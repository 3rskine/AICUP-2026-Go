"""Fine-tune KataGo HumanSL trunk with a rank SetMIL head for T-010.

The only training inputs are the prepared Fold 0-6 pilot rows. Fold 7 and test
rows are featureized for inference after training. No fold 8/9 input is opened.
"""
from __future__ import annotations
import argparse, collections, csv, gzip, hashlib, json, math, multiprocessing as mp
import os, random, sys, time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "shared/t2_pool").exists())
CODE = ROOT / "members/3rskine/code/T-010-t2-hsl-finetune"
DATA = ROOT / "members/3rskine/data/T-010-t2-hsl-finetune"
RESULTS = ROOT / "members/3rskine/results/T-010-t2-hsl-finetune"
SOURCE = DATA / "katago_src/python"
CHECKPOINT = Path(r"C:\Users\user\Desktop\NOPE_AICUP\data\katago\b18c384nbt-humanv0.ckpt")
CHECKPOINT_SHA256 = "84b23476b56a73a775a0f09bad7d1c5c435690adb343aa851e80bf198c0c8b27"
RANKS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
WORKERS = 4
MAX_GAMES_PER_PLAYER = 4  # ~3.2% of 702,111 original training games.

def init_worker():
    global Board, Features, modelconfigs, _feat
    sys.path.insert(0, str(SOURCE))
    from board import Board
    from features import Features
    import modelconfigs
    _feat = None
    globals().update(Board=Board, Features=Features, modelconfigs=modelconfigs)

def _features(game, perspective):
    """Build one v14 19x19 KataGo position after at most the first 64 plies."""
    global _feat
    sys.path.insert(0, str(SOURCE))
    from board import Board, IllegalMoveError
    from features import Features
    import modelconfigs
    if _feat is None:
        torch.serialization.add_safe_globals([collections.defaultdict, float, set])
        config = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)["config"]
        _feat = Features(config, 19)
    moves = []
    boards = [Board(size=19)]
    board = boards[0]
    for color, x, y in game.get("moves", [])[:64]:
        pla = Board.BLACK if color == "B" else Board.WHITE
        loc = Board.PASS_LOC if x < 0 or y < 0 else board.loc(int(x), int(y))
        try:
            board.play(pla, loc)
        except IllegalMoveError:
            break
        moves.append((pla, loc))
        boards.append(board.copy())
    pla = Board.BLACK if perspective == "B" else Board.WHITE
    opp = Board.get_opp(pla)
    # Japanese-like baseline rules; move and stone planes are independent of rules.
    rules = {"koRule":"KO_SIMPLE", "scoringRule":"SCORING_TERRITORY",
             "multiStoneSuicideLegal":False, "encorePhase":0, "taxRule":"TAX_NONE",
             "passWouldEndPhase":False, "asymPowersOfTwo":0, "whiteKomi":7.5}
    b = np.zeros((1, 361, 22), np.float32)
    g = np.zeros((1, _feat.global_input_shape[0]), np.float32)
    _feat.fill_row_features(board, pla, opp, boards, moves, len(moves), rules, b, g, 0)
    spatial = b[0].reshape(19, 19, 22).transpose(2, 0, 1).copy()
    return spatial.astype(np.float16), g[0].astype(np.float16)

def feature_worker(arg):
    key, game, perspective = arg
    try:
        x, g = _features(game, perspective)
        return key, x, g, None
    except Exception as e:
        return key, None, None, f"{type(e).__name__}: {e}"

class SetMIL(nn.Module):
    def __init__(self, dim=384):
        super().__init__()
        self.attention = nn.Sequential(nn.Linear(dim, 128), nn.Tanh(), nn.Linear(128, 1))
        self.rank = nn.Linear(dim, 10)
    def forward(self, x): # players x games x channels
        w = self.attention(x).squeeze(-1).softmax(dim=1)
        return self.rank((x * w.unsqueeze(-1)).sum(dim=1))

def load_model(device, resume=None):
    if hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
        raise RuntimeError("checkpoint SHA-256 mismatch")
    sys.path.insert(0, str(SOURCE))
    from model_pytorch import Model
    from load_model import load_model_state_dict
    torch.serialization.add_safe_globals([collections.defaultdict, float, set])
    raw = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    trunk = Model(raw["config"], 19); trunk.initialize()
    missing, unexpected = trunk.load_state_dict(load_model_state_dict(raw), strict=False)
    if missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch missing={missing} unexpected={unexpected}")
    del raw
    blocks = len(trunk.blocks)
    for block in trunk.blocks[:blocks // 2]:
        for p in block.parameters(): p.requires_grad_(False)
    # Freeze the input stem too; the upper half and final norm remain trainable.
    for p in trunk.conv_spatial.parameters(): p.requires_grad_(False)
    for p in trunk.linear_global.parameters(): p.requires_grad_(False)
    head = SetMIL(trunk.c_trunk)
    if resume and Path(resume).exists():
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        trunk.load_state_dict(ck["trunk"]); head.load_state_dict(ck["head"])
        start_epoch = ck["epoch"] + 1
    else: start_epoch = 0
    return trunk.to(device), head.to(device), start_epoch

def row_features(row):
    return {"moves":row["moves"]}

def read_train(path):
    rows=[]
    with gzip.open(path,"rt",encoding="utf-8") as f:
        for line in f:
            r=json.loads(line)
            if int(r["fold"]) not in range(7): raise RuntimeError("non-training fold in pilot")
            rows.append(r)
    by={}
    for r in rows: by.setdefault(r["player"],[]).append(r)
    rng=random.Random(20261113)
    chosen={p:rng.sample(v,min(MAX_GAMES_PER_PLAYER,len(v))) for p,v in by.items()}
    records=[]; labels=[]; players=[]
    for p, group in chosen.items():
        rank=RANKS.index(group[0]["rank"])
        for r in group:
            records.append((len(records),row_features(r),r["color"]))
            labels.append(rank); players.append(p)
    return records, np.asarray(labels,np.int64), players

def make_batches(trunk, head, spatial, glob, labels, players, optimizer, device, batch_players=8, train=True, status_cb=None):
    unique=sorted(set(players)); rng=np.random.default_rng(20261113)
    pidx={p:[i for i,x in enumerate(players) if x==p] for p in unique}
    batches=[]; last_status=time.monotonic()
    for s in range(0,len(unique),batch_players):
        ps=unique[s:s+batch_players]
        ids=[rng.choice(pidx[p],size=4,replace=len(pidx[p])<4).tolist() for p in ps]
        flat=[int(i) for grp in ids for i in grp]
        embs=[]
        for off in range(0,len(flat),16):
            ix=flat[off:off+16]
            x=torch.from_numpy(spatial[ix].astype(np.float32)).to(device,non_blocking=True)
            g=torch.from_numpy(glob[ix].astype(np.float32)).to(device,non_blocking=True)
            captured=[]
            hook=trunk.act_trunkfinal.register_forward_hook(lambda _m,_i,o: captured.append(o))
            with torch.set_grad_enabled(train), torch.autocast("cuda",dtype=torch.bfloat16):
                trunk(x,g,input_meta=torch.zeros((len(ix),192),device=device),extra_outputs=None)
                emb=captured[0].float().mean(dim=(2,3))
            hook.remove()
            embs.append(emb)
        z=torch.cat(embs,dim=0).reshape(len(ps),4,384)
        y=torch.tensor([labels[pidx[p][0]] for p in ps],device=device)
        with torch.autocast("cuda",dtype=torch.bfloat16): out=head(z)
        loss=nn.functional.cross_entropy(out.float(),y)
        if train:
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
        batches.append((float(loss.detach()),len(flat)))
        if status_cb and time.monotonic()-last_status>=600:
            status_cb(float(np.mean([x for x,_ in batches])),sum(n for _,n in batches))
            last_status=time.monotonic()
    return batches

def save_checkpoint(path, trunk, head, optimizer, epoch):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    torch.save({"trunk":trunk.state_dict(),"head":head.state_dict(),"optimizer":optimizer.state_dict(),"epoch":epoch},tmp)
    os.replace(tmp,path)

def export_contract(trunk, head, contract_out, device):
    from model_pytorch import ExtraOutputs
    trunk.eval(); head.eval()
    contract_out.mkdir(parents=True,exist_ok=True)
    def questions(path):
        out=[]
        with gzip.open(path,"rt",encoding="utf-8") as f:
            for line in f: out.append(json.loads(line))
        return out
    def infer(qs):
        records=[]; bounds=[]
        for q in qs:
            start=len(records)
            for game in q["games"]: records.append((len(records),game,game["color"]))
            bounds.append((start,len(records)))
        with mp.Pool(WORKERS,initializer=init_worker) as pool:
            feats=list(pool.imap(feature_worker,records,chunksize=8))
        bad=[x[3] for x in feats if x[3]]
        if bad: raise RuntimeError(f"inference feature errors={len(bad)} first={bad[0]}")
        sx=np.stack([x[1] for x in feats]); gg=np.stack([x[2] for x in feats]); embeddings=[]
        for off in range(0,len(feats),16):
            x=torch.from_numpy(sx[off:off+16].astype(np.float32)).to(device)
            g=torch.from_numpy(gg[off:off+16].astype(np.float32)).to(device)
            captured=[]; hook=trunk.act_trunkfinal.register_forward_hook(lambda _m,_i,o: captured.append(o))
            with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
                trunk(x,g,input_meta=torch.zeros((len(x),192),device=device),extra_outputs=None)
            hook.remove(); embeddings.extend(captured[0].float().mean(dim=(2,3)).cpu().numpy())
        probs=[]
        with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
            for start,end in bounds:
                z=torch.from_numpy(np.asarray(embeddings[start:end],np.float32))[None].to(device)
                probs.append(torch.softmax(head(z).float(),dim=-1)[0].cpu().numpy())
        return np.asarray(probs,np.float32)
    fold=questions(DATA/"local/fold7_questions.jsonl.gz")
    test=questions(DATA/"local/test_questions.jsonl.gz")
    fp=infer(fold); tp=infer(test)
    ref=ROOT/"shared/t2_pool/RESNET-D4"
    np.save(contract_out/"fold7_probs.npy",fp); np.save(contract_out/"test_probs.npy",tp)
    for name in ("fold7_ids.csv","test_ids.csv"):
        (contract_out/name).write_bytes((ref/name).read_bytes())
    meta={"model_id":"T010-HSL-FT-PILOT","train_folds":[0,1,2,3,4,5,6],"seed":20261113,
          "command":"train.py --train --epochs 1 --export",
          "external_models":[{"name":"KataGo b18c384nbt-humanv0","version":"KataGo v1.15.0",
          "url":"https://github.com/lightvector/KataGo/releases/download/v1.15.0/b18c384nbt-humanv0.bin.gz",
          "license":"KataGo Neural Network License","use":"fine-tuned trunk initialization; local training checkpoint SHA-256 recorded in logs"}]}
    (contract_out/"contract.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print(f"contract_written={contract_out} fold7_questions={len(fp)} test_questions={len(tp)}",flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--train",action="store_true"); ap.add_argument("--epochs",type=int,default=1); ap.add_argument("--export",action="store_true")
    ap.add_argument("--batch-players",type=int,default=8); ap.add_argument("--resume",action="store_true"); ap.add_argument("--probe",action="store_true")
    ap.add_argument("--checkpoint-out",type=Path,default=DATA/"checkpoints/hsl_ft.pt")
    ap.add_argument("--contract-out",type=Path,default=RESULTS/"contract/HSL-FT-PILOT")
    a=ap.parse_args(); torch.set_num_threads(WORKERS); torch.manual_seed(20261113); np.random.seed(20261113)
    device=torch.device("cuda")
    if not a.train and not a.export: raise SystemExit("pass --train or --export")
    if a.export:
        trunk,head,_=load_model(device,a.checkpoint_out)
        ck=torch.load(a.checkpoint_out,map_location="cpu",weights_only=False)
        trunk.load_state_dict(ck["trunk"]); head.load_state_dict(ck["head"])
        export_contract(trunk,head,a.contract_out,device)
        (DATA/"status.json").write_text(json.dumps({"stage":"complete","epoch":1},indent=2),encoding="utf-8")
        (RESULTS/"TRAIN_DONE").write_text("one_epoch_and_contract_complete\n",encoding="utf-8")
        return
    train_path=DATA/"local/train_sub.jsonl.gz"
    rec, labels, players=read_train(train_path)
    if a.probe:
        rec=rec[:256]; labels=labels[:256]; players=players[:256]
    # 4 games per player is a 3.2% cap relative to all 702,111 source games.
    print(f"training_players={len(set(players))} training_games={len(rec)} source_fraction={len(rec)/702111:.5f}",flush=True)
    t0=time.perf_counter()
    with mp.Pool(WORKERS,initializer=init_worker) as pool:
        parsed=list(pool.imap(feature_worker,rec,chunksize=8))
    bad=[x[3] for x in parsed if x[3]]
    if bad: raise RuntimeError(f"feature errors {len(bad)}; first={bad[0]}")
    spatial=np.stack([x[1] for x in parsed]); glob=np.stack([x[2] for x in parsed])
    feature_sec=time.perf_counter()-t0
    print(f"feature_games_per_s={len(rec)/feature_sec:.2f} feature_seconds={feature_sec:.1f}",flush=True)
    trunk,head,start_epoch=load_model(device,a.checkpoint_out if a.resume else None)
    hook_records=[]
    def capture(_m,_i,o): hook_records.append(o)
    # Train only trunk+new rank head. No optimizer slots for frozen parameters.
    trunk_params=[p for p in trunk.parameters() if p.requires_grad]
    opt=torch.optim.AdamW([{"params":trunk_params,"lr":1e-4},{"params":head.parameters(),"lr":1e-3}])
    if a.resume and a.checkpoint_out.exists():
        ck=torch.load(a.checkpoint_out,map_location="cpu",weights_only=False); opt.load_state_dict(ck["optimizer"])
    for epoch in range(start_epoch,a.epochs):
        started=time.perf_counter(); trunk.train(); head.train()
        def emit_status(loss,games):
            elapsed=max(time.perf_counter()-t0,1e-6); rate=games/max(time.perf_counter()-started,1e-6)
            status={"stage":"train","epoch":epoch+1,"loss":loss,"games_per_s":rate,
                    "elapsed_h":elapsed/3600,"eta_h":(len(rec)-games)/max(rate,1e-6)/3600}
            (DATA/"status.json").write_text(json.dumps(status,indent=2),encoding="utf-8")
            print(json.dumps(status),flush=True)
        losses=make_batches(trunk,head,spatial,glob,labels,players,opt,device,a.batch_players,True,emit_status)
        torch.cuda.synchronize(); elapsed=time.perf_counter()-started
        games=sum(n for _,n in losses); loss=float(np.mean([x for x,_ in losses])); rate=games/max(elapsed,1e-6)
        save_checkpoint(a.checkpoint_out,trunk,head,opt,epoch)
        status={"stage":"train","epoch":epoch+1,"loss":loss,"games_per_s":rate,
                "elapsed_h":(time.perf_counter()-t0)/3600,"eta_h":(a.epochs-epoch-1)*games/max(rate,1e-6)/3600,
                "peak_allocated_gb":torch.cuda.max_memory_allocated()/2**30,
                "peak_reserved_gb":torch.cuda.max_memory_reserved()/2**30,
                "gpu_name":torch.cuda.get_device_name(0)}
        (DATA/"status.json").write_text(json.dumps(status,indent=2),encoding="utf-8")
        print(json.dumps({**status,"checkpoint":str(a.checkpoint_out)}),flush=True)
        if a.probe: break
    if a.probe:
        print("PROBE_DONE",flush=True); return
    export_contract(trunk,head,a.contract_out,device)
    (DATA/"status.json").write_text(json.dumps({"stage":"complete","epoch":a.epochs},indent=2),encoding="utf-8")
    (RESULTS/"TRAIN_DONE").write_text("training_and_contract_complete\n",encoding="utf-8")

if __name__=="__main__": main()
