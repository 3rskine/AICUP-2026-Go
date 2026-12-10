"""M3-recipe GoRankResNet training with random per-game D4 and Fold-7 selection."""
from __future__ import annotations
import os
import argparse, csv, hashlib, json, logging, math, subprocess, sys, threading, time
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.network import GoRankResNet
from train_t2_cached import ShardDataset
from shared_t2_eval import load_fold7_cache, expected_reward_decode

RANKS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
ADJ = math.exp(-1)
def gpu_prefetch_batches(cpu_batches, depth=8):
    stream=torch.cuda.Stream(); pending=[]; exhausted=False
    def enqueue():
        nonlocal exhausted
        if exhausted: return
        try: xc,yc=next(cpu_batches)
        except StopIteration: exhausted=True; return
        with torch.cuda.stream(stream):
            x=xc.to(device="cuda",dtype=torch.float32,non_blocking=True)
            y=yc.to(device="cuda",dtype=torch.long,non_blocking=True)
        pending.append((x,y))
    for _ in range(depth): enqueue()
    current=torch.cuda.current_stream()
    while pending:
        current.wait_stream(stream)
        x,y=pending.pop(0); x.record_stream(current); y.record_stream(current)
        enqueue()
        yield x,y

def sample_d4(x):
    """Independently choose one of the eight square symmetries for every game."""
    codes = torch.randint(0, 8, (len(x),), device=x.device)
    out = torch.empty_like(x)
    for code in range(8):
        idx = torch.where(codes == code)[0]
        if not idx.numel(): continue
        part = x.index_select(0, idx)
        k = code // 2
        if k: part = torch.rot90(part, k, dims=(-2, -1))
        if code & 1: part = torch.flip(part, dims=(-1,))
        out.index_copy_(0, idx, part)
    return out

def d4_view(x, code):
    y = torch.rot90(x, code // 2, dims=(-2, -1)) if code // 2 else x
    return torch.flip(y, dims=(-1,)) if code & 1 else y

class Monitor:
    def __init__(self, path): self.path=path; self.rows=[]; self.stop_event=threading.Event()
    def run(self):
        while not self.stop_event.is_set():
            try:
                raw=subprocess.check_output(["nvidia-smi","--query-gpu=timestamp,utilization.gpu,memory.used","--format=csv,noheader,nounits"],text=True,timeout=5).strip().splitlines()[0]
                ts,u,m=[v.strip() for v in raw.split(",")]
                self.rows.append([ts,u,m])
                with self.path.open("w",newline="",encoding="utf-8") as f:
                    w=csv.writer(f); w.writerow(["timestamp","gpu_util_percent","memory_used_mib"]); w.writerows(self.rows)
            except Exception: pass
            self.stop_event.wait(30)
    def start(self): self.thread=threading.Thread(target=self.run,daemon=True); self.thread.start()
    def stop(self): self.stop_event.set(); self.thread.join(timeout=8)

def rewards(p, labels):
    pred=np.asarray([expected_reward_decode(row) for row in p])
    d=np.abs(pred-labels)
    return np.where(d==0,1.0,np.where(d==1,ADJ,0.0))

def eval_fold7(model, cache, device, batch_size=64, tta=False):
    manifest, metadata, arrays=load_fold7_cache(cache)
    model.eval(); game_lp=[]
    with torch.inference_mode():
        for arr in arrays:
            for s in range(0,len(arr),batch_size):
                x=torch.from_numpy(np.array(arr[s:s+batch_size],copy=True)).to(device=device,dtype=torch.float32)
                if tta:
                    lp=[]
                    for code in range(8):
                        with torch.autocast("cuda",dtype=torch.bfloat16): logits=model(d4_view(x,code))
                        lp.append(F.log_softmax(logits.float(),dim=1))
                    logp=torch.stack(lp).mean(0)
                    logp=logp-torch.logsumexp(logp,dim=1,keepdim=True)
                else:
                    with torch.autocast("cuda",dtype=torch.bfloat16): logits=model(x)
                    logp=F.log_softmax(logits.float(),dim=1)
                game_lp.append(logp.cpu().numpy())
    game_lp=np.concatenate(game_lp); groups=defaultdict(list)
    for i,row in enumerate(metadata): groups[row["question_id"]].append(i)
    qids=list(groups); probs=[]; labels=[]
    for q in qids:
        inds=sorted(groups[q],key=lambda i:int(metadata[i]["game_index"]))
        labs={int(metadata[i]["label"]) for i in inds}
        if len(labs)!=1: raise ValueError(f"varying Fold-7 labels in {q}")
        agg=game_lp[inds].sum(0); agg-=agg.max(); agg=np.exp(agg); agg/=agg.sum()
        probs.append(agg); labels.append(next(iter(labs)))
    probs=np.asarray(probs); labels=np.asarray(labels)
    return {"question_ids":qids,"probs":probs,"reward":float(rewards(probs,labels).mean()),
            "questions":len(qids),"players":len(qids)//4,"games":len(metadata),"tta":tta}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--cache-dir",type=Path,default=ROOT/"runs/r2_gpu/cache/t2_uint8_shards_v1")
    ap.add_argument("--fold7-cache",type=Path,default=ROOT/"runs/r2_gpu/cache/shared_fold7_v1")
    ap.add_argument("--run-dir",type=Path,required=True)
    ap.add_argument("--epochs",type=int,default=5)
    ap.add_argument("--batch-size",type=int,default=256)
    ap.add_argument("--workers",type=int,default=8)
    ap.add_argument("--compile",action="store_true")
    ap.add_argument("--resume",type=Path)
    args=ap.parse_args()
    if not 1<=args.workers<=6: raise ValueError("workers must be 1..6")
    if args.run_dir.exists() and any(args.run_dir.iterdir()) and not args.resume: raise FileExistsError(args.run_dir)
    args.run_dir.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format="%(asctime)s | %(levelname)s | %(message)s",handlers=[logging.FileHandler(args.run_dir/"train.log",encoding="utf-8"),logging.StreamHandler()])
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    torch.manual_seed(20261106); np.random.seed(20261106); torch.set_num_threads(4)
    device=torch.device("cuda"); model=GoRankResNet().to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
    epoch0=1; step=0; images=0; skip=0
    if args.resume:
        ck=torch.load(args.resume,map_location="cpu",weights_only=False)
        model.load_state_dict(ck["model_state_dict"]); optimizer.load_state_dict(ck["optimizer_state_dict"])
        step=int(ck["step"]); images=int(ck["images"]); epoch0=int(ck["epoch"])
        # Recompute the resume offset for the selected batch size.
        skip=max(0,(images-(epoch0-1)*702111)//args.batch_size)
        if ck.get("epoch_complete"): epoch0+=1; skip=0
    train_model=torch.compile(model,mode="default",dynamic=False) if args.compile else model
    ds=ShardDataset(args.cache_dir)
    if ds.total!=702111: raise ValueError(f"expected 702111 fold0-6 games, got {ds.total}")
    loader=DataLoader(ds,batch_size=args.batch_size,shuffle=True,num_workers=args.workers,pin_memory=True,persistent_workers=True,prefetch_factor=3,drop_last=True)
    half=len(loader)//2; logging.info("TRAIN_START games=%d steps_per_epoch=%d batch=%d workers=%d lr=1e-3 wd=1e-4 epochs=%d compile=%s D4=per_sample BF16=true",ds.total,len(loader),args.batch_size,args.workers,args.epochs,args.compile)
    # Preserve prior Fold-7 checkpoints and scores when resuming the interrupted run.
    eval_i=0; best=[]; records=[]
    prior_log=args.run_dir/"train.log"
    if args.resume and prior_log.exists():
        for line in prior_log.read_text(encoding="utf-8",errors="replace").splitlines():
            marker="FOLD7_EVAL "
            if marker in line:
                try:
                    rec=json.loads(line.split(marker,1)[1]); records.append(rec); eval_i=max(eval_i,int(rec["eval_index"]))
                except Exception: pass
        for p in args.run_dir.glob("best_candidate_*.pth"):
            try:
                old=torch.load(p,map_location="cpu",weights_only=False)
                best.append((float(old["fold7_no_tta_reward"]),p))
            except Exception: pass
        best=sorted(best,key=lambda z:z[0],reverse=True)[:2]
    monitor=Monitor(args.run_dir/"nvidia_smi_30s.csv"); monitor.start(); started=time.monotonic(); last_time=started; interval=0
    try:
        for epoch in range(epoch0,args.epochs+1):
            model.train(); eloss=[]; eimg=0
            for bi,(x,y) in enumerate(gpu_prefetch_batches(iter(loader),depth=8)):
                if epoch==epoch0 and bi<skip: continue
                x=sample_d4(x)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.bfloat16): logits=train_model(x); loss=F.cross_entropy(logits.float(),y)
                loss.backward(); optimizer.step(); step+=1; images+=len(y); eimg+=len(y); eloss.append(float(loss.detach()))
                if step%50==0: logging.info("TRAIN_PROGRESS epoch=%d step=%d images=%d loss50=%.5f images_s=%.2f",epoch,step,images,float(np.mean(eloss[-50:])),images/max(time.monotonic()-started,1e-9))
                if step%250==0:
                    torch.save({"epoch":epoch,"batch_in_epoch":bi+1,"step":step,"images":images,"epoch_complete":False,"model_state_dict":model.state_dict(),"optimizer_state_dict":optimizer.state_dict(),"cache_manifest":str((args.cache_dir/"cache_manifest.json").resolve())},args.run_dir/"last_checkpoint.pth")
                if (bi+1)%half==0:
                    model.eval(); eval_i+=1; eval_started=time.monotonic()
                    a=eval_fold7(model,args.fold7_cache,device,tta=False); b=eval_fold7(model,args.fold7_cache,device,tta=True)
                    eval_seconds=time.monotonic()-eval_started
                    rec={"eval_index":eval_i,"epoch":epoch,"epoch_position":(bi+1)/len(loader),"fold7_no_tta_reward":a["reward"],"fold7_tta_reward":b["reward"],"questions":a["questions"],"players":a["players"],"games":a["games"],"eval_seconds":eval_seconds,"training_images":images,"fold8_truth_read":False,"fold9_read_or_featurized":0}
                    records.append(rec); last_time=time.monotonic(); logging.info("FOLD7_EVAL %s",json.dumps(rec))
                    np.savez_compressed(args.run_dir/f"fold7_eval_{eval_i:02d}.npz",question_ids=np.asarray(a["question_ids"]),no_tta_probs=a["probs"],tta_probs=b["probs"])
                    score=rec["fold7_no_tta_reward"]
                    ckpath=args.run_dir/f"best_candidate_{eval_i:02d}.pth"
                    torch.save({"epoch":epoch,"step":step,"model_state_dict":model.state_dict(),"cache_manifest":str((args.cache_dir/"cache_manifest.json").resolve()),"fold7_no_tta_reward":score},ckpath)
                    best.append((score,ckpath)); best=sorted(best,key=lambda z:z[0],reverse=True)[:2]
                    keep={p for _,p in best}
                    for p in args.run_dir.glob("best_candidate_*.pth"):
                        if p not in keep: p.unlink()
                    torch.save({"epoch":epoch,"batch_in_epoch":bi+1,"step":step,"images":images,"epoch_complete":False,"model_state_dict":model.state_dict(),"optimizer_state_dict":optimizer.state_dict(),"cache_manifest":str((args.cache_dir/"cache_manifest.json").resolve())},args.run_dir/"last_checkpoint.pth")
                    model.train()
            torch.save({"epoch":epoch,"batch_in_epoch":0,"step":step,"images":images,"epoch_complete":True,"model_state_dict":model.state_dict(),"optimizer_state_dict":optimizer.state_dict(),"cache_manifest":str((args.cache_dir/"cache_manifest.json").resolve())},args.run_dir/"last_checkpoint.pth")
            logging.info("EPOCH_DONE epoch=%d images=%d seconds=%.1f rate=%.2f",epoch,eimg,time.monotonic()-started,eimg/max(time.monotonic()-started,1e-9))
    finally:
        monitor.stop()
        try: loader._iterator._shutdown_workers()
        except Exception: pass
    # Re-score each retained checkpoint and save the best as the canonical checkpoint.
    best.sort(key=lambda z:z[0],reverse=True)
    (args.run_dir/"evaluation_history.json").write_text(json.dumps(records,indent=2)+"\n",encoding="utf-8")
    manifest={"epochs_requested":args.epochs,"steps":step,"training_images":images,"dataset_games":ds.total,"optimizer":"AdamW","learning_rate":1e-3,"weight_decay":1e-4,"schedule":"fixed M3/E4 recipe","sampler":"global random shuffle; all shard memmaps remain cached per worker","bf16":True,"d4_random_per_sample":True,"torch_compile":args.compile,"dataloader_workers":args.workers,"gpu_prefetch_depth":8,"batch_size":args.batch_size,"fold8_truth_read":False,"fold9_read_or_featurized":0,"evals":records,"best_no_tta_reward":best[0][0] if best else None,"best_checkpoint":str(best[0][1].resolve()) if best else None,"retained_best_checkpoints":[{"reward":float(s),"path":str(p.resolve())} for s,p in best],"wall_seconds":time.monotonic()-started}
    (args.run_dir/"training_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    logging.info("TRAIN_DONE %s",json.dumps(manifest))

if __name__=="__main__": main()
