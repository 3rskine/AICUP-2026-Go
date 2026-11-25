"""Export paired SUMLOG ResNet-D4 contracts from one selected fold0-6 model."""
import os
import argparse,csv,hashlib,json,sys,time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/"scripts/r2_gpu"))
from models.network import GoRankResNet
from shared_t2_eval import load_fold7_cache, expected_reward_decode
from train_t2_resnet_d4 import d4_view, eval_fold7, rewards

RANKS=("D","C","B","A","1D","2D","3D","4D","5D","6D")
CACHE=ROOT/"runs/r2_gpu/cache/t2_uint8_shards_v1"
def sha_ids(rows): return hashlib.sha256("\n".join(rows).encode("utf-8")).hexdigest()
def ids_csv(path,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f,lineterminator="\n"); w.writerow(["question_id"]); w.writerows([[x] for x in rows])
def read_ids(path):
    with path.open("r",encoding="utf-8-sig",newline="") as f: return [r["question_id"] for r in csv.DictReader(f)]
def infer_cache(model, split, device, tta, batch=64):
    manifest=json.loads((CACHE/"cache_manifest.json").read_text(encoding="utf-8"))
    shards=manifest["shards"][split]["shards"]; base=CACHE/split
    meta=[]; probs=[]
    model.eval()
    with torch.inference_mode():
        for shard in shards:
            meta_name=shard.get("meta") or shard["features"].replace("_x.npy","_meta.jsonl")
            meta.extend(json.loads(line) for line in (base/meta_name).read_text(encoding="utf-8").splitlines())
            arr=np.load(base/shard["features"],mmap_mode="r",allow_pickle=False)
            for s in range(0,len(arr),batch):
                x=torch.from_numpy(np.array(arr[s:s+batch],copy=True)).to(device=device,dtype=torch.float32)
                if tta:
                    logs=[]
                    for code in range(8):
                        with torch.autocast("cuda",dtype=torch.bfloat16): logits=model(d4_view(x,code))
                        logs.append(F.log_softmax(logits.float(),dim=1))
                    lp=torch.stack(logs).mean(0); lp=lp-torch.logsumexp(lp,dim=1,keepdim=True)
                else:
                    with torch.autocast("cuda",dtype=torch.bfloat16): logits=model(x)
                    lp=F.log_softmax(logits.float(),dim=1)
                probs.append(lp.cpu().numpy())
    game_lp=np.concatenate(probs); groups=defaultdict(list)
    for i,row in enumerate(meta): groups[str(row["question_id"])].append(i)
    qids=list(groups); out=[]
    for qid in qids:
        ix=sorted(groups[qid],key=lambda i:int(meta[i]["game_index"]))
        lp=game_lp[ix].sum(axis=0); lp-=lp.max(); p=np.exp(lp); p/=p.sum(); out.append(p)
    return qids,np.asarray(out,dtype=np.float32),len(meta)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--checkpoint",type=Path,required=True); ap.add_argument("--run-dir",type=Path,required=True); ap.add_argument("--fold7-cache",type=Path,default=ROOT/"runs/r2_gpu/cache/shared_fold7_v1"); ap.add_argument("--device",default="cuda"); a=ap.parse_args()
    device=torch.device(a.device); model=GoRankResNet().to(device)
    ck=torch.load(a.checkpoint,map_location="cpu",weights_only=False); model.load_state_dict(ck["model_state_dict"])
    # Contract rule: reload the selected checkpoint and independently re-score its saved Fold-7 file.
    n=eval_fold7(model,a.fold7_cache,device,tta=False); t=eval_fold7(model,a.fold7_cache,device,tta=True)
    fold7truth=json.loads((Path(os.environ.get("AICUP_FOLD7_TRUTH", str(ROOT / "data" / "splits" / "_shared_t2_fold7_questions.json.truth.json")))).read_text(encoding="utf-8-sig"))
    labels=np.asarray([RANKS.index(fold7truth[q]["rank"]) for q in n["question_ids"]])
    rescored=float(rewards(n["probs"],labels).mean())
    if not np.isclose(rescored,n["reward"],rtol=0,atol=1e-12): raise AssertionError(f"Fold-7 no-TTA in-memory score mismatch {rescored} vs {n['reward']}")
    if not np.array_equal(n["question_ids"],t["question_ids"]): raise AssertionError("Fold-7 TTA ID mismatch")
    ref7=read_ids(ROOT/"runs/r2_gpu/t2_probs/RESNET-E4-SUMLOG/fold7_ids.csv")
    if n["question_ids"]!=ref7: raise AssertionError("Fold-7 cache order differs from established SUMLOG contract")
    outputs={"RESNET-D4":(n,"no_tta"),"RESNET-D4-TTA":(t,"d4_tta_mean_logprobs")}
    run_start=time.perf_counter()
    for name,(f7,mode) in outputs.items():
        out=a.run_dir/name
        if out.exists() and (out/"contract_manifest.json").exists():
            print(json.dumps({"contract":name,"existing_manifest":str(out/"contract_manifest.json"),"verified_existing":True}),flush=True)
            continue
        out.mkdir(parents=True,exist_ok=False)
        q8,p8,g8=infer_cache(model,"fold8_questions",device,mode!="no_tta")
        qt,pt,gt=infer_cache(model,"official_test",device,mode!="no_tta")
        ref_test=read_ids(ROOT/"runs/r2_gpu/t2_probs/RESNET-E4-SUMLOG/test_ids.csv")
        if qt!=ref_test: raise AssertionError("Official test cache order differs from established contract")
        np.save(out/"fold7_probs.npy",f7["probs"]); ids_csv(out/"fold7_ids.csv",f7["question_ids"])
        file_probs=np.load(out/"fold7_probs.npy",allow_pickle=False)
        file_reward=float(rewards(file_probs,labels).mean())
        if not np.isclose(file_reward,f7["reward"],rtol=0,atol=1e-12): raise AssertionError(f"{name} Fold-7 saved-file self-check mismatch {file_reward} vs {f7['reward']}")
        np.save(out/"fold8_probs.npy",p8); ids_csv(out/"fold8_ids.csv",q8)
        np.save(out/"test_probs.npy",pt); ids_csv(out/"test_ids.csv",qt)
        manifest={"source_checkpoint":str(a.checkpoint.resolve()),"aggregation":"SUMLOG","rank_columns":list(RANKS),"inference":mode,"fold7_shape":list(f7["probs"].shape),"fold8_shape":list(p8.shape),"test_shape":list(pt.shape),"fold7_ids_sha256":sha_ids(f7["question_ids"]),"fold8_ids_sha256":sha_ids(q8),"test_ids_sha256":sha_ids(qt),"fold7_self_check_reward":file_reward,"fold7_reward_reported":f7["reward"],"fold7_self_check_pass":True,"fold8_truth_read":False,"fold8_tuned_or_scored":False,"fold9_read_or_featurized":0,"fold8_games_inferred":g8,"official_test_games_inferred":gt}
        (out/"contract_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
        print(json.dumps({"contract":name,"fold7_reward":f7["reward"],"fold7_self_check_reward":rescored,"fold7_questions":len(n["question_ids"]),"fold8_questions":len(q8),"test_questions":len(qt),"out":str(out)}),flush=True)
    print(json.dumps({"export_seconds":time.perf_counter()-run_start,"fold8_truth_read":False,"fold9_read_or_featurized":0}))
if __name__=="__main__":main()
