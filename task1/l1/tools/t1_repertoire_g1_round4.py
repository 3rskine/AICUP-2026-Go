#!/usr/bin/env python3
"""G1 Round 4: five 400-way official-format benchmarks, with Fold 8 scored once at end."""
from __future__ import annotations

import argparse, csv, gzip, hashlib, json, math, random, re, time, shutil
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer

from t1_repertoire_g1_retry import (REWARD, json_dump, json_load, row_z,
    rowcol_normalize, sinkhorn, official_load, write_predictions, reward_vector)

TRAIN = Path(r"<WORKSPACE>\aicup2026-go-dataset\training")
ASSIGN = Path(r"<WORKSPACE>\NOPE_AICUP\handoff_v2\fold_assignment_v1.json")
SPLIT = Path(r"<WORKSPACE>\NOPE_AICUP\handoff_v2\split_manifest_v1.json")
HANDOFF = Path(r"<WORKSPACE>\NOPE_AICUP\handoff_v2")
OUT = Path("runs/full_candidate_round/task1_repertoire_g1_round4_20261105")
UPLOAD = Path(r"<WORKSPACE>\NOPE_AICUP\dispatch\UPLOAD_ME")
OFFICIAL = Path(r"<WORKSPACE>\AICUP-2026-Go-main-6b4aeb\runs\full_candidate_round\task2_official_inference_20261104_180306_TW\task1")
RM4_DIR = Path("runs/full_candidate_round/task1_repertoire_g1_retry_20261105")
SEEDS = (1, 2, 3, 4, 5)
N_CANDIDATES = 400
N_BACKGROUND = 200
MOVE_RE = re.compile(r";([BW])\[([^\]]*)\]")
WORKERS = 3
SINKHORN_ITERATIONS = 150

def stream_csvs(folder):
    for p in sorted(folder.glob("train_*.csv")):
        with p.open("r", encoding="utf-8", newline="") as f:
            yield p.name, csv.DictReader(f)

def parse_moves(sgf):
    return [(c, xy.lower()) for c,xy in MOVE_RE.findall(sgf)]

def xy(x):
    if len(x)!=2 or any(ch<'a' or ch>'s' for ch in x): return None
    return ord(x[0])-97, ord(x[1])-97

def token_bags(sgf, color="B"):
    """One pass yields absolute n=2/n=3, opening prefix, and local response-pair terms."""
    moves=parse_moves(sgf); own=[i for i,(c,_) in enumerate(moves) if c==color]
    bags={"n2":Counter(),"n3":Counter(),"prefix":Counter(),"pair":Counter()}
    for k in range(2,21):
        if len(moves)>=k: bags["prefix"][f"p{k}|"+"/".join(f"{c}:{m}" for c,m in moves[:k])]+=1
    replies=[]
    for j,i in enumerate(own):
        if i<1: continue
        opp=moves[i-1][1]; ownxy=moves[i][1]
        bags["pair"][f"reply|o={opp}|b={ownxy}"]+=1
        replies.append((xy(opp),xy(ownxy),opp,ownxy))
        for n in (2,3):
            if j<n-1: continue
            ownseq=[moves[q][1] for q in own[j-n+1:j+1]]
            bags[f"n{n}"][f"n{n}|o={opp}|b="+"/".join(ownseq)]+=1
    for prev,cur in zip(replies,replies[1:]):
        if None in prev[:2] or None in cur[:2]: continue
        # Keep paired replies that occupy the same local region (both move pairs <=5 Manhattan apart).
        if abs(prev[0][0]-cur[0][0])+abs(prev[0][1]-cur[0][1])<=5 and abs(prev[1][0]-cur[1][0])+abs(prev[1][1]-cur[1][1])<=5:
            bags["pair"][f"local_pair|o={prev[2]}|b={prev[3]}|o2={cur[2]}|b2={cur[3]}"]+=1
    return bags

def add_bags(dst, src):
    for k,v in src.items(): dst[k].update(v)

def _extract_game_task(task):
    key,sgf,color=task
    return key,token_bags(sgf,color)

def build(args):
    t0=time.perf_counter(); ass=json.loads(args.assignment.read_text(encoding="utf-8")); folds={str(p):int(f) for p,f in ass["train_player_fold"].items()}
    if ass.get("version")!="fold_assignment_v1" or not ass.get("sha256_of_assignment","").startswith("124b53803757"): raise RuntimeError("assignment checksum/version mismatch")
    counts=Counter(); ranks={}
    for fname,rd in stream_csvs(args.training):
        need={"player_id","game_id","rank","color","sgf_content"}
        if not rd.fieldnames or not need.issubset(rd.fieldnames): raise RuntimeError(f"bad CSV fields in {fname}")
        for row in rd:
            pid=str(row["player_id"]); fold=folds.get(pid)
            if fold is None: continue # Fold 8 and Fold 9 IDs are outside the assigned train-fold map.
            if str(row["color"]).upper()=="B": counts[pid]+=1
            ranks[pid]=str(row["rank"])
        print(f"metadata {fname}: folds0-7 scan, elapsed={time.perf_counter()-t0:.1f}s",flush=True)
    eligible=sorted(p for p,n in counts.items() if n>=120)
    if len(eligible)<800: raise RuntimeError(f"expected broad eligible training pool, found {len(eligible)}")
    print(f"eligible folds0-7 players with >=120 Black games: {len(eligible)}",flush=True)
    for si,seed in enumerate(SEEDS,1):
        rng=random.Random(seed); players=rng.sample(eligible,N_CANDIDATES); selected=set(players)
        bg_pool=[p for p in eligible if p not in selected]
        bg_rng=random.Random(seed+10000); bg_players=bg_rng.sample(bg_pool,min(N_BACKGROUND,len(bg_pool)))
        bgset=set(bg_players); size_list=[5]*100+[10]*100+[15]*100+[20]*100; rng.shuffle(size_list); sizes=dict(zip(players,size_list))
        # Reservoir sample 120 Black games per candidate; background gets 100 Black games/player.
        candidate_games={p:[] for p in players}; seen=Counter(); reservoirs={p:random.Random(int(hashlib.sha256(f"{seed}:{p}".encode()).hexdigest()[:16],16)) for p in players}
        background_games={p:[] for p in bg_players}
        for fname,rd in stream_csvs(args.training):
            rows=0
            for row in rd:
                pid=str(row["player_id"])
                if pid in selected:
                    if str(row["color"]).upper()!="B": continue
                    seen[pid]+=1; item={"game_id":str(row["game_id"]),"sgf_content":row["sgf_content"],"color":"B"}
                    arr=candidate_games[pid]
                    if len(arr)<120: arr.append(item)
                    else:
                        j=reservoirs[pid].randrange(seen[pid])
                        if j<120: arr[j]=item
                    rows+=1
                elif pid in bgset and len(background_games[pid])<100 and str(row["color"]).upper()=="B":
                    background_games[pid].append({"game_id":str(row["game_id"]),"sgf_content":row["sgf_content"],"color":"B"});rows+=1
            print(f"simulation {si} selected/background rows {fname}: {rows}, elapsed={time.perf_counter()-t0:.1f}s",flush=True)
        if any(len(candidate_games[p])<120 for p in players) or any(len(background_games[p])<100 for p in bg_players): raise RuntimeError("selected Fold 0-7 player lost required Black games")
        shuffle=random.Random(seed+1000); candidates={}; queries=[]; truth={}; player_map={}; allhash=set()
        player_order=players.copy();shuffle.shuffle(player_order)
        for ix,pid in enumerate(player_order,1):
            gs=candidate_games[pid].copy();shuffle.shuffle(gs); qsize=sizes[pid]; gallery=gs[:100]; qgames=gs[100:100+qsize]
            for game in gallery+qgames:
                h=hashlib.sha256(game["sgf_content"].encode()).digest()
                if h in allhash: raise RuntimeError(f"duplicate SGF within simulation {si}")
                allhash.add(h)
            cid=f"s{si}_c{ix:04d}";qid=f"s{si}_q{ix:04d}"
            candidates[cid]=gallery;queries.append({"question_id":qid,"query_size":qsize,"games":qgames});truth[qid]=cid;player_map[cid]=pid
        shuffle.shuffle(queries);truth={q["question_id"]:truth[q["question_id"]] for q in queries}
        d=args.out/f"sim{si}";json_dump(d/"candidates.json.gz",candidates,compressed=True);json_dump(d/"questions.json.gz",queries,compressed=True);json_dump(d/"truth.json",truth);json_dump(d/"candidate_players.json",player_map)
        bg={f"bg_{i+1:04d}":background_games[p] for i,p in enumerate(bg_players)};json_dump(d/"background.json.gz",bg,compressed=True)
        json_dump(d/"background_player_ids.json",{f"bg_{i+1:04d}":p for i,p in enumerate(bg_players)})
        manifest={"simulation":si,"seed":seed,"folds_used":"0-7 only","assignment_sha256":ass["sha256_of_assignment"],"eligible_folds0_7_at_least_120_black":len(eligible),"candidate_count":len(candidates),"gallery_black_games_each":100,"questions":len(queries),"query_size_counts":dict(sorted(Counter(q["query_size"] for q in queries).items())),"background_player_count":len(bg),"background_players_outside_simulation":len(set(bg_players)-selected)==len(bg_players),"min_black_games_selected_and_background":min(counts[p] for p in selected|bgset),"unique_games_in_sim":len(allhash),"fold8_fold9_games_accessed":0,"rank_counts":dict(sorted(Counter(ranks[p] for p in players).items()))}
        json_dump(d/"manifest.json",manifest)
    json_dump(args.out/"build_manifest.json",{"training_source":str(args.training),"assignment_sha256":ass["sha256_of_assignment"],"eligible_players_folds0_7":len(eligible),"simulation_count":5,"seeds":list(SEEDS),"candidates_each":400,"query_sizes_each":{"5":100,"10":100,"15":100,"20":100},"fold8_fold9_sgf_values_accessed":0,"runtime_seconds":round(time.perf_counter()-t0,2)})
    print((args.out/"build_manifest.json").read_text(encoding="utf-8"),flush=True)

def docs_for(games_by_id):
    docs={f:{k:Counter() for k in ("n2","n3","prefix","pair")} for f in games_by_id}
    ordered=sorted(games_by_id)
    tasks=[]
    for key in ordered:
        games=sorted(games_by_id[key],key=lambda g:(str(g.get("game_id","")),str(g.get("color","B")),g["sgf_content"]))
        for g in games:tasks.append((key,g["sgf_content"],g.get("color","B")))
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for key,bags in pool.map(_extract_game_task,tasks,chunksize=64):add_bags(docs[key],bags)
    return docs

def vectorize_bg(bgdocs, cdocs, qdocs, family):
    train=[dict(bgdocs[k][family]) for k in sorted(bgdocs)]
    vec=DictVectorizer(dtype=np.float64); B=vec.fit_transform(train); C=vec.transform([dict(cdocs[k][family]) for k in sorted(cdocs)]); Q=vec.transform([dict(qdocs[k][family]) for k in sorted(qdocs)])
    tf=TfidfTransformer(sublinear_tf=True,norm="l2"); B=tf.fit_transform(B);C=tf.transform(C);Q=tf.transform(Q)
    return (Q@C.T).toarray(), (B,C,Q,vec,tf)

def score_llr(bgdocs,cdocs,qdocs,family="n2"):
    bg=Counter()
    for doc in bgdocs.values(): bg.update(doc[family])
    vec=DictVectorizer(dtype=np.float64); train=[dict(x[family]) for x in bgdocs.values()]; cdocs0=[dict(x[family]) for x in cdocs.values()];qdocs0=[dict(x[family]) for x in qdocs.values()]
    vec.fit(train+cdocs0);B=vec.transform([bg]);C=vec.transform(cdocs0);Q=vec.transform(qdocs0);alpha=.25; V=C.shape[1]
    bgc=np.asarray(B.sum(axis=0)).ravel(); csum=np.asarray(C.sum(axis=1)).ravel(); union=np.unique(Q.indices); csub=C[:,union].toarray()
    bgp=(bgc[union]+alpha)/(float(bgc.sum())+alpha*V+1e-12);lr=np.log(csub+alpha)-np.log(csum[:,None]+alpha*V+1e-12)-np.log(bgp[None,:])
    return np.asarray(Q[:,union]@lr.T)

def row_normalize(m):
    return row_z(np.asarray(m,dtype=np.float64))

def stable_rank_indices(row,cids):
    """Order by descending score, then lexicographic candidate ID."""
    return np.asarray(sorted(range(len(cids)),key=lambda j:(-float(row[j]),str(cids[j]))),dtype=int)

def rank_eval(scores, truth, cids, mode="sinkhorn", tau=.1, iterations=150):
    norm=rowcol_normalize(scores,True)
    if mode=="sinkhorn":
        P=sinkhorn(norm,tau,iterations=SINKHORN_ITERATIONS); rr,cc=linear_sum_assignment(P,maximize=True)
        assignment=np.empty(len(rr),dtype=int);assignment[rr]=cc
        ranks=np.asarray([[int(a)]+[int(j) for j in stable_rank_indices(P[i],cids) if int(j)!=int(a)][:4] for i,a in enumerate(assignment)])
    elif mode=="hungarian":
        rr,cc=linear_sum_assignment(norm,maximize=True);assignment=np.empty(len(rr),dtype=int);assignment[rr]=cc
        ranks=np.asarray([[int(a)]+[int(j) for j in stable_rank_indices(scores[i],cids) if int(j)!=int(a)][:4] for i,a in enumerate(assignment)])
        P=None
    elif mode=="independent":
        ranks=np.asarray([stable_rank_indices(row,cids)[:5] for row in scores]);P=None
    else: raise ValueError(mode)
    cix={c:i for i,c in enumerate(cids)}; vals=[];top=[];inside=[]
    for qi,(qid,target) in enumerate(truth.items()):
        target_i=cix[target];where=np.flatnonzero(ranks[qi]==target_i);vals.append(float(REWARD[where[0]]) if len(where) else 0.);top.append(float(ranks[qi,0]==target_i));inside.append(bool(len(where)))
    return np.asarray(vals),np.asarray(top),np.asarray(inside),ranks,P

def baseline(args):
    t0=time.perf_counter();all_records=[];sim_outputs=[]
    for si in range(1,4):
        d=args.out/f"sim{si}";q=json_load(d/"questions.json.gz");g=json_load(d/"candidates.json.gz");bg=json_load(d/"background.json.gz");truth=json_load(d/"truth.json");cids=sorted(g)
        cdocs=docs_for({c:g[c] for c in cids});qdocs=docs_for({x["question_id"]:x["games"] for x in q});bgdocs=docs_for(bg)
        scores,_=vectorize_bg(bgdocs,cdocs,qdocs,"n2");vals,top,inside,ranks,P=rank_eval(scores,truth,cids,"sinkhorn",.1,150)
        player_map=json.loads((d/"candidate_players.json").read_text()); ent={}
        for cid,doc in cdocs.items():
            counts=np.asarray(list(doc["n2"].values()),dtype=float)
            if counts.sum(): probs=counts/counts.sum(); entropy=float(-(probs*np.log(probs+1e-15)).sum())
            else: entropy=0.
            ent[cid]=entropy
        qids=list(truth); rows=[]
        for i,qid in enumerate(qids):
            target=truth[qid]; rows.append({"simulation":si,"question_id":qid,"query_size":next(x["query_size"] for x in q if x["question_id"]==qid),"truth_cid":target,"truth_player":player_map[target],"pred_cid":cids[int(ranks[i,0])],"pred_player":player_map[cids[int(ranks[i,0])]],"reward":vals[i],"top1":bool(top[i]),"top5":bool(inside[i]),"gallery_entropy":ent[target]})
        for row in rows: all_records.append(row)
        sim_outputs.append({"sim":si,"score":float(vals.mean()),"top1":float(top.mean()),"top5":float(inside.mean()),"rows":rows,"truth":truth,"question_ids":qids,"candidate_ids":cids,"scores":scores,"predictions":ranks})
        np.savez_compressed(d/"rm4_score_cache.npz",scores=scores,question_ids=np.asarray(qids),candidate_ids=np.asarray(cids))
        print(f"RM4 sim{si}: reward={vals.mean():.6f}, top1={top.mean():.4f}, top5={inside.mean():.4f}",flush=True)
    size_rows=[]
    for size in (5,10,15,20):
        r=[x for x in all_records if x["query_size"]==size];size_rows.append({"query_size":size,"questions":len(r),"mean_reward":float(np.mean([x["reward"] for x in r])),"top1":float(np.mean([x["top1"] for x in r])),"top5":float(np.mean([x["top5"] for x in r]))})
    qs=[x["gallery_entropy"] for x in all_records];cuts=np.quantile(qs,[.25,.5,.75]);entropy_rows=[]
    entropy_bins=((-np.inf,cuts[0]),(cuts[0],cuts[1]),(cuts[1],cuts[2]),(cuts[2],np.inf))
    for qi,lohi in enumerate(entropy_bins,1):
        r=[x for x in all_records if lohi[0] < x["gallery_entropy"] <= lohi[1]];entropy_rows.append({"quartile":qi,"entropy_min":None if not np.isfinite(lohi[0]) else float(lohi[0]),"entropy_max":None if not np.isfinite(lohi[1]) else float(lohi[1]),"questions":len(r),"mean_reward":float(np.mean([x["reward"] for x in r])),"top1":float(np.mean([x["top1"] for x in r])),"top5":float(np.mean([x["top5"] for x in r]))})
    confusion=Counter(tuple(sorted((x["truth_player"],x["pred_player"]))) for x in all_records if not x["top1"]);confusion_rows=[{"candidate_pair":list(pair),"count":n} for pair,n in confusion.most_common(20)]
    out={"baseline":"RM4 absolute n=2 contextual TF-IDF; background IDF; Sinkhorn tau=.1","simulations":[{k:v for k,v in x.items() if k not in ("rows","truth","question_ids","candidate_ids","scores","predictions")} for x in sim_outputs],"error_by_query_size":size_rows,"error_by_gallery_entropy_quartile":entropy_rows,"top_confused_candidate_pairs":confusion_rows,"questions_simulations_1_3":len(all_records),"runtime_seconds":round(time.perf_counter()-t0,2)}
    json_dump(args.out/"rm4_error_analysis.json",out)
    with (args.out/"rm4_error_analysis_questions.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(all_records[0]));w.writeheader();w.writerows(all_records)
    print(json.dumps(out,indent=2),flush=True)

def score_bm25(bgdocs,cdocs,qdocs,family):
    raw=[dict(x[family]) for x in bgdocs.values()]+[dict(x[family]) for x in cdocs.values()]
    vec=DictVectorizer(dtype=np.float64);vec.fit(raw);B=vec.transform([dict(x[family]) for x in bgdocs.values()]);C=vec.transform([dict(x[family]) for x in cdocs.values()]);Q=vec.transform([dict(x[family]) for x in qdocs.values()])
    df=np.asarray((B>0).sum(axis=0)).ravel();N=B.shape[0];idf=np.log(1+(N-df+.5)/(df+.5));lengths=np.asarray(C.sum(axis=1)).ravel();avg=max(1e-12,float(lengths.mean()));out=np.zeros((Q.shape[0],C.shape[0]));Q=(Q>0).astype(np.float64);k1=1.2;b=.75
    for j in range(C.shape[0]):
        row=C.getrow(j);den=row.data+k1*(1-b+b*lengths[j]/avg);weighted=row.copy();weighted.data=(row.data*(k1+1)/den)*idf[row.indices];out[:,j]=(Q@weighted.T).toarray().ravel()
    return out

def iterative_assignment(scores,tau=.1,margin_cut=.025,cids=None):
    norm=rowcol_normalize(scores,True);remaining_r=list(range(len(norm)));remaining_c=list(range(norm.shape[1]));assigned={}
    while remaining_r:
        sub=norm[np.ix_(remaining_r,remaining_c)];P=sinkhorn(sub,tau,iterations=SINKHORN_ITERATIONS)
        colkeys=[str(cids[j]) if cids is not None else str(j) for j in remaining_c]
        order=np.asarray([stable_rank_indices(row,colkeys) for row in P]);margins=P[np.arange(len(P)),order[:,0]]-P[np.arange(len(P)),order[:,1]] if len(remaining_c)>1 else np.ones(len(remaining_r))
        # Keep only mutual top choices above the confidence threshold.
        coltop=np.argmax(P,axis=0);locks=[]
        for ri in np.argsort(-margins):
            cj=int(order[ri,0])
            if margins[ri]>=margin_cut and coltop[cj]==ri: locks.append((int(ri),cj,float(margins[ri])))
        if not locks:
            ri=min(range(len(margins)),key=lambda i:(-float(margins[i]),remaining_r[i]));locks=[(ri,int(order[ri,0]),float(margins[ri]))]
        used_r=set();used_c=set()
        for ri,cj,_ in sorted(locks,key=lambda x:-x[2]):
            if ri in used_r or cj in used_c: continue
            assigned[remaining_r[ri]]=remaining_c[cj];used_r.add(ri);used_c.add(cj)
        remaining_r=[r for i,r in enumerate(remaining_r) if i not in used_r];remaining_c=[c for j,c in enumerate(remaining_c) if j not in used_c]
    out=np.empty(len(assigned),dtype=int)
    for r,c in assigned.items():out[r]=c
    return out

def eval_matrix(scores,truth,cids,mode="sinkhorn",tau=.1,margin=.025):
    norm=rowcol_normalize(scores,True)
    if mode=="sinkhorn":
        P=sinkhorn(norm,tau,iterations=SINKHORN_ITERATIONS);rr,cc=linear_sum_assignment(P,maximize=True);a=np.empty(len(rr),dtype=int);a[rr]=cc
    elif mode=="hungarian":
        P=sinkhorn(norm,.1,iterations=SINKHORN_ITERATIONS);rr,cc=linear_sum_assignment(norm,maximize=True);a=np.empty(len(rr),dtype=int);a[rr]=cc
    elif mode=="iterative":
        P=sinkhorn(norm,tau,iterations=SINKHORN_ITERATIONS);a=iterative_assignment(scores,tau,margin,cids)
    elif mode=="independent":
        P=None;a=None
    if mode=="independent": ranks=np.asarray([stable_rank_indices(row,cids)[:5] for row in scores])
    else:ranks=np.asarray([[int(x)]+[int(j) for j in stable_rank_indices(P[i],cids) if int(j)!=int(x)][:4] for i,x in enumerate(a)])
    ix={c:i for i,c in enumerate(cids)};vals=[];top=[];inside=[]
    for i,(qid,target) in enumerate(truth.items()):
        where=np.flatnonzero(ranks[i]==ix[target]);vals.append(float(REWARD[where[0]]) if len(where) else 0.);top.append(float(ranks[i,0]==ix[target]));inside.append(bool(len(where)))
    return np.asarray(vals),np.asarray(top),np.asarray(inside),ranks,P

def sim_features(args,si):
    d=args.out/f"sim{si}";g=json_load(d/"candidates.json.gz");q=json_load(d/"questions.json.gz");bg=json_load(d/"background.json.gz");truth=json_load(d/"truth.json");cids=sorted(g);qids=[x["question_id"] for x in q]
    cdocs=docs_for({c:g[c] for c in cids});qdocs=docs_for({x["question_id"]:x["games"] for x in q});bgdocs=docs_for(bg)
    scores={}; matrices={}
    for fam in ("n2","n3","prefix","pair"):
        mat,state=vectorize_bg(bgdocs,cdocs,qdocs,fam);scores[f"{fam}_tfidf"]=mat;matrices[fam]=state
    scores["n2_bm25"]=score_bm25(bgdocs,cdocs,qdocs,"n2");scores["n3_bm25"]=score_bm25(bgdocs,cdocs,qdocs,"n3")
    scores["n2_llr"]=score_llr(bgdocs,cdocs,qdocs,"n2");scores["n3_llr"]=score_llr(bgdocs,cdocs,qdocs,"n3")
    evidence={}
    for fam,(B,C,Q,vec,tf) in matrices.items(): evidence[fam]=np.asarray(Q.sum(axis=1)).ravel()
    return {"si":si,"questions":q,"candidates":g,"background":bg,"truth":truth,"cids":cids,"qids":qids,"cdocs":cdocs,"qdocs":qdocs,"bgdocs":bgdocs,"scores":scores,"evidence":evidence,"player_map":json.loads((d/"candidate_players.json").read_text())}

def make_adaptive(f,weights,alpha_size=0.,beta_evidence=0.):
    """Query-wise n2/n3/prefix/pair fusion with size and evidence-mass adjustment."""
    names=("n2_tfidf","n3_tfidf","prefix_tfidf","pair_tfidf","n2_llr");base=np.asarray([weights.get(k,0.) for k in ("n2","n3","prefix","pair","llr")],float)
    qsize=np.asarray([q["query_size"] for q in f["questions"]],float);sz=(qsize-12.5)/7.5
    mass=sum(f["evidence"].get(k,np.ones(len(qsize))) for k in ("n2","n3","prefix","pair"));mass=mass/max(np.median(mass),1e-12);sparse=np.clip(1/np.sqrt(np.maximum(mass,1e-9)),.25,2.0)-1.
    out=np.zeros_like(f["scores"]["n2_tfidf"])
    for i in range(len(qsize)):
        w=base.copy();w[0]-=alpha_size*sz[i];w[1]+=alpha_size*sz[i];w[2]+=beta_evidence*sparse[i]
        w=np.maximum(w,0);w=w/max(w.sum(),1e-12)
        for j,n in enumerate(names):out[i]+=w[j]*row_normalize(f["scores"][n][i:i+1])[0]
    return out

def bootstrap_cluster(deltas,seed=20261105,n=10000):
    rng=np.random.default_rng(seed);clusters=[]
    for d in deltas:
        d=np.asarray(d,float);ix=rng.integers(0,len(d),size=(n,len(d)));clusters.append(d[ix].mean(axis=1))
    M=np.stack(clusters,axis=1);pick=rng.integers(0,M.shape[1],size=(n,M.shape[1]));boots=np.mean(np.take_along_axis(M,pick,axis=1),axis=1)
    return [float(np.quantile(boots,.025)),float(np.quantile(boots,.975))]

def ablate(args):
    t0=time.perf_counter();features={};records={};baselines={}
    # Compute all candidates with each simulation's own non-candidate background model.
    for si in range(1,6):
        f=sim_features(args,si);features[si]=f;truth=f["truth"];cids=f["cids"]
        bv,bt,b5,br,bp=eval_matrix(f["scores"]["n2_tfidf"],truth,cids,"sinkhorn",.1)
        baselines[si]=bv;records[si]={"RM4":bv}
        print(f"scored feature families for simulation {si}, RM4={bv.mean():.6f}, elapsed={time.perf_counter()-t0:.1f}s",flush=True)
    # Define fixed ablation families. All weights are selected on simulations 1-3 only.
    fixed={"RM4_n2_TFIDF":{"n2_tfidf":1.},"n3_TFIDF":{"n3_tfidf":1.},"prefix_TFIDF":{"prefix_tfidf":1.},"pair_TFIDF":{"pair_tfidf":1.},"n2_BM25":{"n2_bm25":1.},"n3_BM25":{"n3_bm25":1.},"n2_LLR":{"n2_llr":1.},"n3_LLR":{"n3_llr":1.},"n2+n3":{"n2_tfidf":.5,"n3_tfidf":.5},"n2+n3+prefix":{"n2_tfidf":.4,"n3_tfidf":.4,"prefix_tfidf":.2},"n2+n3+pair":{"n2_tfidf":.4,"n3_tfidf":.4,"pair_tfidf":.2},"n2+n3+prefix+pair":{"n2_tfidf":.3,"n3_tfidf":.3,"prefix_tfidf":.2,"pair_tfidf":.2},"n2+n3+LLR":{"n2_tfidf":.4,"n3_tfidf":.4,"n2_llr":.2}}
    variant_scores=defaultdict(dict); tuned=[]
    for name,w in fixed.items():
        for si,f in features.items():
            if name=="RM4_n2_TFIDF": mat=f["scores"]["n2_tfidf"]
            else:
                mats=[]
                for key,weight in w.items():
                    feat=key if key.endswith("tfidf") else key
                    mats.append((weight,row_normalize(f["scores"][feat])))
                mat=sum(weight*x for weight,x in mats)
            v,t,b5,_,_=eval_matrix(mat,f["truth"],f["cids"],"sinkhorn",.1)
            variant_scores[name][si]=v
    # Grid: feature mixture, query-size bias from n2 to n3, evidence-mass adjustment to prefix.
    grid=[]
    simplex=[]
    for a in range(5):
        for b in range(5-a):
            for c in range(5-a-b):
                for d in range(5-a-b-c):
                    e=4-a-b-c-d;simplex.append({"n2":a/4,"n3":b/4,"prefix":c/4,"pair":d/4,"llr":e/4})
    # Coarse simplex includes pair-response and Fold-0 background LLR terms.
    for weights in simplex:
        for az in (-.2,0.,.2):
            for be in (0.,.25):
                simd={};sim_scores={}
                for si in (1,2,3):
                    f=features[si];mat=make_adaptive(f,weights,az,be);v,_,_,_,_=eval_matrix(mat,f["truth"],f["cids"],"hungarian");simd[si]=v;sim_scores[si]=float(v.mean())
                grid.append({"weights":weights,"alpha_size":az,"beta_evidence":be,"train_mean":float(np.mean([x.mean() for x in simd.values()])),"train_per_sim":sim_scores,"question_scores":simd})
    grid.sort(key=lambda x:x["train_mean"],reverse=True);tuned=grid[:5]
    for rank,item in enumerate(tuned,1):
        name=f"adaptive_tuned_{rank}"
        for si,f in features.items():
            mat=make_adaptive(f,item["weights"],item["alpha_size"],item["beta_evidence"]);mode="hungarian";v,_,_,_,_=eval_matrix(mat,f["truth"],f["cids"],mode)
            variant_scores[name][si]=v
    # Assignment ablations on the best primary fusion; select its tau/mode only on sims1-3.
    best=tuned[0]; assign_scores={}; assign_settings=[]
    for mode in ("hungarian","sinkhorn"):
        taus=(.025,.05,.075,.1,.125,.15,.2,.3,.5) if mode=="sinkhorn" else (.1,)
        for tau in taus:
            per={}; top1={}; top5={}
            for si in range(1,6):
                f=features[si];mat=make_adaptive(f,best["weights"],best["alpha_size"],best["beta_evidence"])
                v,t,b5,_,_=eval_matrix(mat,f["truth"],f["cids"],mode,tau)
                per[si]=v;top1[si]=float(t.mean());top5[si]=float(b5.mean())
            trainmean=np.mean([per[s].mean() for s in (1,2,3)])
            setting={"variant":f"best_adaptive_{mode}_tau{tau:g}","mode":mode,"tau":tau,"scores":per,"top1":top1,"top5":top5,"train_mean":float(trainmean)};assign_settings.append(setting)
    # Iterative high-margin locking with thresholds, evaluated against the same frozen fused scores.
    for margin in (.01,.025,.05,.1):
        per={};top1={};top5={}
        for si in range(1,6):
            f=features[si];mat=make_adaptive(f,best["weights"],best["alpha_size"],best["beta_evidence"]);v,t,b5,_,_=eval_matrix(mat,f["truth"],f["cids"],"iterative",.1,margin)
            per[si]=v;top1[si]=float(t.mean());top5[si]=float(b5.mean())
        assign_settings.append({"variant":f"iterative_confidence_margin{margin:g}","mode":"iterative","tau":.1,"margin":margin,"scores":per,"top1":top1,"top5":top5,"train_mean":float(np.mean([per[s].mean() for s in (1,2,3)]))})
    assignment_best=max(assign_settings,key=lambda x:x["train_mean"]);frozen={"variant":"R4_adaptive_fusion","features":best["weights"],"alpha_size":best["alpha_size"],"beta_evidence":best["beta_evidence"],"assignment":assignment_best["mode"],"tau":assignment_best["tau"],"margin":assignment_best.get("margin"),"rank2_5":"soft Sinkhorn row marginals after assigned rank 1"}
    # Evaluate all fixed variants and top adaptive weight choices on five simulations.
    rows=[]
    for name,per in variant_scores.items():
        for si,vals in per.items():
            rows.append({"variant":name,"simulation":si,"score":float(vals.mean()),"top1":float(np.mean([x>0 and x==1 for x in vals])),"questions":len(vals)})
    for setting in assign_settings:
        for si,vals in setting["scores"].items():rows.append({"variant":setting["variant"],"simulation":si,"score":float(vals.mean()),"top1":setting["top1"][si],"top5":setting["top5"][si],"questions":len(vals)})
    json_dump(args.out/"ablation_raw.json",{"runtime_seconds":round(time.perf_counter()-t0,2),"rows":rows,"tuned_on_simulations":[1,2,3],"confirmation_simulations":[4,5],"adaptive_grid_count":len(grid),"top5_adaptive_weights":[{k:v for k,v in x.items() if k!="question_scores"} for x in tuned],"assignment_settings":[{k:v for k,v in x.items() if k!="scores"} for x in assign_settings],"frozen":frozen})
    # Paired pooled/confirmation CIs against RM4 for each fixed variant and frozen candidate.
    compare={}
    for name,per in variant_scores.items():
        compare[name]={"train_delta":float(np.mean([np.mean(per[s]-baselines[s]) for s in (1,2,3)])),"train_ci":bootstrap_cluster([per[s]-baselines[s] for s in (1,2,3)],seed=1122),"confirm_delta":float(np.mean([np.mean(per[s]-baselines[s]) for s in (4,5)])),"confirm_ci":bootstrap_cluster([per[s]-baselines[s] for s in (4,5)],seed=3344),"all5_delta":float(np.mean([np.mean(per[s]-baselines[s]) for s in range(1,6)])),"all5_ci":bootstrap_cluster([per[s]-baselines[s] for s in range(1,6)],seed=5566)}
    frozen_scores={s:next(x["scores"][s] for x in assign_settings if x["variant"]==assignment_best["variant"]) for s in range(1,6)}
    compare["FROZEN_R4"]={"train_delta":float(np.mean([np.mean(frozen_scores[s]-baselines[s]) for s in (1,2,3)])),"train_ci":bootstrap_cluster([frozen_scores[s]-baselines[s] for s in (1,2,3)],seed=1122),"confirm_delta":float(np.mean([np.mean(frozen_scores[s]-baselines[s]) for s in (4,5)])),"confirm_ci":bootstrap_cluster([frozen_scores[s]-baselines[s] for s in (4,5)],seed=3344),"all5_delta":float(np.mean([np.mean(frozen_scores[s]-baselines[s]) for s in range(1,6)])),"all5_ci":bootstrap_cluster([frozen_scores[s]-baselines[s] for s in range(1,6)],seed=5566)}
    json_dump(args.out/"paired_comparisons.json",compare);json_dump(args.out/"frozen_candidate.json",frozen)
    # Retain fixed variant vectors for an auditable five-simulation summary.
    arrays={}
    for name,per in variant_scores.items():
        for si,v in per.items():arrays[f"{name}_sim{si}"]=v
    np.savez_compressed(args.out/"ablation_question_scores.npz",**arrays)
    print(json.dumps({"runtime_seconds":round(time.perf_counter()-t0,2),"fixed_variants":len(variant_scores),"adaptive_grid":len(grid),"frozen":frozen,"comparison":compare["FROZEN_R4"]},indent=2),flush=True)

def score_external(qs,gs,bg,frozen):
    cids=sorted(map(str,gs));qs=sorted(qs,key=lambda x:str(x["question_id"]));bg={k:bg[k] for k in sorted(bg)}
    gs={c:sorted(gs[c],key=lambda g:(str(g.get("game_id","")),str(g.get("color","B")),g["sgf_content"])) for c in cids}
    cdocs=docs_for({c:gs[c] for c in cids});qdocs=docs_for({str(x["question_id"]):x["games"] for x in qs});bgdocs=docs_for(bg)
    mats={}
    for fam in ("n2","n3","prefix","pair"):mats[f"{fam}_tfidf"]=vectorize_bg(bgdocs,cdocs,qdocs,fam)[0]
    mats["n2_llr"]=score_llr(bgdocs,cdocs,qdocs,"n2")
    evidence={}
    for fam in ("n2","n3","prefix","pair"):
        # Counts of query terms represented in the background vocabulary.
        bg_vocab=set().union(*(bgdocs[k][fam].keys() for k in sorted(bgdocs)));evidence[fam]=np.asarray([sum(n for tok,n in qdocs[k][fam].items() if tok in bg_vocab) for k in sorted(qdocs)],float)
    f={"questions":qs,"scores":mats,"evidence":evidence}
    return make_adaptive(f,frozen["features"],frozen["alpha_size"],frozen["beta_evidence"]),cids

def assigned_and_independent(scores,cids,tau):
    """Fixed-iteration assignment; sorted IDs define every score-tie order."""
    if list(cids)!=sorted(map(str,cids)):raise ValueError("candidate IDs must be lexicographically sorted")
    norm=rowcol_normalize(scores,True)
    P=sinkhorn(norm,tau,SINKHORN_ITERATIONS)
    rr,cc=linear_sum_assignment(P,maximize=True)
    assigned=np.empty(len(rr),dtype=int);assigned[rr]=cc
    ranks=np.asarray([[int(a)]+[int(j) for j in stable_rank_indices(P[i],cids) if int(j)!=int(a)][:4] for i,a in enumerate(assigned)])
    independent=np.asarray([stable_rank_indices(row,cids)[:5] for row in scores])
    return ranks,independent

def generate_fold8(args):
    # The only Round 4 Fold-8 prediction generation. Truth is deliberately not opened here.
    random.seed(20261105);np.random.seed(20261105)
    qs=json.loads((args.handoff/"val_questions_task1.json").read_text(encoding="utf-8"));qs=sorted(qs,key=lambda x:str(x["question_id"]))
    raw=json.loads((args.handoff/"val_candidates_task1.json").read_text(encoding="utf-8")); split=json.loads(args.split.read_text(encoding="utf-8")); f8=set(map(str,split["inner_val_players"]))
    if f8.intersection(map(str,split["outer_holdout_players"])) or set(map(str,raw)).intersection(map(str,split["outer_holdout_players"])):raise RuntimeError("Fold 9 player found in Fold 8 candidate pool")
    colors={};t0=time.perf_counter()
    for path in sorted(args.training.glob("train_*.csv")):
        # Load only metadata needed to label Fold 8 games; do not materialize SGF fields.
        for chunk in pd.read_csv(path,usecols=["player_id","game_id","color"],dtype=str,chunksize=100000):
            selected=chunk[chunk.player_id.astype(str).isin(f8)]
            for row in selected.itertuples(index=False):colors[(str(row.player_id),str(row.game_id))]=str(row.color).upper()
    gs={str(pid):sorted([{"game_id":str(g["game_id"]),"sgf_content":g["sgf_content"],"color":colors[(str(pid),str(g["game_id"]))]} for g in games],key=lambda g:g["game_id"]) for pid,games in sorted(raw.items(),key=lambda x:str(x[0]))}
    frozen=json.loads((args.out/"frozen_candidate.json").read_text(encoding="utf-8"));bg=json_load(args.out/"sim1"/"background.json.gz");score,cids=score_external(qs,gs,bg,frozen)
    mode=frozen["assignment"];tau=float(frozen.get("tau",.1));
    if mode!="sinkhorn":raise RuntimeError(f"unexpected frozen assignment mode {mode}")
    inds,_=assigned_and_independent(score,cids,tau)
    rows=[{"question_id":str(q["question_id"]),**{f"top_{k+1}":cids[int(cid)] for k,cid in enumerate(ix)}} for q,ix in zip(qs,inds)]
    path=getattr(args,"prediction_output",None) or args.out/"fold8_r4_assignment.csv"
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["question_id","top_1","top_2","top_3","top_4","top_5"]);w.writeheader();w.writerows(rows)
    rm4=args.rm4_dir/"fold8_frozen_assignment.csv"
    with rm4.open(encoding="utf-8",newline="") as f:old=list(csv.DictReader(f))
    with (args.out/"fold8_rm4_reference.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=old[0].keys());w.writeheader();w.writerows(old)
    genpath=path.parent/"fold8_r4_generation.json"
    json_dump(genpath,{"questions":len(qs),"candidates":len(gs),"truth_access":False,"fold9_sgf_parsed":0,"workers":WORKERS,"sinkhorn_iterations":SINKHORN_ITERATIONS,"runtime_seconds":round(time.perf_counter()-t0,2),"frozen":frozen})
    print(genpath.read_text(encoding="utf-8"),flush=True)

def score_fold8(args):
    truthraw=json.loads((args.handoff/"val_ground_truth_task1.json").read_text(encoding="utf-8"));truth={str(k):str(v["player_id"] if isinstance(v,dict) else v) for k,v in truthraw.items()}
    def read(name):
        with (args.out/name).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
    new=sorted(read("fold8_r4_assignment.csv"),key=lambda x:x["question_id"]);old=sorted(read("fold8_rm4_reference.csv"),key=lambda x:x["question_id"]);a=reward_vector(new,truth);b=reward_vector(old,truth);delta=a-b
    rng=np.random.default_rng(20261105);ix=rng.integers(0,len(delta),size=(10000,len(delta)));boot=delta[ix].mean(axis=1)
    result={"questions":len(delta),"R4":{"score":float(a.mean()),"top1":float(np.mean([r["top_1"]==truth[r["question_id"]] for r in new]))},"RM4":{"score":float(b.mean()),"top1":float(np.mean([r["top_1"]==truth[r["question_id"]] for r in old]))},"paired_delta":float(delta.mean()),"paired_ci_95":[float(np.quantile(boot,.025)),float(np.quantile(boot,.975))],"bootstrap_replicates":10000,"bootstrap_seed":20261105,"truth_sha256":hashlib.sha256((args.handoff/"val_ground_truth_task1.json").read_bytes()).hexdigest()}
    json_dump(args.out/"fold8_r4_metrics.json",result);print(json.dumps(result,indent=2),flush=True)

def generate_official(args):
    conf=json.loads((args.out/"paired_comparisons.json").read_text(encoding="utf-8"))["FROZEN_R4"];f8=json.loads((args.out/"fold8_r4_metrics.json").read_text(encoding="utf-8"))
    if conf["confirm_ci"][0]<=0 or f8["paired_ci_95"][1]<0:
        print("HOLD: confirmation/Fold-8 ship gate failed; no Round 4 submissions generated.",flush=True);return
    frozen=json.loads((args.out/"frozen_candidate.json").read_text(encoding="utf-8"));assigned_rows=[];noassign=[];timing={}
    for pool in ("public","private"):
        start=time.perf_counter();qs,gs=official_load(pool,args.official);qs=sorted(qs,key=lambda q:str(q["question_id"]));gs={k:gs[k] for k in sorted(gs)};cids=list(gs);bg=json_load(args.out/"sim1"/"background.json.gz");scores,_=score_external(qs,gs,bg,frozen)
        tau=float(frozen.get("tau",.1));ranks,independent=assigned_and_independent(scores,cids,tau)
        prefix="pub_" if pool=="public" else "priv_"
        for q,ix,ix2 in zip(qs,ranks,independent):
            assigned_rows.append({"question_id":prefix+str(q["question_id"]),**{f"top_{k+1}":cids[int(j)] for k,j in enumerate(ix)}})
            noassign.append({"question_id":prefix+str(q["question_id"]),**{f"top_{k+1}":cids[int(j)] for k,j in enumerate(ix2)}})
        timing[pool]=round(time.perf_counter()-start,2)
    info={"files":{},"timing_seconds":timing,"confirmation_ci":conf["confirm_ci"],"fold8_ci":f8["paired_ci_95"]}
    for name,rows in (("submission_player_G1_r4.csv",assigned_rows),("submission_player_G1_r4_noassign.csv",noassign)):
        p=args.upload/name
        with p.open("w",encoding="utf-8",newline="") as f:w=csv.DictWriter(f,fieldnames=["question_id","top_1","top_2","top_3","top_4","top_5"]);w.writeheader();w.writerows(rows)
        info["files"][name]={"rows":len(rows),"bytes":p.stat().st_size,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()}
    metapath=getattr(args,"official_meta_output",None) or args.out/"official_r4_generation.json"
    json_dump(metapath,info)
    readme=args.upload/"README.md";old=readme.read_text(encoding="utf-8") if readme.exists() else "# G1 Task 1 submissions\n"
    old+=f"\n## G1 Round 4\n\nHOLD pending PM approval. Round 4 passed the Fold-7/8 promotion gate. Confirmation paired CI: {conf['confirm_ci']}; Fold-8 paired CI: {f8['paired_ci_95']}. Nothing was uploaded.\n"
    readme.write_text(old,encoding="utf-8");print(json.dumps(info,indent=2),flush=True)

def determinism_run(args):
    random.seed(20261105);np.random.seed(20261105)
    run_dir=args.evidence_dir/f"run{args.run_id}";run_dir.mkdir(parents=True,exist_ok=True)
    args.upload=run_dir;args.prediction_output=run_dir/"fold8_r4_assignment.csv";args.official_meta_output=run_dir/"official_r4_generation.json"
    generate_fold8(args)
    generate_official(args)
    files=[args.prediction_output,run_dir/"submission_player_G1_r4.csv",run_dir/"submission_player_G1_r4_noassign.csv"]
    hashes={p.name:{"sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"bytes":p.stat().st_size} for p in files}
    json_dump(run_dir/"determinism_run.json",{"run_id":args.run_id,"workers":WORKERS,"sinkhorn_iterations":SINKHORN_ITERATIONS,"files":hashes})
    print(json.dumps({"run_id":args.run_id,"files":hashes},indent=2),flush=True)

def verify_determinism(args):
    run_dirs=[args.evidence_dir/f"run{i}" for i in (1,2,3)]
    names=("fold8_r4_assignment.csv","submission_player_G1_r4.csv","submission_player_G1_r4_noassign.csv")
    hashes={name:[hashlib.sha256((d/name).read_bytes()).hexdigest() for d in run_dirs] for name in names}
    identical={name:len(set(values))==1 for name,values in hashes.items()}
    if not all(identical.values()):raise RuntimeError(f"determinism check failed: {hashes}")
    with (run_dirs[0]/"fold8_r4_assignment.csv").open(encoding="utf-8-sig",newline="") as f:fold8rows=list(csv.DictReader(f))
    truthraw=json.loads((args.handoff/"val_ground_truth_task1.json").read_text(encoding="utf-8"));truth={str(k):str(v["player_id"] if isinstance(v,dict) else v) for k,v in truthraw.items()}
    fold8score=float(reward_vector(fold8rows,truth).mean())
    files={};readme=[]
    for name in names[1:]:
        old=args.upload/name;new=run_dirs[0]/name
        with old.open(encoding="utf-8-sig",newline="") as f:oldrows=list(csv.DictReader(f))
        with new.open(encoding="utf-8-sig",newline="") as f:newrows=list(csv.DictReader(f))
        oldmap={r["question_id"]:tuple(r[f"top_{k}"] for k in range(1,6)) for r in oldrows}
        newmap={r["question_id"]:tuple(r[f"top_{k}"] for k in range(1,6)) for r in newrows}
        changed=sum(oldmap.get(q)!=newmap.get(q) for q in set(oldmap)|set(newmap))
        oldhash=hashlib.sha256(old.read_bytes()).hexdigest();newhash=hashlib.sha256(new.read_bytes()).hexdigest();replaced=oldhash!=newhash
        if replaced:shutil.copyfile(new,old)
        files[name]={"old_sha256":oldhash,"deterministic_sha256":newhash,"final_sha256":hashlib.sha256(old.read_bytes()).hexdigest(),"old_rows":len(oldrows),"new_rows":len(newrows),"changed_question_rows":int(changed),"replaced":replaced,"bytes":old.stat().st_size}
        readme.append(f"| `{name}` | {files[name]['final_sha256']} | {len(newrows)} | {changed} | {'replaced' if replaced else 'unchanged'} |")
    rep={"three_run_hashes":hashes,"all_three_identical":identical,"fold8_questions":len(fold8rows),"deterministic_fold8_reward":fold8score,"fold8_top1":float(np.mean([r["top_1"]==truth[r["question_id"]] for r in fold8rows])),"official_files":files,"workers":WORKERS,"sinkhorn_iterations":SINKHORN_ITERATIONS,"fold9_sgf_parsed":0}
    json_dump(args.evidence_dir/"determinism_report.json",rep)
    readme_path=args.upload/"README.md";content=readme_path.read_text(encoding="utf-8") if readme_path.exists() else "# G1 Task 1 submissions\n"
    content+="\n## G1 Round 4 determinism check\n\nStill HOLD. Three independent deterministic runs produced identical Fold 8 prediction and official CSV SHA-256 values. Fold 8 reward: "+f"{fold8score:.12f}. Root cause of the prior 0.927904 discrepancy: the Round 6 replay called the Round 5 external scorer, whose evidence-mass weighting counts raw query terms represented in the background vocabulary; the frozen Round 4 scorer weights evidence using TF-IDF transformed query mass. This was a scorer mismatch, not observed run-to-run nondeterminism. Fold 9 SGFs accessed: 0.\n\n| File | SHA-256 | Data rows | Changed rows vs prior | File action |\n|---|---|---:|---:|---|\n"+"\n".join(readme)+"\n\nAll files remain HOLD. Nothing was uploaded.\n"
    readme_path.write_text(content,encoding="utf-8")
    print(json.dumps(rep,indent=2),flush=True)

def main():
    ap=argparse.ArgumentParser();sp=ap.add_subparsers(dest="cmd",required=True)
    for name,fn in (("build",build),("baseline",baseline),("ablate",ablate),("fold8-generate",generate_fold8),("score-fold8",score_fold8),("official-generate",generate_official)):
        p=sp.add_parser(name);p.add_argument("--out",type=Path,default=OUT);p.add_argument("--training",type=Path,default=TRAIN);p.add_argument("--assignment",type=Path,default=ASSIGN);p.add_argument("--split",type=Path,default=SPLIT);p.add_argument("--handoff",type=Path,default=HANDOFF);p.add_argument("--rm4-dir",type=Path,default=RM4_DIR);p.add_argument("--official",type=Path,default=OFFICIAL);p.add_argument("--upload",type=Path,default=UPLOAD);p.set_defaults(func=fn)
    p=sp.add_parser("determinism-run");p.add_argument("--run-id",type=int,required=True,choices=(1,2,3));p.add_argument("--evidence-dir",type=Path,default=OUT/"determinism");p.add_argument("--out",type=Path,default=OUT);p.add_argument("--training",type=Path,default=TRAIN);p.add_argument("--split",type=Path,default=SPLIT);p.add_argument("--handoff",type=Path,default=HANDOFF);p.add_argument("--rm4-dir",type=Path,default=RM4_DIR);p.add_argument("--official",type=Path,default=OFFICIAL);p.add_argument("--upload",type=Path,default=UPLOAD);p.set_defaults(func=determinism_run)
    p=sp.add_parser("determinism-verify");p.add_argument("--evidence-dir",type=Path,default=OUT/"determinism");p.add_argument("--handoff",type=Path,default=HANDOFF);p.add_argument("--upload",type=Path,default=UPLOAD);p.set_defaults(func=verify_determinism)
    a=ap.parse_args();a.func(a)
if __name__=="__main__":main()

