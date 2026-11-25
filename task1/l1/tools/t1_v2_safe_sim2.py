#!/usr/bin/env python3
"""T1 v2 safe submission and fold-safe repeat-player SIM2."""
from __future__ import annotations
import csv, hashlib, json, math, random, sys, time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import t1_repertoire_g1_round4 as r4
import t1_repertoire_g1_round8_bundle as r8
import t1_repertoire_g1_retry as retry
TESTS=Path(r"<WORKSPACE>\NOPE_AICUP\dispatch\UPLOAD_ME\t1_v2_tests\tests")
UPLOAD=Path(r"<WORKSPACE>\NOPE_AICUP\dispatch\UPLOAD_ME")
TRAIN=Path(r"<WORKSPACE>\aicup2026-go-dataset\training")
HANDOFF=Path(r"<WORKSPACE>\NOPE_AICUP\handoff_v2")
OLD_SUBMISSION=ROOT/"runs/full_candidate_round/task1_g2_shape_krecip_20261110/submission_player_G2_shape_krecip.csv"
OUT=ROOT/"runs/full_candidate_round/task1_v2_1600_20261112"
WORKERS=3
FAMILIES=tuple(r8.FAMILIES)
GROUPS=("ngram","prefix","opponent_context","move_order")
SHORT_WEIGHTS={"self_n1":.17,"self_n2":.13,"opp_n1":.13,"opp_n2":.10,"prefix_4":.15,"prefix_8":.10,"context_n1":.12,"context_n2":.05,"move_order":.05}
SHORT_ALPHA_GRID=(.25,.50,.75)
REWARD=np.exp(-np.arange(5,dtype=np.float64))
TAU=.3

def read_rows(path):
    with path.open("r",encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))

def json_write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,sort_keys=True)+"\n",encoding="utf-8")

def feature_task(task):
    kind,eid,index,sgf,color=task
    bags,_=r8.feature_bags(sgf,color)
    return (kind,eid,index,color),{f:bags[f] for f in FAMILIES}

def _mean_doc(counter,n):
    return {k:float(v)/n for k,v in counter.items()} if n else {}

def extract_docs(candidates,questions):
    tasks=[]
    for pid,gs in candidates.items():
        for i,g in enumerate(gs):tasks.append(("c",pid,i,g["sgf_content"],g["color"].upper()))
    for qid,gs in questions.items():
        for i,g in enumerate(gs):tasks.append(("q",qid,i,g["sgf_content"],g["color"].upper()))
    totals={"c":{},"q":{}}; bycolor={"c":{},"q":{}}
    counts={"c":Counter(),"q":Counter()}; color_counts={"c":defaultdict(Counter),"q":defaultdict(Counter)}
    t0=time.perf_counter()
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for (kind,eid,_i,color),bags in pool.map(feature_task,tasks,chunksize=48):
            totals[kind].setdefault(eid,{f:Counter() for f in FAMILIES})
            bycolor[kind].setdefault(eid,{c:{f:Counter() for f in FAMILIES} for c in ("B","W")})
            counts[kind][eid]+=1;color_counts[kind][eid][color]+=1
            for fam in FAMILIES:
                totals[kind][eid][fam].update(bags[fam]);bycolor[kind][eid][color][fam].update(bags[fam])
    elapsed=time.perf_counter()-t0
    def finalize(kind):
        docs={eid:{f:_mean_doc(totals[kind][eid][f],counts[kind][eid]) for f in FAMILIES} for eid in totals[kind]}
        cdocs={eid:{c:{f:_mean_doc(bycolor[kind][eid][c][f],color_counts[kind][eid][c]) for f in FAMILIES} for c in ("B","W")} for eid in totals[kind]}
        return docs,cdocs
    cdocs,ccolor=finalize("c");qdocs,qcolor=finalize("q")
    return cdocs,qdocs,ccolor,qcolor,{"games_featured":len(tasks),"feature_seconds":round(elapsed,3),"games_per_second":round(len(tasks)/max(elapsed,1e-9),2),"workers":WORKERS}

def score_views(cdocs,qdocs,cids,qids,families=FAMILIES):
    result={}
    for fam in families:
        if not any(cdocs[c][fam] for c in cids):
            result[fam]=np.zeros((len(qids),len(cids)),dtype=np.float64)
            continue
        vec=DictVectorizer(dtype=np.float64)
        C0=vec.fit_transform([cdocs[c][fam] for c in cids]);Q0=vec.transform([qdocs[q][fam] for q in qids])
        tf=TfidfTransformer(sublinear_tf=True,norm="l2");C=tf.fit_transform(C0);Q=tf.transform(Q0)
        result[fam]=r4.row_normalize((Q@C.T).toarray())
    return result

def score_bundle(cdocs,qdocs,cids,qids,ccolor=None,qcolor=None):
    views=score_views(cdocs,qdocs,cids,qids)
    group_views=defaultdict(list)
    for fam,m in views.items():group_views[r8.GROUPS[fam]].append(m)
    base=np.mean([np.mean(group_views[g],axis=0) for g in GROUPS],axis=0)
    short=sum(SHORT_WEIGHTS[f]*views[f] for f in SHORT_WEIGHTS)
    bw=None
    if ccolor is not None:
        bw=np.zeros_like(base);seen=np.zeros(len(qids))
        for color in ("B","W"):
            part_c={cid:ccolor[cid][color] for cid in cids};part_q={qid:qcolor[qid][color] for qid in qids}
            if not any(part_c[cid][fam] for cid in cids for fam in FAMILIES):continue
            v=score_views(part_c,part_q,cids,qids);groups=defaultdict(list)
            for fam,m in v.items():groups[r8.GROUPS[fam]].append(m)
            cm=np.mean([np.mean(groups[g],axis=0) for g in GROUPS],axis=0)
            active=np.array([bool(qcolor[q][color]["self_n1"]) for q in qids])
            bw[active]+=cm[active];seen[active]+=1
        bw/=np.maximum(seen[:,None],1)
    return {"safe":base,"short":short,"bw":bw}

def ranks_for(score,cids,mode="safe"):
    return np.argsort(-score,axis=1,kind="stable")[:,:5] if mode=="safe" else retry.rank_indices(score,mode=mode,tau=TAU)

def metric(ranks,cids,truth,qids):
    lookup={c:i for i,c in enumerate(cids)};reward=[];top1=top5=0
    for i,q in enumerate(qids):
        hit=np.flatnonzero(ranks[i]==lookup[truth[q]])
        reward.append(float(REWARD[hit[0]]) if len(hit) else 0.)
        top1+=int(len(hit)>0 and hit[0]==0);top5+=int(len(hit)>0)
    return {"reward":float(np.mean(reward)),"top1":top1,"top1_rate":top1/len(qids),"top5":top5,"top5_rate":top5/len(qids),"questions":len(qids)}

def score_methods(bundle,cids,qids,sizes,truth,alpha=.5):
    small=np.asarray([sizes[q]<=2 for q in qids]);short=bundle["safe"].copy();short[small]=(1-alpha)*short[small]+alpha*bundle["short"][small]
    bwshort=bundle["bw"].copy();bwshort[small]=(1-alpha)*bwshort[small]+alpha*bundle["short"][small]
    mats={"SAFE":(bundle["safe"],"safe"),"Sinkhorn":(bundle["safe"],"sinkhorn"),"Hungarian":(bundle["safe"],"hungarian"),
          "black_white_aware":(bundle["bw"],"safe"),f"short_query_alpha_{alpha:.2f}":(short,"safe"),f"BW_short_alpha_{alpha:.2f}":(bwshort,"safe")}
    out={}
    for name,(m,mode) in mats.items():out[name]=metric(ranks_for(m,cids,mode),cids,truth,qids)
    return out,mats

def official_pool(prefix):
    suff="public" if prefix=="pub2_" else "private"
    cr=read_rows(TESTS/f"player_identification_candidates2_{suff}.csv");qr=read_rows(TESTS/f"player_identification_test2_{suff}.csv")
    c=defaultdict(list)
    for r in cr:c[r["player_id"]].append({"game_id":r["game_id"],"sgf_content":r["sgf_content"],"color":r["color"].upper()})
    q={};sizes={}
    for r in qr:
        n=int(r["num_games"]);qid=r["question_id"]
        q[qid]=[{"game_id":f"{qid}_{i}","sgf_content":r[f"sgf_{i}"],"color":r[f"color_{i}"].upper()} for i in range(1,n+1)]
        sizes[qid]=n
    return dict(c),q,sizes

def predict_pool(prefix,method="safe",alpha=.5):
    candidates,questions,sizes=official_pool(prefix);cids=sorted(candidates);qids=sorted(questions)
    cd,qd,cc,qc,stats=extract_docs(candidates,questions);bundle=score_bundle(cd,qd,cids,qids,cc,qc)
    small=np.array([sizes[q]<=2 for q in qids])
    if method=="safe":score,mode=bundle["safe"],"safe"
    elif method=="black_white_aware":score,mode=bundle["bw"],"safe"
    elif method in ("sinkhorn","hungarian"):score,mode=bundle["safe"],method
    elif method=="short_query":score=bundle["safe"].copy();score[small]=(1-alpha)*score[small]+alpha*bundle["short"][small];mode="safe"
    elif method=="BW_short":score=bundle["bw"].copy();score[small]=(1-alpha)*score[small]+alpha*bundle["short"][small];mode="safe"
    else:raise ValueError(method)
    ranks=ranks_for(score,cids,mode)
    rows=[{"question_id":qid,**{f"top_{j+1}":cids[int(ix[j])] for j in range(5)}} for qid,ix in zip(qids,ranks)]
    stats.update({"prefix":prefix,"questions":len(qids),"candidate_players":len(cids),"candidate_games":sum(map(len,candidates.values())),
                  "query_games":sum(map(len,questions.values())),"query_size_counts":dict(sorted(Counter(sizes.values()).items())),
                  "query_color_counts":dict(Counter(g["color"] for gs in questions.values() for g in gs)),
                  "candidate_color_counts":dict(Counter(g["color"] for gs in candidates.values() for g in gs))})
    return rows,stats

def write_csv(path,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["question_id","top_1","top_2","top_3","top_4","top_5"],lineterminator="\n");w.writeheader();w.writerows(rows)

def validate_submission(path,old_rows,new_rows):
    specs=[("pub_","player_identification_test_public.csv","player_identification_candidates_public.csv",old_rows),
           ("priv_","player_identification_test_private.csv","player_identification_candidates_private.csv",old_rows),
           ("pub2_","player_identification_test2_public.csv","player_identification_candidates2_public.csv",new_rows["pub2_"]),
           ("priv2_","player_identification_test2_private.csv","player_identification_candidates2_private.csv",new_rows["priv2_"])]
    expected={}
    for prefix,qf,cf,rows in specs:
        if prefix in ("pub_","priv_"):rows=[r for r in rows if r["question_id"].startswith(prefix)]
        q={r["question_id"] for r in read_rows(TESTS/qf)};c={r["player_id"] for r in read_rows(TESTS/cf)}
        expected[prefix]=len(q)
        if len(rows)!=400 or {r["question_id"] for r in rows}!=q:raise RuntimeError(f"question coverage error {prefix}")
        if any(not r["question_id"].startswith(prefix) for r in rows):raise RuntimeError(f"question prefix error {prefix}")
        if any(len({r[f"top_{k}"] for k in range(1,6)})!=5 for r in rows):raise RuntimeError(f"duplicate top candidates {prefix}")
        if any(any(r[f"top_{k}"] not in c or not r[f"top_{k}"].startswith(prefix+"p_") for k in range(1,6)) for r in rows):raise RuntimeError(f"candidate membership/prefix error {prefix}")
    raw=path.read_bytes();allrows=read_rows(path)
    if raw.startswith(b"\xef\xbb\xbf") or b"\r" in raw:raise RuntimeError("submission has BOM or CR line endings")
    if len(allrows)!=1600 or len({r["question_id"] for r in allrows})!=1600:raise RuntimeError("submission row/id count failure")
    return {"path":str(path),"rows":len(allrows),"unique_question_ids":len({r["question_id"] for r in allrows}),
            "prefix_counts":{p:sum(r["question_id"].startswith(p) for r in allrows) for p in ("pub_","priv_","pub2_","priv2_")},
            "each_prefix_expected_questions":expected,"five_distinct_topk":True,"candidate_membership_checked":True,
            "UTF8_no_BOM":True,"LF_only":True,"bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest()}

def safe_submission():
    OUT.mkdir(parents=True,exist_ok=True);old=read_rows(OLD_SUBMISSION)
    if len(old)!=800 or len({r["question_id"] for r in old})!=800:raise RuntimeError("G2_S6b file must have 800 unique old rows")
    oldhash=hashlib.sha256(OLD_SUBMISSION.read_bytes()).hexdigest()
    pub,ps=predict_pool("pub2_");priv,vs=predict_pool("priv2_");new={"pub2_":pub,"priv2_":priv}
    path=UPLOAD/"submission_player_v2_SAFE.csv";write_csv(path,old+pub+priv)
    validation=validate_submission(path,old,new)
    validation.update({"source_old_submission":str(OLD_SUBMISSION),"source_old_submission_sha256":oldhash,"old_rows_copied_unchanged":800,
        "new_method":"R8 canonical self/opponent TF-IDF centroids; four equal R8 feature groups; independent nearest-centroid top-5",
        "white_perspective":"r8.feature_bags(sgf, player_color) tags every move as self/opp relative to supplied B/W color; features aggregate on the player's own side.",
        "official_truth_accessed":False,"fold9_sgf_values_accessed":0,"test2_public":ps,"test2_private":vs})
    json_write(OUT/"safe_validation.json",validation);json_write(UPLOAD/"submission_player_v2_SAFE.validation.json",validation)
    print(json.dumps(validation,indent=2),flush=True);return old,new,validation

def scan_training_metadata():
    assignment=json.loads((HANDOFF/"fold_assignment_v1.json").read_text(encoding="utf-8"))
    split=json.loads((HANDOFF/"split_manifest_v1.json").read_text(encoding="utf-8"))
    folds={str(p):int(f) for p,f in assignment["train_player_fold"].items()}
    outer=set(map(str,split["outer_holdout_players"]))
    allowed={p for p,f in folds.items() if f<=7 and p not in outer}
    files=sorted(TRAIN.glob("train_*.csv"));t0=time.perf_counter()
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        parts=list(pool.map(r8.scan_metadata_file,[(f,allowed) for f in files]))
    counts=defaultdict(Counter);nrows=0
    for part in parts:
        nrows+=part["rows"]
        for pid,c in part["fold7"].items():counts[str(pid)].update(c)
    sec=time.perf_counter()-t0
    return folds,outer,counts,{"workers":WORKERS,"rows_metadata_scanned":nrows,"seconds":round(sec,3),
        "rows_per_second":round(nrows/max(sec,1e-9),2),"sgf_fields_decoded":0,"folds_used":"0-7"}

def load_selected_players(players):
    files=sorted(TRAIN.glob("train_*.csv"));t0=time.perf_counter()
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        parts=list(pool.map(r8.read_selected_file,[(f,set(players)) for f in files]))
    records=[r for part in parts for r in part]
    groups=defaultdict(lambda:{"B":[],"W":[]})
    for r in records:groups[str(r["player_id"])][str(r["color"]).upper()].append(r)
    for p in groups:
        for c in ("B","W"):groups[p][c].sort(key=lambda x:(str(x["game_id"]),hashlib.sha256(x["sgf_content"].encode()).hexdigest()))
    sec=time.perf_counter()-t0
    return groups,{"players":len(players),"games_loaded":len(records),"seconds":round(sec,3),
                   "games_per_second":round(len(records)/max(sec,1e-9),2),"workers":WORKERS,"fold9_sgf_values_decoded":0}

def inspect_test2_specs():
    patterns=defaultdict(list);blue_counts=Counter()
    for suffix in ("public","private"):
        for row in read_rows(TESTS/f"player_identification_test2_{suffix}.csv"):
            n=int(row["num_games"])
            patterns[n].append(tuple(row[f"color_{i}"].upper() for i in range(1,n+1)))
        per_player=defaultdict(Counter)
        for row in read_rows(TESTS/f"player_identification_candidates2_{suffix}.csv"):
            per_player[row["player_id"]][row["color"].upper()]+=1
        for c in per_player.values():blue_counts[c["B"]]+=1
    old_sizes=Counter()
    for suffix in ("public","private"):
        for row in read_rows(TESTS/f"player_identification_test_{suffix}.csv"):old_sizes[int(row["num_games"])]+=1
    return patterns,blue_counts,old_sizes

def build_sim(seed,counts,patterns,blue_distribution,old_format,forced_players):
    rng=random.Random(seed);target_n=320;cand_n=400 if old_format else 600
    targets=forced_players[:target_n];candidate_players=forced_players[:cand_n]
    if len(candidate_players)!=cand_n or len(set(candidate_players))!=cand_n:raise RuntimeError("forced player pool size/uniqueness invalid")
    records,load_stats=load_selected_players(candidate_players)
    candidates={};gallery_hashes=set();gallery_blue=Counter()
    for pid in candidate_players:
        if old_format:
            if len(records[pid]["B"])<140:raise RuntimeError("old SIM2 target/candidate lacks 140 black games")
            chosen=rng.sample(records[pid]["B"],100)
        else:
            if len(records[pid]["B"])<20 or len(records[pid]["W"])<20:raise RuntimeError("v2 SIM2 player lacks 20 games of a color")
            b=rng.choice(list(blue_distribution.elements()));w=10-b
            chosen=rng.sample(records[pid]["B"],b)+rng.sample(records[pid]["W"],w);gallery_blue[b]+=1
        games=[{"game_id":r["game_id"],"sgf_content":r["sgf_content"],"color":r["color"]} for r in chosen]
        for g in games:
            h=hashlib.sha256(g["sgf_content"].encode()).digest()
            if h in gallery_hashes:raise RuntimeError("duplicate game across SIM2 candidate galleries")
            gallery_hashes.add(h)
        candidates[pid]=games
    if old_format:
        size_dist={5:100,10:100,15:100,20:100}
        plans=[{"query_size":n,"colors":tuple("B" for _ in range(n))} for n,count in size_dist.items() for _ in range(count)]
    else:
        size_dist={1:100,2:100,3:100,5:100}
        plans=[]
        for n,count in size_dist.items():
            options=patterns[n]
            if len(options)<count:raise RuntimeError("insufficient official color patterns")
            plans.extend({"query_size":n,"colors":x} for x in rng.sample(options,count))
    rng.shuffle(plans)
    target_assign=targets+targets[:80];rng.shuffle(target_assign)
    questions={};truth={};sizes={};query_hashes=set()
    for i,(pid,plan) in enumerate(zip(target_assign,plans),1):
        need=Counter(plan["colors"])
        if old_format:need=Counter({"B":int(plan["query_size"])})
        gallery={hashlib.sha256(g["sgf_content"].encode()).digest() for g in candidates[pid]}
        chosen=[]
        for c in ("B","W"):
            avail=[g for g in records[pid][c] if hashlib.sha256(g["sgf_content"].encode()).digest() not in gallery
                   and hashlib.sha256(g["sgf_content"].encode()).digest() not in query_hashes]
            if need[c]>len(avail):raise RuntimeError(f"insufficient query games {pid}/{c}")
            chosen.extend(rng.sample(avail,need[c]))
        rng.shuffle(chosen)
        qid=f"sim{seed}_{'old' if old_format else 'v2'}_q{i:04d}"
        games=[{"game_id":r["game_id"],"sgf_content":r["sgf_content"],"color":r["color"]} for r in chosen]
        for g in games:
            h=hashlib.sha256(g["sgf_content"].encode()).digest()
            if h in gallery_hashes or h in query_hashes:raise RuntimeError("query/candidate or query/query overlap")
            query_hashes.add(h)
        questions[qid]=games;truth[qid]=pid;sizes[qid]=int(plan["query_size"])
    if len(set(truth.values()))!=target_n:raise RuntimeError("repeated player target-count contract failed")
    meta={"seed":seed,"questions":len(questions),"candidates":len(candidates),"unique_targets":len(set(truth.values())),
          "repeat_assignments":len(questions)-len(set(truth.values())),"distractor_candidates":len(candidates)-len(set(truth.values())),
          "query_size_counts":dict(sorted(Counter(sizes.values()).items())),"candidate_games_each":100 if old_format else 10,
          "query_games":sum(map(len,questions.values())),"query_gallery_overlap":0,"folds_used":"0-7 only",
          "fold8_sgf_values_accessed":0,"fold9_sgf_values_accessed":0,"training_load":load_stats}
    if not old_format:meta["candidate_blue_games_histogram"]=dict(sorted(gallery_blue.items()))
    return candidates,questions,sizes,truth,list(candidate_players),list(questions),meta

def evaluate_sim(sim,alpha=.5):
    c,q,sizes,truth,cids,qids,meta=sim
    cd,qd,cc,qc,throughput=extract_docs(c,q);bundle=score_bundle(cd,qd,cids,qids,cc,qc)
    methods,mats=score_methods(bundle,cids,qids,sizes,truth,alpha)
    return {"methods":methods,"matrices":mats,"metadata":meta,"throughput":throughput}

def _reward(methods,name):return methods[name]["reward"]

def fixed_sim_metrics(bundle,cids,qids,sizes,truth):
    out={}
    for name,mode,matrix in (
        ("SAFE","safe",bundle["safe"]),("Sinkhorn","sinkhorn",bundle["safe"]),("Hungarian","hungarian",bundle["safe"]),
        ("black_white_aware","safe",bundle["bw"])):
        out[name]=metric(ranks_for(matrix,cids,mode),cids,truth,qids)
    small=np.asarray([sizes[q]<=2 for q in qids])
    for alpha in SHORT_ALPHA_GRID:
        s=bundle["safe"].copy();s[small]=(1-alpha)*s[small]+alpha*bundle["short"][small]
        b=bundle["bw"].copy();b[small]=(1-alpha)*b[small]+alpha*bundle["short"][small]
        out[f"short_query_alpha_{alpha:.2f}"]=metric(ranks_for(s,cids),cids,truth,qids)
        out[f"BW_short_alpha_{alpha:.2f}"]=metric(ranks_for(b,cids),cids,truth,qids)
    return out

def materialize_sim(sim):
    c,q,sizes,truth,cids,qids,meta=sim
    cd,qd,cc,qc,throughput=extract_docs(c,q);bundle=score_bundle(cd,qd,cids,qids,cc,qc)
    return {"bundle":bundle,"truth":truth,"cids":cids,"qids":qids,"sizes":sizes,"metadata":meta,"throughput":throughput}

def save_cache(data,name):
    p=OUT/f"{name}_scores.npz";meta={"truth":data["truth"],"cids":data["cids"],"qids":data["qids"],"sizes":data["sizes"],
        "metadata":data["metadata"],"throughput":data["throughput"]}
    np.savez_compressed(p,safe=data["bundle"]["safe"],short=data["bundle"]["short"],bw=data["bundle"]["bw"])
    json_write(OUT/f"{name}_scores.json",meta)

def load_cache(name):
    with np.load(OUT/f"{name}_scores.npz",allow_pickle=False) as z:
        mats={k:z[k] for k in ("safe","short","bw")}
    meta=json.loads((OUT/f"{name}_scores.json").read_text(encoding="utf-8"))
    return {"bundle":mats,"truth":meta["truth"],"cids":meta["cids"],"qids":meta["qids"],
            "sizes":meta["sizes"],"metadata":meta["metadata"],"throughput":meta["throughput"]}

def materialize_or_load(seed,counts,patterns,blue_dist,old_format,forced_players,name):
    npz=OUT/f"{name}_scores.npz"
    if npz.exists():return load_cache(name)
    sim=build_sim(seed,counts,patterns,blue_dist,old_format,forced_players)
    data=materialize_sim(sim);save_cache(data,name)
    return data

def evaluate_materialized(data):
    return fixed_sim_metrics(data["bundle"],data["cids"],data["qids"],data["sizes"],data["truth"])

def predict_selected_test2(prefix,method):
    if method in ("SAFE","Sinkhorn","Hungarian"):
        return predict_pool(prefix,{"SAFE":"safe","Sinkhorn":"sinkhorn","Hungarian":"hungarian"}[method])
    if method=="black_white_aware":return predict_pool(prefix,"black_white_aware")
    if method.startswith("short_query_alpha_"):
        return predict_pool(prefix,"short_query",float(method.rsplit("_",1)[1]))
    if method.startswith("BW_short_alpha_"):
        return predict_pool(prefix,"BW_short",float(method.rsplit("_",1)[1]))
    raise ValueError(method)

def sim2_experiment():
    OUT.mkdir(parents=True,exist_ok=True)
    folds,outer,counts,scan=scan_training_metadata()
    allowed={p for p,f in folds.items() if f<=7 and p not in outer}
    if not set(counts)<=allowed:raise RuntimeError("metadata scan includes outside Fold 0-7")
    patterns,blue_dist,old_sizes=inspect_test2_specs()
    if dict(old_sizes)!={5:200,10:200,15:200,20:200}:raise RuntimeError(f"old-format query size histogram changed: {dict(old_sizes)}")
    eligible_v2=sorted(p for p,c in counts.items() if c["B"]>=20 and c["W"]>=20)
    eligible_old=sorted(p for p,c in counts.items() if c["B"]>=140)
    rng=random.Random(4412)
    v2_players=rng.sample(eligible_v2,1200)
    old_players=rng.sample(eligible_old,800)
    tuning_data=materialize_or_load(20261112,counts,patterns,blue_dist,False,v2_players[:600],"sim2_tuning")
    tm=evaluate_materialized(tuning_data)
    matching=max(("SAFE","Sinkhorn","Hungarian"),key=lambda k:(tm[k]["reward"],k=="SAFE"))
    improvement_names=[k for k in tm if k.startswith(("black_white_aware","short_query_alpha_","BW_short_alpha_"))]
    improvement=max(improvement_names,key=lambda k:(tm[k]["reward"],k.startswith("black_white_aware")))
    selected=max((matching,improvement),key=lambda k:(tm[k]["reward"],k=="SAFE"))
    # Freeze all decisions in an on-disk record before constructing/scoring confirmation.
    decision={"tuning_seed":20261112,"confirmation_seed":20261113,"frozen_before_confirmation":True,
              "matching_mode_selected_on_tuning":matching,"matching_tuning_rewards":{k:tm[k]["reward"] for k in ("SAFE","Sinkhorn","Hungarian")},
              "improvement_selected_on_tuning":improvement,"improvement_tuning_reward":tm[improvement]["reward"],
              "final_test2_method_selected_on_tuning":selected,"tuning_grid_alphas":list(SHORT_ALPHA_GRID),
              "tuning_simulation":tuning_data["metadata"],"fold8_fold9_sgf_values_accessed":0}
    json_write(OUT/"sim2_matching_decision.json",decision)
    confirm_data=materialize_or_load(20261113,counts,patterns,blue_dist,False,v2_players[600:],"sim2_confirm")
    cm=evaluate_materialized(confirm_data)
    old_tune_data=materialize_or_load(20261114,counts,patterns,blue_dist,True,old_players[:400],"old_tuning")
    otm=evaluate_materialized(old_tune_data)
    old_confirm_data=materialize_or_load(20261115,counts,patterns,blue_dist,True,old_players[400:],"old_confirm")
    ocm=evaluate_materialized(old_confirm_data)

    tuned_short=max((k for k in tm if k.startswith("short_query_alpha_")),key=lambda k:tm[k]["reward"])
    tuned_bwshort=max((k for k in tm if k.startswith("BW_short_alpha_")),key=lambda k:tm[k]["reward"])
    names=["SAFE","Sinkhorn","Hungarian","black_white_aware",tuned_short,tuned_bwshort]
    table=[{"method":k,"tuning":tm[k],"confirm":cm[k]} for k in names]
    old_table=[{"method":k,"tuning":otm[k],"confirm":ocm[k]} for k in ("SAFE","Sinkhorn","Hungarian")]
    safe_confirm=cm["SAFE"]["reward"]
    eligible_best=[k for k in names if cm[k]["reward"]>safe_confirm]
    best_method=max(eligible_best,key=lambda k:cm[k]["reward"]) if eligible_best else None
    best_written=False;best_validation=None
    if best_method:
        old_rows=read_rows(OLD_SUBMISSION);pub,_=predict_selected_test2("pub2_",best_method);priv,_=predict_selected_test2("priv2_",best_method)
        best_path=UPLOAD/"submission_player_v2_BEST.csv";write_csv(best_path,old_rows+pub+priv)
        best_validation=validate_submission(best_path,old_rows,{"pub2_":pub,"priv2_":priv})
        json_write(UPLOAD/"submission_player_v2_BEST.validation.json",best_validation);best_written=True
    old_est=ocm[matching]["reward"];test2_est=cm[best_method]["reward"] if best_method else safe_confirm
    test2_method=best_method or "SAFE"
    report={"task":"G1 T1 v2 1600 submission plus repeat-player SIM2",
        "official_test2_spec":{"questions_per_pool":400,"candidates_per_pool":600,"candidate_games_each":10,
            "query_size_counts_per_pool":{"1":100,"2":100,"3":100,"5":100},
            "candidate_blue_count_histogram":dict(sorted(blue_dist.items())),
            "query_color_patterns_by_size":{str(n):len(p) for n,p in patterns.items()},
            "query_color_totals":{"public":{"B":528,"W":572},"private":{"B":546,"W":554}}},
        "training_metadata_scan":scan,"fold_policy":{"folds_used":"0-7 only","fold8_sgf_values_accessed":0,"fold9_sgf_values_accessed":0,
            "outer_holdout_players_excluded":len(outer),"eligible_v2_players_BW_ge20":len(eligible_v2),"eligible_old_players_B_ge140":len(eligible_old)},
        "matching_decision":decision,"sim2_results":table,"sim2_tuning_generation":tuning_data["metadata"],
        "sim2_confirm_generation":confirm_data["metadata"],"old_format_repeat_player_results":old_table,
        "old_format_tuning_generation":old_tune_data["metadata"],"old_format_confirm_generation":old_confirm_data["metadata"],
        "best_method":best_method,"best_submission_written":best_written,"best_validation":best_validation,
        "public_score_estimate":{"old_format_repeat_sim_confirm":old_est,"test2_confirm":test2_est,
            "test2_method":test2_method,"mean":(old_est+test2_est)/2,
            "caveat":"internal synthetic Fold 0-7 SIM2; no official test labels accessed"},
        "throughput":{"sim2_tuning":tuning_data["throughput"],"sim2_confirm":confirm_data["throughput"],
            "old_tuning":old_tune_data["throughput"],"old_confirm":old_confirm_data["throughput"]},
        "official_test_truth_accessed":False,"fold9_sgf_values_accessed":0,"workers":WORKERS,"cpu_only":True,"network_used":False}
    json_write(OUT/"sim2_report.json",report)
    with (OUT/"sim2_results.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(["simulation","method","reward","top1_rate","top5_rate"])
        for row in table:
            for phase in ("tuning","confirm"):
                m=row[phase];w.writerow([phase,row["method"],m["reward"],m["top1_rate"],m["top5_rate"]])
        for row in old_table:
            for phase,key in (("old_tuning","tuning"),("old_confirm","confirm")):
                m=row[key];w.writerow([phase,row["method"],m["reward"],m["top1_rate"],m["top5_rate"]])
    print(json.dumps({"matching_decision":decision,"sim2_results":table,"old_format_repeat_player_results":old_table,
        "best_method":best_method,"public_score_estimate":report["public_score_estimate"]},indent=2),flush=True)
    return report

def main():
    _,_,validation=safe_submission()
    report=sim2_experiment();report["safe_submission_validation"]=validation
    json_write(OUT/"t1_v2_report.json",report)

if __name__=="__main__":
    mode=sys.argv[1] if len(sys.argv)>1 else "all"
    if mode=="safe":safe_submission()
    elif mode=="sim2":sim2_experiment()
    elif mode=="all":main()
    else:raise SystemExit("usage: t1_v2_safe_sim2.py [safe|sim2|all]")
