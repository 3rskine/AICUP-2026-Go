#!/usr/bin/env python3
"""Fold-7 repertoire tuning and frozen Fold-8/official inference (CPU only)."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import random
import re
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer

SEED = 20261105
K_VALUES = tuple(range(2, 21))
REWARD = np.exp(-np.arange(5, dtype=np.float64))
MOVE_RE = re.compile(r";([BW])\[([^\]]*)\]")
DEFAULT_TRAIN = Path(r"<WORKSPACE>\aicup2026-go-dataset\aicup2026_go_training.tar.xz")
DEFAULT_SPLIT = Path(r"<WORKSPACE>\NOPE_AICUP\handoff_v2\split_manifest_v1.json")
DEFAULT_HANDOFF = Path(r"<WORKSPACE>\NOPE_AICUP\handoff_v2")
DEFAULT_OFFICIAL = Path(r"<WORKSPACE>\AICUP-2026-Go-main-6b4aeb\runs\full_candidate_round\task2_official_inference_20261104_180306_TW\task1")
DEFAULT_OUT = Path("runs/full_candidate_round/task1_repertoire_g1_retry_20261105")


def json_load(path: Path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(path.read_text(encoding="utf-8"))


def json_dump(path: Path, value, compressed=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if compressed:
        with gzip.open(path, "wt", encoding="utf-8", compresslevel=5) as f:
            json.dump(value, f, separators=(",", ":"))
    else:
        path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def iter_training_csvs(source: Path):
    """Yield read-only CSV DictReaders from an extracted directory or tar.xz."""
    if source.is_dir():
        for path in sorted(source.glob("train_*.csv")):
            with path.open("r", encoding="utf-8", newline="") as f:
                yield path.name, csv.DictReader(f)
        return
    if not source.is_file():
        raise FileNotFoundError(source)
    with tarfile.open(source, mode="r:xz") as tf:
        members=sorted((m for m in tf.getmembers() if m.isfile() and re.fullmatch(r"training/train_[A-Z0-9]+\.csv",m.name)),key=lambda m:m.name)
        if len(members)!=10: raise RuntimeError(f"expected 10 CSV members in {source}, found {len(members)}")
        for member in members:
            raw=tf.extractfile(member)
            if raw is None: raise RuntimeError(f"cannot stream {member.name}")
            text=io.TextIOWrapper(raw,encoding="utf-8",newline="")
            try:
                yield Path(member.name).name,csv.DictReader(text)
            finally:
                text.close()


def build_sim(args):
    """Sample eligible train-fold players and make disjoint 100-game galleries."""
    t0 = time.perf_counter()
    manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    val_ids = set(map(str, manifest["inner_val_players"]))
    hold_ids = set(map(str, manifest["outer_holdout_players"]))
    if val_ids & hold_ids or len(hold_ids) != 800:
        raise RuntimeError("split manifest validation failed")
    train_ids: set[str] = set()
    black_counts: Counter = Counter()
    ranks: dict[str, str] = {}
    hold_rows = val_rows = 0
    paths = []
    for fname, reader in iter_training_csvs(args.training_source):
        paths.append(fname)
        file_rows = 0
        required = {"player_id", "game_id", "rank", "color", "sgf_content"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise RuntimeError(f"missing required columns in {fname}")
        for row in reader:
            pid = str(row["player_id"])
            if pid in hold_ids:
                hold_rows += 1
                continue
            if pid in val_ids:
                val_rows += 1
                continue
            file_rows += 1
            train_ids.add(pid)
            ranks[pid] = str(row["rank"])
            if str(row["color"]).strip().upper() == "B":
                black_counts[pid] += 1
        print(f"metadata pass {fname}: trainfold_rows={file_rows}, elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    eligible = sorted(pid for pid, n in black_counts.items() if n >= 120)
    if len(train_ids) != 6407 or len(eligible) < 400:
        raise RuntimeError(f"need 6,407 trainfold players and >=400 with 120 Black games; got {len(train_ids)}, {len(eligible)}")

    rng = random.Random(SEED)
    sampled = rng.sample(eligible, 400)
    rng.shuffle(sampled)
    sizes = [5] * 100 + [10] * 100 + [15] * 100 + [20] * 100
    rng.shuffle(sizes)
    size_for_player = dict(zip(sampled, sizes))
    player_to_cid = {pid: f"f7cand_{i+1:04d}" for i, pid in enumerate(sampled)}
    selected = set(sampled)
    games: dict[str, list[dict]] = {pid: [] for pid in sampled}
    hold_rows_second = 0
    for fname, reader in iter_training_csvs(args.training_source):
        file_rows = 0
        for row in reader:
            pid = str(row["player_id"])
            if pid in hold_ids:
                hold_rows_second += 1
                continue
            if pid in val_ids or pid not in selected or str(row["color"]).strip().upper() != "B":
                continue
            file_rows += 1
            games[pid].append({"game_id": str(row["game_id"]), "sgf_content": row["sgf_content"]})
        print(f"selected-game pass {fname}: selected_black_rows={file_rows}, elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    if any(len(games[p]) < 120 for p in sampled):
        raise RuntimeError("selected player lost required Black games during selected-game pass")
    q_items, candidates, truth = [], {}, {}
    used_game_hashes = set()
    query_id_order = list(range(400))
    rng.shuffle(query_id_order)
    for slot, pid in enumerate(sampled):
        player_games = games[pid]
        rng.shuffle(player_games)
        qsize = size_for_player[pid]
        gallery, qgames = player_games[:100], player_games[100:100+qsize]
        ghashes=[hashlib.sha256(x["sgf_content"].encode("utf-8")).hexdigest() for x in gallery+qgames]
        if len(set(ghashes)) != len(ghashes):
            raise RuntimeError("duplicate SGF content within a candidate's gallery and query")
        used_game_hashes.update(ghashes)
        cid = player_to_cid[pid]
        qid = f"f7_q_task1_{query_id_order[slot]+1:04d}"
        candidates[cid] = gallery
        q_items.append({"question_id": qid, "query_size": qsize, "games": qgames})
        truth[qid] = {"player_id": cid}
    expected_game_total=sum(100 + size_for_player[p] for p in sampled)
    if len(used_game_hashes) != expected_game_total:
        raise RuntimeError("duplicate SGF content across queries and galleries")
    rng.shuffle(q_items)
    truth = {q["question_id"]: truth[q["question_id"]] for q in q_items}
    json_dump(args.out / "fold7_candidates.json.gz", candidates, compressed=True)
    json_dump(args.out / "fold7_questions.json.gz", q_items, compressed=True)
    json_dump(args.out / "fold7_ground_truth.json", truth)
    record = {
        "split": "sampled trainfold fallback (manifest has no per-player Fold-7 mapping)",
        "manifest_seed": manifest["seed"], "sampling_seed": SEED,
        "training_source_used": str(args.training_source),
        "training_source_note": "read-only source archive, member sizes match handoff data_manifest.json",
        "training_players_excluding_inner_val_and_outer_holdout": len(train_ids),
        "eligible_players_with_at_least_120_black_games": len(eligible),
        "sampled_candidates": len(candidates), "gallery_black_games_each": 100,
        "query_count": len(q_items), "query_size_counts": dict(sorted(Counter(q["query_size"] for q in q_items).items())),
        "gallery_query_disjoint": True, "unique_sgfs_across_sim": len(used_game_hashes),
        "fold9_rows_streamed_and_dropped_first_pass": hold_rows,
        "fold9_rows_streamed_and_dropped_second_pass": hold_rows_second,
        "fold9_sgf_parsed_or_featurized": 0,
        "fold8_rows_used": 0, "elapsed_seconds": round(time.perf_counter()-t0, 2),
        "rank_counts": dict(sorted(Counter(ranks[p] for p in sampled).items())),
        "artifacts": ["fold7_candidates.json.gz", "fold7_questions.json.gz", "fold7_ground_truth.json"],
    }
    json_dump(args.out / "fold7_sim_manifest.json", record)
    print(json.dumps(record, indent=2), flush=True)


def validate_fold7_sim(args):
    candidates=json_load(args.sim_dir/"fold7_candidates.json.gz")
    questions=json_load(args.sim_dir/"fold7_questions.json.gz")
    truth=json_load(args.sim_dir/"fold7_ground_truth.json")
    manifest=json.loads((args.sim_dir/"fold7_sim_manifest.json").read_text(encoding="utf-8"))
    assert len(candidates)==400 and len(questions)==400 and set(truth)=={q["question_id"] for q in questions}
    assert all(len(gs)==100 for gs in candidates.values())
    assert dict(sorted(Counter(q["query_size"] for q in questions).items()))=={5:100,10:100,15:100,20:100}
    assert {v["player_id"] for v in truth.values()}==set(candidates)
    hashes=set(); total=0
    for games in candidates.values():
        for game in games:
            h=hashlib.sha256(game["sgf_content"].encode("utf-8")).digest()
            assert h not in hashes, "duplicate SGF across candidate galleries"
            hashes.add(h); total+=1
    for q in questions:
        assert len(q["games"])==q["query_size"]
        for game in q["games"]:
            h=hashlib.sha256(game["sgf_content"].encode("utf-8")).digest()
            assert h not in hashes, "query/gallery or query/query SGF overlap"
            hashes.add(h); total+=1
    assert total==45000 and manifest["fold9_sgf_parsed_or_featurized"]==0
    result={"status":"PASS","candidates":len(candidates),"gallery_games_each":100,"questions":len(questions),"query_size_counts":manifest["query_size_counts"],"total_games":total,"unique_full_sgf_hashes":len(hashes),"fold9_sgf_parsed_or_featurized":0}
    print(json.dumps(result,indent=2),flush=True)


def parse_moves(sgf: str) -> tuple[tuple[str, str], ...]:
    return tuple((c, xy.lower()) for c, xy in MOVE_RE.findall(sgf))


def coords(xy: str):
    if len(xy) != 2 or not all("a" <= c <= "s" for c in xy):
        return None
    return ord(xy[0])-ord("a"), ord(xy[1])-ord("a")


def transform_xy(xy: str, t: int) -> str:
    p = coords(xy)
    if p is None:
        return xy
    x, y = p
    if t >= 4:
        x = 18 - x
        t -= 4
    for _ in range(t):
        x, y = 18-y, x
    return chr(ord("a")+x) + chr(ord("a")+y)


def canonical_d4(seq: tuple[tuple[str, str], ...], colorless=False):
    options = []
    for t in range(8):
        transformed = tuple((c, transform_xy(xy, t)) for c, xy in seq)
        key = tuple(xy for _, xy in transformed[:8])
        options.append((key, t, transformed))
    _, _, best = min(options, key=lambda x: (x[0], x[1]))
    if colorless:
        return tuple(("M", xy) for _, xy in best)
    return best


def make_sequences(games, d4=False, colorless=False):
    out = []
    for game in games:
        seq = parse_moves(game["sgf_content"] if isinstance(game, dict) else game)
        if d4:
            seq = canonical_d4(seq, colorless=colorless)
        elif colorless:
            seq = tuple(("M", xy) for _, xy in seq)
        out.append(seq)
    return out


def prefix_score(questions, galleries, d4=False, colorless=False, idf=False, alpha=0.0):
    cids = sorted(galleries)
    cid_index = {x:i for i,x in enumerate(cids)}
    cseq = {c: make_sequences(gs, d4=d4, colorless=colorless) for c,gs in galleries.items()}
    index = defaultdict(Counter)
    df = Counter()
    for cid, seqs in cseq.items():
        seen = set()
        for seq in seqs:
            for k in K_VALUES:
                if len(seq) >= k:
                    prefix = seq[:k]
                    index[(k,prefix)][cid] += 1
                    seen.add((k,prefix))
        df.update(seen)
    n_candidates = len(cids)
    score = np.zeros((len(questions), n_candidates), dtype=np.float64)
    for qi,q in enumerate(questions):
        for seq in make_sequences(q["games"], d4=d4, colorless=colorless):
            for k in K_VALUES:
                if len(seq) < k: continue
                prefix=seq[:k]; counts=index.get((k,prefix))
                if not counts: continue
                denom=sum(counts.values())
                weight=(k/10.0)**alpha
                if idf:
                    weight *= math.log((n_candidates+1)/(df[(k,prefix)]+1))+1.0
                for cid,count in counts.items():
                    score[qi,cid_index[cid]] += weight*count/denom
    return score,cids


def game_tokens(seq, n=None, local=False, target_color="B"):
    bag=Counter()
    # target_color is B for Fold 7 and official pools; Fold-8 candidate color
    # is restored from metadata because that handoff omits the color column.
    own_indices=[i for i,(c,_) in enumerate(seq) if c==target_color]
    for own_pos,i in enumerate(own_indices):
        if i<1: continue
        if n is not None:
            prior=own_indices[max(0,own_pos-n+1):own_pos+1]
            if len(prior)==n:
                own="/".join(seq[j][1] for j in prior)
                bag[f"ng{n}|w={seq[i-1][1]}|b={own}"]+=1
        if local and i>=1:
            p1=coords(seq[i-1][1]); p2=coords(seq[i][1])
            if p1 and p2:
                dx,dy=p2[0]-p1[0],p2[1]-p1[1]
                offsets=[]
                for t in range(8):
                    # Apply corresponding linear part to a vector.
                    x,y=dx,dy
                    if t>=4: x=-x; t0=t-4
                    else: t0=t
                    for _ in range(t0): x,y=-y,x
                    offsets.append((x,y))
                rel=min(offsets)
                x,y=p1
                edge=sorted((min(x,18-x),min(y,18-y)))
                phase=i//24
                bag[f"loc|ph={phase}|edge={edge[0]},{edge[1]}|d={rel[0]},{rel[1]}"]+=1
    return bag


def tfidf_score(questions,galleries,cids,n=None,local=False):
    cdocs=[]
    for cid in cids:
        doc=Counter()
        for g in galleries[cid]:
            color=str(g.get("color","B")).upper() if isinstance(g,dict) else "B"
            sgf=g["sgf_content"] if isinstance(g,dict) else g
            doc.update(game_tokens(parse_moves(sgf),n=n,local=local,target_color=color))
        cdocs.append(dict(doc))
    qdocs=[]
    for q in questions:
        doc=Counter()
        for g in q["games"]:
            sgf=g["sgf_content"] if isinstance(g,dict) else g
            color=str(g.get("color","B")).upper() if isinstance(g,dict) else "B"
            doc.update(game_tokens(parse_moves(sgf),n=n,local=local,target_color=color))
        qdocs.append(dict(doc))
    vec=DictVectorizer(dtype=np.float32, sparse=True)
    C=vec.fit_transform(cdocs)
    Q=vec.transform(qdocs)
    tf=TfidfTransformer(sublinear_tf=True,norm="l2")
    C=tf.fit_transform(C)
    Q=tf.transform(Q)
    return (Q @ C.T).toarray().astype(np.float64)


def row_z(a):
    mu=a.mean(axis=1,keepdims=True); sd=a.std(axis=1,keepdims=True)
    sd[sd<1e-12]=1
    return (a-mu)/sd


def rowcol_normalize(a,tie_break=True):
    x=np.asarray(a,dtype=np.float64).copy()
    if tie_break:
        scale=max(1.0,float(np.max(np.abs(x))))
        x += (len(x.T)-np.arange(x.shape[1],dtype=np.float64))[None,:]*np.finfo(np.float64).eps*scale*8
    r=row_z(x)
    c=row_z(x.T).T
    return 0.5*(r+c)


def sinkhorn(score,tau,iterations=150):
    z=score/max(tau,1e-8)
    z-=z.max(axis=1,keepdims=True)
    P=np.exp(np.clip(z,-60,0))
    for _ in range(iterations):
        P/=np.maximum(P.sum(axis=1,keepdims=True),1e-300)
        P/=np.maximum(P.sum(axis=0,keepdims=True),1e-300)
    P/=np.maximum(P.sum(axis=1,keepdims=True),1e-300)
    return P


def rank_indices(score,mode="independent",tau=0.1):
    if mode=="independent":
        return np.argsort(-score,axis=1,kind="stable")[:,:5]
    normalized=rowcol_normalize(score,tie_break=True)
    if mode=="hungarian":
        rr,cc=linear_sum_assignment(normalized,maximize=True)
        assigned=np.empty(score.shape[0],dtype=np.int64); assigned[rr]=cc
        out=[]
        for i in range(len(assigned)):
            order=[int(assigned[i])]
            order.extend(int(j) for j in np.argsort(-score[i],kind="stable") if int(j)!=assigned[i])
            out.append(order[:5])
        return np.asarray(out)
    if mode=="sinkhorn":
        P=sinkhorn(normalized,tau=tau)
        rr,cc=linear_sum_assignment(P,maximize=True)
        assigned=np.empty(score.shape[0],dtype=np.int64); assigned[rr]=cc
        out=[]
        for i in range(len(assigned)):
            order=[int(assigned[i])]
            order.extend(int(j) for j in np.argsort(-P[i],kind="stable") if int(j)!=assigned[i])
            out.append(order[:5])
        return np.asarray(out)
    raise ValueError(mode)


def evaluate_matrix(score,truth,cids,mode="independent",tau=0.1):
    inds=rank_indices(score,mode,tau)
    idx={c:i for i,c in enumerate(cids)}
    scores=np.zeros(len(truth),dtype=np.float64)
    top1=np.zeros(len(truth),dtype=np.float64)
    for i,qid in enumerate(truth):
        target=idx[truth[qid]["player_id"] if isinstance(truth[qid],dict) else truth[qid]]
        matches=np.flatnonzero(inds[i]==target)
        if len(matches): scores[i]=REWARD[int(matches[0])]
        top1[i]=float(inds[i,0]==target)
    return scores,top1,inds


def paired_bootstrap(delta,seed=SEED,n=10000):
    rng=np.random.default_rng(seed)
    ix=rng.integers(0,len(delta),size=(n,len(delta)))
    b=np.asarray(delta)[ix].mean(axis=1)
    return [float(np.quantile(b,.025)),float(np.quantile(b,.975))]


def ablation(questions,galleries,truth,out):
    t0=time.perf_counter()
    cids=sorted(galleries)
    raw,cids=prefix_score(questions,galleries)
    # Prefix variants: D4, color-agnostic, and fold-7-tuned IDF/K weighting.
    d4,_=prefix_score(questions,galleries,d4=True)
    d4ca,_=prefix_score(questions,galleries,d4=True,colorless=True)
    prefix_options={"RM0_PREFIX":raw,"RM1_D4":d4,"RM1_D4_COLORLESS":d4ca}
    rows=[]
    def add_row(name,score,mode="independent",tau=0.1,extra=None):
        values,top1,_=evaluate_matrix(score,truth,cids,mode=mode,tau=tau)
        rec={"variant":name,"assignment":mode,"fold7_official_score":float(values.mean()),"fold7_top1":float(top1.mean()),"parameters":extra or {},"question_scores":values.tolist()}
        rows.append(rec)
        return rec,values
    for name,mat in prefix_options.items(): add_row(name,mat,extra={"d4":name.startswith("RM1_D4"),"colorless":name.endswith("COLORLESS")})

    # Tune prefix IDF and K exponent on Fold 7.
    best_pref=None
    for base_name,base_score in (("raw",raw),("d4",d4)):
        for use_idf in (False,True):
            for alpha in (-1.0,0.0,1.0):
                mat=base_score if not use_idf and alpha==0 else prefix_score(questions,galleries,d4=(base_name=="d4"),idf=use_idf,alpha=alpha)[0]
                nm=f"PWEIGHT_{base_name}_idf{int(use_idf)}_alpha{alpha:g}"
                rec,vals=add_row(nm,mat,extra={"base":base_name,"idf":use_idf,"alpha":alpha})
                if best_pref is None or rec["fold7_official_score"]>best_pref[0]["fold7_official_score"]:
                    best_pref=(rec,mat)

    ngram_scores={}
    for n in (2,3,4):
        ng=tfidf_score(questions,galleries,cids,n=n)
        ngram_scores[n]=ng
        add_row(f"RM2_NGRAM_n{n}",ng,extra={"n":n,"context":"previous W move + last n B moves","tfidf":"sublinear tf, candidate-document IDF"})
        add_row(f"RM2_PREFIX_PLUS_NGRAM_n{n}",row_z(raw)+row_z(ng),extra={"n":n,"fusion":"equal z-score sum"})
    local=tfidf_score(questions,galleries,cids,local=True)
    add_row("RM2_LOCAL_RESPONSE",local,extra={"feature":"previous W origin to B reply offset, phase, edge distance","tfidf":"sublinear tf"})
    add_row("RM2_PREFIX_PLUS_LOCAL",row_z(raw)+row_z(local),extra={"fusion":"equal z-score sum"})

    best_n=max(ngram_scores,key=lambda n: evaluate_matrix(ngram_scores[n],truth,cids)[0].mean())
    best_ng=ngram_scores[best_n]
    best_pref_mat=best_pref[1]
    # Grid fit three normalized feature weights on Fold 7.
    best_fuse=None
    for wp in (0.0,.25,.5,.75,1.0):
        for wn in (0.0,.25,.5,.75,1.0-wp):
            wl=1.0-wp-wn
            if wl < -1e-8: continue
            mat=wp*row_z(best_pref_mat)+wn*row_z(best_ng)+wl*row_z(local)
            rec,vals=add_row(f"RM3_FUSE_p{wp:.2f}_n{wn:.2f}_l{wl:.2f}",mat,extra={"weights":{"prefix":wp,"ngram":wn,"local":wl},"ngram_n":best_n,"prefix":best_pref[0]["parameters"]})
            if best_fuse is None or rec["fold7_official_score"]>best_fuse[0]["fold7_official_score"]:
                best_fuse=(rec,mat,vals)
    best_score=best_fuse[1]
    # Compare assignment algorithms, including raw Hungarian and PM-compatible
    # deterministic tie-breaking followed by row/column score normalization.
    assign_cands=[]
    for mode in ("raw_hungarian","hungarian_norm"):
        for base_name,mat in (("prefix",raw),("fused",best_score)):
            a=mat if mode=="raw_hungarian" else rowcol_normalize(mat,True)
            rr,cc=linear_sum_assignment(a,maximize=True)
            assigned=np.empty(len(rr),dtype=int); assigned[rr]=cc
            # Capture matrix rankings directly for one consistent top-5 score.
            inds=[]
            for i,j in enumerate(assigned):
                order=[int(j)]; order.extend(int(k) for k in np.argsort(-mat[i],kind="stable") if int(k)!=int(j)); inds.append(order[:5])
            vals=np.zeros(len(truth)); top=np.zeros(len(truth)); index={c:i for i,c in enumerate(cids)}
            for i,qid in enumerate(truth):
                target=index[truth[qid]["player_id"] if isinstance(truth[qid],dict) else truth[qid]]
                if target in inds[i]: vals[i]=REWARD[inds[i].index(target)]
                top[i]=float(inds[i][0]==target)
            rec={"variant":f"RM4_{mode}_{base_name}","assignment":mode,"fold7_official_score":float(vals.mean()),"fold7_top1":float(top.mean()),"parameters":{"base":base_name,"tie_break":"column order, epsilon before row/column z-normalization" if mode=="hungarian_norm" else "stable column order"},"question_scores":vals.tolist()}
            rows.append(rec); assign_cands.append((rec,a,mat))
    # Tune Sinkhorn temperature on the fused score after the same norm/tie step.
    normf=rowcol_normalize(best_score,True)
    for tau in (.03,.1,.3,1.0,3.0):
        vals,top,inds=evaluate_matrix(best_score,truth,cids,mode="sinkhorn",tau=tau)
        rec={"variant":f"RM4_SINKHORN_tau{tau:g}","assignment":"sinkhorn","fold7_official_score":float(vals.mean()),"fold7_top1":float(top.mean()),"parameters":{"tau":tau,"iterations":150,"rank2_5":"row-soft assignment probabilities"},"question_scores":vals.tolist()}
        rows.append(rec); assign_cands.append((rec,normf,best_score))

    # Baseline is PM's prefix+assignment with deterministic column tie-break
    # and row/column normalization, per retry clarification.
    rm0_norm=rowcol_normalize(raw,True)
    rr,cc=linear_sum_assignment(rm0_norm,maximize=True)
    rm0_idx=np.empty(len(rr),dtype=int); rm0_idx[rr]=cc
    rm0rows=[]
    for i,j in enumerate(rm0_idx):
        order=[int(j)]; order.extend(int(k) for k in np.argsort(-raw[i],kind="stable") if int(k)!=int(j)); rm0rows.append(order[:5])
    rm0_scores=np.zeros(len(truth)); cindex={c:i for i,c in enumerate(cids)}
    for i,qid in enumerate(truth):
        target=cindex[truth[qid]["player_id"] if isinstance(truth[qid],dict) else truth[qid]]
        if target in rm0rows[i]: rm0_scores[i]=REWARD[rm0rows[i].index(target)]
    rows.append({"variant":"RM0_PREFIX_HUNGARIAN","assignment":"hungarian_norm",
                 "fold7_official_score":float(rm0_scores.mean()),
                 "fold7_top1":float(np.mean([rm0rows[i][0]==cindex[truth[qid]["player_id"] if isinstance(truth[qid],dict) else truth[qid]] for i,qid in enumerate(truth)])),
                 "parameters":{"base":"prefix K=2..20","tie_break":"column order before row/column z-normalization"},
                 "question_scores":rm0_scores.tolist()})
    for rec in rows:
        vals=np.asarray(rec["question_scores"])
        delta=vals-rm0_scores
        rec["paired_delta_vs_RM0"] = float(delta.mean())
        rec["paired_bootstrap_95_vs_RM0"] = paired_bootstrap(delta)
    # Drop per-question arrays from tabular JSON but save per-question evidence separately.
    table=[{k:v for k,v in r.items() if k!="question_scores"} for r in rows]
    winners=sorted(table,key=lambda r:r["fold7_official_score"],reverse=True)
    out.mkdir(parents=True,exist_ok=True)
    json_dump(out/"fold7_ablation.json",{"runtime_seconds":round(time.perf_counter()-t0,2),"rm0_fold7_score":float(rm0_scores.mean()),"n_variants":len(table),"results":table,"top_variants":winners[:10]})
    # Query-wise arrays allow paired candidate comparisons without rerunning scoring.
    arrays={"question_ids":np.asarray(list(truth)),"RM0":rm0_scores}
    for i,r in enumerate(rows): arrays[f"v{i:03d}"]=np.asarray(r["question_scores"],np.float64)
    np.savez_compressed(out/"fold7_variant_question_scores.npz",**arrays)
    # Frozen model is the top variant with a positive lower paired-CI bound;
    # if none pass, keep RM0 per the project's promotion rule.
    promoted=[r for r in table if r["variant"]!="RM0_PREFIX_HUNGARIAN" and r["assignment"]!="independent" and r["paired_bootstrap_95_vs_RM0"][0]>0]
    frozen=max(promoted,key=lambda r:r["fold7_official_score"]) if promoted else {"variant":"RM0_PREFIX_HUNGARIAN","assignment":"hungarian_norm","fold7_official_score":float(rm0_scores.mean()),"parameters":{"base":"prefix K=2..20","prefix_idf":False,"prefix_alpha":0,"tie_break":"column order then row/column normalization"},"paired_delta_vs_RM0":0.0,"paired_bootstrap_95_vs_RM0":[0.0,0.0]}
    # Save only compact frozen parameters. Matrices are recomputed for Fold 8 and official pools.
    frozen_out={"frozen":frozen,"best_prefix_variant":best_pref[0]["parameters"],"best_ngram_n":best_n,"fusion_weights":best_fuse[0]["parameters"].get("weights"),"best_fusion_variant":best_fuse[0]["variant"],"assignment_temperature":frozen.get("parameters",{}).get("tau"),"candidate_families":winners[:10],"rm0_definition":"prefix K=2..20; deterministic column tie break; row/column z-normalization; Hungarian"}
    json_dump(out/"frozen_candidate.json",frozen_out)
    print(json.dumps({"runtime_seconds":round(time.perf_counter()-t0,2),"rm0_fold7_score":float(rm0_scores.mean()),"n_variants":len(table),"top10":winners[:10],"frozen":frozen_out},indent=2),flush=True)


def load_fold8(args):
    questions=json.loads((args.handoff/"val_questions_task1.json").read_text(encoding="utf-8"))
    candidates=json.loads((args.handoff/"val_candidates_task1.json").read_text(encoding="utf-8"))
    val_ids=set(map(str,json.loads(args.split_manifest.read_text(encoding="utf-8"))["inner_val_players"]))
    hold_ids=set(map(str,json.loads(args.split_manifest.read_text(encoding="utf-8"))["outer_holdout_players"]))
    colors={}
    t0=time.perf_counter()
    for fname,reader in iter_training_csvs(args.training_source):
        for row in reader:
            pid=str(row["player_id"])
            if pid in hold_ids: continue
            if pid not in val_ids: continue
            color=str(row["color"]).strip().upper()
            if color in ("B","W"):
                colors[(pid,str(row["game_id"]))]=color
    galleries={}
    for pid, games in candidates.items():
        restored=[]
        for g in games:
            color=colors.get((str(pid),str(g["game_id"])))
            if not color: raise RuntimeError(f"Fold8 candidate color missing for player/game {pid}/{g['game_id']}")
            restored.append({"game_id":str(g["game_id"]),"sgf_content":g["sgf_content"],"color":color})
        galleries[str(pid)]=restored
    if len(questions)!=400 or len(galleries)!=400:
        raise RuntimeError("Fold8 contract must contain 400 questions and 400 candidates")
    print(f"restored Fold8 candidate colors for {len(colors)} metadata rows in {time.perf_counter()-t0:.1f}s; no Fold9 SGFs parsed",flush=True)
    return questions,galleries


def score_frozen_model(questions,galleries,frozen):
    weights=frozen["fusion_weights"]
    cids=sorted(galleries)
    matrix=None
    if weights.get("prefix",0)>0:
        p=frozen["best_prefix_variant"]
        x,_=prefix_score(questions,galleries,d4=p.get("base")=="d4",colorless=p.get("colorless",False),idf=p.get("idf",False),alpha=p.get("alpha",0.0))
        matrix=weights["prefix"]*row_z(x)
    if weights.get("ngram",0)>0:
        x=tfidf_score(questions,galleries,cids,n=frozen["best_ngram_n"])
        matrix=(0 if matrix is None else matrix)+weights["ngram"]*row_z(x)
    if weights.get("local",0)>0:
        x=tfidf_score(questions,galleries,cids,local=True)
        matrix=(0 if matrix is None else matrix)+weights["local"]*row_z(x)
    if matrix is None: raise RuntimeError("frozen candidate has no nonzero feature weights")
    return matrix,cids


def write_predictions(path,questions,cids,score,mode="independent",tau=.1,prefix=""):
    idx=rank_indices(score,mode=mode,tau=tau)
    rows=[]
    for q,inds in zip(questions,idx):
        rows.append({"question_id":prefix+str(q["question_id"]),**{f"top_{k+1}":cids[int(c)] for k,c in enumerate(inds)}})
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["question_id","top_1","top_2","top_3","top_4","top_5"]);w.writeheader();w.writerows(rows)
    return rows


def run_fold8_generate(args):
    t0=time.perf_counter()
    questions,galleries=load_fold8(args)
    frozen=json.loads((args.out/"frozen_candidate.json").read_text(encoding="utf-8"))
    matrix,cids=score_frozen_model(questions,galleries,frozen)
    mode=frozen["frozen"].get("assignment","hungarian_norm")
    mode="sinkhorn" if mode=="sinkhorn" else "hungarian"
    tau=float(frozen.get("assignment_temperature") or .1)
    write_predictions(args.out/"fold8_frozen_assignment.csv",questions,cids,matrix,mode=mode,tau=tau)
    write_predictions(args.out/"fold8_frozen_noassign.csv",questions,cids,matrix,mode="independent")
    # RM0 score matrix/pool order were generated before the score-only truth step.
    rm0_path=args.rm0_scores
    z=np.load(rm0_path,allow_pickle=False)
    rm0_matrix=z["scores"].astype(np.float64)
    rm0_qids=z["question_ids"].astype(str).tolist(); rm0_cids=z["candidate_ids"].astype(str).tolist()
    if rm0_qids!=[str(q["question_id"]) for q in questions] or rm0_cids!=cids:
        raise RuntimeError("saved RM0 Fold8 score matrix IDs/order mismatch")
    write_predictions(args.out/"fold8_rm0_retry_normalized.csv",questions,cids,rm0_matrix,mode="hungarian")
    record={"frozen_variant":frozen["frozen"]["variant"],"frozen_score_kind":frozen["frozen"].get("parameters",{}).get("base","fused"),"questions":len(questions),"candidates":len(galleries),"gallery_count_min":min(map(len,galleries.values())),"gallery_count_max":max(map(len,galleries.values())),"assignment_mode":mode,"tau":tau,"truth_access":False,"runtime_seconds":round(time.perf_counter()-t0,2),"predictions":["fold8_frozen_assignment.csv","fold8_frozen_noassign.csv","fold8_rm0_retry_normalized.csv"]}
    json_dump(args.out/"fold8_frozen_generation.json",record)
    print(json.dumps(record,indent=2),flush=True)


def reward_vector(rows,truth):
    vals=[]
    for row in rows:
        qid=str(row["question_id"]); target=truth[qid]
        if isinstance(target,dict): target=str(target.get("player_id",target.get("candidate_id")))
        rank=[str(row[f"top_{i}"]) for i in range(1,6)]
        vals.append(float(REWARD[rank.index(target)]) if target in rank else 0.0)
    return np.asarray(vals,dtype=np.float64)


def run_score_fold8(args):
    # This is the only retry code path opening Fold-8 truth.
    started=time.perf_counter()
    truth_raw=json.loads((args.handoff/"val_ground_truth_task1.json").read_text(encoding="utf-8"))
    truth={str(q):str(v["player_id"] if isinstance(v,dict) else v) for q,v in truth_raw.items()}
    def read_csv(name):
        with (args.out/name).open(encoding="utf-8-sig",newline="") as f:
            rows=list(csv.DictReader(f))
        if {r["question_id"] for r in rows}!=set(truth): raise RuntimeError(f"prediction coverage mismatch: {name}")
        return rows
    candidate=read_csv("fold8_frozen_assignment.csv")
    independent=read_csv("fold8_frozen_noassign.csv")
    rm0=read_csv("fold8_rm0_retry_normalized.csv")
    # Sort each set into the same stable question order before pairing.
    qids=sorted(truth)
    def sort(rows): return sorted(rows,key=lambda r:r["question_id"])
    candidate,independent,rm0=map(sort,(candidate,independent,rm0))
    target={q:truth[q] for q in qids}
    base=reward_vector(rm0,target); best=reward_vector(candidate,target); noassign=reward_vector(independent,target)
    delta=best-base; rng=np.random.default_rng(SEED); nboot=10000
    ix=rng.integers(0,len(delta),size=(nboot,len(delta)))
    boots=delta[ix].mean(axis=1)
    m={"frozen_variant":json.loads((args.out/"frozen_candidate.json").read_text(encoding="utf-8"))["frozen"]["variant"],"questions":len(qids),"RM0_PREFIX_HUNGARIAN_normalized":{"score":float(base.mean()),"top1":float(np.mean([r["top_1"]==target[r["question_id"]] for r in rm0]))},"frozen_with_assignment":{"score":float(best.mean()),"top1":float(np.mean([r["top_1"]==target[r["question_id"]] for r in candidate]))},"frozen_no_assignment":{"score":float(noassign.mean()),"top1":float(np.mean([r["top_1"]==target[r["question_id"]] for r in independent]))},"frozen_minus_RM0":float(delta.mean()),"paired_bootstrap_95_vs_RM0":[float(np.quantile(boots,.025)),float(np.quantile(boots,.975))],"bootstrap_replicates":nboot,"bootstrap_seed":SEED,"truth_file_sha256":hashlib.sha256((args.handoff/"val_ground_truth_task1.json").read_bytes()).hexdigest(),"score_step_runtime_seconds":round(time.perf_counter()-started,3)}
    json_dump(args.out/"fold8_frozen_metrics.json",m)
    print(json.dumps(m,indent=2),flush=True)


def official_load(pool,root):
    galleries=defaultdict(list)
    with (root/f"player_identification_candidates_{pool}.csv").open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f): galleries[str(row["player_id"])].append({"game_id":row["game_id"],"sgf_content":row["sgf_content"],"color":row["color"].upper()})
    questions=[]
    with (root/f"player_identification_test_{pool}.csv").open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            n=int(row["num_games"]); questions.append({"question_id":row["question_id"],"query_size":n,"games":[{"sgf_content":row[f"sgf_{i}"],"color":row[f"color_{i}"].upper()} for i in range(1,n+1)]})
    return questions,dict(galleries)


def run_official(args):
    frozen=json.loads((args.out/"frozen_candidate.json").read_text(encoding="utf-8"))
    mode=frozen["frozen"].get("assignment","hungarian_norm"); mode="sinkhorn" if mode=="sinkhorn" else "hungarian"
    tau=float(frozen.get("assignment_temperature") or .1)
    timing={}; noassign_rows=[]; assign_rows=[]
    total_start=time.perf_counter()
    for pool in ("public","private"):
        t0=time.perf_counter(); q,g=official_load(pool,args.official)
        if len(q)!=400 or len(g)!=400 or any(len(gs)!=100 for gs in g.values()): raise RuntimeError(f"{pool} must be 400x400 with 100 candidate games each")
        matrix,cids=score_frozen_model(q,g,frozen)
        prefix="pub_" if pool=="public" else "priv_"
        npath=args.submission_dir/".g1_noassign_tmp.csv"; apath=args.submission_dir/".g1_assign_tmp.csv"
        nrows=write_predictions(npath,q,cids,matrix,mode="independent",prefix=prefix)
        arows=write_predictions(apath,q,cids,matrix,mode=mode,tau=tau,prefix=prefix)
        noassign_rows.extend(nrows);assign_rows.extend(arows)
        npath.unlink();apath.unlink()
        timing[pool]=round(time.perf_counter()-t0,3)
    for name,rows in (("submission_player_G1_best.csv",assign_rows),("submission_player_G1_best_noassign.csv",noassign_rows)):
        p=args.submission_dir/name
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open("w",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=["question_id","top_1","top_2","top_3","top_4","top_5"]);w.writeheader();w.writerows(rows)
    record={"frozen_variant":frozen["frozen"]["variant"],"pool_runtime_seconds":timing,"total_runtime_seconds":round(time.perf_counter()-total_start,3),"questions":800,"candidate_games_each":100,"bijection":"consistent with 400x400 structure, labels unavailable to verify","assignment_mode":mode,"tau":tau,"files":["submission_player_G1_best.csv","submission_player_G1_best_noassign.csv"]}
    json_dump(args.out/"official_frozen_generation.json",record)
    print(json.dumps(record,indent=2),flush=True)


def main():
    ap=argparse.ArgumentParser(); sub=ap.add_subparsers(dest="cmd",required=True)
    b=sub.add_parser("build-sim"); b.add_argument("--training-source",type=Path,default=DEFAULT_TRAIN); b.add_argument("--split-manifest",type=Path,default=DEFAULT_SPLIT); b.add_argument("--out",type=Path,default=DEFAULT_OUT); b.set_defaults(func=build_sim)
    v=sub.add_parser("validate-fold7-sim");v.add_argument("--sim-dir",type=Path,default=DEFAULT_OUT);v.set_defaults(func=validate_fold7_sim)
    e=sub.add_parser("ablate-fold7"); e.add_argument("--sim-dir",type=Path,default=DEFAULT_OUT); e.add_argument("--out",type=Path,default=DEFAULT_OUT); e.set_defaults(func=lambda a: ablation(json_load(a.sim_dir/"fold7_questions.json.gz"),json_load(a.sim_dir/"fold7_candidates.json.gz"),json_load(a.sim_dir/"fold7_ground_truth.json"),a.out))
    common={"handoff":(Path,DEFAULT_HANDOFF),"split_manifest":(Path,DEFAULT_SPLIT),"training_source":(Path,DEFAULT_TRAIN),"out":(Path,DEFAULT_OUT)}
    f8=sub.add_parser("fold8-generate")
    for name,(typ,default) in common.items(): f8.add_argument("--"+name.replace("_","-"),dest=name,type=typ,default=default)
    f8.add_argument("--rm0-scores",type=Path,default=Path("runs/full_candidate_round/task1_repertoire_g1_20261105/fold8_rm0_scores.npz")); f8.set_defaults(func=run_fold8_generate)
    s8=sub.add_parser("score-fold8")
    s8.add_argument("--handoff",type=Path,default=DEFAULT_HANDOFF);s8.add_argument("--out",type=Path,default=DEFAULT_OUT);s8.set_defaults(func=run_score_fold8)
    off=sub.add_parser("official-generate");off.add_argument("--official",type=Path,default=DEFAULT_OFFICIAL);off.add_argument("--out",type=Path,default=DEFAULT_OUT);off.add_argument("--submission-dir",type=Path,default=Path(r"<WORKSPACE>\NOPE_AICUP\dispatch\UPLOAD_ME"));off.set_defaults(func=run_official)
    args=ap.parse_args(); args.func(args)

if __name__=="__main__": main()
