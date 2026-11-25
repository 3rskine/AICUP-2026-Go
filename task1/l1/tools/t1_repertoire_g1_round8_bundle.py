#!/usr/bin/env python3
"""Round 8 Task 1 rank-fusion bundle; fold-7-only simulation, CPU/3-worker cap."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import mmap
import random
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import t1_repertoire_g1_round4 as r4
from t1_repertoire_g1_retry import json_dump, json_load, row_z, rowcol_normalize, sinkhorn, REWARD

ROOT = Path(__file__).resolve().parents[1]
TRAIN = Path(r"<WORKSPACE>\aicup2026-go-dataset\training")
ASSIGN = Path(r"<WORKSPACE>\NOPE_AICUP\handoff_v2\fold_assignment_v1.json")
R7 = ROOT / "runs/full_candidate_round/task1_repertoire_g1_round7_ltr_20261105"
R4 = ROOT / "runs/full_candidate_round/task1_repertoire_g1_round4_20261105"
OUT = ROOT / "runs/full_candidate_round/task1_repertoire_g1_round8_bundle_20261106"
WORKERS = 3
TARGET_FOLD = 7
N_CANDIDATES = 400
QUERY_SIZES = (5, 10, 15, 20)
TIME_TAG_RE = re.compile(r"(?:TM|BL|WL|OB|OW)\[[^\]]*\]")
MOVE_RE = re.compile(r";([BW])\[([^\]]*)\]")


def scan_metadata_file(task):
    """Read only the four metadata columns; never decode the SGF column."""
    path, fold7_ids = task
    result = {"path": str(path), "fold7": {}, "rows": 0, "fold7_rows": 0}
    with open(path, "rb") as fh:
        if not fh.seek(0, 2):
            return result
        size = fh.tell()
        if not size:
            return result
        fh.seek(0)
        with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            first_end = mm.find(b"\n")
            if first_end < 0:
                raise ValueError(f"missing CSV header: {path}")
            header = next(csv.reader([mm[:first_end].decode("utf-8-sig").rstrip("\r")]))
            expected = ["player_id", "game_id", "rank", "color", "sgf_content"]
            if header != expected:
                raise ValueError(f"unexpected columns in {path}: {header}")
            pos = first_end + 1
            while pos < size:
                end = mm.find(b"\n", pos)
                if end < 0:
                    end = size
                commas = []
                seek = pos
                for _ in range(4):
                    comma = mm.find(b",", seek, end)
                    if comma < 0:
                        raise ValueError(f"malformed metadata prefix in {path} at {pos}")
                    commas.append(comma)
                    seek = comma + 1
                # Slice/decode only player_id, game_id, rank, and color.
                cols = [mm[pos:commas[0]].decode("utf-8"),
                        mm[commas[0]+1:commas[1]].decode("utf-8"),
                        mm[commas[1]+1:commas[2]].decode("utf-8"),
                        mm[commas[2]+1:commas[3]].decode("utf-8").strip().strip('"').upper()]
                result["rows"] += 1
                pid = cols[0].strip().strip('"')
                if pid in fold7_ids and cols[3] in ("B", "W"):
                    result["fold7_rows"] += 1
                    result["fold7"].setdefault(pid, {"B": 0, "W": 0})[cols[3]] += 1
                pos = end + 1
    return result


def metadata(args):
    t0 = time.perf_counter()
    folds = json.loads(args.assignment.read_text(encoding="utf-8"))["train_player_fold"]
    fold7 = {str(pid) for pid, fold in folds.items() if int(fold) == TARGET_FOLD}
    files = sorted(args.training.glob("train_*.csv"))
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        parts = list(pool.map(scan_metadata_file, [(p, fold7) for p in files]))
    counts = {}
    for part in parts:
        for pid, pair in part["fold7"].items():
            target = counts.setdefault(pid, {"B": 0, "W": 0})
            target["B"] += pair["B"]; target["W"] += pair["W"]
    count = Counter()
    for pair in counts.values():
        for color in ("B", "W"):
            count[f"{color}_ge_{pair[color]}"] = count.get(f"{color}_ge_{pair[color]}", 0) + 1
    report = {
        "target_fold": TARGET_FOLD,
        "fold7_player_ids_in_assignment": len(fold7),
        "fold7_players_observed": len(counts),
        "fold7_black_games_total": sum(x["B"] for x in counts.values()),
        "fold7_white_games_total": sum(x["W"] for x in counts.values()),
        "fold7_players_black_ge_25": sum(x["B"] >= 25 for x in counts.values()),
        "fold7_players_white_ge_25": sum(x["W"] >= 25 for x in counts.values()),
        "fold7_players_both_ge_25": sum(x["B"] >= 25 and x["W"] >= 25 for x in counts.values()),
        "row_count_by_source_file": {Path(x["path"]).name: x["rows"] for x in parts},
        "fold7_row_count_by_source_file": {Path(x["path"]).name: x["fold7_rows"] for x in parts},
        "metadata_scan_seconds": round(time.perf_counter() - t0, 2),
        "total_rows_per_second": round(sum(x["rows"] for x in parts) / max(time.perf_counter()-t0, 1e-9), 2),
        "workers": WORKERS,
        "sgf_fields_decoded_or_materialized": 0,
        "fold9_sgf_values_accessed": 0,
        "fold7_game_counts": counts,
    }
    json_dump(args.out / "fold7_metadata_counts.json", report)
    print(json.dumps({k:v for k,v in report.items() if k != "fold7_game_counts"}, indent=2), flush=True)


def assign_slots(counts, slots, excluded, seed):
    players = sorted(pid for pid, pair in counts.items()
                     if pid not in excluded and (pair["B"] + pair["W"]) > 0)
    rng = random.Random(seed)
    costs = np.full((len(slots), len(players)), 1.0e6, dtype=np.float64)
    for i, (qsize, color) in enumerate(slots):
        for j, pid in enumerate(players):
            if counts[pid][color] >= 2 * (qsize + 5):
                costs[i, j] = rng.random()
    rr, cc = linear_sum_assignment(costs)
    if len(rr) != len(slots) or np.any(costs[rr, cc] >= 1.0e6):
        raise RuntimeError(f"cannot assign {len(slots)} unique Fold 7 players to color/query-size slots")
    return {i: players[j] for i, j in zip(rr, cc)}


def make_slots():
    return [(q, c) for q in QUERY_SIZES for c in ("B", "W") for _ in range(50)]


def build_plan(args):
    meta = json.loads((args.out / "fold7_metadata_counts.json").read_text(encoding="utf-8"))
    counts = meta["fold7_game_counts"]
    slots = make_slots()
    first = assign_slots(counts, slots, set(), 801)
    second = assign_slots(counts, slots, set(), 802)
    if len(first) != 400 or len(second) != 400 or len(set(first.values())) != 400 or len(set(second.values())) != 400:
        raise AssertionError("each Fold 7 simulation must contain 400 distinct players")
    overlap = sorted(set(first.values()) & set(second.values()))
    plans = []
    for sim, assignment in ((1, first), (2, second)):
        rows = []
        for slot_index in range(400):
            qsize, color = slots[slot_index]
            pid = assignment[slot_index]
            rows.append({"slot": slot_index, "player_id": pid, "query_size": qsize, "color": color})
        plans.append(rows)
    payload = {"simulation_count": 2, "candidate_count": 400, "questions_each": 400,
               "query_size_counts": {str(q):100 for q in QUERY_SIZES},
               "query_color_counts_each": {c:200 for c in ("B", "W")},
               "min_candidate_gallery_games": 5,
               "fold7_games_only": True,
               "fold7_game_counts": counts,
               "overlapping_players_across_simulations": overlap,
               "overlap_game_partition": "overlapping players use disjoint halves of the target color; target-color counts are >=2*(query_size+5)",
               "plans": plans}
    json_dump(args.out / "fold7_simulation_plan.json", payload)
    print(json.dumps({k:v for k,v in payload.items() if k != "plans"}, indent=2), flush=True)


def read_selected_file(task):
    """Read SGF values only for explicitly selected fold-7 player IDs."""
    path, selected = task
    records = []
    with open(path, "rb") as fh:
        fh.seek(0, 2); size = fh.tell()
        if not size: return records
        fh.seek(0)
        with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            header_end = mm.find(b"\n")
            header = next(csv.reader([mm[:header_end].decode("utf-8-sig").rstrip("\r")]))
            index = {name:i for i,name in enumerate(header)}
            if header != ["player_id", "game_id", "rank", "color", "sgf_content"]:
                raise ValueError(f"unexpected columns in {path}: {header}")
            pos = header_end + 1
            while pos < size:
                end = mm.find(b"\n", pos)
                if end < 0: end = size
                commas=[]; seek=pos
                for _ in range(4):
                    comma=mm.find(b",",seek,end)
                    if comma<0: raise ValueError(f"malformed metadata prefix in {path} at {pos}")
                    commas.append(comma); seek=comma+1
                pid=mm[pos:commas[0]].decode("utf-8").strip().strip('"')
                color=mm[commas[2]+1:commas[3]].decode("utf-8").strip().strip('"').upper()
                if pid in selected and color in ("B","W"):
                    row=next(csv.reader([mm[pos:end].decode("utf-8")]))
                    records.append({"player_id":pid,"game_id":row[index["game_id"]],"rank":row[index["rank"]],"color":color,"sgf_content":row[index["sgf_content"]]})
                pos=end+1
    return records


def make_simulation(sim_index, plan, records, out_dir, rng_seed):
    rng=random.Random(rng_seed)
    groups=defaultdict(lambda:{"B":[],"W":[]})
    for record in records:
        groups[record["player_id"]][record["color"]].append(record)
    for player in groups:
        for color in ("B","W"):
            groups[player][color].sort(key=lambda r:r["game_id"])
    repeated=set(plan["overlapping_players_across_simulations"])
    candidates={}; questions=[]; truth={}; player_map={}; color_map={}; gallery_sizes={}; selected_hashes=set()
    for row in plan["plans"][sim_index-1]:
        pid=row["player_id"]; qsize=row["query_size"]; qcolor=row["color"]
        bycolor=groups[pid]
        target=bycolor[qcolor].copy()
        opponent=bycolor["W" if qcolor=="B" else "B"].copy()
        if pid in repeated:
            n=len(target)//2
            target=target[:n] if sim_index==1 else target[n:]
            opponent=[]
        if len(target)<qsize+5:
            raise RuntimeError(f"Fold 7 player lacks query+gallery games: {pid} {qcolor} n={len(target)} q={qsize}")
        rng.shuffle(target)
        qgames=target[:qsize]
        gallery_pool=target[qsize:]+opponent
        rng.shuffle(gallery_pool)
        gallery=gallery_pool[:min(100,len(gallery_pool))]
        if len(gallery)<5: raise RuntimeError("candidate gallery below 5 games")
        cid=f"f7_p{row['slot']:04d}"
        qid=f"f7_s{sim_index}_q{row['slot']:04d}"
        for game in gallery+qgames:
            h=hashlib.sha256(game["sgf_content"].encode("utf-8")).digest()
            if h in selected_hashes: raise RuntimeError("duplicate game in Fold 7 simulation")
            selected_hashes.add(h)
        candidates[cid]=[{"game_id":g["game_id"],"sgf_content":g["sgf_content"],"color":g["color"]} for g in gallery]
        questions.append({"question_id":qid,"query_size":qsize,"color":qcolor,"games":[{"game_id":g["game_id"],"sgf_content":g["sgf_content"],"color":g["color"]} for g in qgames]})
        truth[qid]=cid; player_map[cid]=pid; color_map[cid]=qcolor; gallery_sizes[cid]=len(gallery)
    rng.shuffle(questions)
    bg_player_pool={}; bg_id_to_player={}
    exclude=set(player_map.values())
    for source_si in range(1,9):
        source=R7/f"sim{source_si}"
        if not (source/"background.json.gz").exists(): continue
        bg=json_load(source/"background.json.gz")
        ids=json_load(source/"background_player_ids.json")
        for bid, games in bg.items():
            pid=ids[bid]
            if pid in exclude or pid in bg_player_pool: continue
            bg_player_pool[pid]=games
            bg_id_to_player[pid]=bid
    bg_ids=sorted(bg_player_pool)
    rng.shuffle(bg_ids)
    bg_ids=bg_ids[:100]
    if len(bg_ids)<50: raise RuntimeError(f"only {len(bg_ids)} usable background players")
    background={f"bg_{i+1:04d}":[{"game_id":g["game_id"],"sgf_content":g["sgf_content"],"color":"B"} for g in bg_player_pool[pid][:100]] for i,pid in enumerate(bg_ids)}
    q_sizes=Counter(q["query_size"] for q in questions); q_colors=Counter(q["color"] for q in questions)
    d=out_dir/f"sim{sim_index}"; d.mkdir(parents=True,exist_ok=True)
    json_dump(d/"candidates.json.gz",candidates,compressed=True);json_dump(d/"questions.json.gz",questions,compressed=True);json_dump(d/"truth.json",truth)
    json_dump(d/"background.json.gz",background,compressed=True);json_dump(d/"candidate_players.json",player_map);json_dump(d/"candidate_query_colors.json",color_map);json_dump(d/"candidate_gallery_sizes.json",gallery_sizes)
    json_dump(d/"background_player_ids.json",{f"bg_{i+1:04d}":p for i,p in enumerate(bg_ids)})
    manifest={"simulation":sim_index,"seed":rng_seed,"source_fold":7,"candidate_fold":7,"query_fold":7,"candidate_count":len(candidates),"questions":len(questions),"query_size_counts":dict(sorted(q_sizes.items())),"query_color_counts":dict(sorted(q_colors.items())),"candidate_gallery_size_min":min(gallery_sizes.values()),"candidate_gallery_size_median":float(np.median(list(gallery_sizes.values()))),"candidate_gallery_size_max":max(gallery_sizes.values()),"background_players":len(background),"disjoint_query_gallery_hashes":True,"fold9_sgf_values_decoded":0,"workers":WORKERS}
    json_dump(d/"manifest.json",manifest)
    return manifest


def build(args):
    meta_path=args.out/"fold7_metadata_counts.json"
    if not meta_path.exists(): metadata(args)
    plan_path=args.out/"fold7_simulation_plan.json"
    if not plan_path.exists(): build_plan(args)
    plan=json.loads(plan_path.read_text(encoding="utf-8"))
    selected=set(pid for sim in plan["plans"] for pid in (row["player_id"] for row in sim))
    files=sorted(args.training.glob("train_*.csv"));t0=time.perf_counter()
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        parts=list(pool.map(read_selected_file,[(p,selected) for p in files]))
    records=[record for part in parts for record in part]
    expected=sum(sum(1 for r in sim) for sim in plan["plans"])
    found={r["player_id"] for r in records}
    if not selected.issubset(found): raise RuntimeError(f"missing selected Fold 7 players: {len(selected-found)}")
    manifests=[make_simulation(i,plan,records,args.out,880+i) for i in (1,2)]
    summary={"target_fold":7,"simulations":manifests,"fold7_players_sgf_rows_loaded":len(found),"fold7_sgf_rows_loaded":len(records),"sgfs_parsed_into_features_later":sum(sum(len(v) for v in json_load(args.out/f"sim{i}"/"candidates.json.gz").values())+sum(len(q["games"]) for q in json_load(args.out/f"sim{i}"/"questions.json.gz")) for i in (1,2)),"selected_fold7_player_ids":len(selected),"fold9_sgf_values_decoded":0,"workers":WORKERS,"selected_fold7_sgf_scan_seconds":round(time.perf_counter()-t0,2)}
    json_dump(args.out/"build_manifest.json",summary)
    print(json.dumps({k:v for k,v in summary.items() if k!="simulations"},indent=2),flush=True)


def feature_bags(sgf, player_color):
    """Canonical-color move n-grams, opening prefixes, opponent context, and order."""
    moves=MOVE_RE.findall(sgf); own=[]; opp=[]
    for i,(color,move) in enumerate(moves):
        role="self" if color.upper()==player_color.upper() else "opp"
        (own if role=="self" else opp).append((i,move.lower()))
    bags={f"{role}_n{n}":Counter() for role in ("self","opp") for n in range(1,5)}
    bags.update({f"prefix_{n}":Counter() for n in (4,8,12)})
    bags.update({f"context_n{n}":Counter() for n in range(1,5)})
    bags["move_order"]=Counter()
    for role, seq in (("self",own),("opp",opp)):
        for n in range(1,5):
            for j in range(len(seq)-n+1):
                token="/".join(x[1] for x in seq[j:j+n])
                bags[f"{role}_n{n}"][f"{role}{n}|{token}"]+=1
    for n in (4,8,12):
        if len(moves)>=n:
            bags[f"prefix_{n}"][f"p{n}|"+"/".join(f"{c.upper()}:{m.lower()}" for c,m in moves[:n])]+=1
    # The previous opponent move contextualizes each own move and its preceding own-move n-gram.
    own_indices=[i for i,(c,_) in enumerate(moves) if c.upper()==player_color.upper()]
    for j,i in enumerate(own_indices):
        if i==0: continue
        preceding=[moves[k][1].lower() for k in own_indices[max(0,j-3):j+1]]
        opp_move=moves[i-1][1].lower()
        for n in range(1,min(4,len(preceding))+1):
            bags[f"context_n{n}"][f"ctx{n}|o={opp_move}|s="+"/".join(preceding[-n:])]+=1
    total=max(1,len(moves))
    for i,(color,move) in enumerate(moves):
        bucket=min(9,int(10*i/total))
        role="self" if color.upper()==player_color.upper() else "opp"
        bags["move_order"][f"order|{role}|{bucket}|{move.lower()}"]+=1
    # Exact legacy Round 4 bags are retained solely for a valid paired baseline.
    legacy=r4.token_bags(sgf,player_color)
    for fam,counts in legacy.items():bags[f"r4_{fam}"]=counts
    return bags, len(moves)


def _feature_task(task):
    key, sgf, color = task
    return key, feature_bags(sgf,color)


def make_entity_docs(candidates, questions, background):
    docs={}; time_tags=0; game_count=0
    entity_games={**{f"c:{k}":v for k,v in candidates.items()},**{f"q:{x['question_id']}":x["games"] for x in questions},**{f"b:{k}":v for k,v in background.items()}}
    tasks=[]
    for entity,games in entity_games.items():
        for j,g in enumerate(games):
            key=f"{entity}|{j}"
            tasks.append((key,g["sgf_content"],g.get("color","B")))
            time_tags += bool(TIME_TAG_RE.search(g["sgf_content"]))
            game_count+=1
    t0=time.perf_counter()
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for key,result in pool.map(_feature_task,tasks,chunksize=48):
            docs[key]=result
    aggregate={name:{} for name in entity_games}; move_count=Counter()
    for entity,games in entity_games.items():
        for j,_ in enumerate(games):
            bags,nmoves=docs[f"{entity}|{j}"];move_count[entity]+=nmoves
            target=aggregate[entity].setdefault("_all",{k:Counter() for k in bags})
            for family,counts in bags.items(): target[family].update(counts)
    return aggregate, {"games_featured":game_count,"game_moves":int(sum(move_count.values())),"time_tag_games":int(time_tags),"time_tag_fraction":float(time_tags/max(game_count,1)),"feature_seconds":round(time.perf_counter()-t0,2),"games_per_second":round(game_count/max(time.perf_counter()-t0,1e-9),2),"workers":WORKERS}


def tfidf_score(bgdocs, cdocs, qdocs, family):
    bg=[dict(bgdocs[k]["_all"][family]) for k in sorted(bgdocs)]
    c=[dict(cdocs[k]["_all"][family]) for k in sorted(cdocs)]
    q=[dict(qdocs[k]["_all"][family]) for k in sorted(qdocs)]
    vec=DictVectorizer(dtype=np.float64); B=vec.fit_transform(bg); C=vec.transform(c); Q=vec.transform(q)
    tf=TfidfTransformer(sublinear_tf=True,norm="l2");B=tf.fit_transform(B);C=tf.transform(C);Q=tf.transform(Q)
    return (Q@C.T).toarray(),np.asarray(Q.sum(axis=1)).ravel()


def llr_score(bgdocs, cdocs, qdocs, family):
    bg=Counter()
    for k in sorted(bgdocs): bg.update(bgdocs[k]["_all"][family])
    vec=DictVectorizer(dtype=np.float64); train=[dict(x["_all"][family]) for x in bgdocs.values()]
    c0=[dict(x["_all"][family]) for x in cdocs.values()];q0=[dict(x["_all"][family]) for x in qdocs.values()]
    vec.fit(train+c0);B=vec.transform([dict(bg)]);C=vec.transform(c0);Q=vec.transform(q0)
    alpha=.25;V=C.shape[1]; bgc=np.asarray(B.sum(axis=0)).ravel(); csum=np.asarray(C.sum(axis=1)).ravel()
    union=np.unique(Q.indices)
    if len(union)==0: return np.zeros((Q.shape[0],C.shape[0]))
    csub=C[:,union].toarray(); bgp=(bgc[union]+alpha)/(float(bgc.sum())+alpha*V+1e-12)
    lr=np.log(csub+alpha)-np.log(csum[:,None]+alpha*V+1e-12)-np.log(bgp[None,:])
    return np.asarray(Q[:,union]@lr.T)


FAMILIES=[*(f"{role}_n{n}" for role in ("self","opp") for n in range(1,5)),
          *(f"prefix_{n}" for n in (4,8,12)),*(f"context_n{n}" for n in range(1,5)),"move_order"]
GROUPS={f:"ngram" for f in FAMILIES if f.startswith(("self_","opp_"))}
GROUPS.update({f:"prefix" for f in FAMILIES if f.startswith("prefix_")})
GROUPS.update({f:"opponent_context" for f in FAMILIES if f.startswith("context_")})
GROUPS["move_order"]="move_order"


def score_bundle_sim(args, si):
    d=args.out/f"sim{si}"; candidates=json_load(d/"candidates.json.gz");questions=json_load(d/"questions.json.gz");background=json_load(d/"background.json.gz");truth=json_load(d/"truth.json")
    cids=sorted(candidates);qids=sorted(q["question_id"] for q in questions)
    alldocs,cstats=make_entity_docs(candidates,[],background)
    qonly,qstats=make_entity_docs({},questions,{})
    qdocs={f"q:{qid}":qonly[f"q:{qid}"] for qid in qids}
    cdocs={f"c:{cid}":alldocs[f"c:{cid}"] for cid in cids};bgdocs={f"b:{bid}":alldocs[f"b:{bid}"] for bid in sorted(background)}
    scores={};evidence={}
    for i,fam in enumerate(FAMILIES,1):
        scores[f"{fam}_tfidf"],evidence[fam]=tfidf_score(bgdocs,cdocs,qdocs,fam)
        scores[f"{fam}_llr"]=llr_score(bgdocs,cdocs,qdocs,fam)
        print(f"sim{si} view {i}/{len(FAMILIES)} {fam}: done",flush=True)
    r4_evidence={}
    for fam in ("n2","n3","prefix","pair"):
        scores[f"r4_{fam}_tfidf"],r4_evidence[fam]=tfidf_score(bgdocs,cdocs,qdocs,f"r4_{fam}")
    scores["r4_n2_llr"]=llr_score(bgdocs,cdocs,qdocs,"r4_n2")
    # Exact R4 frozen feature mixture, using this bundle's canonical game-color features.
    r4cfg=json.loads((R4/"frozen_candidate.json").read_text(encoding="utf-8")); w=r4cfg["features"]
    # Recreate R4's frozen adaptive five-view mixture on its exact token bags.
    qsize=np.asarray([next(q["query_size"] for q in questions if q["question_id"]==qid) for qid in qids],float)
    mass=sum(r4_evidence[k] for k in ("n2","n3","prefix","pair")); mass=mass/max(float(np.median(mass)),1e-12)
    sparse=np.clip(1/np.sqrt(np.maximum(mass,1e-9)),.25,2.)-1.
    base=np.asarray([w[k] for k in ("n2","n3","prefix","pair","llr")],float)
    r4mat=np.zeros_like(scores["r4_n2_tfidf"])
    for i in range(len(qids)):
        wi=base.copy();wi[0]-=r4cfg["alpha_size"]*((qsize[i]-12.5)/7.5);wi[1]+=r4cfg["alpha_size"]*((qsize[i]-12.5)/7.5);wi[2]+=r4cfg["beta_evidence"]*sparse[i];wi=np.maximum(wi,0);wi/=max(wi.sum(),1e-12)
        for j,view in enumerate(("r4_n2_tfidf","r4_n3_tfidf","r4_prefix_tfidf","r4_pair_tfidf","r4_n2_llr")):r4mat[i]+=wi[j]*row_z(scores[view][i:i+1])[0]
    np.savez_compressed(d/"view_scores.npz",**scores,r4_score=r4mat,query_ids=np.asarray(qids),candidate_ids=np.asarray(cids))
    return {"sim":si,"questions":questions,"truth":truth,"cids":cids,"qids":qids,"scores":scores,"evidence":evidence,"r4":r4mat,"feature_stats":{"candidate_background":cstats,"query":qstats}}


def ranks_of(scores):
    order=np.argsort(-scores,axis=1,kind="stable"); ranks=np.empty_like(order)
    ranks[np.arange(order.shape[0])[:,None],order]=np.arange(order.shape[1])[None,:]
    return ranks


def fuse_views(bundle,weights,method="zscore"):
    result=np.zeros_like(bundle["r4"]); group_mass=Counter()
    if any(key in bundle["scores"] for key in weights):
        for view,weight in weights.items():
            if weight<=0:continue
            score=bundle["scores"][view]
            if method=="rrf":val=1./(60.+ranks_of(score))
            else:val=row_z(score)
            result+=float(weight)*val
        return result
    selected=[]
    for fam in FAMILIES:
        group=GROUPS[fam];gw=weights.get(group,0.)
        if gw<=0:continue
        selected.append(fam)
    group_counts=Counter(GROUPS[f] for f in selected)
    for fam in selected:
        group=GROUPS[fam];kinds=("tfidf",) if fam=="move_order" else ("tfidf","llr")
        for kind in kinds:
            score=bundle["scores"][f"{fam}_{kind}"]
            if method=="rrf":
                ranks=ranks_of(score); val=1./(60.+ranks)
            else: val=row_z(score)
            result+=weights[group]/group_counts[group]/len(kinds)*val
    return result


def rank_predictions(score,cids,tau,mode="sinkhorn"):
    norm=rowcol_normalize(score,True)
    if mode=="hungarian":
        rr,cc=linear_sum_assignment(norm,maximize=True);assigned=np.empty(len(rr),int);assigned[rr]=cc;P=sinkhorn(norm,tau,150)
    else:
        P=sinkhorn(norm,tau,150);rr,cc=linear_sum_assignment(P,maximize=True);assigned=np.empty(len(rr),int);assigned[rr]=cc
    ranks=np.asarray([[int(a)]+[int(j) for j in np.argsort(-P[i],kind="stable") if int(j)!=int(a)][:4] for i,a in enumerate(assigned)])
    return ranks,P


def confidence_iterative(score,tau,margin):
    norm=rowcol_normalize(score,True);fullp=sinkhorn(norm,tau,150);n=fullp.shape[0]; locked={};used=set(); residual_rows=list(range(n));residual_cols=list(range(n))
    while residual_rows:
        sub=norm[np.ix_(residual_rows,residual_cols)];p=sinkhorn(sub,tau,150)
        row_best=np.argmax(p,axis=1);col_best=np.argmax(p,axis=0);eligible=[]
        for ri,ci in enumerate(row_best):
            if col_best[ci]!=ri:continue
            row_order=np.argsort(-p[ri],kind="stable");col_order=np.argsort(-p[:,ci],kind="stable")
            rm=float(p[ri,ci]-p[ri,row_order[1]]) if p.shape[1]>1 else 1.
            cm=float(p[ri,ci]-p[col_order[1],ci]) if p.shape[0]>1 else 1.
            if min(rm,cm)>=margin:eligible.append((residual_rows[ri],residual_cols[ci]))
        if not eligible:break
        for i,j in eligible:locked[i]=j;used.add(j)
        locked_rows={i for i,_ in eligible};residual_rows=[i for i in residual_rows if i not in locked_rows];residual_cols=[j for j in residual_cols if j not in used]
    if residual_rows:
        p=sinkhorn(norm[np.ix_(residual_rows,residual_cols)],tau,150);rr,cc=linear_sum_assignment(p,maximize=True)
        for a,b in zip(rr,cc):locked[residual_rows[a]]=residual_cols[b]
    assignment=np.asarray([locked[i] for i in range(n)],int)
    ranks=np.asarray([[int(a)]+[int(j) for j in np.argsort(-fullp[i],kind="stable") if int(j)!=int(a)][:4] for i,a in enumerate(assignment)])
    return ranks,fullp,len(locked)


def reward_rows(bundle,ranks):
    cix={c:i for i,c in enumerate(bundle["cids"])};truth=bundle["truth"]
    return np.asarray([float(REWARD[np.where(ranks[i]==cix[truth[qid]])[0][0]]) if cix[truth[qid]] in ranks[i] else 0. for i,qid in enumerate(bundle["qids"])])


def bootstrap_ci(values,seed=881):
    arr=np.asarray(values,float);rng=np.random.default_rng(seed);sample=arr[rng.integers(0,len(arr),(10000,len(arr)))].mean(axis=1)
    return [float(np.quantile(sample,.025)),float(np.quantile(sample,.975))]


def evaluate(args):
    t0=time.perf_counter(); bundles=[]
    for si in (1,2):
        cache=args.out/f"sim{si}"/"view_scores.npz"
        if not cache.exists(): bundles.append(score_bundle_sim(args,si))
        else:
            d=args.out/f"sim{si}";z=np.load(cache,allow_pickle=False);sc={k:z[k] for k in z.files if k not in ("r4_score","query_ids","candidate_ids")}
            old_stats={}
            old_report=args.out/"round8_evaluation.json"
            if old_report.exists():
                try: old_stats=json.loads(old_report.read_text(encoding="utf-8")).get("feature_stats",[])
                except Exception: old_stats={}
            stats=old_stats[si-1] if isinstance(old_stats,list) and len(old_stats)>=si else {}
            bundles.append({"sim":si,"questions":json_load(d/"questions.json.gz"),"truth":json_load(d/"truth.json"),"cids":list(z["candidate_ids"]),"qids":sorted(q["question_id"] for q in json_load(d/"questions.json.gz")),"scores":sc,"r4":z["r4_score"],"evidence":{},"feature_stats":stats})
    # Candidate-balanced R4 reference and all single-view baselines, on both simulations.
    table=[]; base_scores=[]
    view_names=[f"{fam}_{kind}" for fam in FAMILIES for kind in ("tfidf","llr")]
    for view in ["R4_frozen"]+view_names:
        for b in bundles:
            score=b["r4"] if view=="R4_frozen" else b["scores"][view]
            ranks,_=rank_predictions(score,b["cids"],.3,"sinkhorn");vals=reward_rows(b,ranks)
            table.append({"variant":view,"simulation":b["sim"],"reward":float(vals.mean()),"top1":float(np.mean(ranks[:,0]==[b["cids"].index(b["truth"][qid]) for qid in b["qids"]]))})
            if view=="R4_frozen":base_scores.append(vals)
    # Tune group-level weights by Hungarian assignment on simulation 1 only.
    grid=[]
    steps=np.linspace(0,1,5)
    tuned_views=("context_n2_tfidf","self_n2_tfidf","context_n1_tfidf","self_n3_tfidf")
    for a in steps:
        for b in steps:
            for c in steps:
                for d in steps:
                    w=np.asarray([a,b,c,d]);
                    if not np.isclose(w.sum(),1):continue
                    weights=dict(zip(tuned_views,w))
                    score=fuse_views(bundles[0],weights);ranks,_=rank_predictions(score,bundles[0]["cids"],.3,"hungarian");vals=reward_rows(bundles[0],ranks)
                    grid.append({"weights":weights,"train_reward":float(vals.mean())})
    grid.sort(key=lambda x:(-x["train_reward"],str(x["weights"])));best=grid[0]["weights"]
    fusion_rows=[];test_vals=[];test_ranks=[]
    for b in bundles:
        fused=fuse_views(b,best);mode_rows=[]
        for mode,tau,margin in (("hungarian",.3,None),("sinkhorn",.1,None),("sinkhorn",.3,None),("sinkhorn",.5,None),("iterative",.3,.01),("iterative",.3,.025),("iterative",.3,.05)):
            if mode=="iterative": ranks,P,locked=confidence_iterative(fused,tau,margin)
            else:ranks,P=rank_predictions(fused,b["cids"],tau,mode);locked=0
            vals=reward_rows(b,ranks); fusion_rows.append({"simulation":b["sim"],"mode":mode,"tau":tau,"margin":margin,"reward":float(vals.mean()),"top1":float(np.mean([ranks[i,0]==b["cids"].index(b["truth"][qid]) for i,qid in enumerate(b["qids"])])),"top5":float(np.mean(vals>0),),"locked":locked})
            if mode=="iterative" and margin==.025:test_vals.append(vals);test_ranks.append(ranks)
    # Comparison held out on simulation 2; per-player paired-bootstrap CI against R4.
    selected_setting=max((x for x in fusion_rows if x["simulation"]==1),key=lambda x:x["reward"])
    b=bundles[1];best_fused=fuse_views(b,best);mode=selected_setting["mode"];tau=selected_setting["tau"];margin=selected_setting["margin"]
    if mode=="iterative":ranks,P,locked=confidence_iterative(best_fused,tau,margin)
    else:ranks,P=rank_predictions(best_fused,b["cids"],tau,mode);locked=0
    new_vals=reward_rows(b,ranks);r4_vals=base_scores[1];delta=new_vals-r4_vals;ci=bootstrap_ci(delta,902)
    comparison={"R4_sim2_reward":float(r4_vals.mean()),"bundle_sim2_reward":float(new_vals.mean()),"paired_delta":float(delta.mean()),"paired_player_bootstrap_95ci":ci,"beats_R4_gate":bool(ci[0]>0),"sim1_tuned_weights":best,"sim1_selected_assignment":selected_setting,"sim2_assignment":"same frozen sim1 setting; each candidate capacity exactly once","sim2_locked_pairs":locked}
    json_dump(args.out/"simulation_view_table.json",{"rows":table,"fusion_rows":fusion_rows,"tuned_grid_sim1":grid,"frozen_weights":best,"selected_assignment_sim1":selected_setting,"comparison_sim2":comparison})
    # Error anatomy on every R4 sim2 miss, with score rank, margin, query color, gallery size, and prefix overlap.
    write_error_anatomy(args.out,bundles[1],base_scores[1])
    summary={"runtime_seconds":round(time.perf_counter()-t0,2),"view_count":len(view_names),"simulations":2,"tuned_on":"Fold 7 simulation 1 only","confirmation":"Fold 7 simulation 2","comparison":comparison,"feature_stats":[b.get("feature_stats",{}) for b in bundles]}
    json_dump(args.out/"round8_evaluation.json",summary);print(json.dumps(summary,indent=2),flush=True)


def opening_prefix(sgf,k):
    moves=MOVE_RE.findall(sgf)
    if len(moves)<k:return None
    return tuple((c.upper(),m.lower()) for c,m in moves[:k])


def write_error_anatomy(out,bundle,r4_rewards):
    d=out/"sim2";questions=json_load(d/"questions.json.gz");candidates=json_load(d/"candidates.json.gz")
    cids=bundle["cids"];qids=bundle["qids"];score=bundle["r4"]
    assigned,_=rank_predictions(score,cids,.3,"sinkhorn");cix={c:i for i,c in enumerate(cids)}
    player_color=json_load(d/"candidate_query_colors.json");gallery_sizes=json_load(d/"candidate_gallery_sizes.json")
    qmap={q["question_id"]:q for q in questions};truth=bundle["truth"]
    rows=[]
    for i,qid in enumerate(qids):
        target=truth[qid];trueix=cix[target]
        raw_order=np.argsort(-score[i],kind="stable");true_rank=int(np.where(raw_order==trueix)[0][0])+1
        pred=cids[int(assigned[i,0])]
        if pred==target:continue
        q=qmap[qid]; best=float(score[i,raw_order[0]]);true=float(score[i,trueix])
        query_prefix={k:{opening_prefix(g["sgf_content"],k) for g in q["games"]} for k in (4,8,12)}
        candidate=candidates[target];overlap={str(k):any(opening_prefix(g["sgf_content"],k) in query_prefix[k] for g in candidate if opening_prefix(g["sgf_content"],k) is not None) for k in (4,8,12)}
        rows.append({"question_id":qid,"query_size":int(q["query_size"]),"true_candidate":target,"predicted_candidate":pred,"true_rank_in_r4_score_list":true_rank,"rank_margin_best_minus_truth":best-true,"score_margin_top1_minus_top2":float(score[i,raw_order[0]]-score[i,raw_order[1]]),"query_color":player_color[target],"true_candidate_gallery_size":int(gallery_sizes[target]),"prefix4_overlap":overlap["4"],"prefix8_overlap":overlap["8"],"prefix12_overlap":overlap["12"],"any_opening_prefix_overlap":any(overlap.values())})
    with (out/"r4_sim2_error_anatomy.csv").open("w",encoding="utf-8",newline="") as fh:
        cols=list(rows[0]) if rows else ["question_id","query_size","true_candidate","predicted_candidate","true_rank_in_r4_score_list","rank_margin_best_minus_truth","score_margin_top1_minus_top2","query_color","true_candidate_gallery_size","prefix4_overlap","prefix8_overlap","prefix12_overlap","any_opening_prefix_overlap"]
        w=csv.DictWriter(fh,fieldnames=cols);w.writeheader();w.writerows(rows)
    def cross(key):
        vals=defaultdict(list)
        for row in rows:vals[str(row[key])].append(row)
        return {k:{"misses":len(v),"mean_true_rank":float(np.mean([x["true_rank_in_r4_score_list"] for x in v])),"mean_best_minus_truth":float(np.mean([x["rank_margin_best_minus_truth"] for x in v]))} for k,v in sorted(vals.items())}
    margins=np.asarray([x["rank_margin_best_minus_truth"] for x in rows],float)
    cuts=np.quantile(margins,[.25,.5,.75]) if len(margins) else np.asarray([])
    for row in rows:row["score_margin_quartile"]=int(1+np.searchsorted(cuts,row["rank_margin_best_minus_truth"],side="right"))
    # Rewrite CSV with the added margin stratum.
    if rows:
        with (out/"r4_sim2_error_anatomy.csv").open("w",encoding="utf-8",newline="") as fh:
            w=csv.DictWriter(fh,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    anatomy={"r4_assigned_top1_misses":len(rows),"questions":len(qids),"error_by_query_size":cross("query_size"),"error_by_candidate_gallery_size":cross("true_candidate_gallery_size"),"error_by_true_rank":cross("true_rank_in_r4_score_list"),"error_by_score_margin_quartile":cross("score_margin_quartile"),"error_by_query_color":cross("query_color"),"error_by_prefix4_overlap":cross("prefix4_overlap"),"error_by_prefix8_overlap":cross("prefix8_overlap"),"error_by_prefix12_overlap":cross("prefix12_overlap"),"error_by_any_prefix_overlap":cross("any_opening_prefix_overlap"),"score_margin_quantiles":np.quantile(margins,[0,.25,.5,.75,1]).tolist() if len(margins) else []}
    json_dump(out/"r4_sim2_error_anatomy_summary.json",anatomy)


def score_fold8_once(args):
    """One gated Fold-8 prediction/scoring pass; official inputs are never written."""
    upload=Path(r"<WORKSPACE>\NOPE_AICUP\dispatch\UPLOAD_ME")
    submission=upload/"submission_player_G1_r8.csv"
    metrics_path=args.out/"fold8_r8_metrics.json"
    if submission.exists() or metrics_path.exists():raise RuntimeError("Fold 8 R8 output already exists; refusing a second scoring pass")
    eval_started=time.perf_counter()
    split=json.loads(Path(r"<WORKSPACE>\NOPE_AICUP\handoff_v2\split_manifest_v1.json").read_text(encoding="utf-8"))
    f8=set(map(str,split["inner_val_players"]));questions=json.loads(Path(r"<WORKSPACE>\NOPE_AICUP\handoff_v2\val_questions_task1.json").read_text(encoding="utf-8"))
    raw=json.loads(Path(r"<WORKSPACE>\NOPE_AICUP\handoff_v2\val_candidates_task1.json").read_text(encoding="utf-8"))
    if not set(map(str,raw)).issubset(f8):raise RuntimeError("Fold-8 candidate file contains a player outside inner_val_players")
    cids=sorted(map(str,raw));qids=sorted(str(q["question_id"]) for q in questions)
    # Read only Fold-8 player/game/color metadata from source CSVs; SGFs are not loaded here.
    color_map={};tmeta=time.perf_counter()
    for path in sorted(args.training.glob("train_*.csv")):
        for chunk in r4.pd.read_csv(path,usecols=["player_id","game_id","color"],dtype=str,chunksize=100000):
            selected=chunk[chunk.player_id.astype(str).isin(f8)]
            for row in selected.itertuples(index=False):color_map[(str(row.player_id),str(row.game_id))]=str(row.color).upper()
    candidates={pid:[{"game_id":str(g["game_id"]),"sgf_content":g["sgf_content"],"color":color_map[(pid,str(g["game_id"]))]} for g in sorted(raw[pid],key=lambda x:str(x["game_id"]))] for pid in cids}
    bg=json_load(args.out/"sim1"/"background.json.gz")
    docs,feature_stats=make_entity_docs(candidates,questions,bg)
    cdocs={f"c:{cid}":docs[f"c:{cid}"] for cid in cids};qdocs={f"q:{qid}":docs[f"q:{qid}"] for qid in qids};bgdocs={f"b:{bid}":docs[f"b:{bid}"] for bid in sorted(bg)}
    scores={};weights=json.loads((args.out/"round8_evaluation.json").read_text(encoding="utf-8"))["comparison"]["sim1_tuned_weights"]
    # The sim-1 selected fusion weights name the three individual views.
    for view in weights:
        if float(weights[view])>0:
            fam=view.removesuffix("_tfidf");scores[view]=tfidf_score(bgdocs,cdocs,qdocs,fam)[0]
    fused=fuse_views({"r4":np.zeros((len(qids),len(cids))),"scores":scores},weights)
    ranks,_=rank_predictions(fused,cids,.3,"sinkhorn")
    pred_rows=[{"question_id":qid,**{f"top_{k+1}":cids[int(j)] for k,j in enumerate(ranks[i])}} for i,qid in enumerate(qids)]
    upload.mkdir(parents=True,exist_ok=True)
    with submission.open("w",encoding="utf-8",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=["question_id","top_1","top_2","top_3","top_4","top_5"]);w.writeheader();w.writerows(pred_rows)
    # Fold-8 truth is accessed only after predictions have been written.
    truthraw=json.loads(Path(r"<WORKSPACE>\NOPE_AICUP\handoff_v2\val_ground_truth_task1.json").read_text(encoding="utf-8"))
    truth={str(k):str(v["player_id"] if isinstance(v,dict) else v) for k,v in truthraw.items()}
    if set(qids)!=set(truth):raise RuntimeError("Fold-8 truth question IDs do not match prediction IDs")
    vals=np.asarray([float(REWARD[next(i for i,c in enumerate(row[f"top_{j}"] for j in range(1,6)) if c==truth[row["question_id"]])]) if truth[row["question_id"]] in [row[f"top_{j}"] for j in range(1,6)] else 0. for row in pred_rows])
    r4path=R4/"fold8_r4_assignment.csv"
    with r4path.open(encoding="utf-8-sig",newline="") as fh:r4rows={r["question_id"]:r for r in csv.DictReader(fh)}
    r4vals=[]
    for row in pred_rows:
        old=r4rows[row["question_id"]];rank=next((i for i in range(1,6) if old[f"top_{i}"]==truth[row["question_id"]]),None)
        r4vals.append(float(REWARD[rank-1]) if rank else 0.)
    r4vals=np.asarray(r4vals);delta=vals-r4vals;rng=np.random.default_rng(8808);boot=delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(axis=1);ci=[float(np.quantile(boot,.025)),float(np.quantile(boot,.975))]
    result={"questions":len(qids),"candidates":len(cids),"query_size_counts":dict(sorted(Counter(int(q["query_size"]) for q in questions).items())),"bundle_score":float(vals.mean()),"bundle_top1":float(np.mean([row["top_1"]==truth[row["question_id"]] for row in pred_rows])),"R4_score":float(r4vals.mean()),"R4_top1":float(np.mean([r4rows[row["question_id"]]["top_1"]==truth[row["question_id"]] for row in pred_rows])),"paired_delta":float(delta.mean()),"paired_player_bootstrap_95ci":ci,"bootstrap_replicates":10000,"seed":8808,"truth_sha256":hashlib.sha256(Path(r"<WORKSPACE>\NOPE_AICUP\handoff_v2\val_ground_truth_task1.json").read_bytes()).hexdigest(),"workers":WORKERS,"fold9_sgf_values_decoded":0,"metadata_seconds":round(time.perf_counter()-tmeta,2),"feature_stats":feature_stats,"runtime_seconds":round(time.perf_counter()-eval_started,2),"submission":str(submission),"submission_rows":len(pred_rows),"submission_bytes":submission.stat().st_size,"submission_sha256":hashlib.sha256(submission.read_bytes()).hexdigest(),"status":"HOLD; not uploaded"}
    json_dump(metrics_path,result);print(json.dumps(result,indent=2),flush=True)


def main():
    ap=argparse.ArgumentParser();sp=ap.add_subparsers(dest="cmd",required=True)
    for cmd,func in (("metadata",metadata),("build",build),("evaluate",evaluate),("fold8-once",score_fold8_once)):
        p=sp.add_parser(cmd);p.add_argument("--training",type=Path,default=TRAIN);p.add_argument("--assignment",type=Path,default=ASSIGN);p.add_argument("--out",type=Path,default=OUT);p.set_defaults(func=func)
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True);args.func(args)


if __name__ == "__main__":
    main()
