"""Pack Fold 7 and official test games into tar archives for the 3060 extraction.

Fold 7 games come from dispatch/_shared_t2_fold7_questions.json (Fold 7 questions only).
Test games come from the official public and private CSVs.

Game ids inside that Fold 7 file are NOT unique (the same game_id carries different SGF text in
different questions), so every game is keyed by the sha256 of its SGF text: file id "h<16 hex>".
Identical SGF text is extracted once. Question -> (file id, colour) maps keep every slot.
Writes archives plus maps under members/3rskine/data/T-final-katarank/eval/.
"""
import csv
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

csv.field_size_limit(10**9)
NOPE = Path(r"<WORKSPACE>\NOPE_AICUP")
REPO = Path(r"<WORKSPACE>\AICUP-2026-Go")
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)


def fid(text):
    return "h" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def write_tar(path, items):
    with tarfile.open(path, "w") as tf:
        for name, text in items:
            data = text.encode("utf-8")
            info = tarfile.TarInfo(name=f"{name}.sgf")
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))


truth = json.loads((REPO / "shared" / "splits" / "t2_fold7_truth.json").read_text(encoding="utf-8"))
qs = json.loads((NOPE / "dispatch" / "_shared_t2_fold7_questions.json").read_text(encoding="utf-8"))
assert len(qs) == len(truth) == 1148, (len(qs), len(truth))
contents = {}
f7_map = {}
slots = 0
for q in qs:
    qid = q["question_id"]
    assert qid in truth
    refs = []
    for g in q["games"]:
        h = fid(g["sgf_content"])
        contents[h] = g["sgf_content"]
        refs.append({"file_id": h, "color": g["color"]})
        slots += 1
    f7_map[qid] = {"target_color": q["target_color"], "games": refs,
                   "player_id": truth[qid]["player_id"], "rank": truth[qid]["rank"]}
write_tar(OUT / "fold7_games.tar", sorted(contents.items()))
(OUT / "fold7_questions.json").write_text(json.dumps(f7_map, ensure_ascii=False), encoding="utf-8")
print("fold7 questions", len(f7_map), "slots", slots, "unique sgf", len(contents))

test_contents = {}
test_map = {}
for split in ("public", "private"):
    path = NOPE / "data" / "official_tests" / "task2" / f"rank_prediction_test_{split}.csv"
    with open(path, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            qid = row["question_id"]
            n = int(row["num_games"])
            refs = []
            for k in range(1, n + 1):
                h = fid(row[f"sgf_{k}"])
                test_contents[h] = row[f"sgf_{k}"]
                refs.append({"file_id": h, "color": row[f"color_{k}"]})
            test_map[qid] = {"split": split, "games": refs}
write_tar(OUT / "test_games.tar", sorted(test_contents.items()))
(OUT / "test_questions.json").write_text(json.dumps(test_map, ensure_ascii=False), encoding="utf-8")
print("test questions", len(test_map), "unique sgf", len(test_contents))
