"""
sheets_to_jsonl.py  -  Step 2c: turn the hand-corrected sheets back into training files, with checks.

Replaces notebook cells 6, 7, 15 and 16 of the v2 notebook (they did the same job 3 times, and cell 7
re-read the CSV WITHOUT keep_default_na=False, so tokens like "NA" / "null" became NaN and needed the
cell-15 patch). Here it is done once, correctly:
  * keep_default_na=False so "NA", "N/A", "null" stay text;
  * every tag must be in the v3 label set (labels.py) -> an old tag such as B-JOB_TITLE is reported
    with its sheet row, instead of crashing training later;
  * I- must follow B-/I- of the same type (BIO rule);
  * rows are grouped by the sent column IN SHEET ORDER (groupby(sort=False)), so token order is kept;
  * resume_id and source (Real / Generated) are kept on every sentence, so the final test can report
    real and generated resumes separately. If the sheet has no source column, it is looked up from
    bullets.jsonl by resume_id. Every line always has both keys (empty if unknown), so train / val / test
    files have the same columns.

Usage:  python sheets_to_jsonl.py val_fixed.csv val.jsonl  [--labelset core|full]
"""
import sys as _sys
# Windows fix: the console uses cp1252 and crashes on characters like "⁄" or "–" in resume text.
if hasattr(_sys.stdout, "reconfigure"): _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import argparse, json
import pandas as pd
from labels import check_bio

ap = argparse.ArgumentParser()
ap.add_argument("csv"); ap.add_argument("out")
ap.add_argument("--labelset", default="core", choices=["core", "full"])
ap.add_argument("--bullets", default="bullets.jsonl", help="used to look up source by resume_id")
a = ap.parse_args()
import os
src_of = {}
if os.path.exists(a.bullets):
    for line in open(a.bullets, encoding="utf-8"):
        r = json.loads(line); src_of[r["resume_id"]] = r["source"]

df = pd.read_csv(a.csv, keep_default_na=False, dtype=str)
df["tag"] = df["tag"].str.strip().str.upper().replace({"": "O"})
df["tag"] = df["tag"].str.replace(r"^([BI])_", r"\1-", regex=True)       # B_METRIC -> B-METRIC typo fix
bad, n = 0, 0
with open(a.out, "w", encoding="utf-8") as f:
    for sent, g in df.groupby("sent", sort=False):
        g = g[g["token"].str.strip() != ""]
        toks, tags = g["token"].tolist(), g["tag"].tolist()
        if not toks:
            continue
        probs = check_bio(toks, tags, a.labelset)
        if probs:
            bad += 1
            print(f"sentence {sent} (sheet rows {g.index.min() + 2}-{g.index.max() + 2}): {probs[:3]}")
        rid = g["resume_id"].iloc[0] if "resume_id" in g else ""
        src = g["source"].iloc[0] if "source" in g and g["source"].iloc[0] else src_of.get(rid, "")
        f.write(json.dumps({"tokens": toks, "ner_tags": tags, "resume_id": rid, "source": src},
                           ensure_ascii=False) + "\n"); n += 1
print(f"wrote {n} sentences to {a.out}; {bad} with problems" + (" -> fix them in the sheet and re-export" if bad else ""))
if "source" not in df and not src_of:
    print("note: no source column and no bullets.jsonl -> source left empty (per-group test needs it)")
