"""
confusion_matrix.py  -  confusion matrices for one finished run (validation by default).

Makes TWO matrices, because they answer different questions:
  1. TOKEN level (BIO tags):  for every word, gold tag (row) vs predicted tag (column).
     Shows boundary mistakes, e.g. I-METRIC predicted as O = the model cut "50+ students" short.
  2. ENTITY level (span types): each gold span matched to the predicted span that overlaps it.
     Rows = gold type, columns = predicted type, plus a "none" row/column:
       gold X -> pred none  = missed span (false negative)
       gold none -> pred X  = invented span (false positive)
     This matches how entity F1 (seqeval) counts, so it explains the F1 number in the report.

Each matrix is saved twice: raw counts, and row-normalised (each row sums to 1 = "of all gold X,
what share went where"). Use the normalised one to compare classes of very different sizes, and
always quote the counts next to it (a 100 % on 3 spans is not evidence).

Usage:
  python confusion_matrix.py runs_v3/core_gold_lr3e-5_bs16_s42                # validation
  python confusion_matrix.py runs_v3/core_gold_lr3e-5_bs16_s42 --split test   # only AFTER final_test_v3.py
  python confusion_matrix.py runs_v3/<chosen> --split test --source Real       # one source group only
Output (inside the run folder): cm_<split>[_<source>]_token.png, ..._entity.png, ..._*.csv
"""
import sys as _sys
# Windows fix: the console uses cp1252 and crashes on characters like "⁄" or "–" in resume text.
if hasattr(_sys.stdout, "reconfigure"): _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import argparse, json, os
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("run_dir")
ap.add_argument("--split", default="val", choices=["val", "test"])
ap.add_argument("--source", default=None, help="Real or Generated: only sentences from that group")
ap.add_argument("--pred_file", default=None, help="predictions file inside run_dir (default: <split>_predictions.jsonl)")
a = ap.parse_args()

path = os.path.join(a.run_dir, a.pred_file or f"{a.split}_predictions.jsonl")
if not os.path.exists(path):
    raise SystemExit(f"{path} not found. val: produced by train_ner_v3.py. test: produced by final_test.py (run it once first).")
rows = [json.loads(l) for l in open(path, encoding="utf-8")]
if a.source:
    rows = [r for r in rows if r.get("source") == a.source]
    if not rows:
        raise SystemExit(f"no {a.split} sentences with source={a.source} (is 'source' in the predictions file?)")
run = os.path.basename(a.run_dir.rstrip("/"))
tag = a.split + (f"_{a.source}" if a.source else "")

# ---- 1. Token-level BIO matrix ------------------------------------------------------------
gold = [t for r in rows for t in r["gold"]]
pred = [t for r in rows for t in r["pred"]]
try:                       # same axes for every run (empty rows stay visible)
    from labels import get_entity_types
    types = get_entity_types(json.load(open(os.path.join(a.run_dir, "summary.json"))).get("labelset"))
except Exception:
    types = sorted({t[2:] for t in gold + pred if t != "O"})
tags = ["O"] + [f"{p}-{t}" for t in types for p in ("B", "I")]
tok = pd.crosstab(pd.Series(gold, name="gold"), pd.Series(pred, name="pred")).reindex(index=tags, columns=tags, fill_value=0)

# ---- 2. Entity-level type matrix (same span logic as analyze_errors.py) --------------------
def spans(tags):
    out, start, typ = [], None, None
    for i, t in enumerate(tags + ["O"]):
        if start is not None and (t == "O" or t.startswith("B-") or t[2:] != typ):
            out.append((start, i, typ)); start = None
        if t.startswith("B-") or (t.startswith("I-") and start is None):
            start, typ = i, t[2:]
    return out

ent_labels = types + ["none"]
ent = pd.DataFrame(0, index=ent_labels, columns=ent_labels)
exact = 0
for r in rows:
    g, p = spans(r["gold"]), spans(r["pred"])
    used = set()
    for gs in g:
        ov = [ps for ps in p if ps[0] < gs[1] and gs[0] < ps[1]]
        if not ov:
            ent.loc[gs[2], "none"] += 1; continue
        best = next((ps for ps in ov if ps == gs), None) or next((ps for ps in ov if ps[2] == gs[2]), ov[0])
        exact += best == gs
        ent.loc[gs[2], best[2]] += 1; used.update(ov)
    for ps in p:
        if ps not in used:
            ent.loc["none", ps[2]] += 1
ent.index.name, ent.columns.name = "gold", "pred"

# ---- 3. Save CSVs + plots -----------------------------------------------------------------
def norm(df):
    return df.div(df.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)

def plot(df, title, fname):
    n = norm(df)
    fig, ax = plt.subplots(figsize=(1.0 * len(df) + 3, 0.8 * len(df) + 2.5))
    im = ax.imshow(n.values, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(df.columns)), df.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(df.index)), [f"{i} (n={int(df.loc[i].sum())})" for i in df.index])
    for i in range(len(df)):
        for j in range(len(df.columns)):
            c = int(df.iat[i, j])
            if c:
                ax.text(j, i, f"{c}\n{n.iat[i, j]:.0%}", ha="center", va="center", fontsize=7,
                        color="white" if n.iat[i, j] > 0.6 else "black")
    ax.set(xlabel="predicted", ylabel="gold (n = gold count)", title=title)
    fig.colorbar(im, ax=ax, fraction=0.04, label="share of gold row")
    fig.tight_layout(); fig.savefig(os.path.join(a.run_dir, fname), dpi=150); plt.close(fig)

for name, df in [("token", tok), ("entity", ent)]:
    df.to_csv(os.path.join(a.run_dir, f"cm_{tag}_{name}.csv"))
    norm(df).round(3).to_csv(os.path.join(a.run_dir, f"cm_{tag}_{name}_rownorm.csv"))
plot(tok, f"{run}: token-level BIO confusion ({tag})", f"cm_{tag}_token.png")
plot(ent, f"{run}: entity-type confusion ({tag})\nnone = missed (column) / invented (row)", f"cm_{tag}_entity.png")

pd.set_option("display.width", 200)
print(f"Entity-level confusion ({tag}, counts):\n{ent}\n")
n_gold = int(ent.drop(index='none').values.sum())
print(f"{n_gold} gold spans, {exact} predicted exactly (same type + same boundaries). Diagonal = right type, "
      f"maybe wrong boundaries; see analyze_errors.py for examples.")
print("Saved:", ", ".join(f"cm_{tag}_{x}" for x in ["token.png", "entity.png", "token.csv", "entity.csv"]))
