"""
analyze_errors.py  -  concrete failure analysis for one model, or what changed between two models.

Every gold and predicted entity span is put in exactly one bucket:
  correct        same type, same start and end
  wrong_type     overlaps a gold span but with another type   (e.g. gold JOB_TITLE -> pred ORG)
  boundary       same type, overlaps, but start/end differ    (e.g. "Senior [Data Analyst]")
  missed         gold span with no overlapping prediction     (false negative)
  spurious       predicted span with no overlapping gold span (false positive)

Outputs a type-confusion table (gold type x predicted type, 'none' = missed/spurious) and
example sentences per bucket, so the report can say EXACTLY what was confused with what.

Usage:
  python analyze_errors.py runs/lr3e-5_bs16_s42                      # one model
  python analyze_errors.py runs/lr3e-5_bs16_s42 runs/lr5e-5_bs16_s42 # B vs A: fixed / newly broken
"""
import sys as _sys
# Windows fix: the console uses cp1252 and crashes on characters like "⁄" or "–" in resume text.
if hasattr(_sys.stdout, "reconfigure"): _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import json, os, sys, random
from collections import Counter, defaultdict

def spans(tags):
    out, start, typ = [], None, None
    for i, t in enumerate(tags + ["O"]):
        if start is not None and (t == "O" or t.startswith("B-") or t[2:] != typ):
            out.append((start, i, typ)); start = None
        if t.startswith("B-") or (t.startswith("I-") and start is None):
            start, typ = i, t[2:]
    return out

def classify(gold, pred):
    """Return list of (bucket, gold_span, pred_span)."""
    res, used = [], set()
    for g in gold:
        ov = [p for p in pred if p[0] < g[1] and g[0] < p[1]]
        exact = [p for p in ov if p == g]
        if exact:
            res.append(("correct", g, exact[0])); used.add(exact[0])
        elif not ov:
            res.append(("missed", g, None))
        else:
            same = [p for p in ov if p[2] == g[2]]
            p = (same or ov)[0]; used.update(ov)
            res.append(("boundary" if same else "wrong_type", g, p))
    for p in pred:
        if p not in used and not any(p[0] < g[1] and g[0] < p[1] for g in gold):
            res.append(("spurious", None, p))
    return res

def load(run_dir, split="val"):
    rows = [json.loads(l) for l in open(os.path.join(run_dir, f"{split}_predictions.jsonl"))]
    out = []
    for i, r in enumerate(rows):
        for b, g, p in classify(spans(r["gold"]), spans(r["pred"])):
            out.append({"sent": i, "bucket": b, "gold": g, "pred": p})
    return rows, out

def show(rows, e, toks_hi=True):
    t = rows[e["sent"]]["tokens"]
    g, p = e["gold"], e["pred"]
    gs = f"gold {g[2]}='{' '.join(t[g[0]:g[1]])}'" if g else "gold: none"
    ps = f"pred {p[2]}='{' '.join(t[p[0]:p[1]])}'" if p else "pred: none"
    return f"  [{e['bucket']}] {gs} | {ps}\n      sentence: {' '.join(t)}"

def report(run_dir, n_examples=4, seed=0):
    rows, errs = load(run_dir)
    b = Counter(e["bucket"] for e in errs)
    print(f"\n=== {run_dir} ===\nBuckets: {dict(b)}")
    conf = Counter((e["gold"][2] if e["gold"] else "none", e["pred"][2] if e["pred"] else "none")
                   for e in errs if e["bucket"] != "correct")
    types = sorted({k for pair in conf for k in pair} - {"none"}) + ["none"]
    print("\nError confusion (rows = gold type, cols = predicted type, none = missed / spurious):")
    print("gold\\pred".ljust(12) + "".join(c[:10].rjust(11) for c in types))
    for r in types:
        print(r[:11].ljust(12) + "".join(str(conf.get((r, c), "")).rjust(11) for c in types))
    print("\nMost common errors (gold -> pred):")
    for (g, p), n in conf.most_common(6):
        print(f"  {g} -> {p}: {n}")
    random.seed(seed)
    for bucket in ["wrong_type", "boundary", "missed", "spurious"]:
        ex = [e for e in errs if e["bucket"] == bucket]
        if ex:
            print(f"\nExamples: {bucket} ({len(ex)} total)")
            for e in random.sample(ex, min(n_examples, len(ex))):
                print(show(rows, e))
    return rows, errs

def diff(run_a, run_b, n=5):
    rows, ea = load(run_a); _, eb = load(run_b)
    key = lambda e: (e["sent"], e["gold"])
    a_ok = {key(e) for e in ea if e["bucket"] == "correct"}
    b_ok = {key(e) for e in eb if e["bucket"] == "correct"}
    gold_a = {key(e): e for e in ea if e["gold"]}
    gold_b = {key(e): e for e in eb if e["gold"]}
    fixed = [gold_b[k] for k in b_ok - a_ok]
    broken = [gold_b[k] for k in a_ok - b_ok if k in gold_b]
    print(f"\n=== {run_b} vs {run_a} ===")
    print(f"Fixed by B (A wrong, B right): {len(fixed)}   |   Newly broken in B (A right, B wrong): {len(broken)}")
    print("By type, fixed:", dict(Counter(e['gold'][2] for e in fixed)), " broken:", dict(Counter(e['gold'][2] for e in broken)))
    for title, lst in [("Fixed by B", fixed), ("Broken in B", broken)]:
        for e in lst[:n]:
            print(f"  {title}: " + show(rows, e).strip())

if __name__ == "__main__":
    if len(sys.argv) == 2:
        report(sys.argv[1])
    elif len(sys.argv) == 3:
        report(sys.argv[1]); report(sys.argv[2]); diff(sys.argv[1], sys.argv[2])
    else:
        sys.exit(__doc__)
