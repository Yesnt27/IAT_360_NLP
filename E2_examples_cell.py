# E2. Correct and incorrect TEST examples for the report (reads the saved test predictions; changes nothing).
# Shows each sentence twice: the gold labels (what we labelled) and the model's labels, with spans in [brackets].
import json, random
EXP = "combined"                                   # "real" | "generated" | "combined"
RUN = open(f"runs_v4/{EXP}/chosen.txt").read().strip()
rows = [json.loads(l) for l in open(f"{RUN}/test_predictions.jsonl", encoding="utf-8")]

def spans(tags):
    out, cur = [], None
    for i, t in enumerate(tags + ["O"]):
        if cur and (t == "O" or t.startswith("B-") or t[2:] != cur[0]):
            out.append((cur[0], cur[1], i)); cur = None
        if t != "O" and (t.startswith("B-") or cur is None):
            cur = (t[2:], i)
    return set(out)

def show(tokens, sp):
    starts = {s: (t, e) for t, s, e in sp}; out, i = [], 0
    while i < len(tokens):
        if i in starts:
            t, e = starts[i]; out.append(f"[{' '.join(tokens[i:e])}]{t}"); i = e
        else:
            out.append(tokens[i]); i += 1
    return " ".join(out)

def problems(g, p):
    msgs = []
    for t, s, e in sorted(g - p):
        over = [x for x in p if x[1] < e and s < x[2]]
        if not over: msgs.append(("missed", f"MISSED {t}"))
        elif any(x[0] == t for x in over): msgs.append(("boundary", f"BOUNDARY {t} (right tag, wrong length)"))
        else: msgs.append(("wrong_type", f"WRONG TAG: {t} -> {over[0][0]}"))
    for t, s, e in sorted(p - g):
        if not any(x[1] < e and s < x[2] for x in g): msgs.append(("invented", f"INVENTED {t} (labellers left it O)"))
    return msgs

buckets = {"correct": [], "missed": [], "invented": [], "boundary": [], "wrong_type": []}
for r in rows:
    g, p = spans(r["gold"]), spans(r["pred"])
    if not g and not p: continue
    probs = problems(g, p)
    if not probs and len(g) >= 3: buckets["correct"].append((r, g, p, probs))
    for kind in {k for k, _ in probs}: buckets[kind].append((r, g, p, probs))

random.seed(0)
for kind, n in [("correct", 4), ("missed", 3), ("invented", 3), ("boundary", 3), ("wrong_type", 2)]:
    items = buckets[kind]
    print(f"\n==================== {kind.upper()}  ({len(items)} test sentences)  model: {RUN}")
    for r, g, p, probs in random.sample(items, min(n, len(items))):
        print(f"\n  source: {r['source']}   resume: {r['resume_id']}")
        print("  labelled :", show(r["tokens"], g))
        print("  model    :", show(r["tokens"], p))
        if probs: print("  problem  :", "; ".join(m for _, m in probs))
