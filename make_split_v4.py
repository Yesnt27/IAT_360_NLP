"""
make_split_v4.py  -  ONE frozen split of the combined "All Dataset" sheet for all three experiments.

Input : the "All Dataset" sheet exported as CSV (File > Download > CSV), columns
        sentence_id, word_id, word, tag, resume, source
        source values: Resume_BIO_Labelling (-> Real), Generated_Resumes_BIO_Labelling (-> Generated),
                       UPDATED val_to_fix (-> Kaggle)

Split rule (Kenny, Dec 9), measured in LINES (sentences) of the whole combined dataset:
  test  = 10% of all lines, ONLY our own data:  ~5% from Real resumes + ~5% from Generated resumes
  val   = 10% of each source (Real, Generated, Kaggle)
  train = everything else (~80% of all lines)
Kaggle never goes to test (test is our own data only). Its 150 lines are split 90 / 10 train / val.
Documents longer than 1.5x their source's median length always go to train (so no single long CV fills the test).

Real and Generated are split by WHOLE resume (a resume's lines all land in one split), so the test score
measures resumes the model has never seen. The Kaggle lines have no resume id, so each line is its own unit.

Frozen: split_ids.json is written the first time and re-used on every later run (a re-run gives the same files).
Delete it only if you deliberately want a new split, and say so in the report.

Outputs (in --out, default data_v4/):
  split_ids.json
  test.csv                                    same test set for every experiment
  train_combined.csv  val_combined.csv        Real + Generated + Kaggle
  train_real.csv      val_real.csv            Real only
  train_generated.csv val_generated.csv       Generated only
  columns: sent, token, tag, resume_id, source   (the format sheets_to_jsonl.py reads)

Usage:  python make_split_v4.py all_dataset.csv [--out data_v4] [--seed 42] [--labelset full]
"""
import sys as _sys
if hasattr(_sys.stdout, "reconfigure"): _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import argparse, csv, json, os, random
from collections import Counter, defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("path")
ap.add_argument("--out", default="data_v4")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--labelset", default="full", choices=["core", "full"])
ap.add_argument("--test_share", type=float, default=0.05, help="share of ALL lines taken from Real and from Generated each")
ap.add_argument("--val_share", type=float, default=0.10, help="share of EACH source's lines used for validation")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

SOURCE_NAME = {"resume_bio_labelling": "Real", "generated_resumes_bio_labelling": "Generated",
               "updated val_to_fix": "Kaggle", "val_to_fix": "Kaggle"}
TYPES = ["WEAK_PHRASE", "STRONG_VERB", "FILLER", "BUZZWORD", "METRIC"] + (["SKILL"] if a.labelset == "full" else [])
VALID = {"O"} | {f"{p}-{t}" for t in TYPES for p in "BI"}

# ---- read + clean ------------------------------------------------------------------------
rows = list(csv.reader(open(a.path, encoding="utf-8-sig")))
head = [h.strip().lower() for h in rows[0]]
need = ["sentence_id", "word", "tag", "resume", "source"]
if any(k not in head for k in need):
    sys_exit = f"expected columns {need}; found {head}"; raise SystemExit(sys_exit)
col = {k: head.index(k) for k in need}

sents, order, stats = defaultdict(list), [], Counter()
unit_of, source_of = {}, {}
for r in rows[1:]:
    if not any(c.strip() for c in r):
        continue
    src_raw = r[col["source"]].strip()
    src = SOURCE_NAME.get(src_raw.lower())
    if src is None:
        raise SystemExit(f"unknown source {src_raw!r}: add it to SOURCE_NAME")
    w = r[col["word"]].strip()
    if not w:
        stats["empty words dropped"] += 1; continue
    t = (r[col["tag"]].strip() or "O").upper().replace("B_", "B-").replace("I_", "I-")
    if t[2:] == "SKILL" and "SKILL" not in TYPES:
        t = "O"; stats["SKILL -> O"] += 1
    if t not in VALID:
        stats[f"unknown tag {t!r} -> O"] += 1; t = "O"
    sid = int(float(r[col["sentence_id"]]))
    # unit = what is kept together in one split: a whole resume, or (Kaggle) a single line
    unit = f"kaggle_{sid:04d}" if src == "Kaggle" else r[col["resume"]].strip()
    key = (src, unit, sid)
    if key not in sents:
        order.append(key); unit_of[key] = unit; source_of[unit] = src
    sents[key].append([w, t])

for key in order:  # BIO repair: an I- that does not continue the same type becomes B-
    toks = sents[key]
    for i, (w, t) in enumerate(toks):
        if t.startswith("I-") and (i == 0 or toks[i - 1][1][2:] != t[2:]):
            toks[i][1] = "B-" + t[2:]; stats["orphan I- -> B-"] += 1

lines_of = Counter(unit_of[k] for k in order)              # lines per unit
total = len(order)

# ---- frozen split ----------------------------------------------------------------------
split_path = os.path.join(a.out, "split_ids.json")
if os.path.exists(split_path):
    split = json.load(open(split_path))
    print(f"re-using frozen split {split_path}")
else:
    split = {}
    for src in ["Real", "Generated", "Kaggle"]:
        units = sorted(u for u in lines_of if source_of[u] == src)
        random.Random(f"{a.seed}-{src}").shuffle(units)
        # Very long documents (> 1.5x the median length of their source, e.g. a 105-line academic CV) always go
        # to train. Otherwise one CV could fill most of the 5% test budget and the test would have only 2-3
        # resumes; this rule is fixed before any model is trained on this split.
        med = sorted(lines_of[u] for u in units)[len(units) // 2]
        units = [u for u in units if lines_of[u] <= 1.5 * med] + [u for u in units if lines_of[u] > 1.5 * med]
        src_lines = sum(lines_of[u] for u in units)
        targets = [("test", 0 if src == "Kaggle" else a.test_share * total),
                   ("val", a.val_share * src_lines)]
        i = 0
        for name, target in targets:
            got = 0
            # take whole units until the next one would overshoot more than stopping short
            while (i < len(units) and target > 0 and lines_of[units[i]] <= 1.5 * med
                   and abs(got + lines_of[units[i]] - target) <= abs(got - target)):
                split[units[i]] = name; got += lines_of[units[i]]; i += 1
        for u in units[i:]:
            split[u] = "train"
    json.dump(split, open(split_path, "w"), indent=1, sort_keys=True)
    print(f"wrote NEW frozen split {split_path}")

new_units = [u for u in lines_of if u not in split]
if new_units:
    raise SystemExit(f"{len(new_units)} units are not in the frozen split (e.g. {new_units[:3]}). "
                     "The data changed after the split was frozen: put them in train by hand or start a new split.")

# ---- write the files ----------------------------------------------------------------------
FILES = {"test.csv": ("test", {"Real", "Generated"}),
         "train_combined.csv": ("train", {"Real", "Generated", "Kaggle"}),
         "val_combined.csv": ("val", {"Real", "Generated", "Kaggle"}),
         "train_real.csv": ("train", {"Real"}), "val_real.csv": ("val", {"Real"}),
         "train_generated.csv": ("train", {"Generated"}), "val_generated.csv": ("val", {"Generated"})}
for fname, (part, srcs) in FILES.items():
    with open(os.path.join(a.out, fname), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["sent", "token", "tag", "resume_id", "source"])
        for key in order:
            src, unit, sid = key
            if split[unit] == part and src in srcs:
                for tok, tag in sents[key]:
                    w.writerow([f"{src}|{unit}|{sid:04d}", tok, tag, unit, src])

# ---- report -------------------------------------------------------------------------------
print("clean-up:", dict(stats) or "nothing to fix")
print(f"\nall data: {total} lines")
print(f"{'source':<10}{'part':<7}{'units':>6}{'lines':>7}{'% of source':>13}{'% of all':>10}   spans")
for src in ["Real", "Generated", "Kaggle"]:
    src_lines = sum(n for u, n in lines_of.items() if source_of[u] == src)
    for part in ["train", "val", "test"]:
        us = [u for u in lines_of if source_of[u] == src and split[u] == part]
        n = sum(lines_of[u] for u in us)
        sp = Counter(t[2:] for k in order if k[0] == src and split[k[1]] == part for _, t in sents[k] if t.startswith("B-"))
        print(f"{src:<10}{part:<7}{len(us):>6}{n:>7}{100 * n / max(1, src_lines):>12.1f}%{100 * n / total:>9.1f}%   "
              + " ".join(f"{t[:6]}={sp.get(t, 0)}" for t in TYPES))
for part in ["train", "val", "test"]:
    n = sum(lines_of[u] for u in lines_of if split[u] == part)
    print(f"{'ALL':<10}{part:<7}{'':>6}{n:>7}{'':>13}{100 * n / total:>9.1f}%")
print("\ntest resumes:", ", ".join(sorted(u for u in lines_of if split[u] == "test")))
