"""
final_test_v4.py  -  the ONE AND ONLY evaluation on the gold test set, reported for ALL test resumes and
separately for each source group (Real, Generated).

Why one script run gives "two separate tests": the chosen model predicts every test sentence once, and
the metrics are then computed on the Real test resumes alone and on the Generated test resumes alone.
Nothing is re-trained or re-tuned between the groups, so neither group's result can influence the other.

Like v2's final_test.py, it refuses to run twice (the result file already exists), so the test set cannot
leak back into model selection.

Usage:
  python final_test_v4.py --run_dir runs_v3/<chosen run> --test test.jsonl
Output:
  test_result_v3.json                      overall + per-group P / R / F1 + per-class scores with support
  <run_dir>/test_predictions.jsonl         word-level predictions with source, for confusion matrices
"""
import sys as _sys
# Windows fix: the console uses cp1252 and crashes on characters like "⁄" or "–" in resume text.
if hasattr(_sys.stdout, "reconfigure"): _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import argparse, json, os, sys
# Windows fix: transformers 5.x "hub kernels" crash on Microsoft Store Python (platform.libc_ver
# cannot open python.exe). DistilBERT does not need them, so switch them off before transformers is imported.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
import numpy as np
from collections import Counter
from seqeval.metrics import classification_report, f1_score as seq_f1
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForTokenClassification, DataCollatorForTokenClassification, Trainer

ap = argparse.ArgumentParser()
ap.add_argument("--run_dir", required=True)
ap.add_argument("--test", default="test.jsonl")
ap.add_argument("--result", default="test_result_v4.json")
ap.add_argument("--n_boot", type=int, default=1000, help="bootstrap resamples (of whole resumes) for the 95% CI")
ap.add_argument("--pred_file", default="test_predictions.jsonl",
                help="name of the predictions file inside run_dir (use a new name for a second, separate test set)")
a = ap.parse_args()

if os.path.exists(a.result):
    sys.exit(f"{a.result} already exists: the test set has been used. Do not re-run or pick another model now.")

model_dir = os.path.join(a.run_dir, "best_model")
tok = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForTokenClassification.from_pretrained(model_dir)
label2id, id2label = model.config.label2id, model.config.id2label
ENTITY_TYPES = sorted({l[2:] for l in label2id if l != "O"})

raw = load_dataset("json", data_files={"test": a.test})["test"]
sources = raw["source"] if "source" in raw.column_names else [""] * len(raw)
if not any(sources):
    sys.exit("test.jsonl has no 'source' field. Re-create it with sheets_to_jsonl.py (it adds source) before the one test run.")

def tokenize_and_align(batch):
    enc = tok(batch["tokens"], is_split_into_words=True, truncation=True, max_length=256)
    all_labels = []
    for i, tags in enumerate(batch["ner_tags"]):
        prev, labels = None, []
        for w in enc.word_ids(batch_index=i):
            labels.append(-100 if (w is None or w == prev) else label2id[tags[w]])
            prev = w
        all_labels.append(labels)
    enc["labels"] = all_labels
    return enc

ds = raw.map(tokenize_and_align, batched=True, remove_columns=raw.column_names)
trainer = Trainer(model=model, data_collator=DataCollatorForTokenClassification(tok), processing_class=tok)
pred = trainer.predict(ds)
preds = np.argmax(pred.predictions, axis=-1)
y_pred = [[id2label[p] for p, l in zip(pr, la) if l != -100] for pr, la in zip(preds, pred.label_ids)]
y_true = [[id2label[l] for p, l in zip(pr, la) if l != -100] for pr, la in zip(preds, pred.label_ids)]

def score(idx):
    yt, yp = [y_true[i] for i in idx], [y_pred[i] for i in idx]
    r = classification_report(yt, yp, output_dict=True, zero_division=0)
    m = r["micro avg"]
    per = {t: {k: float(v) for k, v in r.get(t, {"precision": 0, "recall": 0, "f1-score": 0, "support": 0}).items()}
           for t in ENTITY_TYPES}
    present = [per[t]["f1-score"] for t in ENTITY_TYPES if per[t]["support"] > 0]
    # 95% bootstrap CI: resample whole RESUMES with replacement (the unit we split by), recompute micro F1
    by_res = {}
    for i in idx:
        by_res.setdefault(raw[i]["resume_id"] if "resume_id" in raw.column_names else i, []).append(i)
    units, rng, boots = list(by_res), np.random.default_rng(0), []
    for _ in range(a.n_boot if len(units) > 1 else 0):
        pick = [j for u in rng.choice(len(units), len(units)) for j in by_res[units[u]]]
        boots.append(seq_f1([y_true[j] for j in pick], [y_pred[j] for j in pick], zero_division=0))
    ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))] if boots else [None, None]
    return {"sentences": len(idx), "f1_ci95": ci,
            "resumes": len({raw[i]["resume_id"] for i in idx}) if "resume_id" in raw.column_names else None,
            "gold_spans": int(sum(per[t]["support"] for t in ENTITY_TYPES)),
            "precision": float(m["precision"]), "recall": float(m["recall"]), "f1": float(m["f1-score"]),
            "macro_f1": float(np.mean(present)) if present else 0.0, "per_class": per}

groups = sorted(set(sources))
out = {"model": a.run_dir, "overall": score(range(len(y_true)))}
out["by_source"] = {g: score([i for i, s in enumerate(sources) if s == g]) for g in groups}
json.dump(out, open(a.result, "w"), indent=2)

with open(os.path.join(a.run_dir, a.pred_file), "w") as f:
    for toks, g, p, s, rid in zip(raw["tokens"], y_true, y_pred, sources,
                                  raw["resume_id"] if "resume_id" in raw.column_names else [""] * len(raw)):
        f.write(json.dumps({"tokens": toks[:len(g)], "gold": g, "pred": p, "source": s, "resume_id": rid}) + "\n")

# Readable table: one row per group, then per-class F1 with support (n) per group
print(f"\nFINAL TEST ({a.run_dir})")
print(f"{'group':<12}{'resumes':>8}{'sents':>7}{'spans':>7}{'P':>7}{'R':>7}{'F1':>7}{'   F1 95% CI':>16}{'macroF1':>9}")
for name, r in [("ALL", out["overall"])] + list(out["by_source"].items()):
    lo, hi = r["f1_ci95"]
    ci = f"[{lo:.3f}, {hi:.3f}]" if lo is not None else "n/a"
    print(f"{name:<12}{str(r['resumes']):>8}{r['sentences']:>7}{r['gold_spans']:>7}"
          f"{r['precision']:>7.3f}{r['recall']:>7.3f}{r['f1']:>7.3f}{ci:>16}{r['macro_f1']:>9.3f}")
print("CI = 95% bootstrap interval over test resumes: two models whose intervals overlap a lot are not clearly different.")
print("\nPer-class F1 (n = gold spans):")
print(f"{'class':<14}" + "".join(f"{g:>18}" for g in ["ALL"] + groups))
for t in ENTITY_TYPES:
    cells = [out["overall"]["per_class"][t]] + [out["by_source"][g]["per_class"][t] for g in groups]
    print(f"{t:<14}" + "".join(f"{c['f1-score']:>10.3f} (n={int(c['support']):>3})" for c in cells))
print(f"\nSaved {a.result} and {a.run_dir}/{a.pred_file}")
