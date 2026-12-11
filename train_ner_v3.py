"""
train_ner_v3.py  -  one TUNING run for the resume NER model (validation set only).

v3 = train_ner_v2.py with ONE change: the label set comes from labels.py (--labelset core|full)
instead of being typed into this file. Everything else (early stopping on val F1, loss curves,
test never loaded, per-class support) is unchanged, so v2 and v3 runs are comparable in method.
Runs go to runs_v3/ by default so compare_runs.py never mixes old-label and new-label runs.

What changed from train_ner.py, and why (instructor feedback):
  1. Epochs are NOT a hyperparameter any more. We set a generous ceiling (--max_epochs) and let
     EarlyStoppingCallback stop when validation F1 has not improved for --patience epochs.
     The checkpoint with the best validation F1 is restored (load_best_model_at_end).
  2. Train loss AND validation loss are logged every epoch, saved to history.csv and plotted
     (loss_curves.png), so every claim about under/overfitting can point to a curve.
  3. The TEST set is never loaded here. Tuning uses validation only. Test is evaluated once,
     at the very end, with final_test.py on the single selected model.
  4. Primary metric = entity-level micro F1 (seqeval), plus per-class P/R/F1 AND support
     (how many gold entities of that class exist), so tiny classes are not over-interpreted.
  5. Word-level validation predictions are saved (val_predictions.jsonl) for failure analysis
     with analyze_errors.py, so each model gets its own concrete failure examples.

Usage (Colab local runtime or terminal):
  python train_ner_v3.py --run_name core_lr3e-5_bs16_s42 --labelset core --lr 3e-5 --bs 16
  python train_ner_v3.py --run_name core_lr3e-5_bs16_s13 --labelset core --lr 3e-5 --bs 16 --seed 13
"""
import sys as _sys
# Windows fix: the console uses cp1252 and crashes on characters like "⁄" or "–" in resume text.
if hasattr(_sys.stdout, "reconfigure"): _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import argparse, csv, json, os
# Windows fix: transformers 5.x "hub kernels" crash on Microsoft Store Python (platform.libc_ver
# cannot open python.exe). DistilBERT does not need them, so switch them off before transformers is imported.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
import numpy as np
from seqeval.metrics import classification_report
from datasets import load_dataset
from transformers import (AutoTokenizer, AutoModelForTokenClassification, DataCollatorForTokenClassification,
                          TrainingArguments, Trainer, EarlyStoppingCallback, set_seed)

# ---- 0. Command-line hyperparameters (no epochs: early stopping decides) ------------------
ap = argparse.ArgumentParser()
ap.add_argument("--run_name", required=True)
ap.add_argument("--lr", type=float, default=3e-5)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--wd", type=float, default=0.01)          # weight decay
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--max_epochs", type=int, default=20)      # a ceiling, not a tuned value
ap.add_argument("--patience", type=int, default=3)         # epochs without val-F1 gain before stopping
ap.add_argument("--warmup_ratio", type=float, default=0.1) # converted to steps below
ap.add_argument("--train", default="train.jsonl")
ap.add_argument("--val", default="val.jsonl")
ap.add_argument("--model", default="distilbert-base-cased")
ap.add_argument("--out_root", default="runs_v3")
ap.add_argument("--labelset", default="core", choices=["core", "full"])  # full = core + SKILL
a = ap.parse_args()
set_seed(a.seed)
OUT = os.path.join(a.out_root, a.run_name)
os.makedirs(OUT, exist_ok=True)

# ---- 1. Labels ----------------------------------------------------------------------------
from labels import get_labels, check_bio
ENTITY_TYPES, LABELS, label2id, id2label = get_labels(a.labelset)
tok = AutoTokenizer.from_pretrained(a.model)

# ---- 2. Data: train + validation ONLY (test is not loaded during tuning) -------------------
raw = load_dataset("json", data_files={"train": a.train, "validation": a.val})
# Fail early, with a readable message, if a file still contains an old-label tag (e.g. B-JOB_TITLE)
# or a broken BIO sequence, instead of a KeyError deep inside .map().
for split in ("train", "validation"):
    for n, (toks, tags) in enumerate(zip(raw[split]["tokens"], raw[split]["ner_tags"])):
        probs = check_bio(toks, tags, a.labelset)
        if probs:
            raise SystemExit(f"{split} line {n}: {probs[:3]}  -> fix the sheet or re-run the prelabel step")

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

ds = raw.map(tokenize_and_align, batched=True, remove_columns=raw["train"].column_names)

model = AutoModelForTokenClassification.from_pretrained(
    a.model, num_labels=len(LABELS), id2label=id2label, label2id=label2id)

# ---- 3. Metrics: entity-level (seqeval) micro F1 is the primary metric --------------------

def to_tags(preds, labels):
    y_pred = [[id2label[p] for p, l in zip(pr, la) if l != -100] for pr, la in zip(preds, labels)]
    y_true = [[id2label[l] for p, l in zip(pr, la) if l != -100] for pr, la in zip(preds, labels)]
    return y_pred, y_true

def compute_metrics(p):
    logits, labels = p
    y_pred, y_true = to_tags(np.argmax(logits, axis=-1), labels)
    # same numbers as evaluate.load("seqeval"), without needing to download the metric script
    r = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    m = r["micro avg"]
    out = {"precision": m["precision"], "recall": m["recall"], "f1": m["f1-score"]}
    f1s = []
    for t in ENTITY_TYPES:
        d = r.get(t, {"precision": 0.0, "recall": 0.0, "f1-score": 0.0, "support": 0})
        out[f"f1_{t}"], out[f"p_{t}"], out[f"r_{t}"], out[f"n_{t}"] = d["f1-score"], d["precision"], d["recall"], int(d["support"])
        if d["support"] > 0:
            f1s.append(d["f1-score"])
    out["macro_f1"] = float(np.mean(f1s)) if f1s else 0.0   # secondary: treats rare classes equally
    return out

# ---- 4. Training arguments ----------------------------------------------------------------
steps_per_epoch = int(np.ceil(len(ds["train"]) / a.bs))
args = TrainingArguments(
    output_dir=os.path.join(OUT, "ckpt"),
    learning_rate=a.lr,
    per_device_train_batch_size=a.bs,
    per_device_eval_batch_size=64,
    num_train_epochs=a.max_epochs,          # ceiling only
    weight_decay=a.wd,
    warmup_steps=int(a.warmup_ratio * steps_per_epoch * a.max_epochs),
    eval_strategy="epoch",                  # validation loss + F1 every epoch
    logging_strategy="epoch",               # mean TRAIN loss every epoch -> loss curve
    save_strategy="epoch",                  # must match eval_strategy for best-model restore
    save_total_limit=2,                     # keeps best + latest, saves disk space
    save_only_model=True,                   # no optimizer state in checkpoints (we never resume): ~3x smaller
    load_best_model_at_end=True,
    metric_for_best_model="f1",             # the primary metric (validation entity micro F1)
    greater_is_better=True,
    seed=a.seed,
    report_to="none",
)

trainer = Trainer(model=model, args=args,
                  train_dataset=ds["train"], eval_dataset=ds["validation"],
                  data_collator=DataCollatorForTokenClassification(tok),
                  processing_class=tok,
                  compute_metrics=compute_metrics,
                  callbacks=[EarlyStoppingCallback(early_stopping_patience=a.patience)])
trainer.train()
trainer.save_model(os.path.join(OUT, "best_model"))
tok.save_pretrained(os.path.join(OUT, "best_model"))
# Disk fix: the Trainer checkpoints (model + optimizer state, ~1.5 GB per run) are no longer needed once the
# best model is saved above; 54 runs would otherwise fill the disk.
import shutil; shutil.rmtree(os.path.join(OUT, "ckpt"), ignore_errors=True)

# ---- 5. Per-epoch history table: epoch, train_loss, val_loss, val metrics -----------------
rows = {}
for h in trainer.state.log_history:
    if "epoch" not in h:
        continue
    e = int(round(h["epoch"]))
    r = rows.setdefault(e, {"epoch": e})
    if "loss" in h:
        r["train_loss"] = h["loss"]
    for k, v in h.items():
        if k.startswith("eval_") and not k.endswith(("_runtime", "_per_second")):
            r[k.replace("eval_", "val_")] = v
hist = [rows[e] for e in sorted(rows) if "val_f1" in rows[e]]
keys = ["epoch", "train_loss", "val_loss", "val_precision", "val_recall", "val_f1", "val_macro_f1"] + \
       [f"val_f1_{t}" for t in ENTITY_TYPES]
with open(os.path.join(OUT, "history.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(hist)

best = max(hist, key=lambda r: r["val_f1"])
summary = {"run_name": a.run_name, "labelset": a.labelset, "train_file": a.train, "lr": a.lr, "bs": a.bs, "wd": a.wd, "seed": a.seed,
           "best_epoch": best["epoch"], "stopped_epoch": hist[-1]["epoch"], "max_epochs": a.max_epochs,
           "patience": a.patience, "val_f1": best["val_f1"], "val_precision": best["val_precision"],
           "val_recall": best["val_recall"], "val_macro_f1": best["val_macro_f1"],
           "val_loss_at_best": best["val_loss"], "train_loss_at_best": best.get("train_loss"),
           "min_val_loss_epoch": min(hist, key=lambda r: r["val_loss"])["epoch"]}
for t in ENTITY_TYPES:
    summary[f"val_f1_{t}"] = best.get(f"val_f1_{t}")
    summary[f"support_{t}"] = best.get(f"val_n_{t}")
json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=2)
path = os.path.join(a.out_root, "summary.csv")
new = not os.path.exists(path)
with open(path, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summary)); new and w.writeheader(); w.writerow(summary)

# ---- 6. Loss curves + validation F1 curve -------------------------------------------------
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ep = [r["epoch"] for r in hist]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(ep, [r.get("train_loss") for r in hist], "o-", label="train loss")
ax[0].plot(ep, [r["val_loss"] for r in hist], "o-", label="validation loss")
ax[0].axvline(best["epoch"], ls="--", c="grey", label=f"best epoch ({best['epoch']})")
ax[0].set(xlabel="epoch", ylabel="cross-entropy loss", title=f"{a.run_name}: loss"); ax[0].legend()
ax[1].plot(ep, [r["val_f1"] for r in hist], "o-", label="val entity micro F1")
ax[1].plot(ep, [r["val_macro_f1"] for r in hist], "s--", label="val macro F1")
ax[1].axvline(best["epoch"], ls="--", c="grey")
ax[1].set(xlabel="epoch", ylabel="F1", title=f"{a.run_name}: validation F1", ylim=(0, 1)); ax[1].legend()
fig.tight_layout(); fig.savefig(os.path.join(OUT, "loss_curves.png"), dpi=150)

# ---- 7. Word-level validation predictions of the BEST model (for failure analysis) -------
pred = trainer.predict(ds["validation"])
y_pred, y_true = to_tags(np.argmax(pred.predictions, axis=-1), pred.label_ids)
vcols = raw["validation"].column_names
srcs = raw["validation"]["source"] if "source" in vcols else [""] * len(y_true)
rids = raw["validation"]["resume_id"] if "resume_id" in vcols else [""] * len(y_true)
with open(os.path.join(OUT, "val_predictions.jsonl"), "w") as f:
    for toks, gold, pr, src, rid in zip(raw["validation"]["tokens"], y_true, y_pred, srcs, rids):
        f.write(json.dumps({"tokens": toks[:len(gold)], "gold": gold, "pred": pr,
                            "source": src, "resume_id": rid}) + "\n")

print(json.dumps(summary, indent=2))
