"""
Steps 5-6: fine-tune distilbert-base-cased for resume token classification (BIO tags).

Run in Google Colab with a GPU:
    !pip install -q transformers datasets evaluate seqeval accelerate
    !python train_ner.py

Expects train.jsonl / val.jsonl / test.jsonl, each line: {"tokens": [...], "ner_tags": ["O", "B-SKILL", ...]}
Split by RESUME, not by bullet, so no resume appears in two splits.
"""
import numpy as np
import evaluate
from datasets import load_dataset
from transformers import (AutoTokenizer, AutoModelForTokenClassification,
                          DataCollatorForTokenClassification, TrainingArguments, Trainer)

# ---- 1. Label set: fixed number of classes ----------------------------------------------
ENTITY_TYPES = ["SKILL", "JOB_TITLE", "ORG", "DEGREE", "METRIC", "WEAK_PHRASE"]
LABELS = ["O"] + [f"{p}-{t}" for t in ENTITY_TYPES for p in ("B", "I")]   # 13 labels
label2id = {l: i for i, l in enumerate(LABELS)}
id2label = {i: l for l, i in label2id.items()}

MODEL = "distilbert-base-cased"   # cased: capital letters help find skills, orgs and titles
tok = AutoTokenizer.from_pretrained(MODEL)

# ---- 2. Load data -------------------------------------------------------------------------
raw = load_dataset("json", data_files={"train": "train.jsonl",
                                       "validation": "val.jsonl",
                                       "test": "test.jsonl"})

# ---- 3. Tokenize + align word labels to WordPiece sub-tokens -----------------------------
def tokenize_and_align(batch):
    enc = tok(batch["tokens"], is_split_into_words=True, truncation=True, max_length=256)
    all_labels = []
    for i, tags in enumerate(batch["ner_tags"]):
        prev, labels = None, []
        for w in enc.word_ids(batch_index=i):
            if w is None:            # [CLS], [SEP], padding
                labels.append(-100)
            elif w != prev:          # first piece of a word gets the word's label
                labels.append(label2id[tags[w]])
            else:                    # later pieces are ignored by the loss
                labels.append(-100)
            prev = w
        all_labels.append(labels)
    enc["labels"] = all_labels
    return enc

ds = raw.map(tokenize_and_align, batched=True, remove_columns=raw["train"].column_names)

# Sanity check (Step 5): eyeball one example
ex = ds["train"][0]
for t, l in zip(tok.convert_ids_to_tokens(ex["input_ids"]), ex["labels"]):
    print(f"{t:15s} {id2label.get(l, '-100')}")

# ---- 4. Model: pretrained encoder + new token-classification head -----------------------
model = AutoModelForTokenClassification.from_pretrained(
    MODEL, num_labels=len(LABELS), id2label=id2label, label2id=label2id)

# ---- 5. Entity-level metrics with seqeval ------------------------------------------------
seqeval = evaluate.load("seqeval")

def compute_metrics(p):
    logits, labels = p
    preds = np.argmax(logits, axis=-1)
    y_pred = [[id2label[pp] for pp, ll in zip(pr, la) if ll != -100] for pr, la in zip(preds, labels)]
    y_true = [[id2label[ll] for pp, ll in zip(pr, la) if ll != -100] for pr, la in zip(preds, labels)]
    r = seqeval.compute(predictions=y_pred, references=y_true)
    out = {"precision": r["overall_precision"], "recall": r["overall_recall"], "f1": r["overall_f1"]}
    for t in ENTITY_TYPES:
        if t in r:
            out[f"f1_{t}"] = r[t]["f1"]
    return out

# ---- 6. Training (Wesley tunes these in Step 7) -----------------------------------------
args = TrainingArguments(
    output_dir="out",
    learning_rate=3e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    num_train_epochs=4,
    weight_decay=0.01,
    warmup_steps=500,
    ep16=True,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    seed=42,
    report_to="none",
)

trainer = Trainer(model=model, args=args,
                  train_dataset=ds["train"], eval_dataset=ds["validation"],
                  data_collator=DataCollatorForTokenClassification(tok),
                  processing_class=tok,
                  compute_metrics=compute_metrics)
trainer.train()

# ---- 7. Final, one-time evaluation on the gold test set ---------------------------------
print(trainer.evaluate(ds["test"], metric_key_prefix="test"))
trainer.save_model("resume-ner-final")
