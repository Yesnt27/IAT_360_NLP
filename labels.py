"""
labels.py  -  ONE place that defines the v3 label set. Every other script imports from here,
so changing the label set is a one-line change instead of editing 4 files (the v2 bug risk).

Label set v3 (group decision, Dec 2026):
  WEAK_PHRASE   vague / passive role wording      "responsible for", "helped", "assisted with"
  STRONG_VERB   specific action verb               "led", "built", "increased"
  FILLER        adds length, no meaning            "in order to", "various", "successfully"
  BUZZWORD      generic self-description           "team player", "detail-oriented"
  METRIC        number + what it measures          "20%", "50+ students", "$8 million"
  SKILL         (optional) tool / skill keyword    "Excel", "Python", "customer service"

Pick the set with the environment variable LABELSET=core (5 types) or LABELSET=full (6 types,
adds SKILL), or pass labelset= to get_labels(). Default: core (the group can switch on SKILL with LABELSET=full).
"""
import os

CORE = ["WEAK_PHRASE", "STRONG_VERB", "FILLER", "BUZZWORD", "METRIC"]
FULL = CORE + ["SKILL"]

def get_entity_types(labelset=None):
    labelset = (labelset or os.environ.get("LABELSET", "core")).lower()
    if labelset not in ("core", "full"):
        raise ValueError("labelset must be 'core' or 'full'")
    return CORE if labelset == "core" else FULL

def get_labels(labelset=None):
    types = get_entity_types(labelset)
    labels = ["O"] + [f"{p}-{t}" for t in types for p in ("B", "I")]
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}
    return types, labels, label2id, id2label

def valid_tags(labelset=None):
    return set(get_labels(labelset)[1])

def check_bio(tokens, tags, labelset=None):
    """Return a list of problems in one labelled sentence (empty list = OK)."""
    ok, probs = valid_tags(labelset), []
    if len(tokens) != len(tags):
        probs.append(f"{len(tokens)} tokens but {len(tags)} tags")
    for i, t in enumerate(tags):
        if t not in ok:
            probs.append(f"token {i} '{tokens[i] if i < len(tokens) else '?'}': unknown tag {t!r}")
        elif t.startswith("I-") and (i == 0 or tags[i - 1][2:] != t[2:]):
            probs.append(f"token {i} '{tokens[i]}': {t} does not follow B-/I-{t[2:]}")
    return probs
