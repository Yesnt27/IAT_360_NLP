"""
Step 4a: weak (automatic) pre-labelling of resume bullets with BIO tags.

Input : bullets.jsonl  -> one JSON object per line: {"id": ..., "resume_id": ..., "category": ..., "text": ...}
Output: silver.jsonl   -> same fields + "tokens": [...], "ner_tags": ["O", "B-SKILL", ...]

These labels come from word lists + regex, so they are only a starting point ("silver").
The validation and test sets MUST be hand-corrected afterwards ("gold").
"""
import json, re, sys

# ---- 1. Word lists (replace with the group's curated, cited lists) -------------------------
SKILLS = ["Python", "Java", "SQL", "Excel", "REST API", "machine learning", "React", "Tableau"]
JOB_TITLES = ["software engineer", "data analyst", "project manager", "research assistant"]
DEGREES = ["Bachelor of Science", "B.Sc.", "BSc", "Master of Science", "MBA", "PhD"]
ORGS = []  # often easier to hand-label; leave empty for the silver pass if needed
WEAK_PHRASES = ["responsible for", "helped", "assisted with", "worked on", "was tasked with",
                "duties included", "participated in", "involved in"]

# ---- 2. Tokenizer: words + punctuation, keeps "C++", "Node.js", "40%" together enough -----
TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[.+#'\-][A-Za-z0-9+#]+)*\+*|\S")

def tokenize(text):
    return TOKEN_RE.findall(text)

# ---- 3. Phrase matcher -------------------------------------------------------------------
def build_patterns():
    pats = []
    for label, phrases in [("SKILL", SKILLS), ("JOB_TITLE", JOB_TITLES), ("DEGREE", DEGREES),
                           ("ORG", ORGS), ("WEAK_PHRASE", WEAK_PHRASES)]:
        for p in phrases:
            toks = [t.lower() for t in tokenize(p)]
            if toks:
                pats.append((label, toks))
    pats.sort(key=lambda x: -len(x[1]))  # longest match wins
    return pats

PATTERNS = build_patterns()
NUM_RE = re.compile(r"^\$?\d[\d,.]*[kKmM]?$")

def label_tokens(tokens):
    tags = ["O"] * len(tokens)
    low = [t.lower() for t in tokens]
    # phrase lists
    i = 0
    while i < len(tokens):
        hit = None
        for label, p in PATTERNS:
            if low[i:i + len(p)] == p:
                hit = (label, len(p)); break
        if hit and all(t == "O" for t in tags[i:i + hit[1]]):
            label, n = hit
            tags[i] = f"B-{label}"
            for j in range(i + 1, i + n):
                tags[j] = f"I-{label}"
            i += n
        else:
            i += 1
    # METRIC: a number followed by %, or $-amounts, or "N users/clients/..."
    for i, t in enumerate(tokens):
        if tags[i] == "O" and NUM_RE.match(t):
            nxt = low[i + 1] if i + 1 < len(tokens) else ""
            if nxt in {"%", "percent", "users", "clients", "customers", "people", "hours", "x"} or t.startswith("$"):
                tags[i] = "B-METRIC"
                if nxt and tags[i + 1] == "O":
                    tags[i + 1] = "I-METRIC"
        # "$" followed by an amount, e.g. "$ 50k"
        if t == "$" and tags[i] == "O" and i + 1 < len(tokens) and NUM_RE.match(tokens[i + 1]) and tags[i + 1] == "O":
            tags[i], tags[i + 1] = "B-METRIC", "I-METRIC"
    return tags

def main(inp="bullets.jsonl", out="silver.jsonl"):
    n = 0
    with open(inp) as f, open(out, "w") as g:
        for line in f:
            row = json.loads(line)
            row["tokens"] = tokenize(row["text"])
            row["ner_tags"] = label_tokens(row["tokens"])
            g.write(json.dumps(row) + "\n"); n += 1
    print(f"wrote {n} pre-labelled bullets to {out}")

if __name__ == "__main__":
    main(*sys.argv[1:])
