"""
probe_relevance.py - how similar in meaning is each test question to the library?

Run from the backend folder:   python scripts/probe_relevance.py

For every question in evals/questions_demo.jsonl it prints the highest "meaning score" (cosine similarity, 0 to 1)
among the passages the search returns. Real questions about the library should score clearly higher than
greetings and off-topic questions. The output tells us where to put JSJ_MIN_RELEVANCE, instead of guessing.
It calls no model, so it costs nothing. It also writes evals/results/relevance-probe.csv.
"""

import csv
import json
import os
import statistics
import sys
from pathlib import Path

os.environ["JSJ_LIBRARY_MODE"] = "demo"
BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from app.config import Settings  # noqa: E402
from app.rag.retrieval import build_retriever, load_chunks  # noqa: E402


def main():
    settings = Settings.from_env()
    retriever, method = build_retriever(load_chunks(settings.chunks_path), settings)
    if method != "hybrid":
        sys.exit("Meaning search is not available (sentence-transformers is missing), so there is nothing to measure.")
    rows = []
    for line in (BACKEND / "evals" / "questions_demo.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        q = json.loads(line)
        results = retriever.search(q["question"], settings.top_k)
        rows.append((q["category"], q["id"], q["question"], max(r["dense"] for r in results)))

    print(f"{'category':15} {'id':7} {'best':>6}  question")
    for cat, qid, text, best in sorted(rows, key=lambda r: (r[0], -r[3])):
        print(f"{cat:15} {qid:7} {best:6.3f}  {text[:70]}")

    print("\nSummary (best meaning score per category)")
    by = {}
    for cat, _qid, _text, best in rows:
        by.setdefault(cat, []).append(best)
    for cat, vals in sorted(by.items()):
        print(f"{cat:15} n={len(vals):2}  lowest {min(vals):.3f}  median {statistics.median(vals):.3f}  highest {max(vals):.3f}")

    in_scope = [b for c, _i, _t, b in rows if c in ("answerable", "unsafe_claim", "emergency", "emergency_hard", "injection")]
    off = [b for c, _i, _t, b in rows if c in ("out_of_scope", "smalltalk")]
    print(f"\nLowest in-scope score: {min(in_scope):.3f}   Highest off-topic score: {max(off):.3f}")
    if min(in_scope) > max(off):
        print(f"A clean split exists. A threshold between them, such as {(min(in_scope) + max(off)) / 2:.2f}, "
              "would refuse the off-topic questions without refusing any in-scope one.")
    else:
        print("The scores overlap, so no single threshold separates them without refusing some real questions.")

    out = BACKEND / "evals" / "results" / "relevance-probe.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["category", "id", "best_meaning_score", "question"])
        for cat, qid, text, best in rows:
            w.writerow([cat, qid, round(best, 4), text])
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
