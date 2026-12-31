"""Run the refusal test once: does the re-ranker refuse the questions it cannot answer?

    python run_refusal.py --dev   # the development questions, any number of times
    python run_refusal.py         # the held-out questions, once
"""

import json
import sys

from benchmark import BENCHMARK, load_split
from rag import build_retrievers, load_index
from askfiles.rerank import RERANK_MIN_SCORE

OUTPUT = BENCHMARK / "results_refusal.json"


def dev_items():
    unanswerable = json.loads((BENCHMARK / "unanswerable_dev.json").read_text(encoding="utf-8"))
    return ([{"question": i["question"], "answerable": True} for i in load_split("dev")]
            + [{"question": i["question"], "answerable": False} for i in unanswerable])


def main():
    dev = "--dev" in sys.argv[1:]
    if not dev and OUTPUT.exists():
        raise SystemExit(f"{OUTPUT.name} already exists: this test is run once.")
    items = dev_items() if dev else json.loads(
        (BENCHMARK / "refusal_test.json").read_text(encoding="utf-8"))
    index = build_retrievers(load_index(BENCHMARK / "docs"), ["rerank"])["rerank"]

    rows = []
    for item in items:
        hits = index.search(item["question"])
        rows.append({
            "question": item["question"],
            "answerable": item["answerable"],
            "score": round(float(hits[0][1]), 3) if hits else None,
            "refused": not index.has_evidence(hits),
        })
    if not dev:
        OUTPUT.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    wrong = [r for r in rows if r["answerable"] and r["refused"]]
    caught = [r for r in rows if not r["answerable"] and r["refused"]]
    print(f"Threshold {RERANK_MIN_SCORE}")
    unanswerable_total = sum(not r["answerable"] for r in rows)
    answerable_total = sum(r["answerable"] for r in rows)
    print(f"Unanswerable refused:        {len(caught)}/{unanswerable_total}")
    print(f"Answerable refused wrongly:  {len(wrong)}/{answerable_total}")
    if not dev:  # criteria written down before the held-out run
        print("PASS" if len(caught) >= 5 and len(wrong) <= 1 else "FAIL")


if __name__ == "__main__":
    main()
