"""Run retrievers on the benchmark and report results per question category.

    python benchmark.py check                     # validate the question files
    python benchmark.py run                       # BM25 on the development set
    python benchmark.py run --retrievers bm25 semantic hybrid

`benchmark/dev.json` is for developing and tuning. `benchmark/test.json` is
held out: it was run once, at the end, with --split test.
Published results are never replaced by accident: save new ones with --output.
"""

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

from rag import RETRIEVERS, build_retrievers, load_index

BENCHMARK = Path(__file__).resolve().parent / "benchmark"
CATEGORIES = ("direct", "paraphrase", "ar_to_en", "en_to_ar")
DEPTH = 5  # metrics are computed on the top 5 results


def load_split(split):
    return json.loads((BENCHMARK / f"{split}.json").read_text(encoding="utf-8"))


def is_relevant(chunk, item):
    """A chunk is relevant if it is from the expected file and holds the expected text."""
    text = " ".join(chunk.text.lower().split())
    wanted = " ".join(item["expected_text"].lower().split())
    return chunk.source == item["expected_source"] and wanted in text


def check(items_by_split, chunks):
    """Return a list of problems (an empty list means the benchmark is valid)."""
    problems, seen = [], {}
    for split, items in items_by_split.items():
        for number, item in enumerate(items, start=1):
            where = f"{split} #{number}"
            if item.get("category") not in CATEGORIES:
                problems.append(f"{where}: unknown category {item.get('category')!r}")
            if not any(is_relevant(chunk, item) for chunk in chunks):
                problems.append(f"{where}: expected_text is not in any chunk of the file")
            question = " ".join(item["question"].lower().split())
            if question in seen:
                problems.append(f"{where}: same question as {seen[question]}")
            seen[question] = where
    return problems


def first_relevant_rank(index, item):
    """Rank (1-based) of the first relevant chunk in the top results, or None."""
    for rank, (chunk, _) in enumerate(index.search(item["question"], DEPTH), start=1):
        if is_relevant(chunk, item):
            return rank
    return None


def summarize(ranks):
    """Metrics for a list of ranks. Each question has exactly one relevant passage,
    so recall@k equals hit rate@k, and NDCG is 1 / log2(rank + 1)."""
    total = len(ranks)
    return {
        "questions": total,
        "recall@1": sum(r == 1 for r in ranks) / total,
        "recall@3": sum(r is not None and r <= 3 for r in ranks) / total,
        "recall@5": sum(r is not None for r in ranks) / total,
        "mrr@5": sum(1 / r for r in ranks if r) / total,
        "ndcg@5": sum(1 / math.log2(r + 1) for r in ranks if r) / total,
    }


def run(index, items):
    """Metrics overall and per category, plus the median time of one query."""
    ranks, times = [], []
    for item in items:
        start = time.perf_counter()
        ranks.append(first_relevant_rank(index, item))
        times.append((time.perf_counter() - start) * 1000)
    groups = {"all": ranks}
    for category in CATEGORIES:
        chosen = [r for r, item in zip(ranks, items) if item["category"] == category]
        if chosen:
            groups[category] = chosen
    report = {name: summarize(group) for name, group in groups.items()}
    return {"groups": report, "median_ms": statistics.median(times), "ranks": ranks}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Retrieval benchmark.")
    parser.add_argument("command", choices=("check", "run"))
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--retrievers", nargs="+", choices=RETRIEVERS, default=["bm25"])
    parser.add_argument("--output", help="Where to save the results (must be a new file)")
    args = parser.parse_args(argv)

    keyword_index = load_index(BENCHMARK / "docs")
    problems = check({s: load_split(s) for s in ("dev", "test")}, keyword_index.chunks)
    if problems:
        print("\n".join(problems))
        return 1
    if args.command == "check":
        print(f"OK: {len(load_split('dev'))} dev and {len(load_split('test'))} test "
              f"questions, {len(keyword_index.chunks)} chunks")
        return 0

    published = BENCHMARK / f"results_{args.split}.json"
    output = Path(args.output) if args.output else published
    if args.output and output.exists():
        raise SystemExit(f"{output} already exists: choose a new file name.")
    if not output.parent.is_dir():
        raise SystemExit(f"Folder '{output.parent}' does not exist.")
    if args.split == "test" and output.resolve() == published.resolve() and published.exists():
        raise SystemExit(f"{published.name} holds the published held-out run. "
                         "To measure again, add --output my_results.json")

    items = load_split(args.split)
    if not items:
        raise SystemExit(f"The {args.split} set is empty.")
    results = {}
    for name, index in build_retrievers(keyword_index, args.retrievers).items():
        results[name] = run(index, items)
        print(f"\n{name}  (median {results[name]['median_ms']:.2f} ms per query)")
        print(f"  {'group':<11} {'n':>3} {'R@1':>5} {'R@3':>5} {'R@5':>5} {'MRR':>5} {'NDCG':>5}")
        for group, m in results[name]["groups"].items():
            print(f"  {group:<11} {m['questions']:>3} {m['recall@1']:>5.0%} {m['recall@3']:>5.0%} "
                  f"{m['recall@5']:>5.0%} {m['mrr@5']:>5.2f} {m['ndcg@5']:>5.2f}")
    if args.output or not published.exists():
        output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved to {output}")
    else:
        print(f"\nNot saved: {published.name} holds published results. Use --output to save.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
