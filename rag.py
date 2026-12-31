"""Ask Your Files - a small Retrieval-Augmented Generation (RAG) system.

Pipeline:
    1. load      read .txt / .md (and .pdf if `pypdf` is installed) files
    2. chunk     split each document into overlapping chunks of words
    3. index     build a BM25 keyword index over the chunks (written from scratch)
    4. retrieve  find the chunks that best match the question
    5. generate  ask an LLM to answer using ONLY those chunks, with citations
    6. evaluate  measure retrieval quality (hit rate, MRR, keyword recall)

Without an API key the tool still works: it falls back to an "extractive"
answer made of the most relevant sentences from the retrieved chunks.

Usage:
    python rag.py ask "What does RAG stand for?"
    python rag.py chat
    python rag.py eval
"""

import argparse
import json
import sys
from pathlib import Path

from askfiles.bm25 import BM25Index, load_index
from askfiles.config import TOP_K
from askfiles.evaluation import evaluate, render_eval
from askfiles.hybrid import AbstainHybridIndex, HybridIndex
from askfiles.llm import answer_question, build_prompt
from askfiles.loader import Chunk, build_chunks, chunk_text, describe, load_documents
from askfiles.rerank import RerankIndex, load_reranker
from askfiles.semantic import SemanticIndex, SentenceSemanticIndex, load_embedder
from askfiles.tokenizer import tokenize

HERE = Path(__file__).resolve().parent
RETRIEVERS = ("bm25", "semantic", "hybrid", "mix-abstain", "rerank")
# "compare" skips "rerank" unless asked for: its model is a download of more than 1 GB.
COMPARED = RETRIEVERS[:-1]

# Names that other code (and the tests) can use through `import rag`.
__all__ = [
    "BM25Index", "Chunk", "answer_question", "build_chunks", "build_prompt", "chunk_text",
    "describe", "evaluate", "load_documents", "load_index", "main", "render_eval", "tokenize",
]


def print_answer(result):
    label = "not found" if result["mode"] == "none" else f"{result['mode']} mode"
    print(f"\nAnswer ({label}):\n{result['answer']}")
    if result["mode"] == "llm" and not result["sources"]:
        print("\nThe model did not cite a source.")
    if result["sources"]:
        print("\nSources:")
        for s in result["sources"]:
            page = f", page {s['page']}" if s["page"] else ""
            print(f"  [{s['number']}] {s['source']}{page} (chunk {s['chunk']}, score {s['score']})")


def build_retrievers(keyword_index, names):
    """Return {name: index}. Models are loaded only if a retriever needs them."""
    indexes = {"bm25": keyword_index}
    if any(name != "bm25" for name in names):
        embed = load_embedder()
        indexes["semantic"] = SemanticIndex(keyword_index.chunks, embed)
        indexes["hybrid"] = HybridIndex([keyword_index, indexes["semantic"]])
        if "mix-abstain" in names or "rerank" in names:
            mixed = SentenceSemanticIndex(keyword_index.chunks, embed)
            indexes["mix-abstain"] = AbstainHybridIndex(keyword_index, mixed)
        if "rerank" in names:
            indexes["rerank"] = RerankIndex(indexes["mix-abstain"], load_reranker())
    return {name: indexes[name] for name in names}


def compare(indexes, items, k):
    """One table row of retrieval metrics per retriever."""
    lines = [f"{'retriever':<11} {'file hit':>8} {'MRR':>5} {'chunk hit':>9} {'MRR':>5}"]
    for name, index in indexes.items():
        _, m = evaluate(index, items, k)
        chunk_hit = "-" if m["chunk_hit_rate"] is None else f"{m['chunk_hit_rate']:.0%}"
        chunk_mrr = "-" if m["chunk_mrr"] is None else f"{m['chunk_mrr']:.2f}"
        lines.append(f"{name:<11} {m['hit_rate']:>8.0%} {m['mrr']:>5.2f} {chunk_hit:>9} {chunk_mrr:>5}")
    return "\n".join(lines)


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


def load_eval_items(path):
    """Read an evaluation file, with a clear message instead of a traceback."""
    try:
        items = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SystemExit(f"Cannot read evaluation file '{path}': {error}") from None
    required = ("question", "expected_source")
    if not isinstance(items, list) or not all(
        isinstance(item, dict) and all(isinstance(item.get(key), str) for key in required)
        for item in items
    ):
        raise SystemExit(f"Evaluation file '{path}' must be a list of objects, "
                         "each with 'question' and 'expected_source' text.")
    return items


def main(argv=None):
    parser = argparse.ArgumentParser(description="Ask questions about your own files (RAG).")
    parser.add_argument("--docs", default=str(HERE / "docs"), help="Folder with your documents (default: docs)")
    parser.add_argument("-k", type=positive_int, default=TOP_K, help="How many chunks to retrieve")
    parser.add_argument("--retriever", choices=RETRIEVERS, default="bm25",
                        help="Search method (default: bm25)")
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="Ask one question")
    ask.add_argument("question")
    sub.add_parser("chat", help="Ask several questions interactively")
    ev = sub.add_parser("eval", help="Evaluate retrieval quality")
    ev.add_argument("--eval-file", default=str(HERE / "eval_set.json"))

    cmp_parser = sub.add_parser("compare", help="Compare retrievers on an evaluation file")
    cmp_parser.add_argument("--eval-file", default=str(HERE / "eval_set.json"))

    args = parser.parse_args(argv)
    if args.command == "compare":
        names = RETRIEVERS if args.retriever == "rerank" else COMPARED
    else:
        names = (args.retriever,)
    indexes = build_retrievers(load_index(args.docs), names)
    index = indexes[names[0]]

    if args.command == "ask":
        print_answer(answer_question(args.question, index, args.k))
    elif args.command == "chat":
        print("Ask a question (empty line to quit).")
        while True:
            try:
                question = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):  # Ctrl+D or Ctrl+C
                print()
                break
            if not question:
                break
            print_answer(answer_question(question, index, args.k))
    elif args.command == "compare":
        items = load_eval_items(args.eval_file)
        print(compare(indexes, items, args.k))
    else:
        items = load_eval_items(args.eval_file)
        rows, metrics = evaluate(index, items, args.k)
        print(render_eval(rows, metrics, args.k))
    return 0


if __name__ == "__main__":
    sys.exit(main())
