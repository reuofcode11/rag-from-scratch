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

from bm25 import BM25Index, load_index
from config import TOP_K
from evaluation import evaluate, render_eval
from llm import answer_question, build_prompt
from loader import Chunk, build_chunks, chunk_text, describe, load_documents
from tokenizer import tokenize

HERE = Path(__file__).resolve().parent

# Names that other code (and the tests) can use through `import rag`.
__all__ = [
    "BM25Index", "Chunk", "answer_question", "build_chunks", "build_prompt", "chunk_text",
    "describe", "evaluate", "load_documents", "load_index", "main", "render_eval", "tokenize",
]


def print_answer(result):
    print(f"\nAnswer ({result['mode']} mode):\n{result['answer']}")
    if result["sources"]:
        print("\nSources:")
        for i, s in enumerate(result["sources"], start=1):
            page = f", page {s['page']}" if s["page"] else ""
            print(f"  [{i}] {s['source']}{page} (chunk {s['chunk']}, score {s['score']})")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Ask questions about your own files (RAG).")
    parser.add_argument("--docs", default=str(HERE / "docs"), help="Folder with your documents (default: docs)")
    parser.add_argument("-k", type=int, default=TOP_K, help="How many chunks to retrieve")
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="Ask one question")
    ask.add_argument("question")
    sub.add_parser("chat", help="Ask several questions interactively")
    ev = sub.add_parser("eval", help="Evaluate retrieval quality")
    ev.add_argument("--eval-file", default=str(HERE / "eval_set.json"))

    args = parser.parse_args(argv)
    index = load_index(args.docs)

    if args.command == "ask":
        print_answer(answer_question(args.question, index, args.k))
    elif args.command == "chat":
        print("Ask a question (empty line to quit).")
        while True:
            question = input("\n> ").strip()
            if not question:
                break
            print_answer(answer_question(question, index, args.k))
    else:
        items = json.loads(Path(args.eval_file).read_text(encoding="utf-8"))
        rows, metrics = evaluate(index, items, args.k)
        print(render_eval(rows, metrics, args.k))
    return 0


if __name__ == "__main__":
    sys.exit(main())
