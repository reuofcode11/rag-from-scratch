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
import math
import os
import re
import sys
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
CHUNK_WORDS = 80
CHUNK_OVERLAP = 20
TOP_K = 3

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2023-06-01"
DEFAULT_MODEL = "claude-sonnet-5-5"  # override with the RAG_MODEL environment variable

STOPWORDS = {
    # English
    "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "in", "on", "at", "for",
    "and", "or", "it", "its", "this", "that", "these", "those", "with", "as", "by", "from",
    "what", "which", "who", "how", "why", "when", "where", "do", "does", "did", "i", "you",
    "we", "can", "should", "would", "could", "about", "into", "than", "then", "so", "if",
    # Arabic (small list)
    "في", "من", "على", "إلى", "الى", "عن", "ما", "ماذا", "هو", "هي", "هذا", "هذه", "ذلك",
    "هل", "كيف", "لماذا", "متى", "أين", "و", "أو", "مع",
}


@dataclass
class Chunk:
    source: str                 # file name the chunk came from
    position: int               # chunk number inside that file
    text: str
    page: Optional[int] = None  # page number (PDF files only)


def warn(message):
    print(f"Warning: {message}", file=sys.stderr)


# ----------------------------------------------------------------------------
# 1. Loading and 2. chunking
# ----------------------------------------------------------------------------
ARABIC_LETTERS = re.compile(r"[؀-ۿ]")
ARABIC_MARKS = re.compile(r"[ً-ْـ]")  # diacritics and tatweel
ARABIC_PREFIXES = ("وال", "بال", "كال", "فال", "ال", "لل")


def normalize_arabic(word):
    """Light Arabic normalization so that 'الاسترجاع' and 'بالاسترجاع' match 'استرجاع'.

    Removes diacritics, unifies alef and yaa forms, and strips common prefixes.
    """
    word = ARABIC_MARKS.sub("", word)
    word = re.sub("[إأآ]", "ا", word).replace("ى", "ي")
    for prefix in ARABIC_PREFIXES:
        if word.startswith(prefix) and len(word) - len(prefix) >= 3:
            return word[len(prefix):]
    return word


def tokenize(text):
    """Lowercase, split into words (Unicode-aware), normalize Arabic and drop stopwords."""
    tokens = []
    # Diacritics must be removed BEFORE splitting, or they cut a word into pieces.
    for word in re.findall(r"\w+", ARABIC_MARKS.sub("", text.lower())):
        if word in STOPWORDS:
            continue
        if ARABIC_LETTERS.search(word):
            word = normalize_arabic(word)
            if word in STOPWORDS:
                continue
        if len(word) > 1:
            tokens.append(word)
    return tokens


def read_pdf(path):
    """Return [(page_number, text), ...]. Returns [] (with a warning) if the PDF can't be read."""
    try:
        from pypdf import PdfReader
    except ImportError:
        warn(f"skipping {path.name}: install 'pypdf' to read PDF files.")
        return []
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted and not reader.decrypt(""):
            warn(f"skipping {path.name}: the PDF is password protected.")
            return []
        pages = []
        for number, page in enumerate(reader.pages, start=1):
            try:
                pages.append((number, page.extract_text() or ""))
            except Exception as error:  # pypdf raises many different error types
                warn(f"{path.name} page {number} could not be read ({error}).")
        if not any(text.strip() for _, text in pages):
            warn(f"{path.name} has no extractable text (scanned PDF?).")
        return pages
    except Exception as error:
        warn(f"skipping {path.name}: cannot read PDF ({error}).")
        return []


def load_documents(folder):
    """Return {file_name: [(page_or_None, text), ...]} for every supported, readable file."""
    folder = Path(folder)
    docs = {}
    for path in sorted(folder.rglob("*")):
        suffix = path.suffix.lower()
        if not path.is_file() or suffix not in {".txt", ".md", ".pdf"}:
            continue
        name = str(path.relative_to(folder))
        if suffix == ".pdf":
            pages = read_pdf(path)
        else:
            try:
                pages = [(None, path.read_text(encoding="utf-8", errors="ignore"))]
            except OSError as error:
                warn(f"skipping {name}: cannot read file ({error}).")
                continue
        pages = [(page, text) for page, text in pages if text.strip()]
        if pages:
            docs[name] = pages
    return docs


def chunk_text(text, size=CHUNK_WORDS, overlap=CHUNK_OVERLAP):
    """Split text into chunks of `size` words; neighbours share `overlap` words."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    words = text.split()
    if not words:
        return []
    if len(words) <= size:
        return [" ".join(words)]
    chunks, step = [], size - overlap
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks


def build_chunks(docs, size=CHUNK_WORDS, overlap=CHUNK_OVERLAP):
    """Chunk every page separately, so each chunk knows its page number."""
    chunks = []
    for name, pages in docs.items():
        position = 0
        for page, text in pages:
            for piece in chunk_text(text, size, overlap):
                chunks.append(Chunk(name, position, piece, page))
                position += 1
    return chunks


# ----------------------------------------------------------------------------
# 3. Index and 4. retrieval (BM25)
# ----------------------------------------------------------------------------
class BM25Index:
    """Keyword search ranked with the BM25 formula.

    score(q, d) = sum over query terms t of
        idf(t) * f(t, d) * (k1 + 1) / (f(t, d) + k1 * (1 - b + b * len(d) / avg_len))
    """

    def __init__(self, chunks, k1=1.5, b=0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.term_counts = [Counter(tokenize(c.text)) for c in chunks]
        self.lengths = [sum(tc.values()) for tc in self.term_counts]
        self.avg_length = (sum(self.lengths) / len(chunks)) if chunks else 1.0
        self.avg_length = self.avg_length or 1.0

        doc_freq = Counter()
        for tc in self.term_counts:
            doc_freq.update(tc.keys())
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - df + 0.5) / (df + 0.5)) for t, df in doc_freq.items()}

    def search(self, query, k=TOP_K):
        """Return up to k (chunk, score) pairs, best first. Chunks with score 0 are dropped."""
        terms = set(tokenize(query))
        scored = []
        for i, counts in enumerate(self.term_counts):
            score = 0.0
            for term in terms:
                freq = counts.get(term)
                if not freq:
                    continue
                norm = freq + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_length)
                score += self.idf[term] * freq * (self.k1 + 1) / norm
            if score > 0:
                scored.append((score, i))
        scored.sort(reverse=True)
        return [(self.chunks[i], score) for score, i in scored[:k]]


def load_index(folder):
    if not Path(folder).is_dir():
        raise SystemExit(f"Folder '{folder}' does not exist.")
    docs = load_documents(folder)
    if not docs:
        raise SystemExit(f"No readable .txt / .md / .pdf files found in '{folder}'.")
    return BM25Index(build_chunks(docs))


# ----------------------------------------------------------------------------
# 5. Generation
# ----------------------------------------------------------------------------
def describe(chunk):
    """Human-readable citation: 'file.pdf, page 3' or just 'file.txt'."""
    return f"{chunk.source}, page {chunk.page}" if chunk.page else chunk.source


def build_prompt(question, hits):
    context = "\n\n".join(
        f"[{i}] (source: {describe(chunk)})\n{chunk.text}" for i, (chunk, _) in enumerate(hits, start=1)
    )
    return (
        "You are a careful assistant. Answer the question using ONLY the context below.\n"
        "Cite the passages you used like [1] or [2]. "
        "If the answer is not in the context, say that you don't know.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )


def call_llm(prompt):
    """Call the Anthropic Messages API. Returns None if there is no key or the call fails."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return None
    body = json.dumps(
        {
            "model": os.environ.get("RAG_MODEL", DEFAULT_MODEL),
            "max_tokens": 500,
            "messages": [{"role": "user", "content": prompt}],
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        API_URL,
        data=body,
        headers={
            "content-type": "application/json",
            "x-api-key": key,
            "anthropic-version": API_VERSION,
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            data = json.load(response)
        return "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text").strip()
    except urllib.error.HTTPError as error:
        hints = {
            401: "the API key is invalid",
            403: "the API key is not allowed to use this model",
            404: "the model name is not valid; check the RAG_MODEL environment variable",
            429: "rate limit reached, try again later",
        }
        warn(f"LLM call failed (HTTP {error.code}: {hints.get(error.code, error.reason)}). "
             "Using the extractive answer instead.")
        return None
    except (urllib.error.URLError, KeyError, ValueError, TimeoutError) as error:
        warn(f"LLM call failed ({error}). Using the extractive answer instead.")
        return None


def extractive_answer(question, hits, n=2):
    """No-LLM fallback: return the sentences that share the most words with the question."""
    query_terms = set(tokenize(question))
    candidates = []
    for chunk, _ in hits:
        for sentence in re.split(r"(?<=[.!?؟])\s+|\n+", chunk.text):
            overlap = len(query_terms & set(tokenize(sentence)))
            if overlap:
                candidates.append((overlap, sentence.strip().lstrip("# ")))
    best = sorted(candidates, key=lambda c: -c[0])[:n]
    return " ".join(sentence for _, sentence in best) or hits[0][0].text[:300]


def answer_question(question, index, k=TOP_K):
    """Run retrieval + generation. Returns a dict with the answer, the mode and the sources."""
    hits = index.search(question, k)
    if not hits:
        return {"answer": "I couldn't find anything relevant in your documents.", "mode": "none", "sources": []}

    llm_answer = call_llm(build_prompt(question, hits))
    mode = "llm" if llm_answer else "extractive"
    answer = llm_answer or extractive_answer(question, hits)
    sources = [
        {"source": c.source, "page": c.page, "chunk": c.position, "score": round(s, 2)} for c, s in hits
    ]
    return {"answer": answer, "mode": mode, "sources": sources}


# ----------------------------------------------------------------------------
# 6. Evaluation
# ----------------------------------------------------------------------------
def evaluate(index, items, k=TOP_K):
    """Measure retrieval quality on a list of {question, expected_source, keywords?} items.

    Each item: {"question", "expected_source", "expected_text"?, "keywords"?}

    hit_rate        share of questions whose expected FILE appears in the top k
    mrr             mean reciprocal rank of the expected file (1, 1/2, 1/3, ... or 0)
    chunk_hit_rate  share of questions where a retrieved CHUNK contains `expected_text`
                    (stricter: the right file but the wrong chunk counts as a miss)
    chunk_mrr       the same idea as mrr, but ranked at the chunk level
    keyword_recall  share of questions whose keywords all appear in the retrieved text
    """
    rows = []
    for item in items:
        hits = index.search(item["question"], k)
        sources = [chunk.source for chunk, _ in hits]
        expected = item["expected_source"]
        rank = sources.index(expected) + 1 if expected in sources else None

        chunk_rank = None
        phrase = item.get("expected_text")
        if phrase:
            wanted = " ".join(phrase.lower().split())
            for position, (chunk, _) in enumerate(hits, start=1):
                if chunk.source == expected and wanted in " ".join(chunk.text.lower().split()):
                    chunk_rank = position
                    break

        keywords = item.get("keywords")
        keyword_ok = None
        if keywords:
            text = " ".join(chunk.text.lower() for chunk, _ in hits)
            keyword_ok = all(word.lower() in text for word in keywords)
        rows.append(
            {
                "question": item["question"],
                "expected": expected,
                "rank": rank,
                "has_chunk_check": bool(phrase),
                "chunk_rank": chunk_rank,
                "keyword_ok": keyword_ok,
            }
        )

    total = len(rows) or 1
    with_keywords = [r for r in rows if r["keyword_ok"] is not None]
    with_chunks = [r for r in rows if r["has_chunk_check"]]
    metrics = {
        "questions": len(rows),
        "hit_rate": sum(r["rank"] is not None for r in rows) / total,
        "mrr": sum(1 / r["rank"] for r in rows if r["rank"]) / total,
        "chunk_hit_rate": (sum(r["chunk_rank"] is not None for r in with_chunks) / len(with_chunks))
        if with_chunks else None,
        "chunk_mrr": (sum(1 / r["chunk_rank"] for r in with_chunks if r["chunk_rank"]) / len(with_chunks))
        if with_chunks else None,
        "keyword_recall": (sum(r["keyword_ok"] for r in with_keywords) / len(with_keywords))
        if with_keywords else None,
    }
    return rows, metrics


def render_eval(rows, metrics, k):
    lines = [f"{'file':>5}  {'chunk':>5}  {'kw':>3}  question"]
    for r in rows:
        rank = str(r["rank"]) if r["rank"] else "miss"
        if r["has_chunk_check"]:
            chunk = str(r["chunk_rank"]) if r["chunk_rank"] else "miss"
        else:
            chunk = "-"
        kw = {True: "ok", False: "no", None: "-"}[r["keyword_ok"]]
        lines.append(f"{rank:>5}  {chunk:>5}  {kw:>3}  {r['question']}")
    lines.append("")
    lines.append(f"Questions: {metrics['questions']}")
    lines.append(f"File hit rate @{k}: {metrics['hit_rate']:.0%}   MRR: {metrics['mrr']:.2f}")
    if metrics["chunk_hit_rate"] is not None:
        lines.append(f"Chunk hit rate @{k}: {metrics['chunk_hit_rate']:.0%}   MRR: {metrics['chunk_mrr']:.2f}")
    if metrics["keyword_recall"] is not None:
        lines.append(f"Keyword recall: {metrics['keyword_recall']:.0%}")
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------
def print_answer(result):
    print(f"\nAnswer ({result['mode']} mode):\n{result['answer']}")
    if result["sources"]:
        print("\nSources:")
        for i, s in enumerate(result["sources"], start=1):
            page = f", page {s['page']}" if s["page"] else ""
            print(f"  [{i}] {s['source']}{page} (chunk {s['chunk']}, score {s['score']})")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Ask questions about your own files (RAG).")
    parser.add_argument("--docs", default="docs", help="Folder with your documents (default: docs)")
    parser.add_argument("-k", type=int, default=TOP_K, help="How many chunks to retrieve")
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="Ask one question")
    ask.add_argument("question")
    sub.add_parser("chat", help="Ask several questions interactively")
    ev = sub.add_parser("eval", help="Evaluate retrieval quality")
    ev.add_argument("--eval-file", default="eval_set.json")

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
