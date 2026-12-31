"""Measure retrieval quality."""

from .config import TOP_K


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
