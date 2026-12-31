# Run from the rag-from-scratch folder. Development questions only. Changes no file.
import json
from collections import Counter

from askfiles.bm25 import BM25Index
from askfiles.hybrid import AbstainHybridIndex
from askfiles.llm import LINE_MARKER, extractive_answer
from askfiles.loader import build_chunks, load_documents
from askfiles.semantic import SentenceSemanticIndex, dot, load_embedder, normalize, split_sentences
from askfiles.tokenizer import tokenize


def flat(text):
    return " ".join(text.split())


def by_meaning(question, hits, embed, n):
    """The n sentences whose meaning is closest to the question."""
    sentences = list(dict.fromkeys(
        LINE_MARKER.sub("", s.strip())
        for chunk, _ in hits for line in chunk.text.split("\n") for s in split_sentences(line)))
    query = normalize(embed([question])[0])
    scores = [dot(query, normalize(v)) for v in embed(sentences)]
    best = sorted(range(len(sentences)), key=lambda i: -scores[i])[:n]
    return "\n".join(sentences[i] for i in best)


def shares_words(question, sentence):
    return len(set(tokenize(question)) & set(tokenize(sentence)))


def one_each(question, hits, embed):
    """The best sentence by words (if any shares a word), then the best by meaning."""
    by_words = [s for s in extractive_answer(question, hits).split("\n") if shares_words(question, s)]
    picked = by_words[:1] + by_meaning(question, hits, embed, 3).split("\n")
    return "\n".join(list(dict.fromkeys(picked))[:2])


def fused(question, hits, embed):
    """Reciprocal rank fusion of the two sentence rankings, as the retriever does for chunks."""
    meaning = by_meaning(question, hits, embed, 1000).split("\n")
    words = sorted((s for s in meaning if shares_words(question, s)),
                   key=lambda s: -shares_words(question, s))
    score = Counter()
    for ranking in (words, meaning):
        for rank, sentence in enumerate(ranking, start=1):
            score[sentence] += 1 / (60 + rank)
    return "\n".join(s for s, _ in score.most_common(2))


def main(embed):
    chunks = build_chunks(load_documents("benchmark/docs"))
    index = AbstainHybridIndex(BM25Index(chunks), SentenceSemanticIndex(chunks, embed))
    with open("benchmark/dev.json", encoding="utf-8") as f:
        items = json.load(f)
    methods = {
        "words (now)": extractive_answer,
        "meaning, 1 sentence": lambda q, h: by_meaning(q, h, embed, 1),
        "meaning, 2 sentences": lambda q, h: by_meaning(q, h, embed, 2),
        "words 1 + meaning 1": lambda q, h: one_each(q, h, embed),
        "fused ranks (RRF)": lambda q, h: fused(q, h, embed),
    }
    total = Counter(item["category"] for item in items)
    retrieved, right = Counter(), {name: Counter() for name in methods}
    for item in items:
        hits = index.search(item["question"], 3)
        if not hits:
            continue
        expected, category = flat(item["expected_text"]), item["category"]
        retrieved[category] += any(expected in flat(chunk.text) for chunk, _ in hits)
        for name, method in methods.items():
            right[name][category] += expected in flat(method(item["question"], hits))
    print(f"{'':22}" + "".join(f"{c:>12}" for c in total) + f"{'ALL':>8}")
    for name, counts in [("passage retrieved", retrieved), *right.items()]:
        cells = "".join(f"{f'{counts[c]}/{total[c]}':>12}" for c in total)
        print(f"{name:22}{cells}{f'{sum(counts.values())}/{len(items)}':>8}")


if __name__ == "__main__":
    main(load_embedder())
