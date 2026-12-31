# Benchmark

Run `python benchmark.py run --retrievers bm25 semantic hybrid mix-abstain rerank`. It uses the development set unless you add `--split test`. The published result files are not replaced: add `--output my_results.json` to save your own run.

- `docs/`: 24 short documents in English and Arabic on separate topics. The 16 new ones were drafted with AI help for this benchmark.
- `dev.json`: 30 questions for development and tuning, drafted with AI help by the same assistant that helps design the retrievers, so treat its results as optimistic.
- `unanswerable_dev.json`: 10 questions with no answer in the documents, used to study refusing.
- `refusal_test.json`: 20 held-out questions (10 answerable, 10 not) written by the project author, run once by `run_refusal.py`.
- `test.json`: held-out questions written by the project author. An AI assistant suggested topics and source sentences and reviewed the questions for overlap and clarity; the wording is the author's (one typo fixed). They are run once, after all design choices are final. No setting may be changed because of their results.

Known limits of `test.json`: it covers 17 of the 24 documents, and `ar_networks.txt` has 4 of the 30 questions.

Each question has one relevant passage: a chunk of `expected_source` that contains `expected_text`.

| category | meaning |
|---|---|
| `direct` | same language, shares words with the passage |
| `paraphrase` | same language, different words |
| `ar_to_en` | Arabic question, English passage |
| `en_to_ar` | English question, Arabic passage |

Limits: the corpus is small and written for this purpose, so results do not tell how the retrievers behave on large real collections.

## Stage 2 results (development set, 30 questions)

Recall@1 / Recall@3 / MRR@5, using `paraphrase-multilingual-MiniLM-L12-v2`.

| group (n) | BM25 | Semantic | Hybrid (RRF) |
|---|---|---|---|
| all (30) | 37% / 40% / 0.38 | 50% / 83% / 0.66 | 30% / 57% / 0.46 |
| direct (8) | 100% / 100% / 1.00 | 100% / 100% / 1.00 | 100% / 100% / 1.00 |
| paraphrase (8) | 38% / 50% / 0.42 | 12% / 62% / 0.39 | 12% / 62% / 0.35 |
| ar_to_en (7) | 0% / 0% / 0.00 | 14% / 71% / 0.38 | 0% / 29% / 0.19 |
| en_to_ar (7) | 0% / 0% / 0.00 | 71% / 100% / 0.86 | 0% / 29% / 0.23 |

Plain RRF hurts cross-language retrieval: BM25 can only match passages in the
language of the question, and fusion rewards those passages. Groups are small,
and these are development questions, not the held-out test.

## Stage 3 results (development set)

`mix-abstain` scores chunks by whole text and best sentence, and lets BM25 abstain
when it has no evidence. Recall@3 / MRR@5:

| group (n) | Semantic | Hybrid (RRF) | mix-abstain |
|---|---|---|---|
| all (30) | 83% / 0.66 | 57% / 0.46 | 87% / 0.75 |
| direct (8) | 100% / 1.00 | 100% / 1.00 | 100% / 1.00 |
| paraphrase (8) | 62% / 0.39 | 62% / 0.35 | 75% / 0.53 |
| ar_to_en (7) | 71% / 0.38 | 29% / 0.19 | 71% / 0.54 |
| en_to_ar (7) | 100% / 0.86 | 29% / 0.23 | 100% / 0.93 |

These numbers are optimistic: the method was chosen on this set (see the test
results below). All attempts, including the failed ones, are in
[EXPERIMENTS.md](EXPERIMENTS.md).

## Stage 4 results (development set)

`rerank` re-orders the 10 best chunks of `mix-abstain` with a cross-encoder.
Recall@3 / MRR@5:

| group (n) | mix-abstain | rerank |
|---|---|---|
| all (30) | 87% / 0.75 | 100% / 0.94 |
| direct (8) | 100% / 1.00 | 100% / 1.00 |
| paraphrase (8) | 75% / 0.53 | 100% / 0.85 |
| ar_to_en (7) | 71% / 0.54 | 100% / 0.93 |
| en_to_ar (7) | 100% / 0.93 | 100% / 1.00 |

The price is about 3.3 seconds per question on a 2-core machine. To reproduce:

```bash
python benchmark.py run --retrievers bm25 semantic hybrid mix-abstain rerank
```

## Held-out test results

Run once on 30 December 2026, after all design choices were final. Nothing was
changed because of these results. Raw output: `results_test.json`.

Recall@3 / MRR@5:

| group (n) | BM25 | Semantic | Hybrid (RRF) | mix-abstain | rerank |
|---|---|---|---|---|---|
| all (30) | 50% / 0.49 | 97% / 0.82 | 60% / 0.57 | 97% / 0.86 | 93% / 0.94 |
| direct (8) | 100% / 1.00 | 100% / 0.94 | 100% / 1.00 | 100% / 0.94 | 100% / 1.00 |
| paraphrase (8) | 88% / 0.84 | 100% / 0.79 | 100% / 0.94 | 100% / 0.85 | 88% / 0.91 |
| ar_to_en (7) | 0% / 0.00 | 86% / 0.79 | 0% / 0.06 | 86% / 0.79 | 86% / 0.86 |
| en_to_ar (7) | 0% / 0.00 | 100% / 0.74 | 29% / 0.15 | 100% / 0.86 | 100% / 1.00 |

- BM25 found no passage in the other language, as expected from word matching.
- `mix-abstain` is not the best in every group: plain hybrid ranked same-language
  paraphrases higher (0.94 against 0.85).
- Test scores are higher than development scores for every method except `rerank`,
  which is equal. The two sets differ in difficulty, so compare methods within a
  set, not across sets.
