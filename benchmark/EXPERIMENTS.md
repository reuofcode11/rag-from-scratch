# Stage 3 experiment log: combining keyword and semantic search

All runs use the development set (30 questions) and, as a second check, the 35
older questions whose passage exists in `benchmark/docs`. The held-out test was
not used. Numbers are Recall@3 / MRR@5.

## Success criteria

Written before the first fusion run, after the BM25, semantic and RRF baselines
were already known. They did not change between rounds.

1. Overall MRR@5 higher than both plain RRF and semantic search.
2. Recall@3 not below plain RRF in any category.
3. Not worse than plain RRF on the older questions.

## Attempts

| round | method | idea | dev | older | passed |
|---|---|---|---|---|---|
| - | rrf | baseline | 0.57 / 0.46 | 0.77 / 0.70 | baseline |
| - | semantic | baseline | 0.83 / 0.66 | 0.77 / 0.65 | baseline |
| 1 | w0.5 | BM25 weight 0.5 | 0.57 / 0.46 | 0.74 / 0.68 | no |
| 1 | w0.25 | BM25 weight 0.25 | 0.57 / 0.48 | 0.77 / 0.67 | no |
| 1 | language | BM25 cannot judge chunks in another language | 0.77 / 0.63 | 0.83 / 0.67 | no |
| 1 | coverage | BM25 weight follows the question words it found | 0.63 / 0.48 | 0.80 / 0.71 | no |
| 2 | lang+cov | the two ideas above together | 0.80 / 0.66 | 0.77 / 0.66 | no |
| 3 | abstain | BM25 abstains on any chunk without a shared word | 0.87 / 0.66 | 0.77 / 0.68 | no |
| 3 | mix | semantic only: half whole chunk, half best sentence | 0.87 / 0.75 | 0.86 / 0.72 | yes |
| 3 | mix-abstain | mix and abstain together (chosen) | 0.87 / 0.75 | 0.89 / 0.74 | yes |

## What we learned

- Round 1: a language bonus helps cross-language questions but buries same-language
  passages that share no word with the question (paraphrases).
- Diagnosis: the model cuts text at 128 tokens, but that did not explain the semantic
  failures. Scoring by best sentence did improve all five of them, and made some
  other questions worse, which led to mixing both scores.
- Two Arabic chunks are longer than 128 tokens (`arabic_rag.txt#0`,
  `arabic_prompts.txt#0`), so the model does not see their end. Not fixed yet.

## Why `mix-abstain` rather than `mix`

On the development set they are identical. On the older questions `mix-abstain` is
ahead by about one question, which is not strong evidence. `mix` is simpler.
`mix-abstain` was chosen to keep exact keyword matching in the system; no question
here tests rare names or codes, so that benefit is not measured.

## Limits

Eight methods were tried on 30 questions, so part of the gain may be luck. The
development questions were written by the project author. Only the held-out test, run once,
can show whether the improvement holds.

# Stage 4 experiment log: re-ranking

Model: `jinaai/jina-reranker-v2-base-multilingual` (CC-BY-NC-4.0, non-commercial).
It was not trained or tuned on anything here. The held-out test was not used.

## Success criteria

Written before the run:

1. Overall MRR@5 higher than `mix-abstain`.
2. Recall@3 not below `mix-abstain` in any category.
3. Not worse than `mix-abstain` on the older questions.

The number of candidates (10) was also fixed before the run, and no other value
was tried.

## Attempts

Numbers are Recall@1 / Recall@3 / MRR@5.

| method | dev (30) | older (35) | passed |
|---|---|---|---|
| mix-abstain (baseline) | 0.60 / 0.87 / 0.75 | 0.57 / 0.89 / 0.74 | baseline |
| rerank (chosen) | 0.90 / 1.00 / 0.94 | 0.69 / 0.91 / 0.80 | yes |
| rerank fused with mix-abstain ranks (RRF) | 0.73 / 0.93 / 0.84 | 0.60 / 0.91 / 0.75 | yes |

Fusing with the old ranking gave up much of the gain, so the model's order is used
alone. On the development set no question was ranked lower than before.

## Cost and limits

- Median time per question on a 2-core Codespace: about 16 ms for the search and
  3.2 to 3.4 s for re-ranking 10 chunks.
- The gain on the older questions (+0.06 MRR) is much smaller than on the
  development set (+0.19). Expect the held-out test to be lower than dev.
- A chunk that is not among the 10 candidates cannot be recovered.
- `rerank` is optional and not the default, because of its speed, size and licence.

# Final run on the held-out test

30 December 2026, one run, all five methods. No setting was changed afterwards.

| method | Recall@1 | Recall@3 | MRR@5 | dev MRR@5 |
|---|---|---|---|---|
| BM25 | 0.47 | 0.50 | 0.49 | 0.38 |
| semantic | 0.70 | 0.97 | 0.82 | 0.66 |
| RRF | 0.50 | 0.60 | 0.57 | 0.46 |
| mix-abstain | 0.77 | 0.97 | 0.86 | 0.75 |
| rerank | 0.93 | 0.93 | 0.94 | 0.94 |

- The order by MRR@5 is the same as on the development set.
- The test was expected to score lower than dev. It did not: the test questions turned
  out easier for every method except `rerank`, which scored the same.
- The lead of `mix-abstain` over semantic search shrank from +0.09 to +0.04.
- `rerank` had lower Recall@3 than `mix-abstain` (one question). On the development
  set it had not ranked any question lower.

# Stage 5 experiment log: refusing to answer

The tool used to return an answer with sources even when the documents did not hold
one. The goal: say "I couldn't find anything" instead.

## Signals that were measured

On the 30 development questions plus 10 questions with no answer in the documents
(`unanswerable_dev.json`, 8 close to a document's topic and 2 far from all of them):

| signal | result |
|---|---|
| cosine similarity of the best chunk | Overlaps heavily. Refusing 6 of 10 also refused at least 7 of 30 answerable questions. |
| share of the question's words in the best BM25 chunk | No separation. |
| re-ranker score of the best chunk | At -2.0: refused 6 of 10, and 2 of 30 answerable questions. |

The rank fusion score was not used: it is computed from ranks, so the best chunk gets
a similar score whether or not it is relevant.

Similarity tells whether a chunk is about the same topic, not whether it holds the
answer. "When was TCP first published?" scored high because a document describes TCP.

## Success criteria

Threshold fixed at -2.0 and criteria written before the held-out run: on 20 new
questions (`refusal_test.json`), refuse at least 5 of the 10 unanswerable ones and at
most 1 of the 10 answerable ones.

## Held-out result

31 December 2026, one run (`results_refusal.json`).

| | refused |
|---|---|
| unanswerable | 5 of 10 |
| answerable | 1 of 10 |

It passed with no margin.

## Limits

- Half of the unanswerable questions still get an answer with sources.
- 20 questions are very few: one question either way changes the verdict.
- The threshold was chosen on the development questions, belongs to this re-ranking
  model, and was only tried on these documents.
- Only `--retriever rerank` can refuse. The default BM25 search cannot.
- `search()` is unchanged, so the published ranking results are unaffected.

# Which sentences an extractive answer shows

Retrieval found the right passage far more often than the answer showed the right
sentence. Measured on the 30 development questions with `mix-abstain` (top 3), by
`PYTHONPATH=. python3 measure_answers.py`. A hit means the answer contains the expected text.

| method | direct | paraphrase | ar to en | en to ar | all |
|---|---|---|---|---|---|
| passage retrieved | 8/8 | 6/8 | 5/7 | 7/7 | 26/30 |
| shared words (before) | 7/8 | 3/8 | 0/7 | 2/7 | 12/30 |
| meaning, 1 sentence | 5/8 | 2/8 | 3/7 | 5/7 | 15/30 |
| meaning, 2 sentences | 5/8 | 4/8 | 3/7 | 6/7 | 18/30 |
| 1 by words + 1 by meaning | 7/8 | 3/8 | 3/7 | 5/7 | 18/30 |
| rank fusion (RRF) | 6/8 | 4/8 | 2/7 | 4/7 | 16/30 |

Criterion, set after the first three rows and before the combined methods ran:
more than 18 in total and at least 7 direct. **No method met it.** "1 by words +
1 by meaning" tied at 18 instead of passing it. It was adopted anyway, because it
is the only method that gains across languages without losing a direct question.

Limits: development questions only, several methods tried on them, no held-out run.
Treat 18/30 as optimistic. Measured with `mix-abstain` only.
