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
development questions were drafted with AI help. Only the held-out test, run once,
can show whether the improvement holds.
