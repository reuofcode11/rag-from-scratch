# Ask Your Files: a RAG system built from scratch

Ask questions about your own documents, in Arabic or English, and get answers **with sources**.

- BM25 keyword search written from scratch, with light Arabic normalization.
- Semantic search, hybrid search and optional re-ranking, compared on a 60-question Arabic and English benchmark.
- Success criteria written down before each experiment, and failed attempts kept in the [experiment log](benchmark/EXPERIMENTS.md).
- The basic tool needs only Python's standard library. It works offline without an API key.

## Results

Held-out test: 30 questions written by the project author, run once on 30 December 2026 after all design choices were final.

| Retriever | Recall@1 | Recall@3 | MRR@5 | Dev MRR@5 | Time per question |
|---|---|---|---|---|---|
| BM25 | 47% | 50% | 0.49 | 0.38 | under 1 ms |
| Semantic | 70% | 97% | 0.82 | 0.66 | 15 ms |
| Hybrid (RRF) | 50% | 60% | 0.57 | 0.46 | 17 ms |
| `mix-abstain` | 77% | 97% | 0.86 | 0.75 | 18 ms |
| `rerank` (optional) | 93% | 93% | 0.94 | 0.94 | 3.6 s |

Where the right passage came first, split by whether the question and the passage share a language:

| | BM25 | `rerank` |
|---|---|---|
| Same language (16 questions) | 14 | 15 |
| Different language (14 questions) | 0 | 13 |

Most of the gap between 47% and 93% is cross-language questions, which keyword search cannot match.

- **Plain rank fusion was worse than semantic search alone** on both sets, because of questions and passages in different languages (RRF Recall@3 on the test: 0% Arabic-to-English, 29% English-to-Arabic).
- **`mix-abstain` kept a small lead over semantic search:** MRR@5 0.86 against 0.82, with the same Recall@3. The gap was larger on the development set, where the method was chosen.
- **`rerank` put the right passage first most often** (28 of 30), but its Recall@3 was one question lower than `mix-abstain`.
- One question is about 3 points, so small differences are not conclusive.
- Times are medians on a 2-core GitHub Codespace. Per-category results are in [benchmark/README.md](benchmark/README.md).

## Saying "I don't know"

With `--retriever rerank`, the tool refuses to answer when its best passage scores too low, instead of citing unrelated text. On 20 held-out questions it refused 5 of 10 that had no answer and wrongly refused 1 of 10 that had one. It met the criteria set beforehand with no margin, so it reduces wrong answers but does not stop them. Details: [Stage 5 log](benchmark/EXPERIMENTS.md).

## Quick start

```bash
git clone https://github.com/reuofcode11/rag-from-scratch.git
cd rag-from-scratch
python rag.py ask "What does RAG stand for?"

pip install -r requirements.txt   # optional: semantic search, re-ranking and PDF files
```

## How it works

```
documents ──► chunks ──► BM25 index ──► top-k chunks ──► LLM prompt ──► answer + sources
 (load)      (split)      (index)        (retrieve)       (generate)
```

1. **Load**: reads `.txt` and `.md` files, and `.pdf` if `pypdf` is installed (`pip install pypdf`). Unreadable, corrupt, encrypted or scanned PDFs are skipped with a warning instead of crashing.
2. **Chunk**: splits each document (each PDF page separately) into overlapping chunks of words, so citations can include the **page number**.
3. **Index**: builds a BM25 keyword index (idf and length normalization implemented in `BM25Index`).
4. **Retrieve**: returns the chunks that best match the question.
5. **Generate**: asks an LLM to answer using only those chunks and to cite them like `[1]`. If the answer is not in the context, the model is told to say it doesn't know.
6. **Evaluate**: measures retrieval quality on a set of test questions.

If no API key is set, the tool falls back to an **extractive answer** (the most relevant sentences from the retrieved chunks), so it always works offline.

> **Status of the LLM integration:** the Anthropic Messages API call was tested end to end with a valid key and works (`llm mode`). Error handling was also tested: an invalid key reports `HTTP 401` and falls back to the extractive answer. The sample outputs and evaluation results below come from extractive mode, because retrieval quality is measured separately from answer generation.

## Usage

```bash
# Ask one question (uses the files in ./docs)
# (--docs and --retriever go before the command)
python rag.py ask "What does RAG stand for?"

# Interactive mode
python rag.py chat

# Use your own folder of documents
python rag.py --docs my_notes ask "your question"

# Evaluate the retriever
python rag.py eval
python rag.py eval --eval-file eval_hard.json

# Semantic and hybrid search (needs: pip install fastembed)
python rag.py --retriever hybrid ask "your question"
python rag.py --retriever mix-abstain ask "your question"
python rag.py compare --eval-file eval_paraphrase.json

# Benchmark
python benchmark.py run --retrievers bm25 semantic hybrid mix-abstain rerank

# Optional re-ranking: most accurate on our questions, but slow (see below)
python rag.py --retriever rerank ask "your question"
python rag.py --retriever rerank compare --eval-file eval_paraphrase.json
```

### Example output (real run, extractive mode)

```
$ python rag.py ask "What does RAG stand for?"

Answer (extractive mode):
Retrieval-Augmented Generation (RAG) is a technique that gives a language model access to external knowledge at answer time.
RAG stands for Retrieval-Augmented Generation.

Sources:
  [1] rag_intro.txt (chunk 0, score 2.2)
  [2] fine_tuning_vs_rag.md (chunk 0, score 1.88)
  [3] fine_tuning_vs_rag.md (chunk 1, score 1.69)
```

With a PDF, citations include the page:

```
$ python rag.py ask "What does HNSW stand for?"

Answer (extractive mode):
Approximate methods such as HNSW graphs trade a small loss in accuracy for a large gain in speed.
HNSW stands for Hierarchical Navigable Small World.

Sources:
  [1] vector_databases.pdf, page 2 (chunk 1, score 4.11)
```

### Using an LLM for better answers

```bash
export ANTHROPIC_API_KEY="your-key"        # Windows PowerShell: $env:ANTHROPIC_API_KEY="your-key"
export RAG_MODEL="claude-sonnet-5-5"       # optional, this is the default
python rag.py ask "When should I use fine-tuning instead of RAG?"
```

The output header shows `llm mode` or `extractive mode` so you always know which one ran.
If the call fails you get a clear message (for example `HTTP 404: the model name is not valid`) and the tool falls back to the extractive answer.
To use another provider, change only `call_llm()` in `llm.py`.

## Re-ranking (optional)

`--retriever rerank` takes the 10 best chunks of `mix-abstain` and re-orders them with a cross-encoder, which reads the question and a chunk together.

It is not the default, for three reasons:

- **Speed:** a median of about 3.3 seconds per question on a 2-core machine, against about 16 ms for the search before it.
- **Size:** the model is a download of more than 1 GB.
- **Licence:** `jina-reranker-v2-base-multilingual` is CC-BY-NC-4.0, so it may not be used commercially.

Details are in [benchmark/EXPERIMENTS.md](benchmark/EXPERIMENTS.md).

## Arabic support

Tokenization removes diacritics, unifies alef/yaa forms and strips common prefixes (`ال`, `بال`, `وال`, `لل`...), so `الاسترجاع` and `بالاسترجاع` both match `استرجاع`. The repository includes Arabic sample documents and Arabic questions in the evaluation sets. This is light normalization, not a full Arabic stemmer.

## Older question sets

RAG systems should be measured, not trusted by feel. `python rag.py eval` runs the questions in an evaluation file and reports:

| Metric | Meaning |
|---|---|
| File hit rate @k, MRR | Is the expected **file** in the top k, and how high is it ranked |
| Chunk hit rate @k, MRR | Stricter: does a retrieved **chunk** of that file contain `expected_text`? The right file with the wrong chunk counts as a miss |
| Keyword recall | Whether the retrieved text contains the facts needed for the answer |

Each item looks like:

```json
{"question": "...", "expected_source": "file.txt", "expected_text": "a phrase from the right chunk", "keywords": ["..."]}
```

### Keyword search (BM25)

| Set | Questions | File hit rate @3 | File MRR | Chunk hit rate @3 |
|---|---|---|---|---|
| `eval_set.json` (questions reuse the document's words) | 14 | 100% | 1.00 | 100% |
| `eval_hard.json` (paraphrased questions) | 6 | 83% | 0.64 | 83% |

The easy set only proves the pipeline works. The hard set shows the real limits of keyword search:

- **"Why does a model make things up?"** fails completely. The document says *hallucination*, and the question shares no word with it. BM25 matches words, not meaning.
- **"Which technique should I pick to teach my model a writing style?"** finds the right file, but only at rank 3.
- Paraphrases that still share some words ("How do I stop a model inventing facts?") work, but rank lower.

### Comparing retrievers

`python rag.py compare --eval-file <file>` runs BM25, semantic search and two hybrid methods on the same questions. `rerank` is only included when asked for (see above). Results at k=3, using `paraphrase-multilingual-MiniLM-L12-v2`:

| Question set | Retriever | File hit | File MRR | Chunk hit | Chunk MRR |
|---|---|---|---|---|---|
| `eval_set.json` (14 direct questions) | BM25 | 100% | 1.00 | 100% | 1.00 |
| | Semantic | 100% | 0.92 | 93% | 0.82 |
| | Hybrid | 100% | 1.00 | 100% | 0.93 |
| | `mix-abstain` | 100% | 0.93 | 100% | 0.89 |
| `eval_hard.json` (6 paraphrases) | BM25 | 83% | 0.64 | 83% | 0.56 |
| | Semantic | 67% | 0.56 | 50% | 0.50 |
| | Hybrid | 83% | 0.64 | 83% | 0.64 |
| | `mix-abstain` | 67% | 0.58 | 67% | 0.58 |
| `eval_paraphrase.json` (10 paraphrases, 5 Arabic-to-English) | BM25 | 67% | 0.63 | 60% | 0.57 |
| | Semantic | 87% | 0.73 | 73% | 0.53 |
| | Hybrid | 80% | 0.68 | 67% | 0.50 |
| | `mix-abstain` | 93% | 0.79 | 87% | 0.61 |

What this shows:

- **No retriever wins everywhere.** BM25 is best on direct questions; semantic search is best at finding the right passage across languages.
- **Hybrid is not automatically better.** For an Arabic question about an English document, BM25 returns unrelated Arabic chunks that share common words. RRF then rewards those chunks for appearing in both rankings, which pushes the correct English chunk down.
- **`mix-abstain` is not better everywhere either.** It has the best file and chunk results on `eval_paraphrase.json`, but it is behind BM25 and plain hybrid on the 6 questions of `eval_hard.json`.
- **These sets are small** (one question is 7 to 17 points), so small differences are not conclusive. The cross-language questions were written to target a known weakness of keyword search.

## Tests

```bash
python -m unittest -v
```

82 tests cover search, fusion, re-ranking, refusing, document loading, Arabic normalization, the metrics, the benchmark command and error handling. They use fake models and a mocked API, so no download or key is needed. GitHub Actions runs them on every push.

## Project structure

```
rag.py                # command line entry point
config.py             # settings
tokenizer.py          # tokenizing and Arabic normalization
loader.py             # reading files and chunking
bm25.py               # BM25 index and search
semantic.py           # search by meaning (embeddings)
hybrid.py             # rank fusion: plain RRF and the abstaining variant
rerank.py             # optional second pass with a cross-encoder
llm.py                # prompt, LLM call and extractive fallback
evaluation.py         # retrieval metrics
benchmark.py          # benchmark runner
benchmark/            # documents, questions, results and experiment log
utils.py              # small helpers
test_rag.py           # unit tests
test_hybrid.py        # tests for semantic, hybrid search and re-ranking
test_benchmark.py     # tests for the benchmark
test_refusal.py       # tests for refusing to answer
test_answers.py       # tests for encodings, sources and saved results
run_refusal.py        # measures refusing on dev and held-out questions
eval_set.json         # easy evaluation set
eval_hard.json        # paraphrased questions that expose weaknesses
eval_paraphrase.json  # rephrased and Arabic-to-English questions
docs/                 # sample documents: English, Arabic and a PDF (replace with your own)
README.md
.gitignore
.github/workflows/     # runs the tests on every push
```

## Configuration

Chunking and retrieval settings are constants in `config.py`:

```python
CHUNK_WORDS = 80
CHUNK_OVERLAP = 20
TOP_K = 3
```

## Known limitations

- The benchmark is small (24 short documents, 30 questions per set), so it says little about large real collections.
- The development questions were drafted with AI help, and several methods were tried on them, so part of the gain may be luck.
- The embedding model reads at most 128 tokens, so the end of some long Arabic chunks is not seen.
- No English stemming, so "hallucination" and "hallucinations" are different terms.
- PDF support was tested on a small generated PDF. Scanned PDFs need OCR, which is not included.
- The index is rebuilt on every run. Fine for small folders; for large ones, save it to disk.
- Only `--retriever rerank` can refuse to answer, and it misses about half of the unanswerable questions. With other retrievers an unrelated question can still get an answer with sources.
- Arabic normalization is light: `ة` and `ه` are not unified, a stacked prefix as in `وبالاسترجاع` is not removed, and `والدين` (parents) is cut to `دين`. Plurals are not matched: `سياسات` and `سياسة` are different words.
- The benchmark measures retrieval only, not the quality of the generated answer.
- Ideas: a small web interface, and measuring answer quality (not only retrieval) with an LLM judge.

## License

The code is released under the [MIT License](LICENSE). The downloaded models have their own licences; the optional re-ranker is non-commercial (see above).

---

**بالعربي:** نظام يجاوب على أسئلتك من ملفاتك مع ذكر المصدر. البحث مكتوب من الصفر بخوارزمية BM25، ويشتغل بدون إنترنت، وإذا حطيت مفتاح API يستخدم نموذج لغوي لصياغة الإجابة. تكامل النموذج اللغوي مجرَّب فعلياً بمفتاح صالح.
