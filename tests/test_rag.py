import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import rag
from askfiles.llm import extractive_answer

HERE = Path(__file__).resolve().parent.parent  # the repository root
DOCS = HERE / "docs"


class FakeChunk:
    def __init__(self, source):
        self.source = source


class FakeIndex:
    """An index that always returns the same ranking (to test the metrics maths)."""

    def __init__(self, sources):
        self.sources = sources

    def search(self, query, k=3):
        return [(rag.Chunk(s, 0, "some text"), 1.0) for s in self.sources][:k]


class TokenizeTests(unittest.TestCase):
    def test_lowercase_and_stopwords(self):
        self.assertEqual(rag.tokenize("What IS the Attention Mechanism?"), ["attention", "mechanism"])

    def test_arabic_words_are_kept_and_normalized(self):
        self.assertEqual(rag.tokenize("ما هو الذكاء الاصطناعي"), ["ذكاء", "اصطناعي"])

    def test_arabic_prefixes_match(self):
        # 'بالاسترجاع' (with the) and 'الاسترجاع' must both match 'استرجاع'
        self.assertEqual(rag.tokenize("بالاسترجاع"), rag.tokenize("الاسترجاع"))
        self.assertEqual(rag.tokenize("بالاسترجاع"), ["استرجاع"])

    def test_diacritics_are_removed(self):
        self.assertEqual(rag.tokenize("تُقسَّم"), rag.tokenize("تقسم"))


class ChunkTests(unittest.TestCase):
    def test_short_text_is_one_chunk(self):
        self.assertEqual(rag.chunk_text("one two three", size=10, overlap=2), ["one two three"])

    def test_chunks_respect_size_and_overlap(self):
        text = " ".join(str(i) for i in range(30))
        chunks = rag.chunk_text(text, size=10, overlap=3)
        self.assertTrue(all(len(c.split()) <= 10 for c in chunks))
        self.assertEqual(chunks[0].split()[-3:], chunks[1].split()[:3])
        self.assertIn("29", chunks[-1].split())  # nothing is lost at the end

    def test_bad_overlap_raises(self):
        with self.assertRaises(ValueError):
            rag.chunk_text("a b c", size=5, overlap=5)

    def test_empty_text(self):
        self.assertEqual(rag.chunk_text("   "), [])


class LoadingTests(unittest.TestCase):
    def test_corrupt_pdf_is_skipped_not_fatal(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "broken.pdf").write_bytes(b"this is not a real pdf")
            Path(tmp, "ok.txt").write_text("hello world from a good file", encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()) as err:
                docs = rag.load_documents(tmp)
            self.assertEqual(list(docs), ["ok.txt"])
            self.assertIn("broken.pdf", err.getvalue())

    def test_binary_text_file_does_not_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "weird.txt").write_bytes(b"\xff\xfe\x00bad bytes but some words here")
            docs = rag.load_documents(tmp)
            self.assertIn("weird.txt", docs)

    def test_missing_folder_exits_cleanly(self):
        with self.assertRaises(SystemExit):
            rag.load_index("folder_that_does_not_exist")

    def test_pages_are_kept_in_chunks_and_citations(self):
        docs = {"book.pdf": [(1, "alpha beta gamma"), (2, "delta epsilon zeta")]}
        chunks = rag.build_chunks(docs)
        self.assertEqual([c.page for c in chunks], [1, 2])
        self.assertEqual([c.position for c in chunks], [0, 1])
        self.assertEqual(rag.describe(chunks[1]), "book.pdf, page 2")
        self.assertEqual(rag.describe(rag.Chunk("a.txt", 0, "x")), "a.txt")

    def test_same_file_name_in_two_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            for sub in ("a", "b"):
                Path(tmp, sub).mkdir()
                Path(tmp, sub, "notes.txt").write_text(f"text {sub}", encoding="utf-8")
            self.assertEqual(len(rag.load_documents(tmp)), 2)


try:
    import pypdf  # noqa: F401
    HAS_PYPDF = True
except ImportError:
    HAS_PYPDF = False


@unittest.skipUnless(HAS_PYPDF, "pypdf is not installed")
class PdfTests(unittest.TestCase):
    def test_real_pdf_gives_page_numbers(self):
        index = rag.load_index(DOCS)
        hits = index.search("What does HNSW stand for?")
        self.assertEqual(hits[0][0].source, "vector_databases.pdf")
        self.assertEqual(hits[0][0].page, 2)

    def test_pdf_citation_is_printed_with_page(self):
        index = rag.load_index(DOCS)
        with mock.patch.dict(os.environ, {}, clear=True):
            result = rag.answer_question("What does HNSW stand for?", index)
        self.assertEqual(result["sources"][0]["page"], 2)


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = rag.load_index(DOCS)

    def test_finds_the_right_document(self):
        hits = self.index.search("What is the attention mechanism?")
        self.assertEqual(hits[0][0].source, "transformers.txt")

    def test_arabic_question_finds_arabic_document(self):
        for question, source in [
            ("ما هو التوليد المعزز بالاسترجاع؟", "arabic_rag.txt"),
            ("كيف نقلل الهلوسة؟", "arabic_rag.txt"),
            ("ما هي سلسلة التفكير؟", "arabic_prompts.txt"),
        ]:
            with self.subTest(question=question):
                self.assertEqual(self.index.search(question)[0][0].source, source)

    def test_unrelated_query_returns_nothing(self):
        self.assertEqual(self.index.search("zzzz qqqq"), [])

    def test_scores_are_sorted(self):
        scores = [s for _, s in self.index.search("retrieval chunks model")]
        self.assertEqual(scores, sorted(scores, reverse=True))


class GenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = rag.load_index(DOCS)

    def test_prompt_contains_numbered_sources(self):
        hits = self.index.search("What is MRR?")
        prompt = rag.build_prompt("What is MRR?", hits)
        self.assertIn("[1]", prompt)
        self.assertIn("evaluation.txt", prompt)
        self.assertIn("Question: What is MRR?", prompt)

    def test_extractive_fallback_without_api_key(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            result = rag.answer_question("What is a context window?", self.index)
        self.assertEqual(result["mode"], "extractive")
        self.assertIn("tokens", result["answer"])
        self.assertEqual(result["sources"][0]["source"], "transformers.txt")

    def test_overlapping_chunks_do_not_repeat_a_sentence(self):
        full = "Grounding answers reduces hallucinations."
        hits = [(rag.Chunk("a.txt", 0, "answers reduces hallucinations."), 2.0),
                (rag.Chunk("a.txt", 1, full + " " + full), 1.0),
                (rag.Chunk("b.txt", 0, "Hallucinations are made up facts."), 0.5)]
        answer = extractive_answer("What reduces hallucinations?", hits)
        self.assertEqual(answer.count("reduces hallucinations"), 1)
        self.assertIn(full, answer)
        self.assertIn("made up facts", answer)

    def test_llm_mode_with_mocked_api_response(self):
        fake_body = json.dumps({"content": [{"type": "text", "text": "RAG means retrieval-augmented generation [1]."}]})
        fake_response = mock.MagicMock()
        fake_response.__enter__.return_value = io.StringIO(fake_body)
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}), \
                mock.patch("askfiles.llm.urllib.request.urlopen", return_value=fake_response) as urlopen:
            result = rag.answer_question("What does RAG stand for?", self.index)
        self.assertEqual(result["mode"], "llm")
        self.assertIn("[1]", result["answer"])
        request = urlopen.call_args[0][0]
        self.assertEqual(request.get_header("X-api-key"), "test-key")
        self.assertIn("What does RAG stand for?", request.data.decode("utf-8"))

    def test_no_match_gives_polite_answer(self):
        result = rag.answer_question("zzzz qqqq", self.index)
        self.assertEqual(result["mode"], "none")


class EvaluationTests(unittest.TestCase):
    def test_metrics_maths(self):
        items = [
            {"question": "q1", "expected_source": "a"},  # rank 1
            {"question": "q2", "expected_source": "b"},  # rank 2
            {"question": "q3", "expected_source": "z"},  # miss
        ]
        _, metrics = rag.evaluate(FakeIndex(["a", "b", "c"]), items, k=3)
        self.assertAlmostEqual(metrics["hit_rate"], 2 / 3)
        self.assertAlmostEqual(metrics["mrr"], (1 + 0.5 + 0) / 3)

    def test_chunk_level_metric_catches_wrong_chunk(self):
        # The right FILE is retrieved, but its chunk does not contain the expected text.
        items = [
            {"question": "q1", "expected_source": "a", "expected_text": "some text"},
            {"question": "q2", "expected_source": "a", "expected_text": "not in the chunk"},
        ]
        _, metrics = rag.evaluate(FakeIndex(["a"]), items, k=3)
        self.assertEqual(metrics["hit_rate"], 1.0)           # file-level looks perfect...
        self.assertAlmostEqual(metrics["chunk_hit_rate"], 0.5)  # ...chunk-level is stricter

    def test_project_eval_set_quality(self):
        index = rag.load_index(DOCS)
        items = json.loads((HERE / "eval_set.json").read_text(encoding="utf-8"))
        _, metrics = rag.evaluate(index, items)
        self.assertGreaterEqual(metrics["hit_rate"], 0.85)
        self.assertGreaterEqual(metrics["mrr"], 0.75)
        self.assertGreaterEqual(metrics["chunk_hit_rate"], 0.85)

    def test_hard_set_runs_and_finds_weaknesses(self):
        """The hard set is allowed to fail some questions; it documents the BM25 limits."""
        index = rag.load_index(DOCS)
        items = json.loads((HERE / "eval_hard.json").read_text(encoding="utf-8"))
        rows, metrics = rag.evaluate(index, items)
        self.assertEqual(metrics["questions"], len(items))
        self.assertLess(metrics["hit_rate"], 1.0)  # keyword search cannot solve every paraphrase


if __name__ == "__main__":
    unittest.main()
