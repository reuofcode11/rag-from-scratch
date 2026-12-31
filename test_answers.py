"""Tests for file encodings, cited sources, the not-found reply and test-result safety."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import benchmark
from llm import answer_question
from loader import Chunk, load_documents

ARABIC = "سياسة الإجازة المرضية 30 يوم"


class Index:
    def __init__(self, hits):
        self.hits = hits

    def search(self, query, k):
        return self.hits


HITS = [(Chunk("a.txt", 0, "Alpha."), 2.0), (Chunk("b.txt", 0, "Beta."), 1.0)]


class EncodingTest(unittest.TestCase):
    def test_arabic_survives_common_encodings(self):
        for encoding in ("utf-8", "utf-8-sig", "utf-16", "cp1256"):
            with self.subTest(encoding=encoding), tempfile.TemporaryDirectory() as folder:
                Path(folder, "a.txt").write_bytes(ARABIC.encode(encoding))
                with mock.patch("loader.warn"):
                    self.assertEqual(load_documents(folder)["a.txt"][0][1], ARABIC)


class SourcesTest(unittest.TestCase):
    def ask(self, llm_reply):
        with mock.patch("llm.call_llm", return_value=llm_reply):
            return answer_question("alpha beta?", Index(HITS))["sources"]

    def test_only_cited_sources_keep_their_numbers(self):
        self.assertEqual([(s["number"], s["source"]) for s in self.ask("Yes [2].")], [(2, "b.txt")])
        self.assertEqual(len(self.ask("Both [1, 2].")), 2)

    def test_answer_without_citations_lists_no_sources(self):
        self.assertEqual(self.ask("I don't know."), [])

    def test_extractive_answer_keeps_all_sources(self):
        self.assertEqual(len(self.ask(None)), 2)

    def test_not_found_reply_follows_the_question_language(self):
        self.assertIn("لم أجد", answer_question("وش هذا؟", Index([]))["answer"])
        self.assertIn("couldn't find", answer_question("What?", Index([]))["answer"])


class HeldOutResultsTest(unittest.TestCase):
    def test_test_results_are_not_overwritten(self):
        saved = (benchmark.BENCHMARK / "results_test.json").read_bytes()
        with self.assertRaises(SystemExit):
            benchmark.main(["run", "--split", "test"])
        self.assertEqual((benchmark.BENCHMARK / "results_test.json").read_bytes(), saved)


if __name__ == "__main__":
    unittest.main()
