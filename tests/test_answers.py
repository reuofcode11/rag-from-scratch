"""Tests for file encodings, cited sources, the not-found reply and test-result safety."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import benchmark
from askfiles.llm import answer_question, extractive_answer
from askfiles.loader import Chunk, chunk_text, load_documents, read_text_file
from rag import print_answer
from askfiles.tokenizer import tokenize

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
                with mock.patch("askfiles.loader.warn"):
                    self.assertEqual(load_documents(folder)["a.txt"][0][1], ARABIC)


    def read(self, data):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "a.txt")
            path.write_bytes(data)
            with mock.patch("askfiles.loader.warn"):
                return read_text_file(path, "a.txt")

    def test_one_bad_byte_does_not_ruin_a_utf8_file(self):
        self.assertIn(ARABIC, self.read(ARABIC.encode() + b"\xff"))

    def test_old_arabic_line_in_a_long_english_file_is_kept(self):
        data = b"Plain English text. " * 200 + ARABIC.encode("cp1256")
        self.assertIn(ARABIC, self.read(data))

    def test_utf16_without_a_marker(self):
        for encoding in ("utf-16-le", "utf-16-be"):
            with self.subTest(encoding=encoding):
                self.assertEqual(self.read(ARABIC.encode(encoding)), ARABIC)

    def test_stray_zero_byte_is_not_utf16(self):
        for text in (ARABIC, "Sick leave is 30 days."):
            with self.subTest(text=text):
                self.assertIn(text, self.read(text.encode() + b"\x00"))


class SourcesTest(unittest.TestCase):
    def ask(self, llm_reply):
        with mock.patch("askfiles.llm.call_llm", return_value=llm_reply):
            return answer_question("alpha beta?", Index(HITS))["sources"]

    def test_only_cited_sources_keep_their_numbers(self):
        self.assertEqual([(s["number"], s["source"]) for s in self.ask("Yes [2].")], [(2, "b.txt")])
        self.assertEqual(len(self.ask("Both [1, 2].")), 2)

    def test_cited_range(self):
        self.assertEqual(len(self.ask("All of it [1-2].")), 2)

    def test_answer_without_citations_says_so(self):
        with mock.patch("askfiles.llm.call_llm", return_value="Yes."):
            result = answer_question("alpha?", Index(HITS))
        with mock.patch("builtins.print") as printed:
            print_answer(result)
        self.assertIn("did not cite", " ".join(str(c.args) for c in printed.call_args_list))

    def test_answer_without_citations_lists_no_sources(self):
        self.assertEqual(self.ask("I don't know."), [])

    def test_extractive_answer_lists_only_passages_it_used(self):
        with mock.patch("askfiles.llm.call_llm", return_value=None):
            result = answer_question("beta", Index(HITS))
        self.assertEqual([source["number"] for source in result["sources"]], [2])

    def test_not_found_reply_follows_the_question_language(self):
        self.assertIn("لم أجد", answer_question("وش هذا؟", Index([]))["answer"])
        self.assertIn("couldn't find", answer_question("What?", Index([]))["answer"])


class HeldOutResultsTest(unittest.TestCase):
    def test_test_results_are_not_overwritten(self):
        saved = (benchmark.BENCHMARK / "results_test.json").read_bytes()
        with self.assertRaises(SystemExit):
            benchmark.main(["run", "--split", "test"])
        self.assertEqual((benchmark.BENCHMARK / "results_test.json").read_bytes(), saved)


class PublishedDevResultsTest(unittest.TestCase):
    def test_dev_results_change_only_when_asked(self):
        published = benchmark.BENCHMARK / "results_dev.json"
        saved = published.read_bytes()
        with tempfile.TemporaryDirectory() as folder, mock.patch("builtins.print"):
            output = Path(folder, "mine.json")
            benchmark.main(["run"])
            benchmark.main(["run", "--output", str(output)])
            self.assertTrue(output.exists())
        self.assertEqual(published.read_bytes(), saved)


class OutputSafetyTest(unittest.TestCase):
    def test_output_never_replaces_a_file_or_needs_a_missing_folder(self):
        questions = benchmark.BENCHMARK / "dev.json"
        saved = questions.read_bytes()
        with tempfile.TemporaryDirectory() as folder, mock.patch("builtins.print"):
            for output in (questions, Path(folder, "missing", "a.json")):
                with self.subTest(output=output), self.assertRaises(SystemExit):
                    benchmark.main(["run", "--output", str(output)])
        self.assertEqual(questions.read_bytes(), saved)


class ArabicMatchingTest(unittest.TestCase):
    def test_arabic_digits_match_western_digits(self):
        self.assertEqual(tokenize("٣٠ يوم ۳۰"), tokenize("30 يوم 30"))

    def test_joined_letter_forms_from_pdfs_match(self):
        self.assertEqual(tokenize("ﺳﻴﺎﺳﺔ"), tokenize("سياسة"))


class ListTest(unittest.TestCase):
    TEXT = "# Leave\n- Annual leave is 30 days.\n- Sick leave needs a report\nAsk your manager."

    def test_list_items_stay_on_their_own_lines(self):
        self.assertEqual(chunk_text(self.TEXT), [self.TEXT])

    def test_indented_line_stays_with_its_item(self):
        text = "- Sick leave needs\n  a medical report\n- Annual leave is 30 days."
        self.assertEqual(chunk_text(text), [text.replace("\n  ", " ")])

    def test_paragraph_lines_are_still_joined(self):
        self.assertEqual(chunk_text("one two\nthree"), ["one two three"])

    def test_answer_is_the_matching_item_not_the_whole_list(self):
        hits = [(Chunk("a.md", 0, chunk_text(self.TEXT)[0]), 1.0)]
        self.assertEqual(extractive_answer("sick report?", hits, n=1), "Sick leave needs a report")


class CrossLanguageAnswerTest(unittest.TestCase):
    def test_meaning_finds_the_sentence_when_no_word_is_shared(self):
        def embed(texts):
            return [[1.0, 0.0] if "index" in t or "الفهرس" in t else [0.0, 1.0] for t in texts]

        hits = [(Chunk("a.txt", 0, "Cats sleep a lot. A B-tree is an index."), 1.0)]
        self.assertEqual(extractive_answer("وش نوع الفهرس؟", hits, embed, n=1), "A B-tree is an index.")

    def answer(self, text):
        return extractive_answer("وش نوع الفهرس؟", [(Chunk("a.txt", 0, text), 1.0)])

    def test_answer_ends_at_a_sentence(self):
        text = "Most databases use a B-tree. " * 30
        answer = self.answer(text)
        self.assertLessEqual(len(answer), 300)
        self.assertTrue(answer.endswith("B-tree."))

    def test_text_without_punctuation_is_cut_between_words(self):
        answer = self.answer("index " * 200)
        self.assertLessEqual(len(answer), 301)
        self.assertTrue(answer.endswith("index…"))


if __name__ == "__main__":
    unittest.main()
