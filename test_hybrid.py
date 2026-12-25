"""Tests for semantic and hybrid search. A fake embedder replaces the real model."""

import contextlib
import io
import unittest
from unittest import mock

import rag
from hybrid import AbstainHybridIndex, HybridIndex
from semantic import SemanticIndex, SentenceSemanticIndex

# The fake model knows two "meanings", written in English or Arabic.
CONCEPTS = [("car", "سيارة"), ("fruit", "تفاح")]


def fake_embed(texts):
    return [[float(any(word in text for word in words)) for words in CONCEPTS] for text in texts]


CHUNKS = [rag.Chunk("cars.txt", 0, "a car has wheels"), rag.Chunk("food.txt", 0, "a fruit is sweet")]


class FixedIndex:
    def __init__(self, ranking):
        self.chunks = ranking

    def search(self, query, k=3):
        return [(chunk, 1.0) for chunk in self.chunks][:k]


class SemanticTests(unittest.TestCase):
    def test_finds_meaning_without_shared_words(self):
        index = SemanticIndex(CHUNKS, fake_embed)
        self.assertEqual(index.search("سيارة")[0][0].source, "cars.txt")

    def test_no_chunks(self):
        self.assertEqual(SemanticIndex([], fake_embed).search("car"), [])


class HybridTests(unittest.TestCase):
    def test_semantic_fills_in_when_keywords_find_nothing(self):
        index = HybridIndex([rag.BM25Index(CHUNKS), SemanticIndex(CHUNKS, fake_embed)])
        self.assertEqual(index.search("تفاح")[0][0].source, "food.txt")

    def test_chunk_ranked_well_by_both_wins(self):
        a, b, c = [rag.Chunk(name, 0, name) for name in "abc"]
        index = HybridIndex([FixedIndex([a, b, c]), FixedIndex([c, a, b])])
        self.assertEqual([chunk.source for chunk, _ in index.search("q")], ["a", "c", "b"])


class SentenceSemanticTests(unittest.TestCase):
    def test_one_matching_sentence_is_not_hidden_by_the_rest_of_the_chunk(self):
        vectors = {"q": [1.0, 0.0], "Other. Answer.": [0.0, 1.0], "Other.": [0.0, 1.0],
                   "Answer.": [1.0, 0.0], "Close.": [0.3, 1.0]}
        chunks = [rag.Chunk("close.txt", 0, "Close."), rag.Chunk("mixed.txt", 0, "Other. Answer.")]
        embed = lambda texts: [vectors[t] for t in texts]
        self.assertEqual(SemanticIndex(chunks, embed).search("q")[0][0].source, "close.txt")
        self.assertEqual(SentenceSemanticIndex(chunks, embed).search("q")[0][0].source, "mixed.txt")

    def test_no_chunks(self):
        self.assertEqual(SentenceSemanticIndex([], fake_embed).search("car"), [])


class AbstainHybridTests(unittest.TestCase):
    def test_chunk_without_shared_words_is_not_punished(self):
        english = rag.Chunk("fruit.txt", 0, "a fruit is sweet")
        arabic = rag.Chunk("noise.txt", 0, "سعر السيارة مرتفع")
        index = AbstainHybridIndex(rag.BM25Index([arabic, english]), FixedIndex([english, arabic]))
        # BM25 matches only the Arabic chunk, on one of the two question words.
        self.assertEqual(index.search("سعر تفاح")[0][0].source, "fruit.txt")

    def test_without_any_shared_word_the_semantic_order_is_kept(self):
        index = AbstainHybridIndex(rag.BM25Index(CHUNKS), FixedIndex(CHUNKS[::-1]))
        self.assertEqual([c.source for c, _ in index.search("zzz")], ["food.txt", "cars.txt"])


class CommandLineTests(unittest.TestCase):
    def test_compare_prints_every_retriever(self):
        output = io.StringIO()
        with mock.patch("rag.load_embedder", return_value=fake_embed), contextlib.redirect_stdout(output):
            rag.main(["compare"])
        for name in rag.RETRIEVERS:
            self.assertIn(name, output.getvalue())

    def test_k_below_one_is_rejected(self):
        for k in ("0", "-1"):
            with self.subTest(k=k), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    rag.main(["-k", k, "ask", "model"])

    def test_missing_eval_file_gives_a_clear_message(self):
        with self.assertRaises(SystemExit) as caught:
            rag.main(["eval", "--eval-file", "no_such_file.json"])
        self.assertIn("Cannot read evaluation file", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
