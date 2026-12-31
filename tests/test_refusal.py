"""Tests for refusing to answer when the re-ranker finds no good evidence."""

import os
import unittest
from unittest import mock

from askfiles.llm import answer_question
from askfiles.loader import Chunk
from askfiles.rerank import RERANK_MIN_SCORE, RerankIndex

CHUNK = Chunk("a.txt", 0, "Git stores history as commits.")


class FirstStage:
    chunks = [CHUNK]

    def search(self, query, k):
        return [(CHUNK, 1.0)]


def rerank_index(score):
    return RerankIndex(FirstStage(), lambda query, texts: [score for _ in texts])


@mock.patch.dict(os.environ, {}, clear=True)
class RefusalTest(unittest.TestCase):
    def test_score_at_threshold_is_answered(self):
        result = answer_question("What does Git store?", rerank_index(RERANK_MIN_SCORE))
        self.assertEqual(result["mode"], "extractive")
        self.assertTrue(result["sources"])

    def test_score_below_threshold_is_refused_without_sources(self):
        with mock.patch("askfiles.llm.call_llm") as call_llm:
            result = answer_question("What does Git store?", rerank_index(RERANK_MIN_SCORE - 0.01))
        self.assertEqual((result["mode"], result["sources"]), ("none", []))
        call_llm.assert_not_called()

    def test_search_still_returns_low_scoring_chunks(self):
        # The benchmark ranks with search(), so refusing must not change it.
        self.assertEqual(len(rerank_index(RERANK_MIN_SCORE - 5).search("Git")), 1)

    def test_no_hits_is_not_evidence(self):
        self.assertFalse(rerank_index(0).has_evidence([]))


if __name__ == "__main__":
    unittest.main()
