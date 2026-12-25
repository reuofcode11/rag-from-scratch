"""Tests for the benchmark tool and the benchmark files."""

import unittest

import benchmark
import rag


def item(question="q", text="alpha beta", category="direct"):
    return {"question": question, "expected_source": "a.txt",
            "expected_text": text, "category": category}


class MetricTests(unittest.TestCase):
    def test_metrics_maths(self):
        m = benchmark.summarize([1, 3, None, 5])
        self.assertEqual(m["recall@1"], 0.25)
        self.assertEqual(m["recall@3"], 0.5)
        self.assertEqual(m["recall@5"], 0.75)
        self.assertAlmostEqual(m["mrr@5"], (1 + 1 / 3 + 1 / 5) / 4)
        self.assertAlmostEqual(m["ndcg@5"], (1 + 0.5 + 0.38685) / 4, places=4)


class CheckTests(unittest.TestCase):
    chunks = [rag.Chunk("a.txt", 0, "Alpha  beta gamma")]

    def test_valid_item(self):
        self.assertEqual(benchmark.check({"dev": [item()]}, self.chunks), [])

    def test_wrong_text_and_category_are_reported(self):
        problems = benchmark.check({"dev": [item(text="delta", category="x")]}, self.chunks)
        self.assertEqual(len(problems), 2)

    def test_dev_question_may_not_appear_in_test(self):
        problems = benchmark.check({"dev": [item()], "test": [item()]}, self.chunks)
        self.assertIn("same question", problems[0])

    def test_project_benchmark_is_valid(self):
        chunks = rag.load_index(benchmark.BENCHMARK / "docs").chunks
        splits = {s: benchmark.load_split(s) for s in ("dev", "test")}
        self.assertEqual(benchmark.check(splits, chunks), [])


if __name__ == "__main__":
    unittest.main()
