"""Tests for the benchmark tool and the benchmark files."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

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


class RunTests(unittest.TestCase):
    chunks = [rag.Chunk("a.txt", 0, "alpha beta"), rag.Chunk("b.txt", 0, "gamma delta")]

    def test_ranks_are_grouped_by_category(self):
        items = [item("alpha"), item("gamma", category="paraphrase")]
        report = benchmark.run(rag.BM25Index(self.chunks), items)
        self.assertEqual(report["ranks"], [1, None])
        self.assertEqual(report["groups"]["all"]["recall@1"], 0.5)
        self.assertEqual(report["groups"]["direct"]["recall@1"], 1.0)
        self.assertEqual(report["groups"]["paraphrase"]["recall@1"], 0.0)
        self.assertNotIn("ar_to_en", report["groups"])


class CommandTests(unittest.TestCase):
    """Runs the command on a tiny temporary benchmark, never on the real questions."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "benchmark"
        (self.root / "docs").mkdir(parents=True)
        (self.root / "docs" / "a.txt").write_text("alpha beta", encoding="utf-8")
        self.write("dev", [item("alpha")])
        self.write("test", [item("beta")])
        patch = mock.patch.object(benchmark, "BENCHMARK", self.root)
        patch.start()
        self.addCleanup(patch.stop)

    def write(self, split, items):
        (self.root / f"{split}.json").write_text(json.dumps(items), encoding="utf-8")

    def command(self, *args):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = benchmark.main(list(args))
        return code, output.getvalue()

    def test_check(self):
        code, output = self.command("check")
        self.assertEqual(code, 0)
        self.assertIn("1 dev and 1 test", output)

    def test_each_split_is_saved_to_its_own_file(self):
        for split in ("dev", "test"):
            self.assertEqual(self.command("run", "--split", split)[0], 0)
            saved = json.loads((self.root / f"results_{split}.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["bm25"]["ranks"], [1])

    def test_invalid_questions_stop_the_run(self):
        self.write("test", [item("beta", text="missing")])
        code, output = self.command("run")
        self.assertEqual(code, 1)
        self.assertIn("test #1", output)
        self.assertFalse((self.root / "results_dev.json").exists())

    def test_empty_split_gives_a_clear_message(self):
        self.write("test", [])
        with self.assertRaises(SystemExit) as caught:
            self.command("run", "--split", "test")
        self.assertIn("empty", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
