import tempfile
import unittest
from pathlib import Path

from evaluation import (
    bootstrap_delta, evaluate, f1, lcs_length, markdown_report,
    ngram_counts, score, tokenize, validate_rows, save_json,
)
from train import parameter_counts, prompt


def record(ident="1", pred="hello world", ref="hello world"):
    return {"id": ident, "reference": ref, "predictions": {"baseline": pred, "lora": ref}}


class MetricTests(unittest.TestCase):
    def test_identical(self):
        self.assertEqual(score("The cat sat", "the cat sat."), {"rouge1": 1, "rouge2": 1, "rougeL": 1})

    def test_nonoverlap(self):
        self.assertEqual(score("blue sky", "red car"), {"rouge1": 0, "rouge2": 0, "rougeL": 0})

    def test_empty(self):
        self.assertEqual(score("", ""), {"rouge1": 0, "rouge2": 0, "rougeL": 0})

    def test_multiset_overlap(self):
        self.assertAlmostEqual(score("a a a", "a")["rouge1"], 0.5)

    def test_order(self):
        actual = score("one two three", "three two one")
        self.assertEqual(actual["rouge1"], 1)
        self.assertEqual(actual["rouge2"], 0)
        self.assertAlmostEqual(actual["rougeL"], 1 / 3)

    def test_lcs_linear_space(self):
        self.assertEqual(lcs_length(["a", "b", "c"], ["b", "c"]), 2)
        self.assertEqual(lcs_length(["b", "c"], ["a", "b", "c"]), 2)

    def test_tokenization(self):
        self.assertEqual(tokenize("HELLO, world!"), ["hello", "world"])

    def test_macro_mean_and_bootstrap(self):
        output = evaluate([record("1"), record("2", "nothing", "something else")])
        self.assertEqual(output["examples"], 2)
        self.assertAlmostEqual(output["methods"]["baseline"]["rougeL"], .5)
        self.assertAlmostEqual(output["paired_rougeL_deltas"]["lora vs baseline"]["mean_delta"], .5)

    def test_duplicate_record_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_rows([record(), record()])

    def test_mismatched_method_rejected(self):
        other = {"id": "2", "reference": "yes", "predictions": {"baseline": "yes"}}
        with self.assertRaisesRegex(ValueError, "All methods"):
            evaluate([record(), other])

    def test_empty_rows_rejected(self):
        with self.assertRaises(ValueError):
            evaluate([])

    def test_nontext_rejected(self):
        with self.assertRaises(ValueError):
            evaluate([record(pred=None)])

    def test_bootstrap_reproducible(self):
        self.assertEqual(bootstrap_delta([0, 1, -1]), bootstrap_delta([0, 1, -1]))

    def test_bootstrap_constant(self):
        self.assertEqual(bootstrap_delta([.25] * 3),
                         {"mean_delta": .25, "ci95_low": .25, "ci95_high": .25})

    def test_report_and_output(self):
        report = evaluate([record()])
        self.assertIn("| baseline | 1.0000 | 1.0000 | 1.0000 |", markdown_report(report))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "report.json"
            save_json(path, report)
            self.assertTrue(path.is_file())

    def test_parameter_counts(self):
        class P:
            def __init__(self, n, trainable):
                self.n = n
                self.requires_grad = trainable
            def numel(self):
                return self.n
        class Model:
            def parameters(self):
                return [P(100, False), P(5, True)]
        self.assertEqual(parameter_counts(Model()), {"total_parameters": 105, "trainable_parameters": 5})

    def test_prompt(self):
        self.assertIn("example dialogue", prompt("example dialogue"))


if __name__ == "__main__":
    unittest.main()
