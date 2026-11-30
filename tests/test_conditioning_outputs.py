"""Keep legacy comparisons strict while allowing validation metadata."""
import importlib.util
from pathlib import Path
import unittest

import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "experiments/conditioning/check_outputs.py"
spec = importlib.util.spec_from_file_location("conditioning_check_outputs", SCRIPT)
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)


class ConditioningOutputTests(unittest.TestCase):
    def setUp(self):
        self.expected = pd.DataFrame({
            "train_delta": [0.0], "train_full_finite": [True], "val_r2": [0.9],
        })
        self.actual = self.expected.assign(selection="validation")

    def test_legacy_and_current_schemas(self):
        checker.compare_table(self.expected, self.expected)
        checker.compare_table(self.actual, self.expected)
        checker.compare_table(self.actual, self.actual)
        checker.compare_table(
            self.actual.assign(val_r2=0.9 + 1e-12), self.expected
        )

    def test_wrong_or_missing_selection_metadata(self):
        for value in ("train", None, ""):
            with self.subTest(value=value), self.assertRaises(AssertionError):
                checker.compare_table(
                    self.actual.assign(selection=value), self.expected
                )
        with self.assertRaises(AssertionError):
            checker.compare_table(self.expected, self.actual)

    def test_schema_and_numerical_errors_remain_visible(self):
        invalid = [
            self.actual.drop(columns="train_full_finite"),
            self.actual.assign(unexpected=1),
            self.actual.assign(val_r2=0.8),
            self.actual.assign(train_full_finite=False),
            self.actual[self.actual.columns[::-1]],
        ]
        for actual in invalid:
            with self.subTest(columns=list(actual)), self.assertRaises(AssertionError):
                checker.compare_table(actual, self.expected)
