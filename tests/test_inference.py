import csv
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# The pytest executable can put tests/ on the import path without the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from examples.generate import generate
from inference import main, predict, print_metrics, read_inputs, read_labels, read_table
from model import VAE_attention
from schema import FEATURES, OUTCOMES


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class TableTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)

    def write(self, name, header, row, delimiter=","):
        path = self.directory / name
        with path.open("w", newline="") as f:
            csv.writer(f, delimiter=delimiter).writerows([header, row])
        return path

    def test_examples_are_reproducible(self):
        generate(self.directory)
        for file in ("inputs.csv", "outcomes.csv"):
            self.assertEqual((self.directory / file).read_bytes(), (EXAMPLES / file).read_bytes())
        x, ids = read_inputs(EXAMPLES / "inputs.csv")
        y = read_labels(EXAMPLES / "outcomes.csv", ids)
        self.assertEqual(x.shape, (12, 663))
        self.assertEqual(y.shape, (12, 6))
        self.assertTrue(np.all(y.min(axis=0) == 0) and np.all(y.max(axis=0) == 1))

    def test_index_boolean_tsv_and_column_order(self):
        row = ["TRUE", "FALSE"] + [0] * 660 + [3]
        path = self.write("inputs.csv", ["", *reversed(FEATURES)], ["a", *row])
        x, ids = read_inputs(path)
        self.assertEqual(ids.tolist(), ["a"])
        self.assertEqual(x.shape, (1, 663))
        np.testing.assert_allclose(x[0, [0, -2, -1]], np.log([4, 1, 2]), atol=1e-6)
        labels = self.write("labels.csv", ["", *OUTCOMES], ["a", 0, 1, 0, 1, 1, 0], "\t")
        np.testing.assert_array_equal(read_labels(labels, ids), [[0, 1, 0, 1, 1, 0]])
        with self.assertRaisesRegex(ValueError, "row IDs"):
            read_labels(labels, pd.Index(["b"], name="row_id"))

    def test_reject_invalid_data(self):
        for value in ("", "NaN", "inf", -1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                read_inputs(self.write("x.csv", FEATURES, [value] + [0] * 662))
        with self.assertRaisesRegex(ValueError, "663 columns"):
            read_inputs(self.write("x.csv", FEATURES[:-1], [0] * 662))
        with self.assertRaisesRegex(ValueError, "binary"):
            read_labels(self.write("y.csv", OUTCOMES, [0] * 5 + [2]), pd.RangeIndex(1))

    def test_single_class_is_reported(self):
        labels = np.array([[0] * 6, [0] + [1] * 5])
        with redirect_stdout(io.StringIO()) as log:
            print_metrics(labels, labels)
        self.assertIn("one class", log.getvalue())
        self.assertEqual(log.getvalue().count("1.0000"), 10)


class PredictionTests(unittest.TestCase):
    def test_matches_original_forward_offline(self):
        # Exercise the real architecture without network access or trained weights.
        torch.manual_seed(7)
        model = VAE_attention(z_dim=64).eval()
        x, _ = read_inputs(EXAMPLES / "inputs.csv")
        x = x[:3]
        with torch.no_grad():
            logits = model(x)[-1]
            reference = torch.stack(
                [logits[:, i, :2].softmax(dim=1)[:, 1] for i in range(6)], dim=1
            )
        scores = predict(model.train(), x, batch_size=2)
        self.assertEqual(scores.shape, (3, 6))
        self.assertTrue(((scores >= 0) & (scores <= 1)).all())
        np.testing.assert_allclose(scores, reference, atol=1e-5)

    @unittest.skipUnless(
        Path("checkpoints/model_fold0.pickle").is_file(),
        "Run the README quickstart to cache fold 0",
    )
    def test_published_fold0_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.csv"
            with redirect_stdout(io.StringIO()):
                main(["--output", str(path), "--batch-size", "5"])
            self.assertEqual(
                path.read_text().splitlines()[0],
                "cardiac,AF,arrest,DVT_PE,post_aki_status,total_blood",
            )
            scores = read_table(path, OUTCOMES)
            reference = read_table(EXAMPLES / "expected_fold0.csv", OUTCOMES)
            np.testing.assert_allclose(scores, reference, atol=1e-5)
