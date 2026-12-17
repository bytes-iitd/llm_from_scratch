import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import train_nano_10 as training
from models.nano_10 import AryaNano10
from tokenizer import encode


class TrainingTests(unittest.TestCase):
    def test_shuffled_pairs_keep_their_neighbors(self):
        numbers = np.array(encode("hello"), dtype=np.uint8)
        current, targets = training.get_batch(numbers, np.array([3, 0, 2, 1]))
        np.testing.assert_array_equal(current, encode("lhle"))
        np.testing.assert_array_equal(targets, encode("oell"))

    def test_validation_matches_model_without_changing_weights(self):
        model = AryaNano10()
        model.train_step(encode("hell"), encode("ello"), learning_rate=1)
        before = model.linear.weights.copy()
        loss = training.evaluate(model, np.array(encode("hello")))
        self.assertAlmostEqual(loss, model.confusion("hello"))
        np.testing.assert_array_equal(model.linear.weights, before)

    def test_short_run_includes_last_partial_batch_and_saves_best_step(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            numbers = np.array(encode("quququ"), dtype=np.uint8)
            with (
                patch.object(training, "RUN_DIR", path),
                patch.object(training, "BATCH_SIZE", 2),
                patch.object(training, "EVALUATE_EVERY", 2),
                patch.object(training, "load_split", return_value=numbers) as load,
                patch.object(AryaNano10, "weights_file", path / "test.npz"),
            ):
                training.train()
                self.assertEqual([call.args[0] for call in load.call_args_list], ["train", "validation"])
                model = AryaNano10()
                model.load()
                config = json.loads((path / "config.json").read_text())
                samples = json.loads((path / "samples.json").read_text())
                with (path / "history.csv").open() as history:
                    rows = list(csv.DictReader(history))
                self.assertEqual(config["steps"], 3)
                self.assertEqual(list(samples), ["0", "2", "3"])
                self.assertEqual(samples[str(config["best_step"])], training.sample_text(model))
                losses = [float(row["validation_loss"]) for row in rows]
                self.assertAlmostEqual(min(losses), training.evaluate(model, numbers))
