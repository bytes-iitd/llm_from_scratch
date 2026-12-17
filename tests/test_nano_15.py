import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import train_nano_15 as training
from models.base import AryaModel
from models.nano_15 import AryaNano15
from tokenizer import encode, vocab_size


class Nano15Tests(unittest.TestCase):
    def test_parameters_and_memory(self):
        model = AryaNano15()
        self.assertEqual(sum(p.size for p in model.parameters().values()), 27097)
        self.assertEqual(model.chances([]).shape, (vocab_size,))
        self.assertAlmostEqual(model.chances([]).sum(), 1)
        np.testing.assert_allclose(model.chances([]), model.chances(encode("\n" * 8)))
        np.testing.assert_allclose(model.chances(encode("x12345678")), model.chances(encode("12345678")))
        self.assertFalse(np.allclose(model.chances(encode("hell")), model.chances(encode("ball"))))

    def test_batched_score_matches_character_by_character(self):
        model = AryaNano15()
        numbers = encode("Once upon a time. " * 61)
        self.assertAlmostEqual(model.confusion_on_numbers(numbers),
                               AryaModel.confusion_on_numbers(model, numbers))

    def test_learns_different_answers_with_same_suffix(self):
        model = AryaNano15()
        windows = [encode("abcdefgh"), encode("zbcdefgh")]
        targets = encode("df")
        for _ in range(60):
            model.train_step(windows, targets, 0.2)
        np.testing.assert_array_equal(model.forward(windows).argmax(axis=1), targets)

    def test_invalid_inputs(self):
        model = AryaNano15()
        for window in [[0] * 7, [-1] * 8, [vocab_size] * 8]:
            with self.assertRaises(ValueError):
                model.forward([window])
        with self.assertRaises(ValueError):
            model.train_step([[0] * 8], [0], 0)

    def test_checkpoint_round_trip_and_bad_shape(self):
        with TemporaryDirectory() as folder:
            model = AryaNano15()
            model.weights_file = Path(folder) / "weights.npz"
            model.train_step([encode("abcdefgh")], [1], 0.1)
            expected = model.chances([])
            model.save()
            model.output.bias[0] += 7
            model.load()
            np.testing.assert_array_equal(model.chances([]), expected)
            with np.load(model.weights_file) as saved:
                arrays = dict(saved)
            arrays["output_bias"] = np.zeros(2)
            np.savez(model.weights_file, **arrays)
            with self.assertRaises(ValueError):
                model.load()

    def test_partial_batch_and_validation_checkpoint(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            with (
                patch.object(training, "RUN_DIR", path),
                patch.object(training, "BATCH_SIZE", 3),
                patch.object(training, "EVALUATE_EVERY", 2),
                patch.object(training, "load_split", return_value=np.array(encode("hello world!!!?"))) as load,
                patch.object(AryaNano15, "weights_file", path / "model.npz"),
            ):
                training.train()
                self.assertEqual([c.args[0] for c in load.call_args_list], ["train", "validation"])
                config = json.loads((path / "config.json").read_text())
                samples = json.loads((path / "samples.json").read_text())
                self.assertEqual(list(samples), ["0", "2", "3"])
                model = AryaNano15()
                model.load()
                self.assertEqual(samples[str(config["best_step"])], training.sample_text(model))
