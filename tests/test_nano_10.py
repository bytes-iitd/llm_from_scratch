import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from models.nano_10 import AryaNano10
from tokenizer import encode, stoi, vocab_size


class Nano10Tests(unittest.TestCase):
    def setUp(self):
        self.model = AryaNano10()

    def test_initial_predictions(self):
        logits = self.model.forward(encode("hell"))
        np.testing.assert_array_equal(logits, np.zeros((4, vocab_size)))
        probabilities = self.model.chances(encode("hell"))
        self.assertEqual(probabilities.shape, (vocab_size,))
        np.testing.assert_allclose(probabilities, 1 / vocab_size)

    def test_one_update_changes_only_the_q_row(self):
        loss = self.model.train_step(encode("q"), encode("u"), learning_rate=1.0)
        self.assertAlmostEqual(loss, np.log(vocab_size))
        expected = np.zeros((vocab_size, vocab_size))
        expected[stoi["q"], :] = -1 / vocab_size
        expected[stoi["q"], stoi["u"]] += 1
        np.testing.assert_allclose(self.model.linear.weights, expected)
        self.assertLess(self.model.confusion("qu"), loss)

    def test_repeated_inputs_share_the_update(self):
        self.model.train_step(encode("ll"), encode("lo"), learning_rate=2.0)
        row = self.model.linear.weights[stoi["l"]]
        self.assertAlmostEqual(row[stoi["l"]], 1 - 2 / vocab_size)
        self.assertAlmostEqual(row[stoi["o"]], 1 - 2 / vocab_size)
        self.assertAlmostEqual(row[stoi["e"]], -2 / vocab_size)

    def test_only_last_character_matters(self):
        self.model.train_step(encode("l\n"), encode("oh"), learning_rate=1.0)
        np.testing.assert_allclose(self.model.chances(encode("hell")), self.model.chances(encode("ball")))
        np.testing.assert_allclose(self.model.chances([]), self.model.chances(encode("\n")))

    def test_invalid_step_leaves_weights_unchanged(self):
        for rate in (0, -1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                self.model.train_step([0], [1], rate)
        with self.assertRaises(ValueError):
            self.model.train_step([0, 1], [2], 1.0)
        np.testing.assert_array_equal(self.model.linear.weights, 0)

    def test_save_and_load(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "weights" / "nano_10.npz"
            self.model.weights_file = path
            self.model.train_step(encode("q"), encode("u"), learning_rate=1.0)
            self.model.save()
            restored = AryaNano10()
            restored.weights_file = path
            restored.load()
            np.testing.assert_array_equal(restored.linear.weights, self.model.linear.weights)
