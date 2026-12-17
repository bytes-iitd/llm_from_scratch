import unittest

import numpy as np

from nn.functional import cross_entropy, one_hot, softmax
from tokenizer import encode, vocab_size


class FunctionalTests(unittest.TestCase):
    def test_one_hot_repeated_ids(self):
        ids = np.array([2, 0, 2], dtype=np.uint8)
        expected = [[0, 0, 1], [1, 0, 0], [0, 0, 1]]
        np.testing.assert_array_equal(one_hot(ids, 3), expected)

    def test_invalid_ids(self):
        for ids in ([-1], [3], [1.5], [[1]]):
            with self.assertRaises(ValueError):
                one_hot(ids, 3)
        with self.assertRaises(ValueError):
            cross_entropy([[0.2, 0.8]], [-1])

    def test_softmax_is_stable_and_normalizes_each_row(self):
        scores = [[2, 1, 0], [1000, 999, 998], [-1000, -1000, -1000]]
        with np.errstate(over="raise", invalid="raise"):
            probabilities = softmax(scores)
        np.testing.assert_allclose(probabilities[0], [0.665241, 0.244728, 0.090031], atol=1e-6)
        np.testing.assert_allclose(probabilities[1], probabilities[0])
        np.testing.assert_allclose(probabilities[2], [1 / 3] * 3)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)

    def test_cross_entropy_selects_one_target_per_row(self):
        probabilities = [[0.7, 0.3], [0.2, 0.8]]
        expected = (-np.log(0.7) - np.log(0.8)) / 2
        self.assertAlmostEqual(cross_entropy(probabilities, [0, 1]), expected)

    def test_zero_probability_is_safe(self):
        self.assertAlmostEqual(cross_entropy([[1, 0]], [1]), -np.log(1e-12))

    def test_invalid_batches(self):
        with self.assertRaises(ValueError):
            softmax([1, 2, 3])
        with self.assertRaises(ValueError):
            cross_entropy([[0.5, 0.5]], [0, 1])
        with self.assertRaises(ValueError):
            cross_entropy([[0.6, 0.6]], [0])

    def test_arya_initial_confusion(self):
        tokens = encode("hello")
        scores = np.zeros((len(tokens) - 1, vocab_size))
        loss = cross_entropy(softmax(scores), tokens[1:])
        self.assertAlmostEqual(loss, np.log(vocab_size))
        self.assertEqual(round(loss, 2), 4.29)
