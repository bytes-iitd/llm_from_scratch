import unittest

import numpy as np

from nn.functional import cross_entropy, one_hot, softmax
from nn.layers import Linear
from tokenizer import encode, vocab_size


class LinearTests(unittest.TestCase):
    def test_initial_weights(self):
        layer = Linear(3, 5)
        self.assertEqual(layer.weights.shape, (3, 5))
        np.testing.assert_array_equal(layer.weights, np.zeros((3, 5)))

    def test_zero_weights_give_zero_scores(self):
        layer = Linear(3, 5)
        scores = layer.forward(np.ones((10, 3)))
        np.testing.assert_array_equal(scores, np.zeros((10, 5)))

    def test_one_hot_input_selects_a_weight_row(self):
        layer = Linear(3, 3)
        layer.weights[:] = [
            [0.2, -0.3, 0.5],
            [0.1, 0.8, -0.2],
            [-0.4, 0.2, 0.7],
        ]
        scores = layer.forward(one_hot([1], 3))
        np.testing.assert_allclose(scores, [[0.1, 0.8, -0.2]])

    def test_multiple_active_features(self):
        layer = Linear(2, 3)
        layer.weights[:] = [[1, 2, 3], [4, 5, 6]]
        scores = layer.forward([[2, 1], [1, -1]])
        np.testing.assert_allclose(scores, [[6, 9, 12], [-3, -3, -3]])

    def test_invalid_dimensions(self):
        with self.assertRaises(ValueError):
            Linear(0, 3)
        with self.assertRaises(ValueError):
            Linear(3, -1)
        layer = Linear(3, 5)
        with self.assertRaises(ValueError):
            layer.forward([0, 1, 0])
        with self.assertRaises(ValueError):
            layer.forward([[0, 1]])

    def test_arya_initial_confusion(self):
        tokens = encode("hello")
        inputs = one_hot(tokens[:-1], vocab_size)
        targets = tokens[1:]
        layer = Linear(vocab_size, vocab_size)
        logits = layer.forward(inputs)
        probabilities = softmax(logits)
        loss = cross_entropy(probabilities, targets)
        self.assertEqual(logits.shape, (4, vocab_size))
        np.testing.assert_allclose(probabilities, 1 / vocab_size)
        self.assertAlmostEqual(loss, np.log(vocab_size))
