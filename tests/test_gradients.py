import unittest

import numpy as np

from models.nano_15 import AryaNano15
from nn.gradcheck import check_gradients, numerical_gradient
from nn.layers import Embedding, Flatten, Linear, Tanh
from tokenizer import encode


class GradientTests(unittest.TestCase):
    def test_linear_input_weights_and_bias(self):
        layer = Linear(3, 2, bias=True, rng=np.random.default_rng(1))
        x = np.array([[1., 2., 3.], [2., 3., 4.]])
        gradient = np.array([[1., -2.], [3., 1.]])
        dx = layer.backward(x, gradient)

        def loss():
            return np.sum(layer.forward(x) * gradient)

        for parameter, expected in [(x, dx), (layer.weights, layer.weight_gradient),
                                    (layer.bias, layer.bias_gradient)]:
            for index in np.ndindex(parameter.shape):
                self.assertAlmostEqual(numerical_gradient(loss, parameter, index), expected[index])

    def test_flatten_and_tanh(self):
        x = np.array([[[1., -1.], [0., 0.2]]])
        flatten = Flatten()
        activation = Tanh()
        output = activation.forward(flatten.forward(x))
        self.assertEqual(output.shape, (1, 4))
        dx = flatten.backward(x, activation.backward(output, np.ones_like(output)))
        for index in np.ndindex(x.shape):
            slope = numerical_gradient(lambda: np.tanh(x).sum(), x, index)
            self.assertAlmostEqual(dx[index], slope)

    def test_repeated_letters_add_and_reset(self):
        layer = Embedding(3, 2, np.random.default_rng(1))
        ids = np.array([[1, 1], [2, 1]])
        for _ in range(2):
            layer.backward(ids, np.ones((2, 2, 2)))
            np.testing.assert_array_equal(layer.weight_gradient, [[0, 0], [3, 3], [1, 1]])

    def test_whole_model(self):
        model = AryaNano15()
        windows = [encode("hello he"), encode("hello he"), encode("Once upo")]
        before = model.forward(windows)
        errors = check_gradients(model, windows, encode("lln"))
        self.assertEqual(set(errors), set(model.parameters()))
        np.testing.assert_array_equal(before, model.forward(windows))
