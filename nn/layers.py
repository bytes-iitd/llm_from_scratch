"""Neural network layers for Arya."""

import numpy as np


class Linear:
    """One column of weights and an optional bias for each output neuron."""

    def __init__(self, in_features, out_features, *, bias=False, rng=None):
        if in_features <= 0 or out_features <= 0:
            raise ValueError("Input and output sizes must be positive.")

        self.in_features = in_features
        self.out_features = out_features

        # Each row represents one input feature, each column one output neuron.
        shape = (in_features, out_features)
        if rng is None:
            # Keep Day 3's zero initialization for the single-layer bigram.
            self.weights = np.zeros(shape)
        else:
            # Xavier initialization gives different hidden neurons different jobs.
            scale = np.sqrt(2 / (in_features + out_features))
            self.weights = rng.normal(0, scale, size=shape)
        self.bias = np.zeros(out_features) if bias else None

    def forward(self, inputs):
        """Return one row of raw scores per input example."""
        inputs = np.asarray(inputs, dtype=float)
        if inputs.ndim != 2:
            raise ValueError("Expected a matrix with one row per example.")
        if inputs.shape[1] != self.in_features:
            raise ValueError(f"Expected {self.in_features} input columns, got {inputs.shape[1]}.")

        # (batch, in_features) @ (in_features, out_features) -> (batch, out_features)
        scores = inputs @ self.weights
        if self.bias is not None:
            scores += self.bias
        return scores

    def backward(self, inputs, score_gradient):
        """Return the input gradient and store the parameter gradients."""
        self.weight_gradient = inputs.T @ score_gradient
        if self.bias is not None:
            self.bias_gradient = score_gradient.sum(axis=0)
        return score_gradient @ self.weights.T


class Embedding:
    """Each vocabulary entry owns one trainable row."""

    def __init__(self, vocab_size, dimension, rng):
        self.weights = rng.normal(0, 0.1, size=(vocab_size, dimension))

    def forward(self, ids):
        ids = np.asarray(ids)
        if not np.issubdtype(ids.dtype, np.integer):
            raise ValueError("Embeddings need integer token IDs.")
        if np.any(ids < 0) or np.any(ids >= len(self.weights)):
            raise ValueError("Token ID outside the vocabulary.")
        return self.weights[ids]

    def backward(self, ids, gradient):
        # Both l's in "hello" must add to the same row, even in one batch.
        self.weight_gradient = np.zeros_like(self.weights)
        np.add.at(self.weight_gradient, ids, gradient)


class Flatten:
    def forward(self, embeddings):
        # Preserve the batch and put each window's vectors side by side.
        return embeddings.reshape(len(embeddings), -1)

    def backward(self, embeddings, gradient):
        return gradient.reshape(embeddings.shape)


class Tanh:
    def forward(self, scores):
        return np.tanh(scores)

    def backward(self, output, gradient):
        return gradient * (1 - output ** 2)
