"""Neural network layers for Arya."""

import numpy as np


class Linear:
    """Multiply a batch of inputs by a weight matrix, without a bias."""

    def __init__(self, in_features, out_features):
        if in_features <= 0 or out_features <= 0:
            raise ValueError("Input and output sizes must be positive.")

        self.in_features = in_features
        self.out_features = out_features

        # Each row represents one input feature, each column one output neuron.
        self.weights = np.zeros((in_features, out_features), dtype=float)

    def forward(self, inputs):
        """Return one row of raw scores per input example."""
        inputs = np.asarray(inputs, dtype=float)
        if inputs.ndim != 2:
            raise ValueError("Expected a matrix with one row per example.")
        if inputs.shape[1] != self.in_features:
            raise ValueError(f"Expected {self.in_features} input columns, got {inputs.shape[1]}.")

        # (batch, in_features) @ (in_features, out_features) -> (batch, out_features)
        return inputs @ self.weights
