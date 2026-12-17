"""Arya's first neural bigram model."""

from pathlib import Path

import numpy as np

from models.base import AryaModel
from nn.functional import cross_entropy, one_hot, softmax
from nn.layers import Linear
from tokenizer import stoi, vocab_size


class AryaNano10(AryaModel):
    """Learn next-character scores from mistakes, using one character of context."""

    name = "ARYA-nano 1.0"
    stage = "baby"
    brain_type = "neural_bigram"
    description = "Learns by gradient descent. Only the last character affects the next guess."
    weights_file = Path(__file__).resolve().parent.parent / "weights" / "nano_10.npz"

    def __init__(self):
        self.linear = Linear(vocab_size, vocab_size)

    def _forward_batch(self, current_ids):
        """Keep the input matrix too, because training needs it for the gradient."""
        inputs = one_hot(current_ids, vocab_size)
        logits = self.linear.forward(inputs)
        return inputs, logits

    def forward(self, current_ids):
        """Return one row of raw scores per current character."""
        inputs, logits = self._forward_batch(current_ids)
        return logits

    def chances(self, memory):
        """Return the one-dimensional probability vector used by generate.py."""
        last = memory[-1] if len(memory) > 0 else stoi["\n"]
        logits = self.forward([last])
        probabilities = softmax(logits)
        return probabilities[0]

    def train_step(self, current_ids, target_ids, learning_rate):
        """Update the weights once and return the mean loss before the update."""
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("The learning rate must be finite and positive.")

        # 1. Predict the next symbol for each example and measure the mistakes.
        inputs, logits = self._forward_batch(current_ids)
        probabilities = softmax(logits)
        loss = cross_entropy(probabilities, target_ids)

        # 2. Gradient of mean softmax cross-entropy with respect to the scores.
        targets = one_hot(target_ids, vocab_size)
        batch_size = len(current_ids)
        logit_gradient = (probabilities - targets) / batch_size

        # 3. Combine contributions from all examples, including repeated letters.
        weight_gradient = inputs.T @ logit_gradient

        # 4. Move the weights in the direction that reduces the loss locally.
        self.linear.weights -= learning_rate * weight_gradient
        return loss

    def save(self):
        """Save the learned scores. Softmax can rebuild the probabilities."""
        self.weights_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez(self.weights_file, weights=self.linear.weights)

    def load(self):
        """Keep the current weights if no saved model exists yet."""
        if not self.weights_file.exists():
            print(f"{self.name}: no saved weights found. Keeping current weights.")
            return

        with np.load(self.weights_file, allow_pickle=False) as saved:
            weights = saved["weights"]
        if weights.shape != self.linear.weights.shape or not np.all(np.isfinite(weights)):
            raise ValueError("Expected a finite weight matrix matching the vocabulary.")
        self.linear.weights[:] = weights
