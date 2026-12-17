"""Day 4. Use the last eight characters to predict the next one."""

from pathlib import Path

import numpy as np

from datasets.context import prompt_window, training_batch
from models.base import AryaModel
from nn.functional import cross_entropy, softmax
from nn.layers import Embedding, Flatten, Linear, Tanh
from tokenizer import VOCAB, stoi, vocab_size


class AryaNano15(AryaModel):
    name = "ARYA-nano 1.5"
    stage = "baby"
    brain_type = "mlp"
    description = "Learns from the last eight characters. Try hell and ball."
    weights_file = Path(__file__).resolve().parents[1] / "weights" / "nano_15.npz"
    context_size = 8
    embedding_size = 16
    hidden_size = 128

    def __init__(self, seed=42):
        rng = np.random.default_rng(seed)
        self.embedding = Embedding(vocab_size, self.embedding_size, rng)
        self.flatten = Flatten()
        features = self.context_size * self.embedding_size
        self.hidden = Linear(features, self.hidden_size, bias=True, rng=rng)
        self.tanh = Tanh()
        self.output = Linear(self.hidden_size, vocab_size, bias=True, rng=rng)

    def parameters(self):
        """These five arrays hold everything Arya learns."""
        return {
            "embeddings": self.embedding.weights,
            "hidden_weights": self.hidden.weights,
            "hidden_bias": self.hidden.bias,
            "output_weights": self.output.weights,
            "output_bias": self.output.bias,
        }

    def _forward_batch(self, windows):
        if windows.ndim != 2 or windows.shape[1] != self.context_size:
            raise ValueError(f"Expected rows of {self.context_size} token IDs.")
        embeddings = self.embedding.forward(windows)  # (batch, 8, 16)
        inputs = self.flatten.forward(embeddings)    # (batch, 128)
        hidden = self.tanh.forward(self.hidden.forward(inputs))
        logits = self.output.forward(hidden)         # (batch, 73)
        return embeddings, inputs, hidden, logits

    def forward(self, windows):
        embeddings, inputs, hidden, logits = self._forward_batch(np.asarray(windows))
        return logits

    def chances(self, memory):
        window = prompt_window(memory, self.context_size)
        return softmax(self.forward([window]))[0]

    def loss_and_gradients(self, windows, targets):
        """Work backwards without changing any weights."""
        windows = np.asarray(windows)
        embeddings, inputs, hidden, logits = self._forward_batch(windows)
        probabilities = softmax(logits)
        loss = cross_entropy(probabilities, targets)

        # Subtract 1 at the correct letter in each row, then average once.
        gradient = probabilities.copy()
        gradient[np.arange(len(windows)), targets] -= 1
        gradient /= len(windows)

        gradient = self.output.backward(hidden, gradient)
        gradient = self.tanh.backward(hidden, gradient)
        gradient = self.hidden.backward(inputs, gradient)
        gradient = self.flatten.backward(embeddings, gradient)
        self.embedding.backward(windows, gradient)

        gradients = {
            "embeddings": self.embedding.weight_gradient,
            "hidden_weights": self.hidden.weight_gradient,
            "hidden_bias": self.hidden.bias_gradient,
            "output_weights": self.output.weight_gradient,
            "output_bias": self.output.bias_gradient,
        }
        return loss, gradients

    def train_step(self, windows, targets, learning_rate):
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("Use a finite, positive learning rate.")
        loss, gradients = self.loss_and_gradients(windows, targets)
        for name, parameter in self.parameters().items():
            parameter -= learning_rate * gradients[name]
        return loss

    def confusion_on_numbers(self, numbers):
        """Score positions 1 through N-1, exactly like the previous models."""
        if len(numbers) < 2:
            raise ValueError("Need at least two characters.")
        padding = [stoi["\n"]] * (self.context_size - 1)
        padded = np.concatenate([padding, numbers])
        total = 0.0
        predictions = len(numbers) - 1
        for start in range(0, predictions, 1024):
            positions = np.arange(start, min(start + 1024, predictions))
            windows, targets = training_batch(padded, positions, self.context_size)
            probabilities = softmax(self.forward(windows))
            total += cross_entropy(probabilities, targets) * len(targets)
        return total / predictions

    def save(self):
        self.weights_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez(self.weights_file, vocab=VOCAB, **self.parameters())

    def load(self):
        if not self.weights_file.exists():
            print(f"{self.name}: no saved weights. Run python train_nano_15.py.")
            return
        with np.load(self.weights_file, allow_pickle=False) as saved:
            if saved["vocab"].item() != VOCAB:
                raise ValueError("Checkpoint vocabulary does not match the tokenizer.")
            arrays = {}
            for name, parameter in self.parameters().items():
                value = saved[name]
                if value.shape != parameter.shape or not np.all(np.isfinite(value)):
                    raise ValueError(f"Invalid checkpoint array: {name}")
                arrays[name] = value
        for name, parameter in self.parameters().items():
            parameter[:] = arrays[name]
