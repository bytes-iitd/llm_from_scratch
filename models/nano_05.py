from pathlib import Path

import numpy as np

from tokenizer import stoi, vocab_size
from models.base import AryaModel


class AryaNano05(AryaModel):
    """ARYA-nano 0.5 — counts which symbol usually comes after each symbol (a bigram)."""

    name = "ARYA-nano 0.5"
    stage = "baby"
    brain_type = "bigram"
    description = "Counts which letter usually comes next. Remembers only the last letter."
    weights_file = Path(__file__).resolve().parent.parent / "weights" / "nano_05.npz"

    def __init__(self):
        # counts[a, b] = how many times symbol b came right after symbol a.
        # Start every cell at 1 ("add-one smoothing") so no symbol ever gets
        # a 0% chance. A 0% chance would make her confusion infinite.
        self.counts = np.ones((vocab_size, vocab_size))
        self.chance_table = self.make_chances()

    def make_chances(self):
        # Divide each row by its total so the chances in every row add up to 1.
        return self.counts / self.counts.sum(axis=1, keepdims=True)

    def train(self, numbers):
        """Read the training data once and count every pair of neighbours."""
        current = numbers[:-1]   # every symbol except the last
        following = numbers[1:]  # the symbol right after each of them

        # np.add.at adds 1 to counts[current[i], following[i]] for every i,
        # even when the same pair appears many times. No slow Python loop.
        np.add.at(self.counts, (current, following), 1)
        self.chance_table = self.make_chances()

    def chances(self, memory):
        # She only looks at the last symbol she read.
        # With an empty prompt she acts as if a new line just started.
        last = memory[-1] if len(memory) > 0 else stoi["\n"]
        return self.chance_table[last]

    def save(self):
        self.weights_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez(self.weights_file, counts=self.counts)

    def load(self):
        if not self.weights_file.exists():
            print(f"{self.name}: no weights yet, run train_nano_05.py. Using equal chances for now.")
            return
        self.counts = np.load(self.weights_file)["counts"]
        self.chance_table = self.make_chances()
