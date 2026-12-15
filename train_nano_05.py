"""Teach ARYA-nano 0.5 by counting symbol pairs in the training stories."""

import time

import numpy as np

from datasets.load_tinystories import load_split
from models.nano_05 import AryaNano05
from tokenizer import itos, stoi


def show_top(model, symbol, how_many=5):
    """Print the symbols she thinks are most likely after `symbol`."""
    chances = model.chances([stoi[symbol]])
    best = np.argsort(chances)[::-1][:how_many]
    guesses = ", ".join(f"{itos[n]!r} {chances[n]:.0%}" for n in best)
    print(f"after {symbol!r:<5} -> {guesses}")


if __name__ == "__main__":
    train = load_split("train")
    print(f"Training on {len(train):,} symbols...")

    arya = AryaNano05()
    start = time.time()
    arya.train(train)
    print(f"Done in {time.time() - start:.1f} s. Pairs counted: {int(arya.counts.sum() - arya.counts.size):,}")

    arya.save()
    print(f"Saved to {arya.weights_file}\n")

    for symbol in ["q", ".", " ", "t", "h"]:
        show_top(arya, symbol)
