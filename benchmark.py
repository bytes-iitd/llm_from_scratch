"""Score every Arya model on the same test symbols. Lower confusion = smarter."""

import time

import numpy as np

from datasets.load_tinystories import BENCHMARK_SIZE, load_benchmark
from models.registry import ALL_MODELS
from tokenizer import vocab_size


if __name__ == "__main__":
    numbers = load_benchmark()
    print(f"Benchmark: first {BENCHMARK_SIZE:,} test symbols ({len(numbers) - 1:,} predictions)")
    print(f"Pure guessing would score ln({vocab_size}) = {np.log(vocab_size):.2f}\n")

    for model in ALL_MODELS:
        start = time.time()
        score = model.confusion_on_numbers(numbers)
        print(f"{model.name:<15} {model.brain_type:<8} confusion {score:.5f}   ({time.time() - start:.1f} s)")
