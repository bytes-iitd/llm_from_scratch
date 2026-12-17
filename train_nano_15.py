"""Train the Day 4 MLP on one shuffled pass over TinyStories."""

import csv
import json
import time
from pathlib import Path

import numpy as np

from datasets.context import training_batch
from datasets.load_tinystories import load_split
from generate import generate
from models.nano_15 import AryaNano15

RUN_DIR = Path(__file__).resolve().parent / "runs" / "nano_15"
BATCH_SIZE = 512
SEED = 42
START_RATE = 0.5
END_RATE = 0.05
LOG_EVERY = 100
EVALUATE_EVERY = 1000


def sample_text(model):
    prompts = ["Hello, Arya!", "Once upon a time", "hell", "ball", "chai", "q"]
    return {prompt: generate(model, prompt, how_many=80, seed=20) for prompt in prompts}


def train():
    numbers = load_split("train")
    validation = load_split("validation")[:50_000]
    model = AryaNano15(seed=SEED)
    examples = len(numbers) - model.context_size
    if examples < 1:
        raise ValueError("Training needs at least one full window and its target.")
    # Shuffle positions instead of characters so each window stays intact.
    starts = np.random.default_rng(SEED).permutation(examples)
    steps = (examples + BATCH_SIZE - 1) // BATCH_SIZE
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    samples = {0: sample_text(model)}
    best_loss = model.confusion_on_numbers(validation)
    best_step = 0
    model.save()
    start = time.perf_counter()
    with (RUN_DIR / "history.csv").open("w", newline="") as file:
        history = csv.writer(file)
        history.writerow(["step", "train_loss", "validation_loss", "learning_rate", "elapsed_seconds"])
        history.writerow([0, None, best_loss, START_RATE, 0])
        total_loss = 0.0
        seen = 0
        for step in range(1, steps + 1):
            offset = (step - 1) * BATCH_SIZE
            batch = starts[offset:offset + BATCH_SIZE]
            windows, targets = training_batch(numbers, batch, model.context_size)
            progress = (step - 1) / max(1, steps - 1)
            rate = START_RATE + (END_RATE - START_RATE) * progress
            loss = model.train_step(windows, targets, rate)
            total_loss += loss * len(batch)
            seen += len(batch)

            validation_loss = None
            if step % EVALUATE_EVERY == 0 or step == steps:
                validation_loss = model.confusion_on_numbers(validation)
                samples[step] = sample_text(model)
                if validation_loss < best_loss:
                    best_loss = validation_loss
                    best_step = step
                    model.save()

            if step % LOG_EVERY == 0 or validation_loss is not None:
                elapsed = time.perf_counter() - start
                history.writerow([step, total_loss / seen, validation_loss, rate, elapsed])
                print(f"Step {step}/{steps}  train {total_loss / seen:.4f}  best validation {best_loss:.4f}")
                total_loss = 0.0
                seen = 0

    config = {
        "seed": SEED, "steps": steps, "examples": examples, "batch_size": BATCH_SIZE,
        "context_size": model.context_size, "embedding_size": model.embedding_size,
        "hidden_size": model.hidden_size, "validation_symbols": len(validation),
        "start_rate": START_RATE, "end_rate": END_RATE, "schedule": "linear",
        "best_step": best_step, "best_validation_loss": best_loss,
        "elapsed_seconds": elapsed, "sample_seed": 20, "evaluate_every": EVALUATE_EVERY,
    }
    (RUN_DIR / "config.json").write_text(json.dumps(config, indent=2))
    (RUN_DIR / "samples.json").write_text(json.dumps(samples, indent=2))
    print(f"Best checkpoint at step {best_step}, validation loss {best_loss:.5f}.")


if __name__ == "__main__":
    train()
