"""Train Arya's neural bigram for one shuffled pass over TinyStories."""

import csv
import json
import time
from pathlib import Path

import numpy as np

from datasets.load_tinystories import load_split
from generate import generate
from models.nano_10 import AryaNano10
from nn.functional import cross_entropy, softmax

RUN_DIR = Path(__file__).resolve().parent / "runs" / "nano_10"
BATCH_SIZE = 512
SEED = 42
START_RATE = 10.0
END_RATE = 1.0
LOG_EVERY = 100
EVALUATE_EVERY = 500
PROMPTS = ["Hello, Arya!", "Once upon a time", "hell", "q"]


def get_batch(numbers, positions):
    """Pair each selected character with its original neighbor."""
    current = numbers[positions]
    following = numbers[positions + 1]
    return current, following


def evaluate(model, numbers):
    """Score a fixed validation sequence without updating any weights."""
    if len(numbers) < 2:
        raise ValueError("Evaluation needs at least two symbols.")
    # There are only 73 possible inputs. Compute each distribution once.
    table = softmax(model.linear.weights)
    probabilities = table[numbers[:-1]]
    return cross_entropy(probabilities, numbers[1:])


def sample_text(model):
    """Use a separate seed so sampling never changes the training order."""
    return {prompt: generate(model, prompt, how_many=80, seed=20) for prompt in PROMPTS}


def train():
    numbers = load_split("train")
    validation = load_split("validation")[:50_000]
    model = AryaNano10()
    rng = np.random.default_rng(SEED)

    # Shuffle starting positions, keeping each input and target together.
    pair_count = len(numbers) - 1
    positions = rng.permutation(pair_count)
    steps = (pair_count + BATCH_SIZE - 1) // BATCH_SIZE
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    config = {
        "seed": SEED, "batch_size": BATCH_SIZE, "steps": steps, "pairs": pair_count,
        "validation_symbols": len(validation), "sample_seed": 20, "sample_length": 80,
        "start_rate": START_RATE, "end_rate": END_RATE, "schedule": "linear",
        "log_every": LOG_EVERY, "evaluate_every": EVALUATE_EVERY,
    }
    (RUN_DIR / "config.json").write_text(json.dumps(config, indent=2))

    start = time.perf_counter()
    best_loss = evaluate(model, validation)
    best_step = 0
    best_weights = model.linear.weights.copy()
    samples = {0: sample_text(model)}
    initial_loss = evaluate(model, numbers[:BATCH_SIZE + 1])
    print(f"Step 0: train {initial_loss:.5f}, validation {best_loss:.5f}")
    with (RUN_DIR / "history.csv").open("w", newline="") as file:
        history = csv.writer(file)
        history.writerow(["step", "train_loss", "validation_loss", "learning_rate", "elapsed_seconds"])
        history.writerow([0, initial_loss, best_loss, START_RATE, 0])
        total_loss = 0.0
        examples = 0

        for step in range(1, steps + 1):
            offset = (step - 1) * BATCH_SIZE
            batch = positions[offset:offset + BATCH_SIZE]
            current, targets = get_batch(numbers, batch)

            # Take smaller steps near the end to reduce fluctuations.
            progress = (step - 1) / max(steps - 1, 1)
            rate = START_RATE + (END_RATE - START_RATE) * progress
            loss = model.train_step(current, targets, rate)
            total_loss += loss * len(batch)
            examples += len(batch)

            validation_loss = None
            if step % EVALUATE_EVERY == 0 or step == steps:
                validation_loss = evaluate(model, validation)
                samples[step] = sample_text(model)
                if validation_loss < best_loss:
                    best_loss = validation_loss
                    best_step = step
                    best_weights = model.linear.weights.copy()

            if step % LOG_EVERY == 0 or validation_loss is not None:
                average = total_loss / examples
                elapsed = time.perf_counter() - start
                history.writerow([step, average, validation_loss, rate, elapsed])
                print(f"Step {step}: train {average:.5f}", end="")
                print(f", validation {validation_loss:.5f}" if validation_loss is not None else "")
                total_loss = 0.0
                examples = 0

    model.linear.weights[:] = best_weights
    model.save()
    config.update(best_step=best_step, best_validation_loss=best_loss, elapsed_seconds=elapsed)
    (RUN_DIR / "config.json").write_text(json.dumps(config, indent=2))
    (RUN_DIR / "samples.json").write_text(json.dumps(samples, indent=2))
    print(f"Saved step {best_step} with validation loss {best_loss:.5f} in {elapsed:.1f} s.")


if __name__ == "__main__":
    train()
