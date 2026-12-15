"""Load the prepared TinyStories splits as arrays of numbers Arya can learn from."""

import numpy as np

from datasets.prepare_tinystories import OUTPUT_DIR, ROOT_DIR, VERSION, split_stories
from tokenizer import decode, encode, vocab_size


# The saved arrays depend on the vocabulary, so the folder name records it.
TOKEN_DIR = ROOT_DIR / "data" / "tinystories" / "tokenized" / f"char_{vocab_size}" / VERSION

# A blank line tells Arya that a new story begins.
STORY_BREAK = "\n\n"

# Every model is scored on these first test symbols, so scores can be compared.
BENCHMARK_SIZE = 50_000


def tokenize_split(name):
    """Read one split, join its stories and turn the text into numbers."""
    text_file = OUTPUT_DIR / f"{name}.txt"
    if not text_file.exists():
        raise FileNotFoundError(f"{text_file} is missing. Run: python -m datasets.prepare_tinystories")

    # Split on the marker first. Otherwise encode() would drop "<" and "|"
    # but keep the letters, and Arya would learn the fake word "endoftext".
    stories = split_stories(text_file.read_text(encoding="utf-8"))
    text = STORY_BREAK.join(stories)

    # 73 symbols fit in one byte, so uint8 uses 8 times less memory than int64.
    return np.array(encode(text), dtype=np.uint8)


def load_split(name):
    """Return the numbers for "train", "validation" or "test". Saved after the first run."""
    array_file = TOKEN_DIR / f"{name}.npy"
    if array_file.exists():
        return np.load(array_file)

    numbers = tokenize_split(name)
    TOKEN_DIR.mkdir(parents=True, exist_ok=True)
    np.save(array_file, numbers)
    return numbers


def load_benchmark():
    """The fixed slice of test data used to score every Arya model."""
    return load_split("test")[:BENCHMARK_SIZE]


if __name__ == "__main__":
    for name in ["train", "validation", "test"]:
        numbers = load_split(name)
        print(f"{name:<10} {len(numbers):>11,} symbols  (biggest number: {numbers.max()})")

    train = load_split("train")
    print("\nFirst 20 numbers:", train[:20].tolist())
    print("As text:", repr(decode(train[:20])))
    print("Contains 'endoftext':", "endoftext" in decode(train[:200_000]))
