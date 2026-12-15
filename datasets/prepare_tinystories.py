"""Prepare TinyStories for Arya. Start reading at main() near the bottom."""

import hashlib
import json
import random
from pathlib import Path

from tokenizer import VOCAB, decode, encode


DATASET_NAME = "tinystories"
VERSION = "v1"
SEED = 42
TRAIN_RATIO = 0.90
VAL_RATIO = 0.05
TEST_RATIO = 0.05
SEPARATOR = "<|endoftext|>"

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT_DIR / "data" / DATASET_NAME
RAW_FILE = DATASET_DIR / "raw" / "tinystories.txt"
OUTPUT_DIR = DATASET_DIR / "processed" / VERSION
METADATA_FILE = DATASET_DIR / "metadata.json"

# This particular download begins halfway through a story.
TRUNCATED_START = "u don't have to be scared of the loud dog"

# Arya only knows the characters in VOCAB. Keep "don't" from becoming "dont".
REPLACEMENTS = {
    "“": '"',
    "”": '"',
    "‘": "'",
    "’": "'",
    "`": "'",
    "–": "-",
    "—": "-",
    "…": "...",
    "é": "e",
    "ñ": "n",
    "/": " ",
    # Some quotes in the source file appear as control characters.
    "\x92": "'",
    "\x93": '"',
    "\x94": '"',
}


def load_data(file_path):
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    return file_path.read_text(encoding="utf-8")


def split_stories(text):
    """Turn one long string into a list of nonempty stories."""
    stories = []
    lines = []

    for line in text.splitlines():
        if line == SEPARATOR:
            story = "\n".join(lines).strip()
            if story:
                stories.append(story)
            lines = []
        else:
            lines.append(line)

    # The last story may have no separator after it.
    last_story = "\n".join(lines).strip()
    if last_story:
        stories.append(last_story)

    return stories


def clean_story(story):
    """Fix unsupported characters and spacing while keeping paragraph breaks."""
    for old, new in REPLACEMENTS.items():
        story = story.replace(old, new)

    clean_lines = []
    for line in story.splitlines():
        # Splitting and joining turns "a   small   cat" into "a small cat".
        words = line.split()
        line = " ".join(words)

        # Skip decorative lines such as "========".
        if line and line.strip("=") == "":
            continue

        # Keep at most one blank line between paragraphs.
        if line == "" and clean_lines and clean_lines[-1] == "":
            continue

        clean_lines.append(line)

    return "\n".join(clean_lines).strip()


def validate_story(story):
    """Check that the tokenizer can read the whole story without losing text."""
    if not story.strip():
        raise ValueError("Empty story")

    for character in story:
        if character not in VOCAB:
            raise ValueError(f"Unsupported character: {character!r}")

    numbers = encode(story)
    restored_text = decode(numbers)
    if restored_text != story:
        raise ValueError("The text changed during encoding and decoding")


def clean_stories(stories):
    cleaned = []
    unsupported_count = 0
    empty_count = 0

    for number, story in enumerate(stories, start=1):
        for character in story:
            if character not in VOCAB:
                unsupported_count += 1

        result = clean_story(story)
        if not result:
            empty_count += 1
            continue

        try:
            validate_story(result)
        except ValueError as error:
            raise ValueError(f"Story {number}: {error}") from error

        cleaned.append(result)

    print(f"Unsupported characters before cleaning: {unsupported_count:,}")
    print("Unsupported characters after validation: 0")
    print(f"Empty stories removed during cleaning: {empty_count}")
    return cleaned


def remove_duplicates(stories):
    """Keep the first copy of each story in its original order."""
    seen = set()
    unique = []
    for story in stories:
        if story not in seen:
            seen.add(story)
            unique.append(story)
    return unique


def split_dataset(stories):
    """Shuffle whole stories so no story gets cut between two datasets."""
    total_ratio = TRAIN_RATIO + VAL_RATIO + TEST_RATIO
    if round(total_ratio, 10) != 1:
        raise ValueError("Split ratios must sum to 1")

    # With the same seed and input order, the same stories go into each split.
    shuffled = stories.copy()
    generator = random.Random(SEED)
    generator.shuffle(shuffled)

    total = len(shuffled)
    train_size = int(total * TRAIN_RATIO)
    validation_size = int(total * VAL_RATIO)
    validation_end = train_size + validation_size

    train = shuffled[:train_size]
    validation = shuffled[train_size:validation_end]
    test = shuffled[validation_end:]  # Include any stories left after rounding.
    return train, validation, test


def check_overlap(first, second, label):
    shared_stories = set(first).intersection(second)
    if shared_stories:
        raise ValueError(f"{label} share {len(shared_stories)} stories")
    print(f"{label} overlap check: PASS")


def save_dataset(stories, file_path):
    """Save stories with a marker between them so we can split them again."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    marker = "\n" + SEPARATOR + "\n"
    text = marker.join(stories)
    file_path.write_text(text, encoding="utf-8")

    saved_stories = split_stories(load_data(file_path))
    if saved_stories != stories:
        raise ValueError(f"Saved stories changed in {file_path}")
    print(f"Saved {file_path.name}: {len(stories):,} stories")


def find_unusual_endings(stories):
    # A story ending in "The End" may be fine. Flag it instead of deleting it.
    review = []
    for number, story in enumerate(stories, start=1):
        if story[-1] not in ".!?\"'":
            review.append(number)
    return review


def save_reports(metadata, splits, duplicates):
    counts = {}
    review = {}
    flagged = 0
    for name, stories in splits.items():
        counts[name] = len(stories)
        review[name] = find_unusual_endings(stories)
        flagged += len(review[name])

    review_file = OUTPUT_DIR / "review.json"
    review_file.write_text(json.dumps(review, indent=2) + "\n", encoding="utf-8")
    print(f"Unusual endings retained: {flagged} (see review.json)")

    if "versions" not in metadata:
        metadata["versions"] = {}

    metadata["versions"][VERSION] = {
        "raw_sha256": metadata["sha256"],
        "cleaning": "Normalize punctuation, accents and whitespace; remove decorative lines, empty stories, known initial fragment and exact duplicates.",
        "vocabulary": VOCAB,
        "split_method": "Shuffle whole stories with random.Random, assign remainder to test",
        "seed": SEED,
        "ratios": {"train": TRAIN_RATIO, "validation": VAL_RATIO, "test": TEST_RATIO},
        "story_counts": counts,
        "duplicates_removed": duplicates,
        "unusual_endings_retained": flagged,
    }
    METADATA_FILE.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main():
    # 1. Check the file's fingerprint before replacing an existing dataset.
    metadata = json.loads(load_data(METADATA_FILE))
    fingerprint = hashlib.sha256(RAW_FILE.read_bytes()).hexdigest()
    if fingerprint != metadata["sha256"]:
        raise ValueError("Raw file changed. Check the source before rebuilding v1.")

    # 2. Separate the stories before the tokenizer sees the marker.
    text = load_data(RAW_FILE)
    stories = split_stories(text)
    segments = text.count(SEPARATOR) + 1
    print(f"Preparing {DATASET_NAME} {VERSION} with {len(VOCAB)} symbols")
    print(f"Raw characters: {len(text):,}")
    print(f"Story segments: {segments:,}")
    print(f"Empty segments removed: {segments - len(stories)}")

    if stories and stories[0].startswith(TRUNCATED_START):
        stories.pop(0)
        print("Removed the incomplete first story.")

    # 3. Clean first because different spellings can become identical.
    cleaned = clean_stories(stories)
    unique = remove_duplicates(cleaned)
    duplicates = len(cleaned) - len(unique)
    print(f"Duplicates removed: {duplicates}")
    print(f"Clean stories: {len(unique):,}")

    # 4. Check that Arya won't be evaluated on stories she trained on.
    train, validation, test = split_dataset(unique)
    check_overlap(train, validation, "Train and validation")
    check_overlap(train, test, "Train and test")
    check_overlap(validation, test, "Validation and test")

    # 5. Save the text files and record how we produced them.
    splits = {"train": train, "validation": validation, "test": test}
    for name, stories in splits.items():
        save_dataset(stories, OUTPUT_DIR / f"{name}.txt")
    save_reports(metadata, splits, duplicates)
    print("Dataset ready for training.")


if __name__ == "__main__":
    main()
