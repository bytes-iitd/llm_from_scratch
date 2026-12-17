"""Build next-character examples without copying the entire dataset."""

import numpy as np

from tokenizer import stoi


def training_batch(numbers, starts, width):
    """A start of 0 and width of 3 turns 'abcd' into 'abc' and 'd'."""
    numbers = np.asarray(numbers)
    starts = np.asarray(starts)
    if width < 1 or numbers.ndim != 1:
        raise ValueError("Use a positive context width and a flat token sequence.")
    if starts.ndim != 1 or not np.issubdtype(starts.dtype, np.integer):
        raise ValueError("Expected a list of integer starting positions.")
    if np.any(starts < 0) or np.any(starts >= len(numbers) - width):
        raise ValueError("Each window needs one more character for its target.")

    # Each row starts at a different position. Add 0, 1, ..., width - 1.
    starts = starts.astype(np.intp, copy=False)
    positions = starts[:, None] + np.arange(width)
    return numbers[positions], numbers[starts + width]


def prompt_window(memory, width):
    """Fill missing positions on the left with the existing newline symbol."""
    if width < 1:
        raise ValueError("Context width must be positive.")
    recent = list(memory[-width:])
    padding = [stoi["\n"]] * (width - len(recent))
    return padding + recent
