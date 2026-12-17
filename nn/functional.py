"""Each row represents one example, and each column represents one symbol."""

import numpy as np


def _check_ids(ids, vocab_size):
    """Reject invalid IDs before NumPy can treat -1 as the last column."""
    if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("Expected a one-dimensional array of integer token IDs.")
    if np.any(ids < 0) or np.any(ids >= vocab_size):
        raise ValueError("Token ID outside the vocabulary.")


def one_hot(token_ids, vocab_size):
    """Turn a batch of token IDs into rows with one 1 and zeros elsewhere."""
    token_ids = np.asarray(token_ids)
    _check_ids(token_ids, vocab_size)

    encoded = np.zeros((len(token_ids), vocab_size), dtype=float)
    for row, token_id in enumerate(token_ids):
        encoded[row, token_id] = 1.0
    return encoded


def softmax(logits):
    """Convert each row of raw scores into probabilities that sum to 1."""
    logits = np.asarray(logits, dtype=float)
    if logits.ndim != 2 or logits.shape[1] == 0:
        raise ValueError("Expected a matrix of scores with at least one column.")
    if not np.all(np.isfinite(logits)):
        raise ValueError("Scores must be finite.")

    # Subtracting the largest score keeps the biggest exponential at 1.
    row_max = np.max(logits, axis=1, keepdims=True)
    shifted = logits - row_max
    weights = np.exp(shifted)
    row_totals = np.sum(weights, axis=1, keepdims=True)
    return weights / row_totals


def cross_entropy(probabilities, targets):
    """Return the average loss in nats for one correct token ID per row."""
    probabilities = np.asarray(probabilities, dtype=float)
    targets = np.asarray(targets)
    if probabilities.ndim != 2 or len(probabilities) == 0:
        raise ValueError("Expected a nonempty matrix of probabilities.")
    _check_ids(targets, probabilities.shape[1])
    if len(targets) != len(probabilities):
        raise ValueError("Each prediction needs one target ID.")
    if not np.all((probabilities >= 0) & (probabilities <= 1)):
        raise ValueError("Probabilities must be between 0 and 1.")
    if not np.allclose(probabilities.sum(axis=1), 1.0):
        raise ValueError("Each probability row must sum to 1.")

    # Pair row 0 with targets[0], row 1 with targets[1], and so on.
    rows = np.arange(len(targets))
    correct_probabilities = probabilities[rows, targets]
    # Very small probabilities can round to zero. Avoid taking log(0).
    safe_probabilities = np.clip(correct_probabilities, 1e-12, 1.0)
    losses = -np.log(safe_probabilities)
    return float(np.mean(losses))
