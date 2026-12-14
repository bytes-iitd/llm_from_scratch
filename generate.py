import numpy as np
from tokenizer import vocab_size, encode, itos


def generate_stream(model, prompt, how_many=100, seed=None):
    """
    Arya continues the prompt, one symbol at a time.
    `yield` hands back each symbol the moment it's picked,
    so the website can show her typing live.
    """

    # A random number generator.
    # Same seed = same output every time. seed=None = different every time.
    rng = np.random.default_rng(seed)

    # Everything Arya has read so far (as numbers)
    memory = encode(prompt)

    for step in range(how_many):
        # 1. Ask her brain: what are the chances for each next symbol?
        chances = model.chances(memory)

        # 2. Pick one symbol using those chances (like rolling a dice)
        next_symbol = int(rng.choice(vocab_size, p=chances))

        # 3. Remember it, so it becomes part of what she has read
        memory.append(next_symbol)

        yield itos[next_symbol]


def generate(model, prompt, how_many=100, seed=None):
    """Same as generate_stream, but returns the whole text at once."""
    return "".join(generate_stream(model, prompt, how_many, seed))


if __name__ == "__main__":
    from models.registry import ALL_MODELS

    for model in ALL_MODELS:
        print("===", model.name, "===")
        print(generate(model, "hello arya", seed=20))
