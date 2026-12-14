import numpy as np

from tokenizer import vocab_size
from models.base import AryaModel


class AryaNano01(AryaModel):
    """ARYA-nano 0.1 — just born. Knows nothing, every symbol equally likely."""

    name = "ARYA-nano 0.1"
    stage = "newborn"
    brain_type = "random"
    description = "Just born. Every letter has the same chance."

    def chances(self, memory):
        # She ignores her memory: same chance for every symbol.
        scores = np.ones(vocab_size)
        return scores / vocab_size


if __name__ == "__main__":
    arya = AryaNano01()
    chances = arya.chances([])
    print(arya.name)
    print("Number of chances:", len(chances))
    print("Chance of each symbol:", chances[0])
    print("All chances added up:", chances.sum())
