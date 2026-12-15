import numpy as np

from tokenizer import encode


class AryaModel:
    """
    The blueprint every Arya brain follows.

    Every future model (bigram, MLP, RNN, transformer) is a new class that
    copies this one and fills in `chances()`. Because they all look the same
    from the outside, generate.py and the website work with ALL of them.
    """

    name = "ARYA-?"        # shown on screen, e.g. "ARYA-nano 0.1"
    stage = "?"            # life stage, e.g. "newborn"
    brain_type = "?"       # what's inside, e.g. "random"
    description = ""       # one line for the website

    # File with learned weights (for models that learn). None = nothing to load.
    weights_file = None

    def chances(self, memory):
        """
        memory = list of numbers Arya has read so far.
        Must return one chance per symbol (they add up to 1).
        Every model MUST write its own version of this.
        """
        raise NotImplementedError("this model has no brain yet")

    def load(self):
        """Load learned weights from weights_file. Models that learn override this."""
        pass

    def save(self):
        """Save learned weights to weights_file. Models that learn override this."""
        pass

    def confusion(self, text):
        """
        How confused is Arya by this text? (also called 'loss')
        For every symbol: -log(chance she gave to the real next symbol).
        Returns the average. Lower = smarter.
        """
        return self.confusion_on_numbers(encode(text))

    def confusion_on_numbers(self, numbers):
        """Same as confusion(), for text that is already numbers (like the benchmark)."""
        # A NumPy slice is a view, not a copy, so numbers[:i] stays fast
        # even for 50,000 symbols. A list slice would copy every time.
        numbers = np.asarray(numbers)
        total = 0.0
        for i in range(1, len(numbers)):
            chances = self.chances(numbers[:i])
            total = total + (-np.log(chances[numbers[i]]))
        return total / (len(numbers) - 1)
