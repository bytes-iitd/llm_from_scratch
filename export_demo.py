"""Run after training to refresh the static GitHub Pages demo."""
import json
from pathlib import Path

from datasets.load_tinystories import load_benchmark
from models.nano_05 import AryaNano05
from tokenizer import VOCAB


def main():
    model = AryaNano05()
    if not model.weights_file.exists():
        raise FileNotFoundError("Run python train_nano_05.py before exporting.")
    model.load()
    data = {
        "vocab": VOCAB,
        "score": round(float(model.confusion_on_numbers(load_benchmark())), 2),
        # The saved counts already include add-one smoothing.
        "counts": model.counts.astype(int).tolist(),
    }
    output = Path(__file__).parent / "docs" / "nano_05.js"
    output.write_text("const bigram = " + json.dumps(data) + ";\n", encoding="utf-8")


if __name__ == "__main__":
    main()
