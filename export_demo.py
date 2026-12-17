"""Run after training to refresh the static GitHub Pages demo."""
import json
from pathlib import Path

from datasets.load_tinystories import load_benchmark
from models.nano_05 import AryaNano05
from models.nano_10 import AryaNano10
from models.nano_15 import AryaNano15
from nn.functional import softmax
from tokenizer import VOCAB


def main():
    model = AryaNano05()
    neural = AryaNano10()
    if not model.weights_file.exists():
        raise FileNotFoundError("Run python train_nano_05.py before exporting.")
    if not neural.weights_file.exists():
        raise FileNotFoundError("Run python train_nano_10.py before exporting.")
    mlp = AryaNano15()
    if not mlp.weights_file.exists():
        raise FileNotFoundError("Run python train_nano_15.py before exporting.")
    mlp.load()
    model.load()
    neural.load()
    benchmark = load_benchmark()
    data = {
        "vocab": VOCAB,
        "score": round(float(model.confusion_on_numbers(benchmark)), 2),
        # The saved counts already include add-one smoothing.
        "counts": model.counts.astype(int).tolist(),
    }
    output = Path(__file__).parent / "docs" / "nano_05.js"
    output.write_text("const bigram = " + json.dumps(data) + ";\n", encoding="utf-8")

    # One-hot inputs select individual weight rows. Export all 73 distributions.
    data = {
        "score": round(float(neural.confusion_on_numbers(benchmark)), 2),
        "probabilities": softmax(neural.linear.weights).tolist(),
    }
    output = output.with_name("nano_10.js")
    output.write_text("const neural = " + json.dumps(data) + ";\n", encoding="utf-8")

    # Eight-character contexts are too numerous for a lookup table.
    # Send the five learned arrays and compute the forward pass in the browser.
    data = {
        "score": round(mlp.confusion_on_numbers(benchmark), 2),
        "context": mlp.context_size,
    }
    for name, parameter in mlp.parameters().items():
        data[name] = parameter.tolist()
    output = output.with_name("nano_15.js")
    output.write_text("const mlp = " + json.dumps(data) + ";\n", encoding="utf-8")


if __name__ == "__main__":
    main()
