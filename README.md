# Arya

[Try all three models in your browser](https://bytes-iitd.github.io/llm_from_scratch/)

Arya generates text one character at a time using Python and NumPy. Try sending
`hell` twice with the reply length set to 1. Nano 0.5 only sees the last
`l` and samples from the chances it learned for that character.

| Model | How it predicts | Confusion score |
| --- | --- | ---: |
| Nano 0.1 | Gives all 73 symbols equal chances | 4.29 |
| Nano 0.5 | Counts neighboring characters with add-one smoothing | 2.29 |
| Nano 1.0 | Learns next-character scores by gradient descent | 2.30 |

The score is average negative log probability in nats on the first 50,000
test symbols (49,999 predictions). Lower is better. Both bigram models
use a single character of context, so they can learn similar predictions.

## Run locally

For the browser demo, open `docs/index.html`. It includes the trained
bigram counts and neural probabilities and needs no server or dataset.

To train in Python, install NumPy and follow the [dataset guide](data/README.md)
to supply the matching TinyStories file. The raw stories are excluded from Git.

```sh
python -m pip install numpy
python -m datasets.prepare_tinystories
python train_nano_05.py
python train_nano_10.py
python benchmark.py
python export_demo.py
```

The last command refreshes the static demo. To run the optional Python server
after training, install FastAPI and Uvicorn and run `uvicorn server:app --reload`.

## How Nano 1.0 learns

Start with `nn/functional.py` and `nn/layers.py`, then read `train_step` in
`models/nano_10.py`. Each update uses softmax cross-entropy and gradient descent.
`train_nano_10.py` shuffles the starting positions of all training pairs once.
It uses batches of 512 and lowers the learning rate linearly from 10 to 1.
Every 500 steps and at the end, it scores the first 50,000 validation symbols.
It saves the best validation weights to `weights/nano_10.npz`.

Training history, fixed-seed samples and settings go into `runs/nano_10/`.
Run `python -m unittest discover -s tests` for the tests.
