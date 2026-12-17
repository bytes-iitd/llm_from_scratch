# Arya

[Try all four models in your browser](https://bytes-iitd.github.io/llm_from_scratch/)

Arya generates text one character at a time using Python and NumPy. Try the
`hell` and `ball` buttons. Nano 0.5 and 1.0 see the same final letter.
Nano 1.5 sees the whole word and predicts different next characters.

| Model | How it predicts | Confusion score |
| --- | --- | ---: |
| Nano 0.1 | Gives all 73 symbols equal chances | 4.29 |
| Nano 0.5 | Counts neighboring characters with add-one smoothing | 2.29 |
| Nano 1.0 | Learns next-character scores by gradient descent | 2.30 |
| Nano 1.5 | Combines eight character embeddings in a hidden layer | 1.19 |

The score is average negative log probability in nats on the first 50,000
test symbols (49,999 predictions). Lower is better. Both bigram models
use a single character of context, so they can learn similar predictions.

## Run locally

For the browser demo, open `docs/index.html`. It includes the trained
bigram counts, neural probabilities and MLP weights and needs no server or dataset.

To train in Python, install NumPy and follow the [dataset guide](data/README.md)
to supply the matching TinyStories file. The raw stories are excluded from Git.

```sh
python -m pip install numpy
python -m datasets.prepare_tinystories
python train_nano_05.py
python train_nano_10.py
python -m nn.gradcheck
python train_nano_15.py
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

## Day 4 · How Nano 1.5 learns

Follow one prediction through the files in this order.

1. [Context windows](datasets/context.py) take eight tokens and use the ninth
   as the answer. For example, `Once upo` predicts `n`. Training shuffles the
   starting positions and builds only the current batch.
2. [Layers](nn/layers.py) look up 16 numbers per character. Flatten puts
   the eight vectors side by side, so order matters. Each of the 128 hidden
   neurons has 128 input weights and a bias. Tanh bends each weighted sum
   into the range from −1 to 1. All 128 values feed each of 73 output scores.
3. [The model](models/nano_15.py) turns scores into probabilities with softmax.
   Read `loss_and_gradients` to trace the error backwards. Repeated letters
   add their gradients to the same embedding row. Only `train_step` changes
   the 27,097 parameters, after all five gradients are ready.
4. [Gradient checks](nn/gradcheck.py) nudge sample parameters up and down
   to compare numerical slopes with the handwritten backward pass.
5. [Training](train_nano_15.py) makes one pass over 19,900,330 examples
   in batches of 512. The learning rate falls from 0.5 to 0.05. Every 1,000
   steps and at the end, we measure loss on the first 50,000 validation
   symbols. The lowest validation loss selects `weights/nano_15.npz`.
   History, settings and seed-20 samples go into `runs/nano_15/`.
6. [The benchmark](benchmark.py) uses a separate test split. Short prompts
   get newline padding on the left, including the first few test windows.
   The models are scored on exactly the same targets. Nano 1.5 has more
   context, so this comparison changes both the model and its input.
7. [Browser prediction](docs/predict.js) repeats the forward pass with
   the exported weights. The bars show the three most likely next symbols.
   Generation samples from all 73 and slides the window one place each time.

On the saved run, the best checkpoint was step 38,868. Validation loss was
1.19016 and test loss was 1.19443. Retraining can produce slightly different
values on other machines.
