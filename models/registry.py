"""
The list of every Arya brain.

Naming plan (size tag changes with the brain type, version grows with milestones):

  Reel   Model name       File                Class        Brain
  1      ARYA-nano 0.1    models/nano_01.py   AryaNano01   random (just born)
  2      ARYA-nano 0.5    models/nano_05.py   AryaNano05   bigram (counting)
  3      ARYA-nano 1.0    models/nano_10.py   AryaNano10   neural bigram
  4      ARYA-nano 1.5    models/nano_15.py   AryaNano15   MLP (8-letter memory)
  7-8    ARYA-mini 2.0    models/mini_20.py   AryaMini20   RNN (real memory)
  9-10   ARYA-base 2.5    models/base_25.py   AryaBase25   attention
  11-13  ARYA-base 3.0    models/base_30.py   AryaBase30   full transformer
  S2     ARYA-large 4.0   models/large_40.py  AryaLarge40  bigger transformer, word-level

To add a new model:
  1. make its file from the table above, with its class
  2. import it here and add it to ALL_MODELS
The local server uses this registry. Update export_demo.py and docs for GitHub Pages.
"""
from models.nano_01 import AryaNano01
from models.nano_05 import AryaNano05
from models.nano_10 import AryaNano10
from models.nano_15 import AryaNano15

ALL_MODELS = [
    AryaNano01(),     # ARYA-nano 0.1   random
    AryaNano05(),     # ARYA-nano 0.5   bigram
    AryaNano10(),     # ARYA-nano 1.0   neural bigram
    AryaNano15(),     # ARYA-nano 1.5   MLP
    # AryaMini20(),   # ARYA-mini 2.0   RNN
    # AryaBase25(),   # ARYA-base 2.5   attention
    # AryaBase30(),   # ARYA-base 3.0   transformer
    # AryaLarge40(),  # ARYA-large 4.0  season 2
]

# Load learned weights for every model once, at start-up.
for model in ALL_MODELS:
    model.load()

# Look up a model by its name: MODELS["ARYA-nano 0.1"]
MODELS = {model.name: model for model in ALL_MODELS}


def get_model(name):
    if name not in MODELS:
        raise KeyError(f"unknown model: {name}")
    return MODELS[name]
