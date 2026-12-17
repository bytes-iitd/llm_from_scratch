"""Optional browser math check. Requires Node and the locally trained weights."""

import json
import shutil
import subprocess
import unittest
from pathlib import Path

import numpy as np

from models.nano_15 import AryaNano15
from tokenizer import encode


@unittest.skipUnless(shutil.which("node") and AryaNano15.weights_file.exists(),
                     "Needs Node and trained weights")
class DemoTests(unittest.TestCase):
    def test_exported_mlp_matches_python(self):
        model = AryaNano15()
        model.load()
        prompts = ["", "q", "hell", "ball", "chai", "Once upon a ", "hello 🌍", "hi\nthere"]
        docs = Path(__file__).resolve().parents[1] / "docs"
        scripts = ["nano_05.js", "nano_10.js", "nano_15.js", "predict.js"]
        source = "\n".join((docs / name).read_text() for name in scripts)
        source += f"\nconsole.log(JSON.stringify({json.dumps(prompts)}.map(mlpChances)));"
        result = subprocess.run(["node"], input=source, text=True, capture_output=True, check=True)
        browser = json.loads(result.stdout)
        expected = [model.chances(encode(text)) for text in prompts]
        np.testing.assert_allclose(browser, expected, atol=1e-10)
