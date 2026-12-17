import unittest

import numpy as np

from datasets.context import prompt_window, training_batch
from tokenizer import encode, stoi


class ContextTests(unittest.TestCase):
    def test_windows_keep_targets_when_shuffled(self):
        numbers = np.array(encode("hello world"), dtype=np.uint8)
        windows, targets = training_batch(numbers, [7, 1, 0], 3)
        np.testing.assert_array_equal(windows, [encode("orl"), encode("ell"), encode("hel")])
        np.testing.assert_array_equal(targets, encode("dol"))

    def test_reject_missing_target_and_negative_start(self):
        for start in [-1, 1]:
            with self.assertRaises(ValueError):
                training_batch(encode("abcd"), [start], 3)

    def test_prompt_padding_and_truncation(self):
        self.assertEqual(prompt_window([], 3), [stoi["\n"]] * 3)
        self.assertEqual(prompt_window(encode("hi"), 3), encode("\nhi"))
        self.assertEqual(prompt_window(encode("abcd"), 3), encode("bcd"))
