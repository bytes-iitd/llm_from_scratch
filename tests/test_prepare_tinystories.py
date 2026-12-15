import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from datasets.prepare_tinystories import (
    SEPARATOR, clean_story, load_data, remove_duplicates, save_dataset,
    split_dataset, split_stories, validate_story,
)


class PreparationTests(unittest.TestCase):
    def test_story_boundaries(self):
        text = f"One.\r\n{SEPARATOR}\r\n\r\n{SEPARATOR}\r\nTwo.\n"
        self.assertEqual(split_stories(text), ["One.", "Two."])

    def test_cleaning_preserves_paragraphs(self):
        raw = '  “I  don’t know…”\n====\n\n\n café—piñata\t!  '
        expected = '"I don\'t know..."\n\ncafe-pinata !'
        self.assertEqual(clean_story(raw), expected)
        self.assertEqual(clean_story(expected), expected)
        validate_story(expected)

    def test_invalid_text(self):
        for text in ["  ", "test😊", SEPARATOR]:
            with self.assertRaises(ValueError):
                validate_story(text)

    def test_duplicate_order(self):
        self.assertEqual(remove_duplicates(["B", "A", "B"]), ["B", "A"])

    def test_split_is_repeatable_and_complete(self):
        stories = [str(n) for n in range(100)]
        parts = split_dataset(stories)
        self.assertEqual(parts, split_dataset(stories))
        self.assertEqual([len(part) for part in parts], [90, 5, 5])
        self.assertCountEqual([s for part in parts for s in part], stories)

    def test_saved_stories_round_trip(self):
        stories = ["First.\nSecond.", "The End"]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "v1" / "train.txt"
            save_dataset(stories, path)
            self.assertEqual(split_stories(load_data(path)), stories)
