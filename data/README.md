# Datasets

Give each dataset its own directory under `data/`. Keep preparation scripts in
`datasets/` at the project root. Git tracks this guide and dataset metadata.
The following directories are local and must be created when needed.

| Path within a dataset | Contents |
| --- | --- |
| `raw/` | Original downloads. Preserve the original bytes. |
| `processed/v1/` | Cleaned stories in train.txt, validation.txt and test.txt |
| `tokenized/char_73/v1/` | Cached token arrays for the 73-symbol vocabulary |
| `cache/` | Temporary files that can be regenerated |
| `metadata.json` | Source, original split, license and raw file checksums |

## TinyStories

Place the source at `data/tinystories/raw/tinystories.txt` and compare its SHA-256
with `tinystories/metadata.json`. Null fields indicate missing provenance.

Run `python -m datasets.prepare_tinystories` from the project root to rebuild
`processed/v1/`. The script verifies the raw checksum before processing.
`review.json` lists one-based story numbers within each split for checking
unusual endings. These stories are retained.

For the v1 split, separate stories on a line containing
`<|endoftext|>` before cleaning. Keep the same delimiter on its own line
between stories in each output file. Split on that line again before encoding
and join the stories with two newlines. The model counts newline transitions too. Never pass the delimiter to the tokenizer.

Record the cleaning rules, split method, seed and final counts when preparing
a version. Keep validation and test membership fixed for model comparisons.
Use a new version if the source, cleaning rules or split changes. A change to
the token ID mapping also requires a new token cache.
