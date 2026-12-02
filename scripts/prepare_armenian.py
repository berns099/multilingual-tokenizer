"""Prepare a deterministic FineWeb-2 train/holdout split and English eval text.

The original experiment's text files and exact split were not committed.
This creates a new reproducible split, not a byte-identical reproduction.
"""
import json
import random
from pathlib import Path

from tokpremium.data.flores import load_sentences
from tokpremium.vocab.corpus import fetch, read_lines


def main():
    path = fetch(
        "hye_Armn", {"repo": "HuggingFaceFW/fineweb-2", "config": "hye_Armn"},
        max_chars=10_000_000, cache_dir="data/vocab/corpus",
    )
    # Deduplicate paragraphs before splitting to avoid exact train/holdout overlap.
    lines = list(dict.fromkeys(read_lines(path)))
    if len(lines) < 1000:
        raise ValueError("Not enough Armenian paragraphs")
    random.Random(0).shuffle(lines)
    holdout_n = min(1000, len(lines) // 10)
    for name, rows in (("hye_heldout", lines[:holdout_n]), ("hye_train", lines[holdout_n:])):
        Path(f"data/{name}.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    Path("data/preparation.json").write_text(json.dumps({
        "source": "HuggingFaceFW/fineweb-2", "config": "hye_Armn",
        "max_chars": 10_000_000, "seed": 0, "train_paragraphs": len(lines)-holdout_n,
        "heldout_paragraphs": holdout_n,
        "note": "New split; original training files were not committed.",
    }, indent=2))
    english = load_sentences("eng_Latn", split="dev")
    load_sentences("hye_Armn", split="dev")
    Path("data/eng_sample.txt").write_text("\n".join(english[:100]) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
