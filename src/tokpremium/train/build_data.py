"""Build the training inputs for a stage-1 / baseline comparison, reproducibly.

    python -m tokpremium.train.build_data --lang hye_Armn --out data/train/hye_Armn

Replaces the hand-made data/<lang>_train.txt, _heldout.txt and eng_sample.txt
that the first Armenian runs used, which no script in the repo produced.

Source: the corpus continue_bpe cached for learning the merges
(data/vocab/corpus/<lang>.txt; for hye_Armn that is FineWeb-2, see
configs/vocab.yaml). Steps, all deterministic given --seed:

  1. NFC-normalize and strip each line (one line = one document); drop empty
     lines and exact duplicates, keeping the first occurrence.
  2. Drop any line identical to a FLORES+ dev or devtest sentence of the
     language, so evaluation text can never appear in training text.
  3. Shuffle with --seed. The first --heldout-docs documents are held out
     (used to pick the learning rate); training text is the next documents,
     in that order, up to --train-mb megabytes of UTF-8.

English is FLORES+ eng_Latn dev. It is only scored (bits/byte before and
after training, to check English retention), never trained on.

Writes train.txt, heldout.txt, english.txt and manifest.json (inputs, seed,
counts and sha256 of every file) to --out.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

from ..data.flores import load_sentences
from ..survey.metrics import normalize


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def select_documents(
    lines: list[str], exclude: set[str], seed: int, heldout_docs: int, train_bytes: int
) -> tuple[list[str], list[str], dict]:
    """Return (heldout, train, counts) per steps 1-3 of the module docstring."""
    seen: set[str] = set()
    docs: list[str] = []
    dropped = {"empty": 0, "duplicate": 0, "eval_overlap": 0}
    for line in lines:
        doc = normalize(line).strip()
        if not doc:
            dropped["empty"] += 1
        elif doc in seen:
            dropped["duplicate"] += 1
        elif doc in exclude:
            dropped["eval_overlap"] += 1
        else:
            seen.add(doc)
            docs.append(doc)
    random.Random(seed).shuffle(docs)
    heldout, rest = docs[:heldout_docs], docs[heldout_docs:]
    train: list[str] = []
    size = 0
    for doc in rest:
        if size >= train_bytes:
            break
        train.append(doc)
        size += len(doc.encode("utf-8")) + 1
    if size < train_bytes:
        raise ValueError(f"corpus too small: {size:,} bytes of training text < {train_bytes:,}")
    counts = {"documents_after_filtering": len(docs), "dropped": dropped}
    return heldout, train, counts


def write_lines(path: Path, docs: list[str]) -> None:
    # newline="\n": same bytes (and sha256) on Windows and macOS.
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(d + "\n" for d in docs)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--lang", required=True, help="e.g. hye_Armn")
    ap.add_argument("--corpus", help="default: data/vocab/corpus/<lang>.txt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--heldout-docs", type=int, default=1000)
    ap.add_argument(
        "--train-mb",
        type=float,
        default=16.0,
        help="MB of training text; enough for 2M stage-1 tokens at ~6 bytes/token",
    )
    args = ap.parse_args(argv)

    corpus = Path(args.corpus or f"data/vocab/corpus/{args.lang}.txt")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    exclude = {
        s.strip() for split in ("dev", "devtest") for s in load_sentences(args.lang, split=split)
    }
    lines = corpus.read_text(encoding="utf-8").splitlines()
    heldout, train, counts = select_documents(
        lines, exclude, args.seed, args.heldout_docs, int(args.train_mb * 1e6)
    )
    english = [s for s in load_sentences("eng_Latn", split="dev") if s.strip()]

    files = {"train": train, "heldout": heldout, "english": english}
    for name, docs in files.items():
        write_lines(out / f"{name}.txt", docs)

    manifest = {
        "command": "python -m tokpremium.train.build_data "
        + " ".join(argv if argv is not None else sys.argv[1:]),
        "lang": args.lang,
        "seed": args.seed,
        "source_corpus": {
            "path": corpus.as_posix(),
            "bytes": corpus.stat().st_size,
            "sha256": sha256(corpus),
            "lines": len(lines),
        },
        "excluded": f"FLORES+ {args.lang} dev+devtest ({len(exclude)} sentences)",
        "english_source": "FLORES+ eng_Latn dev (scored only, never trained on)",
        **counts,
        "files": {
            name: {
                "path": (out / f"{name}.txt").as_posix(),
                "documents": len(docs),
                "bytes": (out / f"{name}.txt").stat().st_size,
                "sha256": sha256(out / f"{name}.txt"),
            }
            for name, docs in files.items()
        },
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {k: manifest[k] for k in ("documents_after_filtering", "dropped", "files")}, indent=1
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
