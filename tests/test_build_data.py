import pytest

from tokpremium.train.build_data import select_documents


def test_filters_dedups_excludes_and_splits_deterministically():
    lines = ["", "  a  ", "a", "flores sentence", "b", "c", "d", "e"] + [
        f"doc{i}" for i in range(20)
    ]
    held, train, counts = select_documents(
        lines, {"flores sentence"}, seed=0, heldout_docs=3, train_bytes=20
    )
    assert counts["dropped"] == {"empty": 1, "duplicate": 1, "eval_overlap": 1}
    assert len(held) == 3
    assert not set(held) & set(train), "held-out documents leaked into training text"
    assert "flores sentence" not in held + train
    assert sum(len(d.encode()) + 1 for d in train) >= 20
    assert (held, train) == select_documents(lines, {"flores sentence"}, 0, 3, 20)[:2]
    assert (held, train) != select_documents(lines, {"flores sentence"}, 1, 3, 20)[:2]


def test_too_small_corpus_is_an_error():
    with pytest.raises(ValueError, match="too small"):
        select_documents(["x", "y"], set(), seed=0, heldout_docs=1, train_bytes=100)
