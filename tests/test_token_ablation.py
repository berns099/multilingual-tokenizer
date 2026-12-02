import copy
import json

import pytest

from tokpremium.train import provenance
from tokpremium.train import token_ablation as ablation
from tokpremium.vocab.init_embeddings import load_decomposition


def reference():
    return {
        "config": {"policy": "emb", "budget": "text", "lr": 1e-4, "seed": 0, "device": "mps"},
        "manifest": {"sha256": "same-data"},
        "runtime": provenance.runtime(),
    }


def test_ablation_reuses_only_matching_training_recipe():
    r = reference()
    ablation.check_reference_report(r, 1, {"sha256": "same-data"})
    wrong = copy.deepcopy(r)
    wrong["config"]["lr"] = 1e-3
    with pytest.raises(ValueError, match="lr"):
        ablation.check_reference_report(wrong, 1, {"sha256": "same-data"})
    with pytest.raises(ValueError, match="manifest"):
        ablation.check_reference_report(r, 1, {"sha256": "different-data"})
    r["runtime"]["source_sha256"][ablation.CORE_FILES[0]] = "changed"
    with pytest.raises(ValueError, match="core changed"):
        ablation.check_reference_report(r, 1, {"sha256": "same-data"})


def test_nested_merge_prefix_and_ids():
    path = ablation.ROOT / "results/vocab/hye_Armn/shipped/merges.json"
    full, merges = load_decomposition(path, 4096)
    for n in [1024, 2048]:
        decomp, prefix = load_decomposition(path, n)
        assert prefix == merges[:n]
        assert list(decomp) == list(full)[:n]
        assert all(decomp[k] == full[k] for k in decomp)


def test_ablation_rejects_same_byte_count_but_different_text_order(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    rows = [
        {"manifest_index": 0, "text_sha256": "first", "bytes": 10, "lang": "hye"},
        {"manifest_index": 1, "text_sha256": "second", "bytes": 10, "lang": "hye"},
    ]

    def write(path, rs):
        return (path / "exposures.jsonl").write_text("\n".join(json.dumps(r) for r in rs))

    write(a, rows)
    write(b, rows)
    ablation.verify_text(a, b)
    write(b, list(reversed(rows)))
    with pytest.raises(ValueError, match="text/order"):
        ablation.verify_text(a, b)
