import json

import pytest

from tokpremium.train import provenance


def test_checkpoint_identity_changes_with_weights(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"first")
    (tmp_path / "config.json").write_text("{}")
    first = provenance.checkpoint(tmp_path)
    (tmp_path / "report.json").write_text("unrelated report")
    assert provenance.checkpoint(tmp_path)["checkpoint_id"] == first["checkpoint_id"]
    (tmp_path / "model.safetensors").write_bytes(b"second")
    assert provenance.checkpoint(tmp_path)["checkpoint_id"] != first["checkpoint_id"]


def test_rejects_missing_weights(tmp_path):
    with pytest.raises(ValueError, match="No model weights"):
        provenance.checkpoint(tmp_path)


def test_evaluation_sidecar_binds_result_and_data(tmp_path):
    out = tmp_path / "result.json"
    out.write_text("{}")
    provenance.save_evaluation(out, {"models": {}}, ["text"])
    record = json.loads((tmp_path / "result.json.provenance.json").read_text())
    assert record["result"]["sha256"] == provenance.fingerprint(out)["sha256"]
    assert record["data_sha256"] != provenance.content_id(["different text"])
