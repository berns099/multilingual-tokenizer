"""Content-addressed execution records. No credentials or environment secrets."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def fingerprint(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def content_id(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()
    ).hexdigest()


def runtime():
    import torch
    import transformers

    root = Path(__file__).resolve().parents[3]

    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

    sources = {
        str(p.relative_to(root)): fingerprint(p)["sha256"]
        for folder in ("src", "configs")
        for p in sorted((root / folder).rglob("*"))
        if p.is_file() and p.suffix in {".py", ".yaml", ".toml"}
    }
    return {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "source_sha256": sources,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
    }


def checkpoint(path, model=None):
    directory = Path(path)
    revision = getattr(getattr(model, "config", None), "_commit_hash", None)
    if not directory.is_dir():
        if not revision:
            raise ValueError(f"Cannot establish immutable model revision for {path}")
        from transformers.utils.hub import cached_file

        directory = Path(cached_file(path, "config.json", revision=revision)).parent
    files = {
        str(p.relative_to(directory)): fingerprint(p)["sha256"]
        for p in sorted(directory.rglob("*"))
        if p.is_file()
        and (p.suffix in {".json", ".safetensors", ".bin", ".model", ".jinja", ".txt"})
        and p.name != "report.json"
    }
    if not any(p.endswith((".safetensors", ".bin")) for p in files):
        raise ValueError(f"No model weights found in {directory}")
    return {
        "spec": str(path),
        "resolved_directory": str(directory.resolve()),
        "hub_revision": revision,
        "files": files,
        "checkpoint_id": content_id(files),
    }


def training_record(args, params, old_rows):
    inputs = {
        name: fingerprint(value)
        for name in ("corpus", "heldout", "english")
        if (value := getattr(args, name, None))
    }
    config = dict(vars(args))
    config["trainable_policy"] = (
        "new_rows_only" if old_rows is not None else getattr(args, "trainable", "unspecified")
    )
    config["first_new"] = old_rows
    return {
        "runtime": runtime(),
        "inputs": inputs,
        "config": config,
        "gradient_tensor_elements": sum(p.numel() for p in params),
        "run_id": content_id({"inputs": inputs, "config": config}),
    }


def evaluation_record(args):
    return {"runtime": runtime(), "arguments": vars(args), "models": {}}


def save_evaluation(out, record, data):
    record["data_sha256"] = content_id(data)
    record["result"] = fingerprint(out)
    Path(str(out) + ".provenance.json").write_text(json.dumps(record, indent=2))
