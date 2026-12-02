"""Token-count ablation against the completed local v3 matched-text recipe.

Adds +1024/+2048, reuses verified 0/+4096 quality references. Timing is measured
again in one job. No CARC results or equal-token approximations are mixed in.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

from ..vocab import continue_bpe
from ..vocab.init_embeddings import load_decomposition, mean_init_rows
from . import provenance
from .local_retrain import atomic_json, load_rows

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/armenian_v3"
CK = ROOT / "checkpoints/armenian_token_ablation"
OUT = ROOT / "results/armenian_token_ablation"
V3 = ROOT / "results/armenian_v3"
CORE_FILES = [
    "src/tokpremium/train/local_retrain.py",
    "src/tokpremium/train/common.py",
    "src/tokpremium/train/provenance.py",
]


def check_reference_report(report, stage, manifest):
    expected = {
        "policy": "emb" if stage == 1 else "all",
        "budget": "text",
        "lr": 1e-4 if stage == 1 else 2e-5,
        "seed": 0,
        "device": "mps",
    }
    for key, value in expected.items():
        if report["config"].get(key) != value:
            raise ValueError(f"Reference recipe differs for {key}")
    if report["manifest"]["sha256"] != manifest["sha256"]:
        raise ValueError("Reference text manifest differs")
    current_runtime = provenance.runtime()
    for library in ["python", "torch", "transformers"]:
        if report["runtime"][library] != current_runtime[library]:
            raise ValueError(f"Reference environment changed for {library}")
    for file in CORE_FILES:
        if (
            provenance.fingerprint(ROOT / file)["sha256"]
            != report["runtime"]["source_sha256"][file]
        ):
            raise ValueError(f"Training core changed since v3: {file}")


def initialize(stock, n, merges_path, out):
    """Pinned local base, prefix merges, identical mean-init method to v3."""
    out = Path(out)
    stamp = out / "initialization.json"
    if stamp.exists():
        record = json.loads(stamp.read_text())
        actual = provenance.checkpoint(out)
        # initialization.json is metadata, excluded from content check by removing it.
        files = dict(actual["files"])
        files.pop("initialization.json", None)
        if provenance.content_id(files) != record["checkpoint_id_before_stamp"]:
            raise ValueError("Initialized model changed")
        if record["merge_source"]["sha256"] != provenance.fingerprint(merges_path)["sha256"]:
            raise ValueError("Merge prefix changed")
        if record["n_new_tokens"] != n:
            raise ValueError("Initialized token count changed")
        return
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Partial initialization at {out}; use a new directory")
    decomp, merges = load_decomposition(merges_path, n)
    base_spec = json.loads((Path(stock) / "tokenizer.json").read_text())
    continue_bpe.build_tokenizer(base_spec, "shipped", "hye_Armn", merges, out)
    tok = PreTrainedTokenizerFast.from_pretrained(out, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(stock, dtype=torch.bfloat16, local_files_only=True)
    first_new = min(decomp)
    needed = max(max(decomp) + 1, len(tok))
    if needed > model.get_input_embeddings().weight.shape[0]:
        model.resize_token_embeddings(needed, mean_resizing=False)
    mean_init_rows(model.get_input_embeddings().weight, decomp, old_rows=first_new)
    if not model.config.tie_word_embeddings:
        mean_init_rows(model.get_output_embeddings().weight, decomp, old_rows=first_new)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    checkpoint = provenance.checkpoint(out)
    atomic_json(
        stamp,
        {
            "n_new_tokens": n,
            "first_new": first_new,
            "merge_source": provenance.fingerprint(merges_path),
            "checkpoint_id_before_stamp": checkpoint["checkpoint_id"],
            "base_checkpoint": provenance.checkpoint(stock),
            "method": "mean of original source pieces; appended prefix merges, old IDs unchanged",
        },
    )
    del model


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    CK.mkdir(parents=True, exist_ok=True)
    spec = json.loads((DATA / "experiment.json").read_text())
    summaries = json.loads((V3 / "summary.json").read_text())
    if (
        provenance.checkpoint(spec["stock"])["checkpoint_id"]
        != spec["stock_checkpoint"]["checkpoint_id"]
    ):
        raise ValueError("Pinned stock checkpoint changed")
    manifests = {
        stage: provenance.fingerprint(DATA / file)
        for stage, file in [(1, "stage1.jsonl"), (2, "mixed.jsonl")]
    }
    references = {}
    for n, prefix in [(0, "stock"), (4096, "expanded")]:
        for stage, suffix in [(1, "stage1_emb"), (2, "stage2_text")]:
            name = f"{prefix}_{suffix}"
            rep = summaries["reports"][name]
            check_reference_report(rep, stage, manifests[stage])
            model_dir = ROOT / "checkpoints/armenian_v3" / name
            if (
                provenance.checkpoint(model_dir)["checkpoint_id"]
                != rep["checkpoint"]["checkpoint_id"]
            ):
                raise ValueError(f"Reference checkpoint changed: {name}")
            references[f"tokens{n}_stage{stage}"] = {
                "model": str(model_dir),
                "report": rep,
                "source": str(V3),
                "alias": name,
            }
    merge_source = ROOT / "results/vocab/hye_Armn/shipped/merges.json"
    for n in [1024, 2048]:
        initialize(spec["stock"], n, merge_source, CK / f"meaninit_{n}")
    toks = {
        n: PreTrainedTokenizerFast.from_pretrained(CK / f"meaninit_{n}", local_files_only=True)
        for n in [1024, 2048]
    }
    manifest_stats = {}
    for stage, filename in [(1, "stage1.jsonl"), (2, "mixed.jsonl")]:
        rows = load_rows(DATA / filename)
        counts = {}
        for n, tok in toks.items():
            enc = tok([r["text"] for r in rows], add_special_tokens=False)["input_ids"]
            if max(map(len, enc)) + 1 > 256:
                raise ValueError("Intermediate tokenizer needs different segmentation")
            counts[n] = sum(map(len, enc))
        manifest_stats[stage] = {
            "segments": len(rows),
            "bytes": sum(r["bytes"] for r in rows),
            "tokens_without_EOT": counts,
        }
    # Existing evaluation rows can be reused only with matching reference identities
    # and intact results. New evaluations will check the exact data hash too.
    evaluation_sources = {}
    for filename in ["flores", "belebele", "prefill", "decode"]:
        path = V3 / f"{filename}.json"
        side = json.loads(Path(str(path) + ".provenance.json").read_text())
        if side["result"]["sha256"] != provenance.fingerprint(path)["sha256"]:
            raise ValueError("Reference evaluation changed")
        for ref in references.values():
            if (
                side["models"][ref["alias"]]["checkpoint_id"]
                != ref["report"]["checkpoint"]["checkpoint_id"]
            ):
                raise ValueError("Reference evaluation scored a different model")
        evaluation_sources[filename] = {
            "path": str(path),
            "data_sha256": side["data_sha256"],
            "result_sha256": side["result"]["sha256"],
        }
    plan = {
        "version": 1,
        "sizes": [0, 1024, 2048, 4096],
        "comparison": "strict matched raw text/order",
        "seed": 0,
        "recipe": "local v3 FP32 Adafactor; Stage 1 whole embedding at 1e-4; "
        "Stage 2 all parameters at 2e-5; approximately 25% English raw bytes",
        "manifests": {str(k): v for k, v in manifests.items()},
        "manifest_stats": manifest_stats,
        "stock": spec["stock"],
        "references": references,
        "reference_evaluations": evaluation_sources,
        "initializations": {
            str(n): provenance.checkpoint(CK / f"meaninit_{n}") for n in [1024, 2048]
        },
        "reuse_note": "0/+4096 weights and quality rows reused after fingerprint/config checks. "
        "All Stage 2 timing measured together. Not an equal-compute comparison.",
        "core_code": {file: provenance.fingerprint(ROOT / file)["sha256"] for file in CORE_FILES},
    }
    plan = json.loads(json.dumps(plan))
    plan_path = OUT / "plan.json"
    if plan_path.exists():
        previous = json.loads(plan_path.read_text())
        if previous != plan:
            raise ValueError("Ablation plan changed; use a new run directory")
    else:
        atomic_json(plan_path, plan)
    print(
        "Token ablation prepared; 0/+4096 references verified; +1024/+2048 initialized.", flush=True
    )
    return plan


def run_job(name, command, output):
    output = Path(output)
    if output.exists():
        if output.name == "report.json":
            rep = json.loads(output.read_text())
            if (
                provenance.checkpoint(output.parent)["checkpoint_id"]
                != rep["checkpoint"]["checkpoint_id"]
            ):
                raise ValueError("Completed ablation checkpoint changed")
        else:
            side = json.loads(Path(str(output) + ".provenance.json").read_text())
            if side["result"]["sha256"] != provenance.fingerprint(output)["sha256"]:
                raise ValueError("Completed evaluation changed")
        print(f"Skip verified {name}", flush=True)
        return
    status = {
        "job": name,
        "status": "running",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "command": command,
    }
    atomic_json(OUT / "status.json", status)
    start = time.perf_counter()
    try:
        subprocess.run(command, cwd=ROOT, check=True)
    except BaseException as exc:
        status.update(status="failed", error=str(exc))
        atomic_json(OUT / "status.json", status)
        raise
    if not output.exists():
        raise ValueError("Missing expected job output")
    status.update(status="completed", job_wall_seconds=time.perf_counter() - start)
    atomic_json(OUT / f"{name}.cost.json", status)


def verify_text(a, b):
    def records(directory):
        return [
            (r["manifest_index"], r["text_sha256"], r["bytes"], r["lang"])
            for r in map(json.loads, (Path(directory) / "exposures.jsonl").read_text().splitlines())
        ]

    if records(a) != records(b):
        raise ValueError("Raw text/order mismatch")


def run():
    CK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (CK / "pipeline.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError("Ablation already running") from exc
    if not torch.backends.mps.is_available():
        raise RuntimeError("Apple GPU unavailable: use Mac Terminal")
    plan = prepare()
    for n in [1024, 2048]:
        for stage in [1, 2]:
            name = f"tokens{n}_stage{stage}"
            model = CK / f"meaninit_{n}" if stage == 1 else CK / f"tokens{n}_stage1"
            manifest = DATA / ("stage1.jsonl" if stage == 1 else "mixed.jsonl")
            cmd = [
                sys.executable,
                "-m",
                "tokpremium.train.local_retrain",
                "train",
                "--model",
                str(model),
                "--manifest",
                str(manifest),
                "--out",
                str(CK / name),
                "--policy",
                "emb" if stage == 1 else "all",
                "--budget",
                "text",
                "--lr",
                "1e-4" if stage == 1 else "2e-5",
                "--seed",
                "0",
                "--save-every",
                "250",
            ]
            run_job(name, cmd, CK / name / "report.json")
            verify_text(plan["references"][f"tokens4096_stage{stage}"]["model"], CK / name)
    models = [
        f"tokens{n}_stage{stage}={CK / f'tokens{n}_stage{stage}'}"
        for n in [1024, 2048]
        for stage in [1, 2]
    ]
    for module, filename, extra in [
        ("evaluate", "new_flores", ["--lang", "hye_Armn", "--n-prompts", "100"]),
        ("evaluate_belebele", "new_belebele", ["--lang", "hye_Armn"]),
    ]:
        run_job(
            module,
            [
                sys.executable,
                "-m",
                f"tokpremium.train.{module}",
                *models,
                "--out",
                str(OUT / f"{filename}.json"),
                *extra,
            ],
            OUT / f"{filename}.json",
        )
        side = json.loads((OUT / f"{filename}.json.provenance.json").read_text())
        oldkey = "flores" if filename == "new_flores" else "belebele"
        if side["data_sha256"] != plan["reference_evaluations"][oldkey]["data_sha256"]:
            raise ValueError("New quality evaluation used a different data sequence")
    timing = [
        f"stock={plan['stock']}",
        f"tokens0_stage2={plan['references']['tokens0_stage2']['model']}",
        f"tokens1024_stage2={CK / 'tokens1024_stage2'}",
        f"tokens2048_stage2={CK / 'tokens2048_stage2'}",
        f"tokens4096_stage2={plan['references']['tokens4096_stage2']['model']}",
    ]
    for module, filename, extra in [
        ("benchmark_inference", "prefill", ["--lang", "hye_Armn"]),
        ("benchmark_decode", "decode", ["--prompts", "10", "--repeats", "3"]),
    ]:
        run_job(
            module,
            [
                sys.executable,
                "-m",
                f"tokpremium.train.{module}",
                *timing,
                "--out",
                str(OUT / f"{filename}.json"),
                *extra,
            ],
            OUT / f"{filename}.json",
        )
    # Unified quality schema retains exact reference origin and provenance.
    new_f = json.loads((OUT / "new_flores.json").read_text())
    new_b = json.loads((OUT / "new_belebele.json").read_text())["models"]
    old_f = json.loads((V3 / "flores.json").read_text())
    old_b = json.loads((V3 / "belebele.json").read_text())["models"]
    quality = {}
    for n in [0, 1024, 2048, 4096]:
        for stage in [1, 2]:
            name = f"tokens{n}_stage{stage}"
            if n in [0, 4096]:
                ref = plan["references"][name]
                fr, br = old_f[ref["alias"]], old_b[ref["alias"]]
                ck = ref["report"]["checkpoint"]
                source = str(V3)
            else:
                fr, br = new_f[name], new_b[name]
                ck = json.loads((CK / name / "report.json").read_text())["checkpoint"]
                source = str(OUT)
            quality[name] = {
                "flores": fr,
                "belebele": br,
                "checkpoint": ck,
                "quality_source": source,
            }
    atomic_json(
        OUT / "quality.json",
        {"models": quality, "plan_sha256": provenance.fingerprint(OUT / "plan.json")["sha256"]},
    )
    atomic_json(
        OUT / "status.json",
        {"status": "completed", "completed_utc": datetime.now(timezone.utc).isoformat()},
    )
    print("Token-count ablation completed", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["prepare", "run"])
    args = ap.parse_args()
    prepare() if args.command == "prepare" else run()


if __name__ == "__main__":
    main()
