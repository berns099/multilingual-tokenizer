"""Serialized launcher for the local v3 retraining and all evaluations."""

from __future__ import annotations

import fcntl
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from . import provenance
from .local_retrain import atomic_json, load_rows

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/armenian_v3"
CK = ROOT / "checkpoints/armenian_v3"
RESULTS = ROOT / "results/armenian_v3"


def run_job(name, cmd, complete):
    status = {
        "job": name,
        "command": cmd,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "status": "running",
    }
    path = Path(complete)
    if path.exists():
        old = json.loads(path.read_text())
        if "checkpoint" in old and "checkpoint_id" in old["checkpoint"]:
            if (
                provenance.checkpoint(path.parent)["checkpoint_id"]
                != old["checkpoint"]["checkpoint_id"]
            ):
                raise ValueError(f"Completed checkpoint changed: {path.parent}")
        else:
            side = json.loads(Path(str(path) + ".provenance.json").read_text())
            if side["result"]["sha256"] != provenance.fingerprint(path)["sha256"]:
                raise ValueError(f"Completed evaluation changed: {path}")
        print(f"Skip verified completed job: {name}", flush=True)
        return
    atomic_json(RESULTS / "status.json", status)
    print(f"[{status['started_utc']}] {name}", flush=True)
    start = time.perf_counter()
    try:
        subprocess.run(cmd, cwd=ROOT, check=True)
    except BaseException as exc:
        status.update(status="failed", error=str(exc), job_wall_seconds=time.perf_counter() - start)
        atomic_json(RESULTS / "status.json", status)
        raise
    if not path.exists():
        raise ValueError(f"Job returned without expected output: {complete}")
    status.update(
        status="completed",
        job_wall_seconds=time.perf_counter() - start,
        completed_utc=datetime.now(timezone.utc).isoformat(),
    )
    atomic_json(RESULTS / f"{name}.cost.json", status)
    atomic_json(RESULTS / "status.json", status)


def training_job(name, model, manifest, policy, lr, budget="text", seconds=1800.0):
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
        policy,
        "--budget",
        budget,
        "--lr",
        str(lr),
        "--seconds",
        str(seconds),
        "--save-every",
        "250",
    ]
    run_job(name, cmd, CK / name / "report.json")


def verify_exposures(a, b):
    rows = []
    for name in [a, b]:
        data = [
            json.loads(line) for line in (CK / name / "exposures.jsonl").read_text().splitlines()
        ]
        rows.append([(r["manifest_index"], r["text_sha256"], r["bytes"], r["lang"]) for r in data])
    if rows[0] != rows[1]:
        raise ValueError(f"Exact-text exposure comparison failed: {a}, {b}")
    return {
        "a": a,
        "b": b,
        "identical_raw_text_order": True,
        "segments": len(rows[0]),
        "raw_bytes": sum(r[2] for r in rows[0]),
    }


def main():
    CK.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    lock = (CK / "pipeline.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError("A v3 pipeline is already running") from exc
    if not torch.backends.mps.is_available():
        raise RuntimeError("Apple GPU unavailable; run this launcher in Mac Terminal")
    spec = json.loads((DATA / "experiment.json").read_text())
    for fp in spec["manifests"].values():
        if provenance.fingerprint(fp["path"])["sha256"] != fp["sha256"]:
            raise ValueError("Prepared manifest changed")
    stock, expanded = spec["stock"], spec["expanded"]
    for model, expected in [
        (stock, spec["stock_checkpoint"]),
        (expanded, spec["expanded_checkpoint"]),
    ]:
        if provenance.checkpoint(model)["checkpoint_id"] != expected["checkpoint_id"]:
            raise ValueError("Initial checkpoint changed")
    # Three short actual-MPS smoke tests; CPU unit tests do not prove GPU memory fits.
    mixed_rows = load_rows(DATA / "mixed.jsonl")
    sample = [next(r for r in mixed_rows if r["lang"] == lang) for lang in ["hye", "eng"]]
    smoke = DATA / "smoke.jsonl"
    contents = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in sample)
    if smoke.exists() and smoke.read_text() != contents:
        raise ValueError("Smoke manifest changed")
    smoke.write_text(contents)
    training_job("smoke_stock_all", stock, smoke, "all", 2e-5)
    training_job("smoke_expanded_emb", expanded, smoke, "emb", 1e-4)
    training_job("smoke_expanded_all", expanded, smoke, "all", 2e-5)
    # Same vocabulary-update POLICY and LR in both preparatory arms.
    training_job("stock_stage1_emb", stock, DATA / "stage1.jsonl", "emb", 1e-4)
    training_job("expanded_stage1_emb", expanded, DATA / "stage1.jsonl", "emb", 1e-4)
    s1check = verify_exposures("stock_stage1_emb", "expanded_stage1_emb")
    # Full-model adaptation: same exact mixed rows and order, both LR=2e-5.
    for prefix in ["stock", "expanded"]:
        training_job(
            f"{prefix}_stage2_text", CK / f"{prefix}_stage1_emb", DATA / "mixed.jsonl", "all", 2e-5
        )
    s2check = verify_exposures("stock_stage2_text", "expanded_stage2_text")
    # Equal TOTAL synchronized training-step wall time, including the respective
    # Stage 1; not FLOP equivalence or equal total pipeline/energy costs.
    s1times = {
        p: json.loads((CK / f"{p}_stage1_emb/report.json").read_text())["training_compute_seconds"]
        for p in ["stock", "expanded"]
    }
    total_budget = max(s1times.values()) + 1800.0
    budgets = {p: total_budget - s1times[p] for p in s1times}
    atomic_json(
        RESULTS / "comparison_plan.json",
        {
            "stage1": s1check,
            "stage2_matched_text": s2check,
            "equal_time_total_training_seconds": total_budget,
            "stage2_time_budgets": budgets,
            "equal_time_definition": "Synchronized training-step wall time; includes both stages, "
            "excludes initialization, checkpoints and evaluations; <=one-step overshoot.",
            "recipe": "Both Stage 1 arms train all embedding rows at 1e-4; both Stage 2 arms "
            "train all parameters at 2e-5. FP32 factored Adafactor; seed 0; "
            "~25% English raw-byte replay. Not a CARC AdamW reproduction.",
            "total_cost_note": "Stage 1 reused for both downstream comparisons. Report its cost "
            "in each adaptation recipe, do not double-count when reporting experiment cost.",
        },
    )
    for prefix in ["stock", "expanded"]:
        training_job(
            f"{prefix}_stage2_time",
            CK / f"{prefix}_stage1_emb",
            DATA / "mixed.jsonl",
            "all",
            2e-5,
            "time",
            budgets[prefix],
        )
    names = [
        "stock_stage1_emb",
        "expanded_stage1_emb",
        "stock_stage2_text",
        "expanded_stage2_text",
        "stock_stage2_time",
        "expanded_stage2_time",
    ]
    models = [f"stock={stock}"] + [f"{n}={CK / n}" for n in names]
    for module, filename, extra in [
        ("benchmark_inference", "prefill.json", ["--lang", "hye_Armn"]),
        ("evaluate", "flores.json", ["--lang", "hye_Armn", "--n-prompts", "100"]),
        ("evaluate_belebele", "belebele.json", ["--lang", "hye_Armn"]),
        ("benchmark_decode", "decode.json", ["--prompts", "10", "--repeats", "3"]),
    ]:
        run_job(
            module,
            [
                sys.executable,
                "-m",
                f"tokpremium.train.{module}",
                *models,
                "--out",
                str(RESULTS / filename),
                *extra,
            ],
            RESULTS / filename,
        )
    reports = {n: json.loads((CK / n / "report.json").read_text()) for n in names}
    final = {
        "status": "completed",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "reports": reports,
        "manifest_spec": spec,
        "exact_text_verified": [s1check, s2check],
        "cumulative_adaptation_cost": {
            f"{prefix}_{mode}": sum(
                reports[n]["training_compute_seconds"]
                for n in [f"{prefix}_stage1_emb", f"{prefix}_stage2_{mode}"]
            )
            for prefix in ["stock", "expanded"]
            for mode in ["text", "time"]
        },
    }
    atomic_json(RESULTS / "summary.json", final)
    atomic_json(
        RESULTS / "status.json", {"status": "completed", "completed_utc": final["completed_utc"]}
    )
    print("All local v3 training and evaluations completed", flush=True)


if __name__ == "__main__":
    main()
