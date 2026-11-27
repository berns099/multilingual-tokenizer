"""Matched Armenian rerun on Google Colab: train every arm, then evaluate.

    python scripts/colab_armenian.py --drive /content/drive/MyDrive/colab_armenian --smoke
    python scripts/colab_armenian.py --drive /content/drive/MyDrive/colab_armenian

Also runs on a Windows desktop GPU: point --drive at the folder that should
receive results (e.g. an external SSD) and --local at a fast internal disk, and
pass --heat-guard (a desktop card idles cool, so the laptop temperature checks
apply). The whole session keeps Windows awake, evaluation included.

Same jobs, data and arguments as scripts/run_matched_armenian.py (which this
drives one job at a time), with Colab settings: micro-batch 4 (fits a 16 GB T4;
gradient accumulation does not change the math) and a resume point every 100
steps.

Where things live:
  * training writes to the Colab disk (--local). Resume files go there, not to
    Drive: Drive keeps every overwritten or deleted 2 GB resume file in its
    trash, which counts against the storage quota.
  * each finished run is copied to <drive>/checkpoints (about 1.2 GB each,
    ~10 GB in all), done-marker files last, so a copy cut off by a disconnect
    never looks finished. On a new session, finished runs are restored from
    Drive and skipped; only the run that was in progress starts over.
  * <drive>/results gets everything needed for the write-up: one report.json per
    run, training_summary.csv, flores/<model>.json and belebele/<model>.json (one
    file per model, saved as each finishes), inference_benchmark.json, and logs.

Order: the six arms, the pre-registered matched-text run (the baseline's best
held-out rate), evaluation of stock + every run, then an extra matched-text run
at the other rate and its evaluation. Every run is evaluated, because at 1e-3
the whole-matrix arms gain the most Armenian but lose English; the
pre-registered choice (best held-out Armenian bits/byte, never FLORES or
Belebele) is flagged in training_summary.csv. All models are timed in one
benchmark call; the extra run, added later, keeps the stock tokenizer and
architecture, so its speed is the stock model's.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import run_matched_armenian as queue  # noqa: E402

GB = 1e9
CKPT_GB = 1.25  # one finished bf16 checkpoint
MARKERS = ("config.json", "report.json")  # what "done" checks; copied last
ARMS = ("hye_stage1_new", "hye_stage1_emb", "hye_base_emb")


def finished(d: Path) -> bool:
    return (d / "report.json").exists() or (
        d.name.endswith("_meaninit") and (d / "config.json").exists()
    )


def mirror(src: Path, dst: Path) -> None:
    """Copy a finished checkpoint directory, done-markers last."""
    files = [f for f in src.iterdir() if f.is_file() and not f.name.startswith("ckpt.")]
    files.sort(key=lambda f: MARKERS.index(f.name) + 1 if f.name in MARKERS else 0)
    dst.mkdir(parents=True, exist_ok=True)
    for f in files:
        out = dst / f.name
        if not (out.exists() and out.stat().st_size == f.stat().st_size):
            shutil.copyfile(f, out)


def restore(drive_ck: Path, local_ck: Path) -> None:
    for d in sorted(drive_ck.iterdir()) if drive_ck.exists() else []:
        if d.is_dir() and finished(d) and not finished(local_ck / d.name):
            print(f"restoring {d.name} from Drive", flush=True)
            mirror(d, local_ck / d.name)


def last_step(log: Path) -> str | None:
    if not log.exists():
        return None
    lines = [s for s in log.read_text(errors="replace").splitlines() if s.startswith("step ")]
    return lines[-1] if lines else None


def _env() -> dict:
    """Children import tokpremium from this checkout (no pip install -e needed) and
    print UTF-8, so Armenian generations can't crash on a Windows console."""
    path = os.pathsep.join(p for p in (str(REPO / "src"), os.environ.get("PYTHONPATH")) if p)
    return {**os.environ, "PYTHONPATH": path, "PYTHONUTF8": "1"}


def run_queue(args, local: Path, extra: list[str], log: Path) -> None:
    cmd = [
        sys.executable,
        str(REPO / "scripts" / "run_matched_armenian.py"),
        "--root",
        str(local),
        "--tokens",
        str(args.tokens),
        "--micro-batch",
        str(args.micro_batch),
        "--save-every",
        str(args.save_every),
        "--cooldown",
        "0",
        # Colab's T4s idle above the laptop's 60 C start limit; a desktop card does not
        *([] if args.heat_guard else ["--no-heat-guard"]),
        *extra,
    ]
    proc = subprocess.Popen(cmd, cwd=REPO, env=_env())
    shown = None
    while True:
        try:
            proc.wait(timeout=60)
            break
        except subprocess.TimeoutExpired:
            step = last_step(log)
            if step and step != shown:
                print(f"    {log.stem}: {step}", flush=True)
                shown = step


def run_module(module: str, argv: list[str]) -> int:
    print("$ python -m", module, " ".join(argv), flush=True)
    return subprocess.run([sys.executable, "-m", module, *argv], cwd=REPO, env=_env()).returncode


def summarize(local_ck: Path, results: Path) -> list[dict]:
    rows = []
    reports = results / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    chosen = set()  # each arm at its best held-out rate, plus the matched-text run
    for prefix in ARMS:
        try:
            chosen.add(f"{prefix}_lr{queue.best(local_ck, prefix)[0]}")
        except FileNotFoundError:
            pass
    for d in sorted(local_ck.iterdir()):
        rep_path = d / "report.json"
        if not rep_path.exists():
            continue
        shutil.copyfile(rep_path, reports / f"{d.name}.json")
        rep = json.loads(rep_path.read_text())
        a = rep["args"]
        rows.append(
            {
                "run": d.name,
                "lr": a["lr"],
                "trainable": a.get("trainable"),
                "tokens_seen": rep["tokens_seen"],
                "bytes_seen": rep["bytes_seen"],
                "epochs": round(rep["epochs"], 3),
                "hye_bpb_before": round(rep["bpb_tel_before"], 4),
                "hye_bpb_after": round(rep["bpb_tel_after"], 4),
                "eng_bpb_before": round(rep.get("bpb_eng_before", float("nan")), 4),
                "eng_bpb_after": round(rep.get("bpb_eng_after", float("nan")), 4),
                "train_hours": round(rep["seconds"] / 3600, 3),
                "gpu": rep["provenance"]["environment"].get("gpu"),
                "commit": rep["provenance"]["git"]["commit"],
                "chosen_lr": d.name in chosen or d.name.endswith("_text"),
            }
        )
    if rows:
        with (results / "training_summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        for r in rows:
            print(
                f"{r['run']:<28} hye bpb {r['hye_bpb_before']:.3f} -> {r['hye_bpb_after']:.3f}"
                f"   eng {r['eng_bpb_before']:.3f} -> {r['eng_bpb_after']:.3f}"
                f"   {r['bytes_seen'] / 1e6:6.1f} MB read   {r['train_hours']:.2f} h"
                f"{'   <- chosen' if r['chosen_lr'] else ''}"
            )
    return rows


def eval_models(local_ck: Path) -> list[tuple[str, str]]:
    """Stock plus every finished run, the 1e-3 runs first so the main results land first.

    Every run is evaluated, not only each arm's best held-out rate: at 1e-3 the
    whole-matrix arms win on Armenian but lose English, so the report shows the
    full trade-off; the pre-registered choice is still flagged in training_summary.csv.
    """
    runs = [d for d in local_ck.iterdir() if (d / "report.json").exists()]
    runs.sort(key=lambda d: ("lr1e-3" not in d.name, d.name))
    return [("stock", "Qwen/Qwen3-0.6B")] + [(d.name, str(d)) for d in runs]


def evaluate(local_ck: Path, results: Path, smoke: bool) -> int:
    """FLORES + Belebele one model at a time, each saved to Drive as soon as it is done,
    so a disconnect loses at most one model; then one benchmark call over all models
    (timings are only comparable when measured together)."""
    models = eval_models(local_ck)
    print("evaluating:", *(f"{n}={p}" for n, p in models), sep="\n  ")
    per_model = [
        ("tokpremium.train.evaluate", "flores", ["--n-prompts", "1" if smoke else "5"]),
        ("tokpremium.train.evaluate_belebele", "belebele", ["--limit", "20"] if smoke else []),
    ]
    tmp = Path(tempfile.gettempdir()) / "eval.json"
    failed = 0
    for module, kind, extra in per_model:
        (results / kind).mkdir(parents=True, exist_ok=True)
        for name, path in models:
            out = results / kind / f"{name}.json"
            if out.exists():
                continue
            tmp.unlink(missing_ok=True)
            rc = run_module(
                module, ["--lang", queue.LANG, "--out", str(tmp), *extra, f"{name}={path}"]
            )
            if rc == 0 and tmp.exists():
                shutil.copyfile(tmp, out)
            else:
                print(f"!! {module} failed on {name} (exit {rc})", flush=True)
                failed += 1

    out = results / "inference_benchmark.json"
    if out.exists():
        print("inference_benchmark.json already on Drive; delete it to re-time", flush=True)
    else:
        tmp.unlink(missing_ok=True)
        extra = ["--max-sentences", "5", "--warmup", "1", "--repeats", "2"] if smoke else []
        specs = [f"{n}={p}" for n, p in models]
        rc = run_module(
            "tokpremium.train.benchmark_inference",
            ["--lang", queue.LANG, "--out", str(tmp), *extra, *specs],
        )
        if rc == 0 and tmp.exists():
            shutil.copyfile(tmp, out)
        else:
            print(f"!! benchmark failed (exit {rc})", flush=True)
            failed += 1
    return failed


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--drive", required=True, help="Drive folder for finished runs + results")
    ap.add_argument("--local", default="/content/tokpremium", help="fast scratch for training")
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--tokens", type=float, default=queue.TOKENS)
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="tiny end-to-end check (~15 min); only its results go to <drive>/smoke",
    )
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument(
        "--no-extra-text",
        action="store_true",
        help="skip the extra matched-text run at the other learning rate",
    )
    ap.add_argument(
        "--heat-guard",
        action="store_true",
        help="keep the GPU temperature checks (start under 60 C, pause at 87 C): desktop GPUs",
    )
    args = ap.parse_args()

    import torch

    if not torch.cuda.is_available():
        print("No GPU. In Colab: Runtime > Change runtime type > T4 GPU, then rerun.")
        return 1
    print("GPU:", torch.cuda.get_device_name(0), flush=True)

    drive, local = Path(args.drive), Path(args.local)
    if args.smoke:  # tiny runs; checkpoints stay on the Colab disk, only results go to Drive
        drive, local, args.tokens = drive / "smoke", local.with_name(local.name + "-smoke"), 16384
    local_ck, drive_ck, results = local / "checkpoints", drive / "checkpoints", drive / "results"
    for d in (local_ck, local / "logs", results):
        d.mkdir(parents=True, exist_ok=True)

    jobs = queue.plan(local, args.tokens, args.micro_batch, args.save_every)
    if not args.smoke:
        restore(drive_ck, local_ck)
        todo = [j for j in jobs if not finished(drive_ck / j["name"])]
        need = (len(todo) + 2) * CKPT_GB  # + 2: the matched-text runs
        free = shutil.disk_usage(drive).free / GB
        print(f"{len(jobs) - len(todo)} of {len(jobs)} runs on Drive; Drive has {free:.1f} GB free")
        if free < need:
            print(f"!! The remaining runs need about {need:.0f} GB on Drive. Free up space first.")
            return 1

    def save(job: dict) -> None:
        if not args.smoke and not finished(drive_ck / job["name"]):
            mirror(job["done"].parent, drive_ck / job["name"])
            print(f"   {job['name']} saved to Drive", flush=True)

    t0 = time.time()
    for job in jobs:
        name = job["name"]
        if not job["done"].exists():
            print(f"== {name}", flush=True)
            run_queue(args, local, ["--only", name], local / "logs" / f"{name}.log")
            if not job["done"].exists():
                print(f"!! {name} did not finish; see {local}/logs/{name}.log. Rerun to resume.")
                shutil.copytree(local / "logs", results / "logs", dirs_exist_ok=True)
                return 2
        save(job)

    def train_text(lr: str | None) -> bool:
        text = queue.matched_text_job(local, args.tokens, args.micro_batch, args.save_every, lr)
        if not text["done"].exists():
            print(f"== {text['name']} (matched text)", flush=True)
            run_queue(args, local, ["--only", text["name"]], local / "logs" / f"{text['name']}.log")
            shutil.copytree(local / "logs", results / "logs", dirs_exist_ok=True)
            if not text["done"].exists():
                print(f"!! {text['name']} did not finish; rerun to resume.")
                return False
        save(text)
        return True

    def report() -> int:
        summarize(local_ck, results)
        if args.no_eval:
            return 0
        failed = evaluate(local_ck, results, args.smoke)
        print(f"\nresults in {results}" + (f" ({failed} evaluation(s) failed)" if failed else ""))
        return failed

    # 1. the pre-registered matched-text run, then evaluate everything trained so far
    if not train_text(None):
        return 2
    print(f"training done ({(time.time() - t0) / 3600:.2f} h this session)\n", flush=True)
    if report():
        return 1

    # 2. extra: matched text at the other rate(s), then evaluate the new model(s) only
    if args.no_extra_text:
        return 0
    best_lr = queue.best(local_ck, "hye_base_emb")[0]
    for lr in (lr for lr in queue.LRS if lr != best_lr):
        if not train_text(lr):
            return 2
    return 1 if report() else 0


if __name__ == "__main__":
    with queue.guard.awake():  # Windows: no sleep mid-run, evaluation included (no-op elsewhere)
        sys.exit(main())
