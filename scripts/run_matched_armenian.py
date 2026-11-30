"""Matched Armenian rerun: every training arm, one at a time, with laptop guards.

    .venv/Scripts/python scripts/run_matched_armenian.py --dry-run   # show the plan
    .venv/Scripts/python scripts/run_matched_armenian.py             # run or resume

Safe to stop (Ctrl+C) and restart at any time: finished arms are skipped and an
interrupted arm resumes from its last checkpoint (every 50 steps).

Design (answers the midterm feedback):
  * every arm reads the same training file in the same order (--order sequential)
  * matched compute: every arm gets 2M tokens, batch 16 x 256, same schedule and seed
  * learning rate: every arm at 1e-3 and 1e-4; each arm is reported at its best
    rate on the held-out Armenian text (never on FLORES or Belebele)
  * trainables: stage1 with new rows only (original stage 1), stage1 with the whole
    embedding matrix, and the baseline with the whole embedding matrix
  * matched text: one extra baseline, at its best rate, given enough tokens to read
    the same bytes the best new-rows stage1 arm read

Laptop guards (src/tokpremium/train/guard.py). Nothing changes system settings:
  * one job at a time, at below-normal CPU priority, so the laptop stays usable
  * waits for mains power before starting; on battery, freezes the job in place
    (no progress lost) and lets the laptop sleep normally until it is plugged in
  * GPU at or above 87 C: freezes the job until it cools to 70 C
  * waits for 5.5 GiB of free RAM before starting a job (close other apps);
    stops the queue if free RAM falls under 0.5 GiB, rather than thrash
  * stops if the checkpoint disk would drop under 3 GiB free
  * keeps the laptop awake only while a job is running; cools down between jobs
  * checkpoints live outside OneDrive (default C:/tokpremium), which would
    otherwise re-upload the 2 GB resume file every 50 steps and can lock it mid-write
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from tokpremium.train import guard  # noqa: E402

LANG = "hye_Armn"
N_NEW = 4096
TOKENS = 2e6
LRS = ("1e-3", "1e-4")
DATA = REPO / "data" / "train" / LANG

# Measured 2026-11-16: loading takes ~1.6 GiB of RAM, then fp32 training needs
# ~4.6+ GiB of GPU memory on a ~3.2 GiB card, and Windows spills the rest into
# system RAM (~2.5 GiB more). 5.5 GiB free at the start leaves a margin.
MIN_RAM_START, MIN_RAM_RUN = 5.5, 0.5  # GiB
MIN_DISK_START, MIN_DISK_RUN = 8.0, 3.0  # GiB
HOT_C, COOL_C, START_C = 87, 70, 60
POLL_S, COOLDOWN_S, RETRIES = 15, 120, 3


class StopQueue(Exception):
    pass


def log(root: Path, msg: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
    print(line, flush=True)
    with (root / "logs" / "queue.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def plan(root: Path, tokens: float, micro: int = 1, save_every: int = 50) -> list[dict]:
    """Every job in order. micro and save_every change memory use and how often a
    resume point is written, never the training math (tests/test_resume.py)."""
    ck = root / "checkpoints"
    init = ck / f"{LANG}_{N_NEW}_meaninit"
    common = [
        "--corpus",
        str(DATA / "train.txt"),
        "--heldout",
        str(DATA / "heldout.txt"),
        "--english",
        str(DATA / "english.txt"),
        "--english-docs",  # all 997 FLORES+ English dev sentences, as in the 3080 runs
        "1000",
        "--tokens",
        str(tokens),
        "--batch",
        "16",
        "--micro-batch",
        str(micro),
        "--order",
        "sequential",
        "--save-every",
        str(save_every),
        "--seed",
        "0",
    ]
    jobs = [
        {
            "name": init.name,
            "done": init / "config.json",
            "cmd": [
                "-m",
                "tokpremium.vocab.init_embeddings",
                "--lang",
                LANG,
                "--pretokenizer",
                "shipped",
                "--n",
                str(N_NEW),
                "--out",
                str(init),
            ],
        }
    ]
    for lr in LRS:
        arms = [
            (
                f"hye_stage1_new_lr{lr}",
                ["tokpremium.train.stage1", "--ckpt", str(init), "--trainable", "new"],
            ),
            (
                f"hye_stage1_emb_lr{lr}",
                ["tokpremium.train.stage1", "--ckpt", str(init), "--trainable", "emb"],
            ),
            (f"hye_base_emb_lr{lr}", ["tokpremium.train.baseline", "--trainable", "emb"]),
        ]
        for name, (mod, *extra) in arms:
            out = ck / name
            jobs.append(
                {
                    "name": name,
                    "done": out / "report.json",
                    "cmd": ["-m", mod, *extra, "--lr", lr, "--out", str(out), *common],
                }
            )
    return jobs


def best(ck: Path, prefix: str) -> tuple[str, dict]:
    """The learning rate whose run has the lowest held-out bits/byte after training."""
    reps = {lr: json.loads((ck / f"{prefix}_lr{lr}" / "report.json").read_text()) for lr in LRS}
    lr = min(
        reps, key=lambda k: reps[k]["bpb_tel_after"]
    )  # 'tel' is the legacy name for the target
    return lr, reps[lr]


def text_job_name(lr: str) -> str:
    return f"hye_base_emb_lr{lr}_text"


def matched_text_job(
    root: Path, tokens: float, micro: int = 1, save_every: int = 50, lr: str | None = None
) -> dict:
    """The baseline given enough tokens to read the text the best stage1_new arm read.

    lr=None is the pre-registered choice: the baseline's best held-out rate. Any
    other rate in LRS is an extra, reported alongside (at 1e-3 the whole-matrix
    runs lose English, so a 1e-4 matched-text run shows the English-safe case).
    """
    ck = root / "checkpoints"
    _, s1 = best(ck, "hye_stage1_new")
    best_lr, base = best(ck, "hye_base_emb")
    lr = lr or best_lr
    text_tokens = round(s1["bytes_seen"] / base["train_bytes_per_token"])  # same at every lr
    job = plan(root, tokens, micro, save_every)[-1]  # a baseline job; swap name, lr, out, budget
    name = text_job_name(lr)
    cmd = list(job["cmd"])
    cmd[cmd.index("--lr") + 1] = lr
    cmd[cmd.index("--out") + 1] = str(ck / name)
    cmd[cmd.index("--tokens") + 1] = str(text_tokens)
    return {"name": name, "done": ck / name / "report.json", "cmd": cmd}


def preflight(root: Path, min_ram: float = MIN_RAM_START, heat_guard: bool = True) -> None:
    """Block until it is safe to start a job; raise StopQueue if it never will be."""
    waited = None
    while True:
        problems = []
        if guard.on_ac_power() is False:
            problems.append("on battery: plug the laptop in")
        ram = guard.available_ram_gib()
        if ram is not None and ram < min_ram:
            problems.append(f"free RAM {ram:.1f} GiB < {min_ram}: close browsers/other apps")
        temp = guard.gpu_temp_c() if heat_guard else None
        if temp is not None and temp > START_C:
            problems.append(f"GPU {temp} C > {START_C} C: cooling down")
        disk = guard.free_disk_gib(root)
        if disk < MIN_DISK_START:
            raise StopQueue(
                f"only {disk:.1f} GiB free on the checkpoint disk (need {MIN_DISK_START})"
            )
        if not problems:
            return
        if waited is None or time.time() - waited > 300:
            log(root, "waiting: " + "; ".join(problems))
            waited = time.time()
        time.sleep(60)


def run_job(root: Path, job: dict, heat_guard: bool = True) -> None:
    logf = (root / "logs" / f"{job['name']}.log").open("a", encoding="utf-8")
    flags = subprocess.BELOW_NORMAL_PRIORITY_CLASS if guard.IS_WINDOWS else 0
    proc = subprocess.Popen(
        [sys.executable, *job["cmd"]],
        cwd=REPO,
        stdout=logf,
        stderr=subprocess.STDOUT,
        creationflags=flags,
        env={**os.environ, "PYTHONUTF8": "1"},
    )
    frozen = None  # reason the job is suspended, if it is
    guard.keep_awake(True)
    try:
        while proc.poll() is None:
            time.sleep(POLL_S)
            ram, disk = guard.available_ram_gib(), guard.free_disk_gib(root)
            if ram is not None and ram < MIN_RAM_RUN:
                guard.kill_tree(proc.pid)
                raise StopQueue(
                    f"free RAM fell to {ram:.2f} GiB; stopped {job['name']} (it will resume)"
                )
            if disk < MIN_DISK_RUN:
                guard.kill_tree(proc.pid)
                raise StopQueue(f"disk fell to {disk:.1f} GiB free; stopped {job['name']}")
            ac, temp = guard.on_ac_power(), guard.gpu_temp_c() if heat_guard else None
            if frozen is None:
                if ac is False:
                    frozen = "battery"
                elif temp is not None and temp >= HOT_C:
                    frozen = "heat"
                if frozen and guard.suspend(proc.pid):
                    why = "on battery" if frozen == "battery" else f"GPU {temp} C"
                    log(root, f"paused {job['name']}: {why}")
                    guard.keep_awake(frozen != "battery")  # on battery, let the laptop sleep
                else:
                    frozen = None
            elif (frozen == "battery" and ac is not False) or (
                frozen == "heat" and (temp is None or temp <= COOL_C)
            ):
                guard.resume(proc.pid)
                guard.keep_awake(True)
                log(root, f"resumed {job['name']} (power {ac}, GPU {temp} C)")
                frozen = None
    except BaseException:
        if proc.poll() is None:
            guard.resume(proc.pid)
            guard.kill_tree(proc.pid)
        raise
    finally:
        guard.keep_awake(False)
        logf.close()


def git_dirty() -> bool:
    out = subprocess.run(["git", "status", "--porcelain"], cwd=REPO, capture_output=True, text=True)
    return bool(out.stdout.strip())


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--root", default="C:/tokpremium", help="checkpoints + logs (keep outside OneDrive)"
    )
    ap.add_argument("--tokens", type=float, default=TOKENS, help="override only for smoke tests")
    ap.add_argument("--only", nargs="*", help="run just these job names")
    ap.add_argument(
        "--min-ram",
        type=float,
        default=MIN_RAM_START,
        help="GiB of free RAM required before a job starts",
    )
    ap.add_argument(
        "--micro-batch",
        type=int,
        default=1,
        help="rows per forward pass (memory only; 1 fits the 4 GB laptop GPU, 4 a 16 GB T4)",
    )
    ap.add_argument("--save-every", type=int, default=50, help="steps between resume points")
    ap.add_argument(
        "--cooldown", type=float, default=COOLDOWN_S, help="seconds to rest the GPU between jobs"
    )
    ap.add_argument(
        "--no-heat-guard",
        action="store_true",
        help="skip the GPU temperature checks (datacenter GPUs such as Colab's T4 idle above "
        "the laptop's 60 C start limit and throttle themselves)",
    )
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--allow-dirty",
        action="store_true",
        help="run with uncommitted changes (smoke tests only: the run can't be traced to a commit)",
    )
    args = ap.parse_args()

    root = Path(args.root)
    (root / "logs").mkdir(parents=True, exist_ok=True)
    jobs = plan(root, args.tokens, args.micro_batch, args.save_every)
    # Matched-text runs are planned once the arms they depend on have finished:
    # by default the pre-registered one (None = best rate); with --only, the ones named.
    text_lrs: list[str | None] = [None]
    if args.only:
        jobs = [j for j in jobs if j["name"] in args.only]
        text_lrs = [lr for lr in LRS if text_job_name(lr) in args.only]
    if args.dry_run:
        for j in jobs:
            state = "done" if j["done"].exists() else "todo"
            print(f"[{state}] {j['name']}\n    python {' '.join(j['cmd'])}")
        print("[after the above] matched-text baseline at the best baseline rate")
        return 0
    if git_dirty() and not args.allow_dirty:
        print("Uncommitted changes: commit first so every run is traceable to a commit.")
        return 1
    if not (DATA / "manifest.json").exists():
        print(f"No training data in {DATA}: run python -m tokpremium.train.build_data first.")
        return 1

    try:
        while True:
            todo = [j for j in jobs if not j["done"].exists()]
            if not todo and text_lrs:
                lr = text_lrs.pop(0)
                jobs.append(
                    matched_text_job(root, args.tokens, args.micro_batch, args.save_every, lr)
                )
                continue
            if not todo:
                break
            job = todo[0]
            for attempt in range(1, RETRIES + 1):
                heat_guard = not args.no_heat_guard
                preflight(root, args.min_ram, heat_guard)
                log(root, f"start {job['name']} (attempt {attempt})")
                t0 = time.time()
                run_job(root, job, heat_guard)
                if job["done"].exists():
                    log(root, f"done  {job['name']} in {(time.time() - t0) / 3600:.2f} h")
                    break
                log(root, f"{job['name']} exited without finishing; see logs/{job['name']}.log")
            else:
                raise StopQueue(f"{job['name']} failed {RETRIES} times")
            time.sleep(args.cooldown)
    except StopQueue as e:
        log(root, f"STOPPED: {e}")
        return 2
    except KeyboardInterrupt:
        log(root, "stopped by user; rerun this script to resume")
        return 130
    log(root, "all jobs finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
