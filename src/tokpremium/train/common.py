"""Shared pieces for stage-1/2 and the matched baseline: data, eval, device."""

from __future__ import annotations

import hashlib
import math
import platform
import subprocess
from argparse import Namespace
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import torch

from ..survey.metrics import normalize

EOT = 151643  # <|endoftext|>, Qwen's document separator; used as context-start


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_fp32(path: str, dev: torch.device):
    """Load a causal LM for training in float32 on `dev`, with a small RAM peak.

    Loads the weights in their stored dtype (bf16 for Qwen and for our saved
    checkpoints), moves them to the device, and only then upcasts. bf16 -> fp32
    is exact, so the result is bit-identical to from_pretrained(dtype=float32),
    but host RAM peaks at ~1 GiB instead of ~2.4 GiB (measured on Windows, where
    the freed host copy is not handed back to other programs).
    """
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(path, dtype="auto").to(dev).float()


def read_lines(path: str | Path) -> list[str]:
    return [normalize(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def file_fingerprint(path: str | Path) -> dict[str, str | int]:
    """Return a stable identity for an input file without loading it into memory."""
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": digest.hexdigest(),
    }


def git_provenance() -> dict[str, str | bool | None]:
    """Return the checked-out revision and whether tracked or untracked files differ."""
    cwd = Path(__file__).resolve().parent
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain=v1", "--untracked-files=all"],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}
    return {"commit": revision, "dirty": bool(status)}


def build_provenance(args: Namespace, dev: torch.device) -> dict:
    """Describe the code, runtime, and exact input files used by a training run."""
    inputs = {
        name: file_fingerprint(path)
        for name in ("corpus", "heldout", "english")
        if (path := getattr(args, name, None))
    }
    return {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "git": git_provenance(),
        "environment": environment(dev),
        "inputs": inputs,
    }


def environment(dev: torch.device) -> dict:
    """Software versions and hardware: timings are only comparable on one GPU model."""
    dev = torch.device(dev)
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "transformers": version("transformers"),
        "device": str(dev),
        "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None,
    }


CHECKPOINT_FILES = ("model.safetensors", "config.json", "tokenizer.json")


def checkpoint_identity(path: str) -> dict:
    """Pin down exactly which model an evaluation scored.

    A local checkpoint is identified by the sha256 of its weights, config and
    tokenizer, plus the provenance of the training run that wrote it (its
    report.json). A hub id is identified by the cached snapshot's commit, plus
    the same file hashes. The weight hash is what ties a number in a results
    file to one set of weights, even if a directory is later overwritten.
    """
    local = Path(path)
    ident: dict = {"spec": path}
    if not local.is_dir():
        try:
            from huggingface_hub import snapshot_download

            local = Path(snapshot_download(path, local_files_only=True))
            ident["hub_revision"] = local.name
        except Exception as exc:  # not cached, or not a hub id
            ident["error"] = f"could not resolve {path!r}: {exc}"
            return ident
    else:
        ident["path"] = local.resolve().as_posix()
    ident["files"] = {
        name: {k: v for k, v in file_fingerprint(local / name).items() if k != "path"}
        for name in CHECKPOINT_FILES
        if (local / name).exists()
    }
    report = local / "report.json"
    if report.exists():
        import json

        rep = json.loads(report.read_text(encoding="utf-8"))
        ident["training_report"] = {
            "sha256": file_fingerprint(report)["sha256"],
            "args": rep.get("args"),
            "provenance": rep.get("provenance"),
        }
    return ident


def eval_provenance(dev: torch.device) -> dict:
    """Code and runtime of an evaluation run (the counterpart of build_provenance)."""
    return {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git": git_provenance(),
        "environment": environment(dev),
    }


def pack(tok, texts: list[str], seq_len: int) -> torch.Tensor:
    """Concatenate docs with EOT between, cut into [N, seq_len] rows.

    Returns exactly the tokens a run will see, so budget = N * seq_len and
    "data exposure" is a number we can log for the matched-compute comparison.
    """
    stream: list[int] = []
    for ids in tok(texts, add_special_tokens=False)["input_ids"]:
        stream += ids + [EOT]
    n = len(stream) // seq_len
    return torch.tensor(stream[: n * seq_len]).view(n, seq_len)


@torch.no_grad()
def bits_per_byte(model, tok, texts: list[str], max_chars: int = 600) -> float:
    """Tokenizer-independent LM quality: total NLL in bits / UTF-8 bytes scored.

    Perplexity is not comparable across tokenizers (different denominators);
    this is. Each doc is truncated by characters, so every tokenizer scores the
    same text, and is prefixed with EOT so the first real token is scored too.
    """
    dev = next(model.parameters()).device
    model.eval()
    nll, n_bytes = 0.0, 0
    for t in texts:
        t = t[:max_chars]
        ids = torch.tensor([[EOT] + tok(t, add_special_tokens=False)["input_ids"]], device=dev)
        logits = model(ids).logits[:, :-1].float()
        nll += torch.nn.functional.cross_entropy(logits[0], ids[0, 1:], reduction="sum").item()
        n_bytes += len(t.encode("utf-8"))
    return nll / math.log(2) / n_bytes


def freeze_old_rows(weight: torch.nn.Parameter, first_new: int) -> None:
    """Zero the gradient of rows < first_new, so only new rows can move.

    With AdamW at weight_decay=0, a row whose gradient is always zero has zero
    moments and a zero update, so old rows stay bit-identical. Verified by a
    test and again at the end of every run.
    """
    weight.register_hook(lambda g: torch.cat([torch.zeros_like(g[:first_new]), g[first_new:]]))


def run_training(model, tok, args, params, old_rows: int | None = None) -> dict:
    """Shared loop for every arm, so arms differ only in tokenizer/trainables.

    Same packing, batch, step count, LR schedule and seed => matched compute.
    Reports bytes_seen (text exposure), which is what differs between arms.
    """
    import json
    import time

    dev = next(model.parameters()).device
    torch.manual_seed(args.seed)
    held = read_lines(args.heldout)[: args.eval_docs]
    eng = read_lines(args.english) if args.english else []
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / "ckpt.pt"
    resume = (
        torch.load(ckpt_path, map_location="cpu", weights_only=True) if ckpt_path.exists() else None
    )
    if resume:
        rep = resume["rep"]
        print(f"resuming from step {resume['step']}", flush=True)
    else:
        rep = {
            "args": vars(args),
            "provenance": build_provenance(args, dev),
            "tokens_seen": 0,
        }
        rep["bpb_tel_before"] = bits_per_byte(model, tok, held)
        if eng:
            rep["bpb_eng_before"] = bits_per_byte(model, tok, eng)
    print(rep, flush=True)

    texts = read_lines(args.corpus)
    data = pack(tok, texts, args.seq_len)
    tot_bytes = sum(len(t.encode()) for t in texts)
    n_tok_corpus = sum(len(x) for x in tok(texts, add_special_tokens=False)["input_ids"])
    bytes_per_tok = tot_bytes / n_tok_corpus
    steps = int(args.tokens // (args.batch * args.seq_len))
    # Gradient accumulation: the optimizer still steps once per `batch` rows, so
    # step count, LR schedule and tokens per step are unchanged; only peak memory
    # drops. Older runs and tests carry no micro_batch, which means "whole batch".
    micro = getattr(args, "micro_batch", None) or args.batch
    if args.batch % micro:
        raise ValueError(f"--batch {args.batch} is not a multiple of --micro-batch {micro}")
    opt =torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 20) * max(0.05, 1 - s / max(steps, 1))
    )
    snap = params[0][:old_rows].detach().clone() if old_rows else None
    perm = torch.randperm(len(data))
    start = 0
    if resume:
        with torch.no_grad():
            for p, v in zip(params, resume["params"], strict=True):
                p.copy_(v.to(p.device))
        opt.load_state_dict(resume["opt"])
        sched.load_state_dict(resume["sched"])
        start = resume["step"]
        # torch.load(map_location="cpu") put the snapshot on the CPU; the live
        # parameters are on the training device, and torch.equal needs both on one.
        snap = resume["snap"].to(dev) if resume["snap"] is not None else None
        del resume
    model.train()
    t0 = time.time()
    seen0 = rep["tokens_seen"]
    # Training time accumulates across resumes (saved in each checkpoint), so a
    # resumed run reports its whole cost, not just the last segment.
    secs0 = rep.get("seconds", 0.0)
    for step in range(start, steps):
        if getattr(args, "order", "random") == "sequential":
            # Rows in corpus order: an arm that reads N bytes reads exactly the
            # first N bytes of the training file, whatever its tokenizer.
            batch = data[torch.arange(step * args.batch, (step + 1) * args.batch) % len(data)]
        else:
            i = (step * args.batch) % max(len(data) - args.batch, 1)
            batch = data[perm[i : i + args.batch]]
        # Every row has seq_len - 1 targets, so the mean over equal-sized chunks,
        # each weighted by its share of rows, equals the whole-batch mean loss.
        loss = 0.0
        for chunk in batch.split(micro):
            chunk = chunk.to(dev)
            part = model(chunk, labels=chunk).loss * (len(chunk) / len(batch))
            part.backward()
            loss += part.detach()
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        rep["tokens_seen"] += batch.numel()
        if step % 25 == 0 or step == steps - 1:
            rate = (rep["tokens_seen"] - seen0) / (time.time() - t0)
            print(f"step {step + 1}/{steps} loss {loss.item():.3f} {rate:,.0f} tok/s", flush=True)
        if args.save_every and (step + 1) % args.save_every == 0 and step + 1 < steps:
            tmp = ckpt_path.with_suffix(".tmp")
            rep["seconds"] = secs0 + time.time() - t0
            torch.save(
                {
                    "step": step + 1,
                    "rep": rep,
                    "params": [p.detach().cpu() for p in params],
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                    "snap": snap,
                },
                tmp,
            )
            tmp.replace(ckpt_path)  # atomic: a crash mid-write never corrupts ckpt.pt

    rep["bytes_seen"] = int(rep["tokens_seen"] * bytes_per_tok)
    rep["train_bytes_per_token"] = bytes_per_tok
    rep["epochs"] = rep["tokens_seen"] / data.numel()  # > 1 means text was repeated
    rep["bpb_tel_after"] = bits_per_byte(model, tok, held)
    if eng:
        rep["bpb_eng_after"] = bits_per_byte(model, tok, eng)
    if snap is not None:
        rep["old_rows_unchanged"] = bool(torch.equal(params[0][:old_rows].detach(), snap))
    rep["seconds"] = secs0 + time.time() - t0  # training steps only, summed over resumes
    model.to(torch.bfloat16).save_pretrained(out)
    tok.save_pretrained(out)
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    ckpt_path.unlink(missing_ok=True)  # run finished; the ~2 GB resume state is not needed
    print(json.dumps({k: v for k, v in rep.items() if k != "args"}, indent=1))
    return rep


def add_common_args(ap) -> None:
    ap.add_argument("--out", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--english")
    ap.add_argument("--tokens", type=float, default=2e6, help="training token budget (compute)")
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument(
        "--micro-batch", type=int, default=None,
        help="rows per forward pass; must divide --batch (default: all of it)",
    )
    ap.add_argument(
        "--order", choices=["random", "sequential"], default="random",
        help="random: shuffled rows (original runs); sequential: corpus order, so arms "
             "with different tokenizers read the same documents in the same order",
    )
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval-docs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--save-every",
        type=int,
        default=50,
        help="steps between resumable checkpoints; 0=off",
    )
