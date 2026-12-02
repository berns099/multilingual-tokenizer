"""A separate, low-memory Armenian experiment; never overwrites October runs.

Strict identical-text manifests and synchronized training-time budgets are distinct
comparisons. Full-model arms use FP32 Adafactor on a 16 GB Mac, NOT CARC AdamW.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import resource
import sys
import time
from pathlib import Path

import psutil
import torch
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast
from transformers.optimization import Adafactor

from . import common, provenance
from .benchmark_inference import sync_device


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    tmp.replace(path)


def split_segments(text, tokenizers, max_tokens=256, chars=128):
    """Same raw Unicode slices for both models; neither drops the last slice."""
    for offset in range(0, len(text), chars):
        pending = [text[offset : offset + chars]]
        while pending:
            part = pending.pop(0)
            if all(
                len(tok(part, add_special_tokens=False)["input_ids"]) + 1 <= max_tokens
                for tok in tokenizers
            ):
                yield part
            else:
                if len(part) < 2:
                    raise ValueError("Single character exceeds model context")
                mid = len(part) // 2
                pending[:0] = [part[:mid], part[mid:]]


def select_rows(lines, lang, byte_budget, tokenizers):
    rows = []
    total = 0
    for source_index, text in enumerate(lines):
        if total >= byte_budget:
            break
        for segment_index, text_slice in enumerate(split_segments(text, tokenizers)):
            if total >= byte_budget:
                break
            b = len(text_slice.encode())
            rows.append(
                {
                    "lang": lang,
                    "source_index": source_index,
                    "segment_index": segment_index,
                    "text": text_slice,
                    "bytes": b,
                    "text_sha256": hashlib.sha256(text_slice.encode()).hexdigest(),
                }
            )
            total += b
    if total < byte_budget:
        raise ValueError(f"Not enough {lang} text for byte budget")
    return rows


def prepare(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "experiment.json").exists():
        raise ValueError("Prepared experiment exists; use it unchanged or choose a new directory")
    toks = [
        PreTrainedTokenizerFast.from_pretrained(p, local_files_only=True)
        for p in (args.stock, args.expanded)
    ]
    train = common.read_lines("data/hye_train.txt")
    english = common.read_lines("data/english_replay_wikitext.txt")
    # English FLORES remains an evaluation-only probe. Replay is WikiText TRAIN.
    probes = json.loads(Path("data/flores/eng_Latn.dev.json").read_text())
    english = [
        x for x in english if len(x) >= 80 and not any(s in x for s in probes if len(s) >= 40)
    ]
    rng = random.Random(0)
    rng.shuffle(english)
    stage1 = select_rows(train, "hye", 2 * 1024**2, toks)
    hye = select_rows(train, "hye", 1024**2, toks)
    eng = select_rows(english, "eng", 1024**2 // 3, toks)
    mixed = hye + eng
    rng.shuffle(mixed)
    joined = "\n".join(train)
    held = [
        x for x in common.read_lines("data/hye_heldout.txt") if len(x) >= 80 and x not in joined
    ][:100]
    if len(held) != 100:
        raise ValueError("Need 100 clean heldout paragraphs")
    atomic_json(out / "heldout.json", held)
    atomic_json(out / "english_probe.json", probes[:100])
    for name, rows in [("stage1", stage1), ("mixed", mixed)]:
        with (out / f"{name}.jsonl").open("w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    spec = {
        "version": 1,
        "seed": 0,
        "stock": str(Path(args.stock).resolve()),
        "expanded": str(Path(args.expanded).resolve()),
        "stock_checkpoint": provenance.checkpoint(args.stock),
        "expanded_checkpoint": provenance.checkpoint(args.expanded),
        "source_inputs": {
            n: provenance.fingerprint(n)
            for n in [
                "data/hye_train.txt",
                "data/hye_heldout.txt",
                "data/english_replay_wikitext.txt",
            ]
        },
        "english_source": "Salesforce/wikitext, wikitext-2-raw-v1, train",
        "stage1": {"segments": len(stage1), "bytes": sum(r["bytes"] for r in stage1)},
        "mixed": {
            "segments": len(mixed),
            "bytes": sum(r["bytes"] for r in mixed),
            "english_byte_fraction": sum(r["bytes"] for r in eng) / sum(r["bytes"] for r in mixed),
        },
        "mix_definition": "approximately 25% English RAW BYTES, not tokens; identical rows/order",
        "optimizer": "FP32 Adafactor, fixed absolute LR, no first moment, weight decay zero",
        "comparison_limits": "New low-memory recipe, not a reproduction of CARC AdamW; seed 0 only",
        "manifests": {
            n: provenance.fingerprint(out / n)
            for n in ["stage1.jsonl", "mixed.jsonl", "heldout.json", "english_probe.json"]
        },
        "runtime": provenance.runtime(),
    }
    atomic_json(out / "experiment.json", spec)
    print(json.dumps({k: spec[k] for k in ["stage1", "mixed", "mix_definition"]}, indent=2))


def load_rows(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line]
    for r in rows:
        if (
            r["bytes"] != len(r["text"].encode())
            or r["text_sha256"] != hashlib.sha256(r["text"].encode()).hexdigest()
        ):
            raise ValueError("Manifest content corrupted")
    if not rows:
        raise ValueError("Empty training manifest")
    return rows


def schedule(progress):
    """Same relative warmup and decay policy in each predeclared budget."""
    return min(1.0, (progress + 0.001) / 0.05) * max(0.05, 1 - progress)


def prefix_tensor_hash(weight, stop):
    digest = hashlib.sha256()
    for first in range(0, stop, 4096):
        digest.update(
            weight[first : min(first + 4096, stop)].detach().cpu().contiguous().numpy().tobytes()
        )
    return digest.hexdigest()


def train(args):
    dev = torch.device(args.device)
    if dev.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Apple GPU inaccessible here; run the launcher in Mac Terminal")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "report.json").exists():
        raise ValueError("Completed run exists; do not overwrite")
    started = time.perf_counter()
    manifest = provenance.fingerprint(args.manifest)
    initial = provenance.checkpoint(args.model)
    runtime = provenance.runtime()
    config = vars(args).copy()
    identity = provenance.content_id(
        {
            "args": config,
            "manifest": manifest["sha256"],
            "initial": initial["checkpoint_id"],
            "code": runtime["source_sha256"],
        }
    )
    resume_path = out / "resume.pt"
    state = (
        torch.load(resume_path, map_location="cpu", weights_only=True)
        if resume_path.exists()
        else None
    )
    if state and state["identity"] != identity:
        raise ValueError("Resume refused: code, data, initial checkpoint, or settings changed")
    # Cap context and batch, use factored optimizer states, checkpoint activations.
    tok = PreTrainedTokenizerFast.from_pretrained(args.model, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, local_files_only=True
        )
        .to(dev)
        .float()
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    torch.manual_seed(args.seed)
    if args.policy == "new":
        if not model.config.tie_word_embeddings:
            raise ValueError("New-row policy requires tied embeddings")
        for p in model.parameters():
            p.requires_grad_(False)
        emb = model.get_input_embeddings().weight
        emb.requires_grad_(True)
        common.freeze_old_rows(emb, args.first_new)
        model.enable_input_require_grads()
    elif args.policy == "emb":
        for p in model.parameters():
            p.requires_grad_(False)
        model.get_input_embeddings().weight.requires_grad_(True)
        if not model.config.tie_word_embeddings:
            model.get_output_embeddings().weight.requires_grad_(True)
        model.enable_input_require_grads()
    else:
        for p in model.parameters():
            p.requires_grad_(True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = Adafactor(
        params,
        lr=args.lr,
        scale_parameter=False,
        relative_step=False,
        warmup_init=False,
        weight_decay=0.0,
        beta1=None,
        clip_threshold=1.0,
    )
    rows = load_rows(args.manifest)
    encoded = [[common.EOT] + tok(r["text"], add_special_tokens=False)["input_ids"] for r in rows]
    if max(map(len, encoded)) > 256:
        raise ValueError("Manifest exceeds common context limit")
    log_path = out / "exposures.jsonl"
    rep = {
        "identity": identity,
        "config": config,
        "initial_checkpoint": initial,
        "manifest": manifest,
        "runtime": runtime,
        "step": 0,
        "training_compute_seconds": 0.0,
        "checkpoint_seconds": 0.0,
        "session_wall_seconds": 0.0,
        "bytes_seen": 0,
        "tokens_scored": 0,
        "language_bytes": {"hye": 0, "eng": 0},
        "peak_sampled_mps_allocated_bytes": 0,
        "peak_sampled_mps_driver_bytes": 0,
        "peak_sampled_process_rss_bytes": 0,
        "old_embedding_sha256_before": prefix_tensor_hash(
            model.get_input_embeddings().weight, args.first_new
        )
        if args.policy == "new"
        else None,
    }
    if state:
        model.load_state_dict(state["weights"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])
        if dev.type == "mps" and state.get("mps_rng") is not None:
            torch.mps.set_rng_state(state["mps_rng"])
        rep = state["report"]
        progress_path = out / "progress.json"
        if progress_path.exists():
            latest = json.loads(progress_path.read_text())
            if latest.get("identity") == identity and latest.get("step") == rep["step"]:
                rep = latest
        del state
        # Log is committed at each atomic checkpoint. Discard post-checkpoint rows.
        committed = rep["step"]
        lines = log_path.read_text().splitlines() if log_path.exists() else []
        log_path.write_text("\n".join(lines[:committed]) + ("\n" if committed else ""))
    elif log_path.exists():
        raise ValueError("Exposure log exists without a recoverable state")
    preparation_seconds = time.perf_counter() - started
    rep["startup_seconds_total"] = rep.get("startup_seconds_total", 0.0) + preparation_seconds
    atomic_json(
        out / "run.json",
        {"identity": identity, "report": rep, "startup_seconds_this_session": preparation_seconds},
    )
    if dev.type == "mps":
        torch.mps.empty_cache()
        torch.mps.reset_peak_memory_stats() if hasattr(
            torch.mps, "reset_peak_memory_stats"
        ) else None
    model.train()
    checkpoint_wall_base = rep["session_wall_seconds"]
    session_start = time.perf_counter()

    def save_state():
        nonlocal checkpoint_wall_base, session_start
        sync_device(dev)
        save_start = time.perf_counter()
        rep["session_wall_seconds"] = checkpoint_wall_base + save_start - session_start
        tmp = resume_path.with_suffix(".tmp")
        torch.save(
            {
                "identity": identity,
                "weights": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "optimizer": opt.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "mps_rng": torch.mps.get_rng_state() if dev.type == "mps" else None,
                "report": rep,
            },
            tmp,
        )
        tmp.replace(resume_path)
        rep["checkpoint_seconds"] += time.perf_counter() - save_start
        rep["session_wall_seconds"] = checkpoint_wall_base + time.perf_counter() - session_start
        # Cost update is also written outside the serialized checkpoint.
        atomic_json(out / "progress.json", rep)

    with log_path.open("a", buffering=1) as exposures:
        while True:
            step = rep["step"]
            if args.budget == "text" and step >= len(rows):
                break
            if args.budget == "time" and rep["training_compute_seconds"] >= args.seconds:
                break
            i = step % len(rows)
            progress = (
                step / len(rows)
                if args.budget == "text"
                else rep["training_compute_seconds"] / args.seconds
            )
            for group in opt.param_groups:
                group["lr"] = args.lr * schedule(progress)
            sync_device(dev)
            t0 = time.perf_counter()
            ids = torch.tensor([encoded[i]], device=dev)
            loss = model(ids, labels=ids, use_cache=False).loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at {step}")
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            sync_device(dev)
            elapsed = time.perf_counter() - t0
            rep["training_compute_seconds"] += elapsed
            rep["step"] += 1
            rep["bytes_seen"] += rows[i]["bytes"]
            rep["tokens_scored"] += len(encoded[i]) - 1
            rep["language_bytes"][rows[i]["lang"]] += rows[i]["bytes"]
            rep["peak_sampled_process_rss_bytes"] = max(
                rep["peak_sampled_process_rss_bytes"], psutil.Process().memory_info().rss
            )
            if dev.type == "mps":
                rep["peak_sampled_mps_allocated_bytes"] = max(
                    rep["peak_sampled_mps_allocated_bytes"], torch.mps.current_allocated_memory()
                )
                rep["peak_sampled_mps_driver_bytes"] = max(
                    rep["peak_sampled_mps_driver_bytes"], torch.mps.driver_allocated_memory()
                )
            exposures.write(
                json.dumps(
                    {
                        "step": rep["step"],
                        "manifest_index": i,
                        "text_sha256": rows[i]["text_sha256"],
                        "bytes": rows[i]["bytes"],
                        "lang": rows[i]["lang"],
                        "tokens_scored": len(encoded[i]) - 1,
                        "compute_seconds": elapsed,
                    }
                )
                + "\n"
            )
            if step % 25 == 0:
                target = str(len(rows)) if args.budget == "text" else f"{args.seconds}s compute"
                print(
                    f"step {rep['step']}/{target} loss={loss.item():.4f} "
                    f"compute={rep['training_compute_seconds']:.1f}s "
                    f"bytes={rep['bytes_seen']}",
                    flush=True,
                )
                atomic_json(out / "progress.json", rep)
            if rep["step"] % args.save_every == 0:
                exposures.flush()
                os.fsync(exposures.fileno())
                save_state()
        # State before final serialization permits recovery if saving output fails.
        exposures.flush()
        os.fsync(exposures.fileno())
        save_state()
    rep["session_wall_seconds"] = checkpoint_wall_base + time.perf_counter() - session_start
    rep["startup_seconds_last_session"] = preparation_seconds
    if args.policy == "new":
        rep["old_embedding_sha256_after"] = prefix_tensor_hash(
            model.get_input_embeddings().weight, args.first_new
        )
        if rep["old_embedding_sha256_after"] != rep["old_embedding_sha256_before"]:
            raise AssertionError("Frozen original rows changed")
    save_start = time.perf_counter()
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.to(dtype=torch.bfloat16).save_pretrained(out)
    tok.save_pretrained(out)
    sync_device(dev)
    rep["final_serialization_seconds"] = time.perf_counter() - save_start
    hashing_start = time.perf_counter()
    rep["checkpoint"] = provenance.checkpoint(out)
    rep["final_hashing_seconds"] = time.perf_counter() - hashing_start
    rep["measured_run_wall_seconds"] = (
        rep["startup_seconds_total"]
        + rep["session_wall_seconds"]
        + rep["final_serialization_seconds"]
        + rep["final_hashing_seconds"]
    )
    rep["process_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )
    rep["exposures"] = provenance.fingerprint(log_path)
    rep["cost_scope"] = {
        "compute": "Synchronized input transfer, forward, backward and optimizer steps; not FLOPs.",
        "time_budget": "Equal synchronized training-compute seconds with <=one-step overshoot.",
        "memory": "Sampled after optimizer step, may miss activation peaks; RSS and MPS overlap.",
        "text": "Exact manifest rows in order; all characters retained, no token-tail drop.",
    }
    atomic_json(out / "report.json", rep)
    resume_path.unlink(missing_ok=True)
    print(f"Completed {out}: {rep['step']} steps, {rep['bytes_seen']} exact raw bytes", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--stock", required=True)
    prep.add_argument("--expanded", required=True)
    prep.add_argument("--out", required=True)
    run = sub.add_parser("train")
    run.add_argument("--model", required=True)
    run.add_argument("--manifest", required=True)
    run.add_argument("--out", required=True)
    run.add_argument("--policy", choices=["new", "emb", "all"], required=True)
    run.add_argument("--budget", choices=["text", "time"], required=True)
    run.add_argument("--seconds", type=float, default=1800.0)
    run.add_argument("--lr", type=float, required=True)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--first-new", type=int, default=151669)
    run.add_argument("--save-every", type=int, default=250)
    run.add_argument("--device", choices=["mps", "cpu"], default="mps")
    args = parser.parse_args()
    if args.command == "train" and (args.seconds <= 0 or args.save_every <= 0):
        parser.error("seconds and save-every must be positive")
    prepare(args) if args.command == "prepare" else train(args)


if __name__ == "__main__":
    main()
