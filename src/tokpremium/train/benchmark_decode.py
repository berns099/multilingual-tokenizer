"""Greedy autoregressive latency on identical raw prompts, with output lengths.

Prefill/first-token and subsequent cached decoding are separated. Generation
content differs across models; bytes/s is descriptive, not equal-quality work.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import psutil
import torch
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

from ..data.flores import load_sentences
from . import common, provenance
from .benchmark_inference import summarize_timings, sync_device


@torch.inference_mode()
def decode_once(model, tok, prompt, max_tokens=60):
    dev = next(model.parameters()).device
    ids = torch.tensor(
        [[common.EOT] + tok(prompt, add_special_tokens=False)["input_ids"]], device=dev
    )
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or [])
    generated = []
    sync_device(dev)
    start = time.perf_counter()
    output = model(ids, use_cache=True)
    token = output.logits[:, -1].argmax(-1, keepdim=True)
    sync_device(dev)
    first = time.perf_counter() - start
    cache = output.past_key_values
    del output
    generated.append(int(token.item()))
    per_step = []
    while len(generated) < max_tokens and generated[-1] not in eos:
        sync_device(dev)
        step_start = time.perf_counter()
        output = model(token, past_key_values=cache, use_cache=True)
        token = output.logits[:, -1].argmax(-1, keepdim=True)
        cache = output.past_key_values
        del output
        sync_device(dev)
        per_step.append(time.perf_counter() - step_start)
        generated.append(int(token.item()))
    sync_device(dev)
    total = time.perf_counter() - start
    text = tok.decode(generated, skip_special_tokens=True)
    return {
        "prompt": prompt,
        "continuation": text,
        "generated_token_ids": generated,
        "generated_tokens_including_eos": len(generated),
        "generated_utf8_bytes_excluding_specials": len(text.encode()),
        "first_token_seconds": first,
        "decode_step_seconds": per_step,
        "generation_seconds": total,
        "ended_on_eos": generated[-1] in eos,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("models", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=60)
    args = ap.parse_args()
    if min(args.prompts, args.repeats, args.max_tokens) < 1:
        ap.error("All counts must be positive")
    texts = {
        lang: [t[:60] for t in load_sentences(lang, split="dev")[: args.prompts]]
        for lang in ["hye_Armn", "eng_Latn"]
    }
    execution = provenance.evaluation_record(args)
    dev = common.device()
    results = {}
    for spec in args.models:
        name, path = spec.split("=", 1)
        if name in results:
            ap.error("Duplicate model alias")
        started = time.perf_counter()
        tok = PreTrainedTokenizerFast.from_pretrained(path, local_files_only=True)
        model = (
            AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True)
            .to(dev)
            .eval()
        )
        sync_device(dev)
        setup = time.perf_counter() - started
        execution["models"][name] = provenance.checkpoint(path, model)
        decode_once(model, tok, texts["hye_Armn"][0], args.max_tokens)
        print(f"Decode benchmark {name} on {dev}", flush=True)
        by_lang = {}
        for lang, prompts in texts.items():
            rows = [
                decode_once(model, tok, p, args.max_tokens)
                for _ in range(args.repeats)
                for p in prompts
            ]
            seconds = sum(r["generation_seconds"] for r in rows)
            steps = [s for r in rows for s in r["decode_step_seconds"]]
            by_lang[lang] = {
                "first_token": summarize_timings([r["first_token_seconds"] for r in rows]),
                "cached_decode_per_token": summarize_timings(steps) if steps else None,
                "total_generation_seconds": seconds,
                "generated_bytes_per_second": sum(
                    r["generated_utf8_bytes_excluding_specials"] for r in rows
                )
                / seconds,
                "mean_generated_tokens": sum(r["generated_tokens_including_eos"] for r in rows)
                / len(rows),
                "rows": rows,
            }
        results[name] = {
            "setup_seconds": setup,
            "languages": by_lang,
            "process_rss_bytes_after": psutil.Process().memory_info().rss,
            "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * (1 if sys.platform == "darwin" else 1024),
            "mps_allocated_after": torch.mps.current_allocated_memory()
            if dev.type == "mps"
            else None,
        }
        del model
        if dev.type == "mps":
            torch.mps.empty_cache()
    report = {
        "models": results,
        "config": vars(args),
        "timing_scope": "Manual greedy cache loop; model calls + argmax + device synchronization. "
        "Full generation includes EOS checks but excludes tokenization, tensor preparation "
        "and final text decode. Per-step synchronization changes production throughput. "
        "Output lengths and contents differ; not a quality-controlled speedup.",
        "memory_scope": "RSS peak is cumulative for this process, not per-model GPU peak.",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    provenance.save_evaluation(out, execution, texts)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
