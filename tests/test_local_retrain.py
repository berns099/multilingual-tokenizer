import argparse
import json

import pytest
import torch

from tokpremium.train import local_retrain as local


class CharTokenizer:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(text)}


def test_common_segments_keep_every_character_and_fit_both_tokenizers():
    class DoubleTokenizer(CharTokenizer):
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": list(text) * 2}

    text = "Հայերեն English 123" * 5
    toks = [CharTokenizer(), DoubleTokenizer()]
    chunks = list(local.split_segments(text, toks, max_tokens=17, chars=40))
    assert "".join(chunks) == text
    assert all(len(t(c)["input_ids"]) + 1 <= 17 for c in chunks for t in toks)


def test_manifest_detects_text_tampering(tmp_path):
    rows = local.select_rows(["Հայերեն տեքստ " * 10], "hye", 60, [CharTokenizer()])
    path = tmp_path / "manifest.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    assert local.load_rows(path) == rows
    rows[0]["text"] += "extra"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    with pytest.raises(ValueError, match="corrupted"):
        local.load_rows(path)


@pytest.fixture
def tiny_checkpoint(tmp_path):
    from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast

    try:
        tok = PreTrainedTokenizerFast.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
        cfg = AutoConfig.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
    except OSError:
        pytest.skip("Cached tokenizer/config unavailable")
    cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers = 16, 32, 1
    cfg.num_attention_heads = cfg.num_key_value_heads = 2
    cfg.head_dim = 8
    cfg.layer_types = cfg.layer_types[:1]
    cfg.attention_dropout = 0.0
    torch.manual_seed(1)
    model = AutoModelForCausalLM.from_config(cfg)
    out = tmp_path / "initial"
    model.save_pretrained(out)
    tok.save_pretrained(out)
    return out


def test_full_model_training_exact_exposures_and_resume(tiny_checkpoint, tmp_path, monkeypatch):
    rows = local.select_rows(
        ["Հայերեն լեզու " * 6, "English language " * 6], "hye", 60, [CharTokenizer()]
    )
    # Ensure >=3 independently logged updates.
    rows = rows * 4
    manifest = tmp_path / "text.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in rows))

    def args(out):
        return argparse.Namespace(
            command="train",
            model=str(tiny_checkpoint),
            manifest=str(manifest),
            out=str(out),
            policy="all",
            budget="text",
            seconds=1.0,
            lr=2e-5,
            seed=0,
            first_new=151669,
            save_every=1,
            device="cpu",
        )

    ref = tmp_path / "reference"
    local.train(args(ref))
    out = tmp_path / "resumed"
    original = local.Adafactor.step
    calls = [0]

    def crash(self, *a, **kw):
        calls[0] += 1
        if calls[0] == 3:
            raise RuntimeError("test crash")
        return original(self, *a, **kw)

    monkeypatch.setattr(local.Adafactor, "step", crash)
    with pytest.raises(RuntimeError, match="test crash"):
        local.train(args(out))
    monkeypatch.setattr(local.Adafactor, "step", original)
    assert (out / "resume.pt").exists()
    local.train(args(out))
    r = json.loads((out / "report.json").read_text())
    assert r["bytes_seen"] == sum(x["bytes"] for x in rows)
    assert r["step"] == len(rows)
    lines = [json.loads(x) for x in (out / "exposures.jsonl").read_text().splitlines()]
    assert [x["manifest_index"] for x in lines] == list(range(len(rows)))
    assert [x["text_sha256"] for x in lines] == [x["text_sha256"] for x in rows]
    from safetensors.torch import load_file

    a, b = load_file(str(ref / "model.safetensors")), load_file(str(out / "model.safetensors"))
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert not (out / "resume.pt").exists()
    assert r["initial_checkpoint"]["checkpoint_id"]


def test_cached_decode_matches_greedy_generate(tiny_checkpoint):
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

    from tokpremium.train.benchmark_decode import decode_once

    tok = PreTrainedTokenizerFast.from_pretrained(tiny_checkpoint)
    model = AutoModelForCausalLM.from_pretrained(tiny_checkpoint).eval()
    prompt = "English language"
    ids = torch.tensor([[local.common.EOT] + tok(prompt, add_special_tokens=False)["input_ids"]])
    expected = model.generate(
        ids, max_new_tokens=4, do_sample=False, repetition_penalty=1.0, use_cache=True
    )[0, ids.shape[1] :].tolist()
    result = decode_once(model, tok, prompt, max_tokens=4)
    assert result["generated_token_ids"] == expected
    assert result["generated_tokens_including_eos"] == len(expected)
    assert len(result["decode_step_seconds"]) == len(expected) - 1
