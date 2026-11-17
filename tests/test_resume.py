"""Resume must reproduce an uninterrupted run, on the device training uses.

Regression: after resuming, the old-rows snapshot loaded on the CPU while the
parameters lived on the GPU, so the final torch.equal crashed -- after all the
training had finished. A CPU-only test cannot see that, hence the mps case.
"""

import argparse

import pytest

torch = pytest.importorskip("torch")
tf = pytest.importorskip("transformers")

from tokpremium.train import common  # noqa: E402

DEVICES = (
    ["cpu"]
    + (["mps"] if torch.backends.mps.is_available() else [])
    + (["cuda"] if torch.cuda.is_available() else [])
)


class Boom(Exception):
    pass


def _setup(tmp_path):
    try:
        tok = tf.PreTrainedTokenizerFast.from_pretrained("Qwen/Qwen3-0.6B")
        cfg = tf.AutoConfig.from_pretrained("Qwen/Qwen3-0.6B")
    except Exception:
        pytest.skip("Qwen3-0.6B tokenizer/config not cached")
    (tmp_path / "t.txt").write_text("\n".join(["తెలుగు భాష చాలా అందమైనది " * 8] * 40), encoding="utf-8")
    cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers = 16, 32, 1
    cfg.num_attention_heads = cfg.num_key_value_heads = 2
    cfg.head_dim = 8
    cfg.layer_types = cfg.layer_types[:1]
    return tok, cfg


def _args(tmp_path, out, **kw):
    a = dict(
        out=str(out),
        corpus=str(tmp_path / "t.txt"),
        heldout=str(tmp_path / "t.txt"),
        english=None,
        tokens=8 * 2 * 16,
        seq_len=16,
        batch=2,
        lr=1e-2,
        eval_docs=3,
        seed=0,
        save_every=2,
    )
    return argparse.Namespace(**{**a, **kw})


@pytest.mark.parametrize("dev", DEVICES)
def test_micro_batches_match_whole_batch(tmp_path, dev):
    """Gradient accumulation changes peak memory, not the training trajectory."""
    tok, cfg = _setup(tmp_path)
    first_new = 151000

    def train(out, **kw):
        torch.manual_seed(1)
        # fp32 like stage1/baseline: from_config takes Qwen's bf16, and bf16 rounding
        # differs between a 4-row and a 1-row forward pass.
        m = tf.AutoModelForCausalLM.from_config(cfg).float().to(dev)
        for p in m.parameters():
            p.requires_grad_(False)
        w = m.get_input_embeddings().weight
        w.requires_grad_(True)
        common.freeze_old_rows(w, first_new)
        args = _args(tmp_path, tmp_path / out, batch=4, tokens=4 * 4 * 16, save_every=0, **kw)
        rep = common.run_training(m, tok, args, [w], old_rows=first_new)
        assert rep["old_rows_unchanged"] is True
        return w.detach().cpu().float()

    whole = train("whole")
    split = train("split", micro_batch=1)
    assert not torch.equal(whole[first_new:], torch.zeros_like(whole[first_new:]))
    assert torch.allclose(split, whole, atol=1e-5)


def test_sequential_order_reads_rows_in_corpus_order(tmp_path):
    """Two runs that differ only in token budget read the same leading rows."""
    tok, cfg = _setup(tmp_path)
    lines = [f"სიტყვა {i} " * 6 for i in range(60)]  # distinct documents
    (tmp_path / "t.txt").write_text("\n".join(lines), encoding="utf-8")
    m = tf.AutoModelForCausalLM.from_config(cfg)
    w = m.get_input_embeddings().weight
    seen = []
    m.register_forward_pre_hook(
        lambda _m, a, kw: seen.append(kw.get("input_ids", a[0] if a else None)), with_kwargs=True
    )
    args = _args(
        tmp_path, tmp_path / "s", batch=2, tokens=3 * 2 * 16, save_every=0, order="sequential"
    )
    rep = common.run_training(m, tok, args, [w])
    rows = common.pack(tok, common.read_lines(tmp_path / "t.txt"), 16)
    # Forwards: 3 held-out evals before training, 3 training steps, 3 evals after.
    trained = torch.cat([x.cpu() for x in seen[3:6]])
    assert torch.equal(trained, rows[:6])
    assert rep["epochs"] == pytest.approx(6 / len(rows))


def test_micro_batch_must_divide_batch(tmp_path):
    tok, cfg = _setup(tmp_path)
    m = tf.AutoModelForCausalLM.from_config(cfg)
    w = m.get_input_embeddings().weight
    with pytest.raises(ValueError, match="multiple"):
        common.run_training(m, tok, _args(tmp_path, tmp_path / "x", batch=4, micro_batch=3), [w])


@pytest.mark.parametrize("dev", DEVICES)
def test_resume_matches_uninterrupted(tmp_path, dev):
    tok, cfg = _setup(tmp_path)
    first_new = 151000

    def make():
        torch.manual_seed(1)
        m = tf.AutoModelForCausalLM.from_config(cfg).to(dev)
        for p in m.parameters():
            p.requires_grad_(False)
        w = m.get_input_embeddings().weight
        w.requires_grad_(True)
        common.freeze_old_rows(w, first_new)
        return m, w

    m, w = make()
    common.run_training(m, tok, _args(tmp_path, tmp_path / "a"), [w], old_rows=first_new)
    ref = w.detach().cpu().clone()

    m, w = make()
    calls = [0]

    def boom(*_):
        calls[0] += 1
        # eval_docs forwards come first (pre-training eval); then one per training
        # step. Crash on the 5th training step, after the step-4 checkpoint.
        if calls[0] == 3 + 5:
            raise Boom

    m.register_forward_pre_hook(boom)
    with pytest.raises(Boom):
        common.run_training(m, tok, _args(tmp_path, tmp_path / "b"), [w], old_rows=first_new)
    assert (tmp_path / "b" / "ckpt.pt").exists(), "crash fired before any checkpoint"
    saved = torch.load(tmp_path / "b" / "ckpt.pt", map_location="cpu", weights_only=True)["rep"]
    original_provenance = saved["provenance"]
    assert saved["seconds"] > 0

    m, w = make()
    rep = common.run_training(m, tok, _args(tmp_path, tmp_path / "b"), [w], old_rows=first_new)
    assert rep["old_rows_unchanged"] is True
    assert rep["provenance"] == original_provenance
    assert rep["seconds"] > saved["seconds"], "training time must add up across resumes"
    assert torch.allclose(w.detach().cpu().float(), ref.float(), atol=1e-5)
    assert not (tmp_path / "b" / "ckpt.pt").exists()
