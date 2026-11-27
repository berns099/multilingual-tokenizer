import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "colab_armenian.py"
spec = importlib.util.spec_from_file_location("colab_armenian", SCRIPT)
colab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(colab)


def _finished_run(d: Path, lr: str, bpb: float) -> None:
    d.mkdir(parents=True)
    (d / "model.safetensors").write_bytes(b"w" * 10)
    (d / "ckpt.pt").write_bytes(b"resume state")  # must never be copied
    (d / "config.json").write_text("{}")
    rep = {
        "args": {"lr": float(lr), "trainable": "emb"},
        "provenance": {"git": {"commit": "abc"}, "environment": {"gpu": "Tesla T4"}},
        "tokens_seen": 4096,
        "bytes_seen": 10000,
        "epochs": 0.5,
        "bpb_tel_before": 2.0,
        "bpb_tel_after": bpb,
        "bpb_eng_before": 1.0,
        "bpb_eng_after": 1.1,
        "seconds": 3600.0,
    }
    (d / "report.json").write_text(json.dumps(rep))


def test_mirror_copies_markers_last_and_skips_resume_state(tmp_path, monkeypatch):
    src, dst = tmp_path / "src", tmp_path / "dst"
    _finished_run(src, "1e-3", 1.2)
    order = []
    real = colab.shutil.copyfile
    monkeypatch.setattr(
        colab.shutil, "copyfile", lambda a, b: (order.append(Path(a).name), real(a, b))
    )

    colab.mirror(src, dst)

    assert order == ["model.safetensors", "config.json", "report.json"]
    assert not (dst / "ckpt.pt").exists()
    assert colab.finished(dst)


def test_finished_needs_report_except_for_the_init_checkpoint(tmp_path):
    run, init = tmp_path / "hye_base_emb_lr1e-3", tmp_path / "hye_Armn_4096_meaninit"
    for d in (run, init):
        d.mkdir()
        (d / "config.json").write_text("{}")
    assert not colab.finished(run), "config.json alone: training may not have finished"
    assert colab.finished(init)


def test_restore_brings_back_only_finished_runs(tmp_path):
    drive, local = tmp_path / "drive", tmp_path / "local"
    _finished_run(drive / "hye_base_emb_lr1e-3", "1e-3", 1.2)
    (drive / "hye_base_emb_lr1e-4").mkdir(parents=True)  # copy cut off by a disconnect
    (drive / "hye_base_emb_lr1e-4" / "model.safetensors").write_bytes(b"partial")
    local.mkdir()

    colab.restore(drive, local)

    assert colab.finished(local / "hye_base_emb_lr1e-3")
    assert not (local / "hye_base_emb_lr1e-4").exists()


def test_summary_marks_each_arm_at_its_best_heldout_rate(tmp_path):
    ck, results = tmp_path / "ck", tmp_path / "results"
    for prefix in colab.ARMS:
        _finished_run(ck / f"{prefix}_lr1e-3", "1e-3", 1.30)
        _finished_run(ck / f"{prefix}_lr1e-4", "1e-4", 1.25)
    _finished_run(ck / "hye_base_emb_lr1e-4_text", "1e-4", 1.20)

    rows = {r["run"]: r for r in colab.summarize(ck, results)}

    assert rows["hye_stage1_new_lr1e-4"]["chosen_lr"] is True
    assert rows["hye_stage1_new_lr1e-3"]["chosen_lr"] is False
    assert rows["hye_base_emb_lr1e-4_text"]["chosen_lr"] is True
    assert rows["hye_base_emb_lr1e-4"]["train_hours"] == 1.0
    assert (results / "training_summary.csv").exists()
    assert len(list((results / "reports").glob("*.json"))) == 7


def test_heat_guard_off_starts_a_job_on_a_warm_datacenter_gpu(tmp_path, monkeypatch):
    q = colab.queue
    (tmp_path / "logs").mkdir()
    monkeypatch.setattr(q.guard, "gpu_temp_c", lambda: 75)  # a Colab T4 at idle
    monkeypatch.setattr(q.guard, "on_ac_power", lambda: None)
    monkeypatch.setattr(q.guard, "available_ram_gib", lambda: None)
    monkeypatch.setattr(q.time, "sleep", lambda s: (_ for _ in ()).throw(TimeoutError))

    q.preflight(tmp_path, heat_guard=False)  # returns at once
    try:
        q.preflight(tmp_path)  # laptop default: waits for 60 C
        raise AssertionError("expected the laptop heat check to wait")
    except TimeoutError:
        pass


def _six_arms(ck: Path) -> None:
    for prefix, b_per_tok in (
        ("hye_stage1_new", 6.4),
        ("hye_stage1_emb", 6.4),
        ("hye_base_emb", 1.9),
    ):
        for lr, bpb in (("1e-3", 1.1), ("1e-4", 1.2)):
            _finished_run(ck / f"{prefix}_lr{lr}", lr, bpb)
            rep = json.loads((ck / f"{prefix}_lr{lr}" / "report.json").read_text())
            rep["train_bytes_per_token"] = b_per_tok
            rep["bytes_seen"] = 12_800_000 if "stage1" in prefix else 3_800_000
            (ck / f"{prefix}_lr{lr}" / "report.json").write_text(json.dumps(rep))


def test_matched_text_job_defaults_to_best_rate_and_accepts_another(tmp_path):
    q = colab.queue
    _six_arms(tmp_path / "checkpoints")

    pre = q.matched_text_job(tmp_path, 2e6)
    extra = q.matched_text_job(tmp_path, 2e6, lr="1e-4")

    assert pre["name"] == "hye_base_emb_lr1e-3_text"
    assert extra["name"] == "hye_base_emb_lr1e-4_text"
    budget = [j["cmd"][j["cmd"].index("--tokens") + 1] for j in (pre, extra)]
    assert budget[0] == budget[1] == str(round(12_800_000 / 1.9)), "same text at every rate"
    assert extra["cmd"][extra["cmd"].index("--lr") + 1] == "1e-4"


def test_evaluation_saves_each_model_and_skips_finished_ones(tmp_path, monkeypatch):
    ck, results = tmp_path / "ck", tmp_path / "results"
    _six_arms(ck)
    (ck / "hye_Armn_4096_meaninit").mkdir()  # starting point: not evaluated
    calls = []

    def fake(module, argv):
        calls.append((module.rsplit(".", 1)[-1], [a.split("=")[0] for a in argv if "=" in a]))
        Path(argv[argv.index("--out") + 1]).write_text("{}")
        return 0

    monkeypatch.setattr(colab, "run_module", fake)

    names = [n for n, _ in colab.eval_models(ck)]
    assert names[0] == "stock" and all("lr1e-3" in n for n in names[1:4])
    assert colab.evaluate(ck, results, smoke=False) == 0
    assert len(list((results / "belebele").glob("*.json"))) == 7
    assert calls[-1][0] == "benchmark_inference" and len(calls[-1][1]) == 7

    (results / "belebele" / "hye_base_emb_lr1e-4.json").unlink()  # e.g. cut off mid-run
    calls.clear()
    assert colab.evaluate(ck, results, smoke=False) == 0
    assert calls == [("evaluate_belebele", ["hye_base_emb_lr1e-4"])]


def test_heat_guard_flag_reaches_the_runner(tmp_path, monkeypatch):
    seen = []

    class Done:
        def __init__(self, cmd, **kw):
            seen.append((cmd, kw["env"]))

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(colab.subprocess, "Popen", Done)
    for heat_guard in (False, True):
        args = colab.argparse.Namespace(
            tokens=2e6, micro_batch=4, save_every=100, heat_guard=heat_guard
        )
        colab.run_queue(args, tmp_path, [], tmp_path / "x.log")

    (colab_cmd, env), (desktop_cmd, _) = seen
    assert "--no-heat-guard" in colab_cmd, "Colab default: T4s idle warm"
    assert "--no-heat-guard" not in desktop_cmd
    assert env["PYTHONUTF8"] == "1"
