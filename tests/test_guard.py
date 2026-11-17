import subprocess
import sys
import time

import pytest

from tokpremium.train import guard


def test_probes_return_sane_values(tmp_path):
    assert guard.free_disk_gib(tmp_path / "not" / "yet" / "made") > 0
    ram = guard.available_ram_gib()
    assert ram is None or ram >= 0
    assert guard.on_ac_power() in (True, False, None)
    temp = guard.gpu_temp_c()
    assert temp is None or 0 < temp < 120
    guard.keep_awake(True)
    guard.keep_awake(False)


@pytest.mark.skipif(not guard.IS_WINDOWS, reason="suspend/resume is Windows-only")
def test_suspend_freezes_and_resume_continues(tmp_path):
    # sys.executable in a venv is a launcher whose child does the work, exactly
    # as with the training jobs, so this also covers acting on the whole tree.
    out = tmp_path / "ticks"
    code = (
        "import time, pathlib\n"
        f"p = pathlib.Path({str(out)!r})\n"
        "for i in range(400):\n"
        "    p.write_text(str(i)); time.sleep(0.05)\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", code])
    try:
        time.sleep(1.0)
        assert guard.suspend(proc.pid)
        time.sleep(0.3)
        frozen = out.read_text()
        time.sleep(0.6)
        assert out.read_text() == frozen, "process kept running while suspended"
        assert guard.resume(proc.pid)
        time.sleep(0.6)
        assert out.read_text() != frozen, "process did not continue after resume"
        tree = guard.process_tree(proc.pid)
        guard.kill_tree(proc.pid)
        proc.wait(timeout=10)
        time.sleep(0.5)
        last = out.read_text()
        time.sleep(0.3)
        assert out.read_text() == last, f"a process in {tree} survived kill_tree"
    finally:
        guard.kill_tree(proc.pid)
