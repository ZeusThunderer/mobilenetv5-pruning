"""Check how the user service handles a capacity wait and a terminal quality stop."""

import os
import selectors
import subprocess
import sys
from pathlib import Path


def test_resource_wait_releases_gpu_lock_and_terminal_result_exits(tmp_path):
    launcher = (
        Path(__file__).resolve().parents[1] / "scripts/pruning_week_unattended.sh"
    )
    for directory in ("scripts", "runs/cadence189_inputs", ".venv/bin", "bin"):
        (tmp_path / directory).mkdir(parents=True)
    (tmp_path / "scripts/env.sh").touch()
    commands = {
        "bin/mountpoint": "exit 0",
        "bin/sleep": 'test "$1" = 600 && flock -n runs/cadence189_inputs/gpu0.lock true && touch waited',
        ".venv/bin/python": (
            "if flock -n runs/cadence189_inputs/gpu0.lock true; then exit 99; fi\n"
            "if ! test -f first; then touch first; exit 75; fi\n"
            "test -f waited || exit 98\nexit 20"
        ),
    }
    for name, script in commands.items():
        path = tmp_path / name
        path.write_text(f"#!/bin/bash\n{script}\n")
        path.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}/bin:{os.environ['PATH']}"}
    result = subprocess.run(
        ["bash", launcher], cwd=tmp_path, env=env, timeout=10, check=False
    )
    assert result.returncode == 20
    assert (tmp_path / "waited").exists()


def test_launcher_waits_for_controller_checkpoint_on_stop(tmp_path):
    root = Path(__file__).resolve().parents[1]
    launcher = root / "scripts/pruning_week_unattended.sh"
    assert "KillMode=mixed" in (root / "scripts/systemd/efficient-nn-week-unattended.service").read_text()
    for directory in ("scripts", "runs/cadence189_inputs", ".venv/bin", "bin"):
        (tmp_path / directory).mkdir(parents=True)
    (tmp_path / "scripts/env.sh").touch()
    mount = tmp_path / "bin/mountpoint"
    mount.write_text("#!/bin/sh\nexit 0\n")
    mount.chmod(0o755)
    child = tmp_path / ".venv/bin/python"
    child.write_text(
        f"#!{sys.executable}\n"
        "import signal, time\nfrom pathlib import Path\n"
        "def stop(*args):\n    time.sleep(.1)\n    Path('saved').touch()\n    raise SystemExit(0)\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        "print('ready', flush=True)\n"
        "while True:\n    signal.pause()\n"
    )
    child.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}/bin:{os.environ['PATH']}"}
    with subprocess.Popen(["bash", launcher], cwd=tmp_path, env=env, stdout=subprocess.PIPE) as proc:
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdout, selectors.EVENT_READ)
                assert selector.select(5) and proc.stdout.readline() == b"ready\n"
            proc.terminate()
            assert proc.wait(timeout=5) == 143
            assert (tmp_path / "saved").is_file()
        finally:
            if proc.poll() is None:
                proc.kill()
