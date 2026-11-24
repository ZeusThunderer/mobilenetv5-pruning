"""Check how the user service handles a capacity wait and a terminal quality stop."""

import os
import subprocess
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
