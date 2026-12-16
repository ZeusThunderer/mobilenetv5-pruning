"""Check how the user service handles a capacity wait and a terminal quality stop."""

import os
import selectors
import shlex
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest

DEFENSE_CUTOFF = 1797661800
FINALIZATION_END = DEFENSE_CUTOFF + 3 * 3600


@pytest.fixture(autouse=True)
def isolate_windows_storage(tmp_path, monkeypatch):
    """Keep shell tests independent of the actual Windows volume."""
    tools = tmp_path / "drive-tools"
    tools.mkdir()
    stat = tools / "stat"
    stat.write_text('#!/bin/sh\ntest "$*" = "-f /mnt/d" && test ! -f drive-offline\n')
    stat.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tools}:{os.environ['PATH']}")


@pytest.mark.parametrize("during_training", [False, True])
def test_stale_mounted_drive_releases_gpu_and_reopens_the_same_cursor(tmp_path, during_training):
    launcher = Path(__file__).resolve().parents[1] / "scripts/pruning_week_unattended.sh"
    for folder in ("scripts", "runs/cadence189_inputs", ".venv/bin", "bin"):
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / "scripts/env.sh").touch()
    if not during_training:
        (tmp_path / "drive-offline").touch()
    commands = {
        "bin/mountpoint": "exit 0",
        "bin/sleep": (
            'test "$1" = 30 && flock -n runs/cadence189_inputs/gpu0.lock true && '
            'grep -q drive_wait runs/cadence189_inputs/checkpoint-drive.json && '
            'mv drive-offline reconnected'
        ),
        ".venv/bin/python": (
            'test ! -f drive-offline || exit 98\n'
            '[[ "$*" == *--resume-only* ]] || exit 97\n'
            'if flock -n runs/cadence189_inputs/gpu0.lock true; then exit 96; fi\n'
            'if [[ ! -e reconnected ]]; then touch drive-offline; exit 1; fi\n'
            'grep -q available runs/cadence189_inputs/checkpoint-drive.json || exit 95\n'
            'exit 20'
        ),
    }
    for name, body in commands.items():
        path = tmp_path / name
        path.write_text(f"#!/bin/bash\n{body}\n")
        path.chmod(0o755)
    run = subprocess.run(["bash", launcher], cwd=tmp_path, timeout=10, check=False,
                         env={**os.environ, "PATH": f"{tmp_path}/bin:{os.environ['PATH']}"})
    assert run.returncode == 20
    assert (tmp_path / "reconnected").is_file()


@pytest.mark.parametrize(("state", "now", "submission_until", "expected"), [
    ("quality_stop", DEFENSE_CUTOFF - 1, FINALIZATION_END, 92),
    ("compute_limit", DEFENSE_CUTOFF, FINALIZATION_END, 92),
    ("compute_limit", FINALIZATION_END - 1, FINALIZATION_END, 92),
    ("compute_limit", FINALIZATION_END, FINALIZATION_END, 0),
    ("running", FINALIZATION_END, FINALIZATION_END, 0),
    ("quality_stop", DEFENSE_CUTOFF - 1, 0, 0),
    ("running", FINALIZATION_END, 0, 92),
])
def test_keepalive_runs_through_defense_finalization(tmp_path, state, now, submission_until, expected):
    main = Path(__file__).resolve().parents[1] / "scripts/pruning_week_keepalive.sh"
    status = tmp_path / "status.json"
    status.write_text(f'{{"state":"{state}"}}')
    script = tmp_path / "foreground.sh"
    script.write_text(main.read_text().replace("/mnt/d/efficient-nn-runs/week_moving_production/status.json",
                                               shlex.quote(str(status))))
    for name, body in (("date", f"printf '%s\\n' {now}"), ("sleep", "test \"$1\" = 60 && exit 92")):
        command = tmp_path / name
        command.write_text(f"#!/bin/sh\n{body}\n")
        command.chmod(0o755)
    result = subprocess.run(["bash", script, str(submission_until)], check=False, timeout=5,
                            env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"})
    assert result.returncode == expected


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


@pytest.mark.parametrize("first_exit", [20, 21, 22])
def test_controller_reloads_once_when_a_new_generation_is_requested(tmp_path, first_exit):
    original = Path(__file__).resolve().parents[1] / "scripts/pruning_week_unattended.sh"
    launcher = tmp_path / "launcher.sh"
    root = tmp_path / "campaign"
    launcher.write_text(original.read_text().replace("/mnt/d/efficient-nn-runs/week_moving_production", shlex.quote(str(root))))
    for directory in ("campaign", "scripts", "runs/cadence189_inputs", ".venv/bin", "bin"):
        (tmp_path / directory).mkdir(parents=True)
    (tmp_path / "scripts/env.sh").touch()
    (root / "controller-reload").write_text("first\n")
    commands = {
        "bin/mountpoint": "exit 0",
        ".venv/bin/python": (
            "if flock -n runs/cadence189_inputs/gpu0.lock true; then exit 99; fi\n"
            'printf "%s\\n" "$SPARSIFY_CONTROLLER_GENERATION" >> calls\n'
            'if [[ "$SPARSIFY_CONTROLLER_GENERATION" == first ]]; then\n'
            f"    printf 'second\\n' > campaign/controller-reload\n    exit {first_exit}\n"
            "fi\nexit 20"
        ),
    }
    for name, script in commands.items():
        path = tmp_path / name
        path.write_text(f"#!/bin/bash\n{script}\n")
        path.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}/bin:{os.environ['PATH']}"}
    result = subprocess.run(["bash", launcher], cwd=tmp_path, env=env, timeout=10, check=False)
    assert result.returncode == (21 if first_exit == 21 else 20)
    assert (tmp_path / "calls").read_text().splitlines() == (["first"] if first_exit == 21 else ["first", "second"])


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


def test_second_launcher_waits_for_first_controller_to_release_the_gpu(tmp_path):
    launcher = Path(__file__).resolve().parents[1] / "scripts/pruning_week_unattended.sh"
    for directory in ("scripts", "runs/cadence189_inputs", ".venv/bin", "bin"):
        (tmp_path / directory).mkdir(parents=True)
    (tmp_path / "scripts/env.sh").touch()
    real_flock = shlex.quote(shutil.which("flock"))
    commands = {
        "bin/mountpoint": "#!/bin/sh\nexit 0\n",
        "bin/flock": (
            "#!/bin/sh\n"
            'if [ "$PRUNING_TEST_WORKER" = follower ] && [ "$*" = 9 ]; then\n'
            f"    if {real_flock} -n 9; then exit 96; fi\n"
            "    echo lock-contended\n"
            "fi\n"
            f'exec {real_flock} "$@"\n'
        ),
        ".venv/bin/python": (
            f"#!{sys.executable}\n"
            "import os, signal\n"
            "from pathlib import Path\n"
            "completed = Path('leader-completed')\n"
            "if os.environ['PRUNING_TEST_WORKER'] == 'leader':\n"
            "    release = {signal.SIGUSR1}\n"
            "    signal.pthread_sigmask(signal.SIG_BLOCK, release)\n"
            "    print(os.getpid(), flush=True)\n"
            "    signal.sigwait(release)\n"
            "    completed.touch()\n"
            "elif not completed.is_file():\n"
            "    raise SystemExit(97)\n"
            "raise SystemExit(20)\n"
        ),
    }
    for name, script in commands.items():
        path = tmp_path / name
        path.write_text(script)
        path.chmod(0o755)

    env = {**os.environ, "PATH": f"{tmp_path}/bin:{os.environ['PATH']}"}
    workers = []
    try:
        with selectors.DefaultSelector() as selector:
            for role in ("leader", "follower"):
                worker = subprocess.Popen(
                    ["bash", launcher], cwd=tmp_path,
                    env={**env, "PRUNING_TEST_WORKER": role}, stdout=subprocess.PIPE,
                )
                workers.append(worker)
                selector.register(worker.stdout, selectors.EVENT_READ)
                assert selector.select(5), role
                message = worker.stdout.readline()
                selector.unregister(worker.stdout)
                if role == "leader":
                    controller_pid = int(message)
                else:
                    assert message == b"lock-contended\n"
            os.kill(controller_pid, signal.SIGUSR1)
            assert [worker.wait(timeout=5) for worker in workers] == [20, 20]
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.terminate()
                worker.wait(timeout=5)
            worker.stdout.close()
