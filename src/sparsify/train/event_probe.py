"""Opt-in snapshots immediately around real cut and return hooks."""

import shutil

import torch

from ..oscache import drop_page_cache
from . import checkpoint
from .loop import Hook


def event_probe_hooks(state, hooks, run_dir, start, offsets, *, first_cut_applied):
    if not isinstance(offsets, list) or not offsets or any(type(n) is not int or n < 0 for n in offsets):
        raise ValueError("Event probe needs nonnegative training offsets")
    if offsets != sorted(set(offsets)):
        raise ValueError("Event probe offsets must be unique and increasing")
    events = [hook for hook in hooks if hook.name in ("prune", "defrost")]
    steps = [start + n for n in offsets]
    root = run_dir / "event_probe"

    def before(state):
        path = root / f"step_{state.step:08d}" / "before"
        path.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(run_dir / "config.json", path / "config.json")
        if not (path / "ckpt" / f"step_{state.step:08d}_probe" / "meta.json").is_file():
            checkpoint.save(state, path, tag="probe")

    def save_after(state, name, component):
        path = root / f"step_{state.step:08d}" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file():
            tmp = path.with_suffix(".tmp")
            torch.save(component.state_dict(), tmp)
            drop_page_cache(tmp, sync=True)
            tmp.replace(path)
        print(f"Event probe snapshot: {path}", flush=True)

    def after(state):
        save_after(state, "model-after.pt", state.model)
        if any(h.name == "defrost" and h.due(state.step) for h in events):
            save_after(state, "halt-after.pt", state.halt)

    pre, post = [], []
    for step in steps:
        if step == start:
            if not first_cut_applied:
                raise ValueError("An offset-zero probe needs a loaded first cut")
            if state.step == start:
                after(state)
            continue
        due = [hook.name for hook in events if hook.due(step)]
        if due:
            pre.append(Hook(1, before, name="event_probe_before", after=step - 1, until=step))
        elif not any(h.name == "defrost" and h.due(step - 1) for h in events):
            raise ValueError(f"No cut, return or first optimizer update scheduled at step {step}")
        post.append(Hook(1, after, name="event_probe_after", after=step - 1, until=step))
    after_edit = max((i for i, hook in enumerate(hooks) if hook.name in ("prune", "defrost")), default=-1) + 1
    return [*pre, *hooks[:after_edit], *post, *hooks[after_edit:]]
