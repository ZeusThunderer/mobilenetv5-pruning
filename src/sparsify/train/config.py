"""YAML and JSON configs with `--set a.b=value` overrides."""
import json
from pathlib import Path
from types import SimpleNamespace

import yaml


def _ns(d):
    return SimpleNamespace(**{k: _ns(v) for k, v in d.items()}) if isinstance(d, dict) else d


def to_dict(ns):
    return {k: to_dict(v) for k, v in vars(ns).items()} if isinstance(ns, SimpleNamespace) else ns


def load(path: str | Path, overrides: list[str] = ()) -> SimpleNamespace:
    path = Path(path)
    text = path.read_text()
    d = json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)
    base = d.pop("base", None)
    if base:  # single inheritance: `base: base.yaml`
        parent = to_dict(load(path.parent / base))
        d = _merge(parent, d)
    for o in overrides:
        key, val = o.split("=", 1)
        cur = d
        *head, last = key.split(".")
        for h in head:
            cur = cur.setdefault(h, {})
        cur[last] = _scalar(yaml.safe_load(val))
    return _ns(d)


def _scalar(v):
    """YAML 1.1 reads `1e-3` as a string; accept it as a float."""
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return v
    return v


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out
