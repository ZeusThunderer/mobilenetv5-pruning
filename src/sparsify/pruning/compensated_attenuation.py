"""Stage one verified curvature cut and its localized survivor fit."""

import hashlib
import json
import math

import torch

from .reconstruction import apply_edits, matrix
from .return_compensation import capture_return_compensation

OFFSETS = (0, 8, 16, 24)
LONG_OFFSETS = (0, 16, 32, 48)
LONG_RETURN_OFFSET = 57


def attenuation_offsets(cfg):
    prune = getattr(cfg, "prune", None)
    long = getattr(prune, "compensated_attenuation_long_ramp", False)
    if type(long) is not bool:
        raise ValueError("prune.compensated_attenuation_long_ramp must be boolean")
    if not long:
        return OFFSETS
    defrost = getattr(cfg, "defrost", None)
    if (getattr(prune, "compensated_attenuation", False) is not True
            or getattr(prune, "bounded_method", None) != "curvature"
            or type(getattr(prune, "every", None)) is not int or prune.every != 64
            or type(getattr(defrost, "every", None)) is not int or defrost.every != 64
            or type(getattr(defrost, "offset", None)) is not int or defrost.offset != LONG_RETURN_OFFSET
            or getattr(defrost, "repair_recent", False) is not True):
        raise ValueError("Long compensated attenuation requires 64-update compensated curvature and a +57 recent return")
    return LONG_OFFSETS


def recent_postmask_enabled(cfg):
    enabled = getattr(getattr(cfg, "defrost", None), "recent_postmask_gradients", False)
    if type(enabled) is not bool:
        raise ValueError("defrost.recent_postmask_gradients must be boolean")
    if enabled and (attenuation_offsets(cfg) != LONG_OFFSETS
                    or not getattr(cfg.prune, "fresh_window", False)
                    or getattr(getattr(cfg, "collector", None), "beta", None) != 0.):
        raise ValueError("Post-mask recent gradients require long compensated attenuation and fresh unweighted windows")
    return enabled


def recent_compensated_returns_enabled(cfg):
    enabled = getattr(getattr(cfg, "defrost", None), "recent_compensated_returns", False)
    if type(enabled) is not bool or enabled and not recent_postmask_enabled(cfg):
        raise ValueError("defrost.recent_compensated_returns must be boolean and requires post-mask recent gradients")
    return enabled


def attenuation_enabled(state):
    prune = getattr(getattr(state, "cfg", None), "prune", None)
    enabled = getattr(prune, "compensated_attenuation", False)
    if type(enabled) is not bool:
        raise ValueError("prune.compensated_attenuation must be boolean")
    return enabled


def attenuation_source(state):
    source = getattr(getattr(state.cfg, "init", None), "ckpt", None)
    if not isinstance(source, str) or not source:
        raise ValueError("Compensated attenuation requires a checkpoint source")
    return source


def pending_reservation(history):
    rows = [row for row in history if "attenuation_digest" in row and row.get("applied_step") is None]
    if rows and (len(rows) != 1 or rows[0] is not history[-1]):
        raise ValueError("Compensated attenuation requires one latest pending reservation")
    return rows[0] if rows else None


def _digest(source, start, layers, offsets):
    header = json.dumps([source, start, offsets], separators=(",", ":")).encode()
    digest = hashlib.sha256(header)
    for name, edits in sorted(layers.items()):
        digest.update(json.dumps(name).encode())
        for key, tensor in sorted(edits.items()):
            digest.update(json.dumps([key, str(tensor.dtype), list(tensor.shape)]).encode())
            digest.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


class CompensatedAttenuation:
    """Apply four fractions after optimizer updates, with masking at the last pulse.

    The caller owns accounting and scheduling for other pruning events. Save
    this phase together with the model and mask, after any event due at the
    checkpoint step. Bind its source and digest to the enclosing branch.
    """

    def __init__(self, state, source, start, layers, digest, applied=0, *, offsets=OFFSETS):
        self._state = state
        self._source = source
        self._start = start
        self._layers = layers
        self._digest = digest
        self._applied = applied
        self._offsets = offsets
        self._targets = []
        self._slots = {}
        by_name = {item.name: (i, item) for i, item in enumerate(state.prunables)}
        for name, layer in layers.items():
            i, item = by_name[name]
            self._slots[name] = i
            weight = matrix(item.param)
            if (state.halt.params[i] is not item.param
                    or tuple(layer["shape"].tolist()) != tuple(weight.shape)):
                raise ValueError(f"Attenuation target does not match model layer {name}")
            victims = _divmod_indices(layer["victims"], weight)
            survivors = _divmod_indices(layer["survivors"], weight)
            values = [value.to(device=weight.device) for value in (layer["original"], layer["before"], layer["after"])]
            self._targets.append((weight, matrix(state.halt.masks[i]), matrix(state.halt.protect[i]),
                                  victims, survivors, *values))
        self._count = sum(layer["victims"].numel() for layer in layers.values())
        self._spent = math.fsum(float(layer["score"].sum(dtype=torch.float64)) for layer in layers.values())

    @property
    def digest(self):
        return self._digest

    @property
    def receipt(self):
        return {"source": self._source, "selection_step": self._start, "digest": self.digest}

    def capture_return_compensation(self, collector):
        if self._applied != len(self._offsets):
            raise ValueError("Recent compensation requires final masking")
        return self._start, self.digest, capture_return_compensation(self._layers, self._slots, collector)

    def verify_pending(self, state, row, *, for_checkpoint=False):
        if (state is not self._state or row is None or row.get("step") != self._start
                or row.get("attenuation_digest") != self.digest or row.get("applied_step") is not None
                or row.get("pos_n") != self._count
                or not math.isclose(row.get("pos_sum", math.inf), self._spent, rel_tol=1e-10, abs_tol=1e-15)
                or state.removed_since_defrost != 0):
            raise ValueError("Compensated attenuation differs from its pending signed reservation")
        if for_checkpoint:
            if self._offsets != attenuation_offsets(getattr(state, "cfg", None)):
                raise ValueError("Compensated attenuation checkpoint has a different ramp schedule")
            progress = sum(self._start + offset <= state.step for offset in self._offsets)
            if self._applied != progress or not 1 <= progress < len(self._offsets):
                raise ValueError("Compensated attenuation checkpoint has invalid pending progress")
            pending = getattr(state.defroster, "pending_recent", None)
            if not isinstance(pending, tuple) or len(pending) != 2 or pending[0] != self._start:
                raise ValueError("Compensated attenuation requires the pending recent victims")
            queued = pending[1]
            if queued.keys() != set(self._slots.values()) or any(
                not torch.equal(actual, original.to(device=actual.device))
                for name, layer in self._layers.items()
                for actual, original in zip(queued[self._slots[name]], (layer["victims"], layer["original"]), strict=True)
            ):
                raise ValueError("Compensated attenuation differs from the pending recent victims")

    @classmethod
    @torch.no_grad()
    def stage(cls, state, layout, edits, stats, *, source, budget_limit=None, live_panel_floor=None):
        """Freeze the checked signed cohort and its fit without writing weights."""
        if not isinstance(source, str) or not source or type(state.step) is not int or state.step < 0:
            raise ValueError("Attenuation requires a source and nonnegative selection step")
        offsets = attenuation_offsets(getattr(state, "cfg", None))
        params = {item.name: item.param for item in state.prunables}
        layers = {}

        def capture(name, index, before, after):
            edit = edits[name]
            layers[name] = {
                "shape": torch.tensor(matrix(params[name]).shape),
                "victims": edit["index"].detach().clone(),
                "original": edit["value"].detach().clone(),
                "score": edit["wdw"].detach().clone(),
                "survivors": index.detach().clone(),
                "before": before.detach().clone(),
                "after": after.detach().clone(),
            }

        apply_edits(state, layout, edits, stats, "curvature", budget_limit=budget_limit,
                    limit_compensation=True, project_compensation=True, localize_compensation=True,
                    live_panel_floor=live_panel_floor, stage_local_fit=capture)
        digest = _digest(source, state.step, layers, offsets)
        return cls(state, source, state.step, layers, digest, offsets=offsets)

    def state_dict(self):
        saved = {
            "source": self._source, "start": self._start, "digest": self.digest, "applied": self._applied,
            "layers": {name: {key: value.detach().to(device="cpu", copy=True) for key, value in layer.items()}
                       for name, layer in self._layers.items()},
        }
        if self._offsets != OFFSETS:
            saved["offsets"] = list(self._offsets)
        return saved

    @classmethod
    @torch.no_grad()
    def restore(cls, state, saved, *, source, digest):
        """Restore an authenticated phase from the matching post-event checkpoint."""
        if saved["source"] != source:
            raise ValueError("Attenuation checkpoint has a different source")
        offsets = attenuation_offsets(getattr(state, "cfg", None))
        if saved.get("offsets", list(OFFSETS)) != list(offsets):
            raise ValueError("Attenuation checkpoint has a different ramp schedule")
        start, applied = saved["start"], saved["applied"]
        if (type(start) is not int or type(applied) is not int or not 0 <= start <= state.step
                or applied != sum(start + offset <= state.step for offset in offsets)):
            raise ValueError("Attenuation progress differs from the checkpoint step")
        layers = saved["layers"]
        if saved["digest"] != digest or _digest(source, start, layers, offsets) != digest:
            raise ValueError("Attenuation checkpoint has a different digest")
        layers = {name: {key: value.detach().clone() for key, value in layer.items()}
                  for name, layer in layers.items()}
        phase = cls(state, source, start, layers, digest, applied, offsets=offsets)
        phase._prepare_updates(validate_only=True)
        return phase

    def _prepare_updates(self, *, validate_only=False):
        checks = {}
        updates = []
        finished = self._applied == len(self._offsets)
        last_event = self._applied + 1 == len(self._offsets)
        for weight, mask, protect, victims, survivors, original, before, after in self._targets:
            live_victims = weight[victims]
            live_survivors = weight[survivors]
            valid_victims = mask[victims] & (live_victims == 0) if finished else ~mask[victims]
            valid = ((valid_victims & (protect[victims] == 0) & torch.isfinite(live_victims)).all()
                     & (~mask[survivors] & (protect[survivors] == 0) & torch.isfinite(live_survivors)).all())
            if not self._applied:
                valid &= (live_victims == original).all() & (live_survivors == before).all()
            if not finished and not validate_only:
                count = len(self._offsets) - self._applied
                next_victims = torch.zeros_like(live_victims) if last_event else live_victims * ((count - 1) / count)
                prior = torch.lerp(before, after, self._applied / len(self._offsets))
                following = after if last_event else torch.lerp(before, after, (self._applied + 1) / len(self._offsets))
                # Keep optimizer movement on survivors relative to the previous scheduled fit.
                next_survivors = torch.where(live_survivors == prior, following,
                                             following + (live_survivors - prior))
                valid &= torch.isfinite(next_victims).all() & torch.isfinite(next_survivors).all()
                updates.append((weight, mask, victims, survivors, next_victims, next_survivors))
            checks.setdefault(weight.device, []).append(valid)
        if not all(bool(torch.stack(flags).all()) for flags in checks.values()):
            raise ValueError("Stale, protected or invalid attenuation coordinates")
        return updates

    @torch.no_grad()
    def apply_due(self, state):
        if state is not self._state:
            raise ValueError("Attenuation is bound to a different training state")
        if self._applied and state.step < self._start + self._offsets[self._applied - 1]:
            raise ValueError("Attenuation step went backwards")
        if self._applied == len(self._offsets):
            return None
        due = self._start + self._offsets[self._applied]
        if state.step < due:
            return None
        if state.step != due:
            raise ValueError(f"Attenuation missed its event at step {due}")
        finished = self._applied + 1 == len(self._offsets)
        for weight, mask, victims, survivors, next_victims, next_survivors in self._prepare_updates():
            weight[survivors] = next_survivors
            weight[victims] = next_victims
            if finished:
                mask[victims] = True
        self._applied += 1
        return {
            "method": "compensated_attenuation", "selection_step": self._start, "digest": self.digest,
            "fraction": self._applied / len(self._offsets), "attenuated": self._count,
            "n": self._count if finished else 0, "sum_wdw": self._spent if finished else 0.,
        }


def _divmod_indices(indices, matrix_weight):
    indices = indices.to(device=matrix_weight.device)
    width = matrix_weight.shape[1]
    return indices // width, indices % width
