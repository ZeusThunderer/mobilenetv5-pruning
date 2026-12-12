"""Periodic weight interpolation during fixed-mask recovery."""

import torch


class RecoveryWeightAverage:
    def __init__(self, parameters, interval, *, activation_step=None, new_fraction=.5):
        if type(new_fraction) not in (int, float) or not 0 < new_fraction <= 1:
            raise ValueError("Recovery weight average needs a new-weight fraction in (0, 1]")
        self.parameters = tuple(parameters)
        self.interval = interval
        self.activation_step = activation_step
        self.new_fraction = new_fraction
        self.step = self.anchor_step = None
        self.anchors = None

    @torch.no_grad()
    def begin(self, step):
        if self.step is not None and self.step != step:
            raise ValueError("Recovery weight average does not match the checkpoint step")
        self.step = step
        if self.activation_step is not None and step < self.activation_step:
            return
        if self.anchors is None:
            if self.activation_step is not None and self.anchor_step is None and step != self.activation_step:
                raise ValueError("Missing recovery weight average after its activation step")
            self.anchor_step = step
            self.anchors = [parameter.detach().clone() for parameter in self.parameters]

    @torch.no_grad()
    def update(self, step):
        if step != self.step + 1:
            raise ValueError("Recovery weight average did not follow optimizer steps")
        self.step = step
        if self.anchor_step is None:
            if step == self.activation_step:
                self.begin(step)
            return False
        if step - self.anchor_step < self.interval:
            return False
        torch._foreach_lerp_(self.parameters, self.anchors, 1 - self.new_fraction)
        torch._foreach_copy_(self.anchors, self.parameters)
        self.anchor_step = step
        return True

    def state_dict(self):
        # At an averaging boundary the checkpoint model already contains the anchors.
        anchors = self.anchors if self.step != self.anchor_step else None
        saved = {"interval": self.interval, "step": self.step, "anchor_step": self.anchor_step, "anchors": anchors}
        if self.activation_step is not None:
            saved["activation_step"] = self.activation_step
        if self.new_fraction != .5:
            saved["new_fraction"] = self.new_fraction
        return saved

    def load_state_dict(self, saved):
        step, anchor, tensors = saved["step"], saved["anchor_step"], saved["anchors"]
        activation = self.activation_step
        dormant = step is None or activation is not None and type(step) is int and 0 <= step < activation
        if (saved["interval"] != self.interval or saved.get("activation_step") != activation
                or saved.get("new_fraction", .5) != self.new_fraction
                or dormant and (anchor is not None or tensors is not None)
                or not dormant and (type(step) is not int or type(anchor) is not int
                                     or not 0 <= anchor <= step < anchor + self.interval
                                     or (tensors is None) != (anchor == step)
                                     or activation is not None and (anchor < activation or (anchor - activation) % self.interval))):
            raise ValueError("Invalid saved recovery weight average")
        if tensors is not None and (len(tensors) != len(self.parameters)
                or any((a.shape, a.dtype) != (p.shape, p.dtype) for a, p in zip(tensors, self.parameters, strict=True))):
            raise ValueError("Recovery weight average contains different parameters")
        self.step, self.anchor_step = step, anchor
        self.anchors = [a.to(p.device) for a, p in zip(tensors, self.parameters, strict=True)] if tensors is not None else None
