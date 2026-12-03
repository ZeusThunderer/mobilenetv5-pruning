"""Periodic weight interpolation during fixed-mask recovery."""

import torch


class RecoveryWeightAverage:
    def __init__(self, parameters, interval):
        self.parameters = tuple(parameters)
        self.interval = interval
        self.step = self.anchor_step = None
        self.anchors = None

    @torch.no_grad()
    def begin(self, step):
        if self.step is not None and self.step != step:
            raise ValueError("Recovery weight average does not match the checkpoint step")
        if self.anchors is None:
            self.step = self.anchor_step = step
            self.anchors = [parameter.detach().clone() for parameter in self.parameters]

    @torch.no_grad()
    def update(self, step):
        if step != self.step + 1:
            raise ValueError("Recovery weight average did not follow optimizer steps")
        self.step = step
        if step - self.anchor_step < self.interval:
            return False
        torch._foreach_lerp_(self.parameters, self.anchors, .5)
        torch._foreach_copy_(self.anchors, self.parameters)
        self.anchor_step = step
        return True

    def state_dict(self):
        # At an averaging boundary the checkpoint model already contains the anchors.
        anchors = self.anchors if self.step != self.anchor_step else None
        return {"interval": self.interval, "step": self.step, "anchor_step": self.anchor_step, "anchors": anchors}

    def load_state_dict(self, saved):
        step, anchor, tensors = saved["step"], saved["anchor_step"], saved["anchors"]
        if (saved["interval"] != self.interval
                or step is None and (anchor is not None or tensors is not None)
                or step is not None and (type(step) is not int or type(anchor) is not int
                                         or not 0 <= anchor <= step < anchor + self.interval
                                         or (tensors is None) != (anchor == step))):
            raise ValueError("Invalid saved recovery weight average")
        if tensors is not None and (len(tensors) != len(self.parameters)
                or any((a.shape, a.dtype) != (p.shape, p.dtype) for a, p in zip(tensors, self.parameters, strict=True))):
            raise ValueError("Recovery weight average contains different parameters")
        self.step, self.anchor_step = step, anchor
        self.anchors = [a.to(p.device) for a, p in zip(tensors, self.parameters, strict=True)] if tensors is not None else None
