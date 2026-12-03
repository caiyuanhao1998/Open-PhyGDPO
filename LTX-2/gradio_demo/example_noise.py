"""Use the evaluation GPU's Gaussian draws when a published example is selected."""
import json

from safetensors import safe_open
import torch
from torch.overrides import TorchFunctionMode


class ExampleNoise(TorchFunctionMode):
    """Look up a raw randn draw by its Philox seed and offset in the evaluation."""

    def __init__(self, path):
        super().__init__()
        self.data = safe_open(path, framework="pt")
        self.next_offsets = json.loads(self.data.metadata()["offsets"])
        self.used = set()

    def randn(self, shape, generator, dtype, device):
        key = f"{generator.initial_seed()}_{generator.get_offset()}"
        if key not in self.next_offsets or key in self.used:
            raise ValueError(f"Unexpected Gaussian draw {key}.")
        value = self.data.get_tensor(key)
        if tuple(shape) != tuple(value.shape) or value.dtype != dtype:
            raise ValueError(f"Unexpected Gaussian draw shape or dtype at {key}.")
        generator.set_offset(self.next_offsets[key])
        self.used.add(key)
        return value.to(device)

    def like(self, value, generator):
        return self.randn(value.shape, generator, value.dtype, value.device)

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.randn and kwargs.get("generator") is not None:
            shape = args[0] if len(args) == 1 and isinstance(args[0], (tuple, list)) else args
            return self.randn(shape, kwargs["generator"], kwargs["dtype"], kwargs["device"])
        return func(*args, **kwargs)

    def check_complete(self):
        if self.used != set(self.next_offsets):
            raise ValueError("The sampler did not consume its complete evaluation noise sequence.")
