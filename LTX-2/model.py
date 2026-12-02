"""The LTX-2.5 distilled audio-video model and the rank-32 adapter layout."""
import json
import math

from peft import LoraConfig, inject_adapter_in_model
from safetensors import safe_open
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.utils import _pytree

from ltx_core.guidance.perturbations import BatchedPerturbationConfig, PerturbationType
from ltx_core.model.transformer.modality import Modality, TokenTimesteps
from ltx_core.model.transformer.model_configurator import LTXModelConfigurator
from ltx_core.model.transformer.transformer_args import (
    AdaLNTimestepEmbedding,
    TransformerArgs,
)

from settings import SEED, TRANSFORMER


def make_model(base, mesh, params):
    """Read only the current block before sharding it; keep the Adam master parameters in FP32."""
    for cls in (Modality, TokenTimesteps, TransformerArgs, AdaLNTimestepEmbedding):
        if cls not in _pytree.SUPPORTED_NODES:
            _pytree.register_dataclass(cls)
    options = dict(
        mesh=mesh,
        reshard_after_forward=True,
        mp_policy=MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            cast_forward_inputs=False,
        ),
    )
    rng = torch.Generator(device="cpu").manual_seed(SEED)
    checkpoint = base / TRANSFORMER
    with safe_open(str(checkpoint), framework="pt", device="cpu") as source:
        metadata = json.loads(source.metadata()["config"])
        with torch.device("meta"):
            net = LTXModelConfigurator.from_metadata({"config": metadata})
            expected = set(net.state_dict())
            net.requires_grad_(False)
            spec = LoraConfig(
                r=params.rank,
                lora_alpha=params.alpha,
                lora_dropout=params.dropout,
                bias="none",
                target_modules=list(params.target_modules),
            )
            inject_adapter_in_model(
                spec, net, adapter_name="default", low_cpu_mem_usage=True
            )
        if len(net.transformer_blocks) != 48:
            raise ValueError(
                "Expected the released 48-block LTX-2.5 distilled transformer"
            )
        loaded = set()

        def materialize(module, prefix, recursive=True):
            for local, p in list(module.named_parameters(recurse=recursive)):
                name = prefix + local
                if ".lora_A." in name:
                    bound = 1 / math.sqrt(p.shape[1])
                    value = torch.empty(p.shape, dtype=torch.float32).uniform_(
                        -bound, bound, generator=rng
                    )
                elif ".lora_B." in name:
                    value = torch.zeros(p.shape, dtype=torch.float32)
                else:
                    key = name.replace(".base_layer.", ".")
                    value = source.get_tensor("model.diffusion_model." + key).to(
                        dtype=torch.bfloat16
                    )
                    loaded.add(key)
                if p.shape != value.shape or p.requires_grad != (".lora_" in name):
                    raise ValueError(f"Unexpected parameter {name}")
                parent, _, leaf = local.rpartition(".")
                module.get_submodule(parent).register_parameter(
                    leaf, nn.Parameter(value, requires_grad=p.requires_grad)
                )

        for i, block in enumerate(net.transformer_blocks):
            materialize(block, f"transformer_blocks.{i}.")
            fully_shard(block, **options)
            if (i + 1) % 12 == 0:
                if dist.get_rank() == 0:
                    print(f"Loaded and sharded {i+1}/48 audio/video blocks", flush=True)
        for name, child in net.named_children():
            if name != "transformer_blocks":
                materialize(child, name + ".")
        materialize(net, "", False)
        if loaded != expected:
            raise ValueError(
                f"Missing foundation parameters: {sorted(expected-loaded)[:6]}"
            )
    fully_shard(net, **options)
    net.set_gradient_checkpointing(True)
    net.train()
    adapters = {
        "diffusion_model." + k.replace(".default.weight", ".weight"): p
        for k, p in net.named_parameters()
        if p.requires_grad
    }
    if len(adapters) != 48 * len(params.target_modules) * 2:
        raise ValueError(f"Unexpected number of LoRA tensors: {len(adapters)}")
    return net, adapters


class MissingAudioMask(BatchedPerturbationConfig):
    """Use exact zero cross-attention gates while keeping all FSDP ranks in the same graph."""

    def all_in_batch(self, kind, block):
        if kind in (
            PerturbationType.SKIP_A2V_CROSS_ATTN,
            PerturbationType.SKIP_V2A_CROSS_ATTN,
        ):
            return False
        return super().all_in_batch(kind, block)
