"""Distributed initialization and compact LoRA checkpoints for the fast I2V recipes."""
from contextlib import contextmanager
from datetime import timedelta
import fcntl
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import tempfile

import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor


def digest(path):
    with Path(path).open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def fingerprint(data):
    return sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def init_distributed():
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=25))
    size = dist.get_world_size()
    return device, dist.get_rank(), size, init_device_mesh("cuda", (size,))


@contextmanager
def locked_run(output, rank, device):
    lock = None
    status = [True]
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        lock = (output / ".lock").open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            status[0] = False
    try:
        dist.broadcast_object_list(status, src=0, device=device)
        if not status[0]:
            raise RuntimeError(f"Another process is using {output}")
        yield
    finally:
        if lock:
            lock.close()


def flat_parameters(groups):
    return {
        f"{name}/{key}": tensor
        for name, group in groups.items()
        for key, tensor in group.items()
    }


def local_tensor(tensor):
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


@torch.no_grad()
def save_checkpoint(output, step, seen, identity, groups, optimizer, metadata, device):
    rank = dist.get_rank()
    stage = [None]
    target = output / f"step-{step:04d}"
    if rank == 0:
        if target.exists():
            raise FileExistsError(target)
        stage[0] = tempfile.mkdtemp(prefix=".checkpoint-", dir=output)
    dist.broadcast_object_list(stage, src=0, device=device)
    stage = Path(stage[0])
    parameters = flat_parameters(groups)
    if optimizer is not None:
        state = {}
        for name, p in parameters.items():
            state[name] = {
                "weight": p.to_local().detach().cpu(),
                "adam": {
                    key: local_tensor(value).detach().cpu()
                    for key, value in optimizer.state.get(p, {}).items()
                },
            }
        torch.save(state, stage / f"optimizer-rank{rank}.pt")
        del state
    for filename, group in groups.items():
        full = {}
        for key, p in group.items():
            tensor = p.full_tensor()
            if rank == 0:
                full[key] = tensor.to(device="cpu", dtype=torch.bfloat16).contiguous()
        if rank == 0:
            save_file(full, str(stage / filename), metadata=metadata)
    dist.barrier()
    if rank == 0:
        record = dict(step=step, seen=seen, identity=identity, weights=list(groups))
        (stage / "training.json").write_text(json.dumps(record, indent=2) + "\n")
        stage.rename(target)
        if optimizer is not None:
            # Publish the new resumable directory before pruning older Adam shards.
            for previous in output.glob("step-*"):
                if previous != target and (previous / "training.json").is_file():
                    for shard in previous.glob("optimizer-rank*.pt"):
                        shard.unlink()
        print(f"Saved {target} with {seen} examples", flush=True)
    dist.barrier()


@torch.no_grad()
def resume(output, identity, groups, optimizer):
    entries = sorted(output.glob("step-*/training.json"))
    if not entries:
        return 0
    latest = entries[-1]
    record = json.loads(latest.read_text())
    if record["identity"] != identity:
        raise ValueError(f"Training settings or inputs changed since {latest}")
    saved = torch.load(
        latest.parent / f"optimizer-rank{dist.get_rank()}.pt",
        weights_only=True,
        map_location="cpu",
        mmap=True,
    )
    parameters = flat_parameters(groups)
    if parameters.keys() != saved.keys():
        raise ValueError("Optimizer parameter names changed")
    for name, p in parameters.items():
        state = saved[name]
        p.to_local().copy_(state["weight"])
        if state["adam"]:
            optimizer.state[p]["step"] = state["adam"]["step"].clone()
            for key in ("exp_avg", "exp_avg_sq"):
                tensor = torch.empty_like(p)
                tensor.to_local().copy_(state["adam"][key])
                optimizer.state[p][key] = tensor
    return record["step"]
