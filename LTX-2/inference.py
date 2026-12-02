"""Generate a video and stereo audio with the native LTX-2.5 distilled sampler."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import yaml

from model import make_model
from mux import Decoder, FPS
from sampler import Sampler
from settings import MODEL_DIR, ROOT
from portable_training import init_distributed
from prepare import VIDEO_SHAPE, encode_image, text_encoder
from training_utils import install_adapter


@torch.no_grad()
def generate(args):
    device, rank, _, mesh = init_distributed()
    dist.barrier()
    if rank == 0:
        text = text_encoder(args.base, device)(args.prompt)
        image = encode_image(args.base, args.image, device)
    else:
        options = dict(device=device, dtype=torch.bfloat16)
        text = {
            "context": torch.empty((1024, 4096), **options),
            "audio_context": torch.empty((1024, 2048), **options),
        }
        image = torch.empty((1, VIDEO_SHAPE[0], 1, *VIDEO_SHAPE[2:]), **options)
    dist.barrier()
    for tensor in (text["context"], text["audio_context"], image):
        dist.broadcast(tensor, src=0)
    torch.cuda.empty_cache()
    raw = yaml.safe_load((ROOT / "ltx-av-sft.yaml").read_text())
    net, adapters = make_model(
        args.base, mesh, SimpleNamespace(**raw["training_strategy"]["lora"])
    )
    net.eval()
    net.set_gradient_checkpointing(False)
    sampler = Sampler(net, args.base, device, FPS)
    decoder = Decoder(args.base, device) if rank == 0 else None
    stages = [(args.adapter, args.output)]
    if args.baseline_output:
        stages.insert(0, (None, args.baseline_output))
    for adapter, output in stages:
        if adapter:
            install_adapter(adapter, adapters, mesh)
        video, audio, generator = sampler.sample(image, text, args.seed)
        if rank == 0:
            decoder.save_video(video, audio, generator, output)
            print(output, flush=True)
        dist.barrier()
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=MODEL_DIR)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--baseline-output",
        type=Path,
        help="Optional baseline before loading the adapter",
    )
    args = parser.parse_args()
    if args.baseline_output and (
        not args.adapter or args.baseline_output.resolve() == args.output.resolve()
    ):
        parser.error("--baseline-output requires an adapter and a different path")
    generate(args)


if __name__ == "__main__":
    main()
