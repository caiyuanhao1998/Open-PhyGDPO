"""Cache the UMT5 and Wan VAE inputs before loading either expert."""
import gc
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from threading import Lock
from types import SimpleNamespace

import numpy as np
import torch
from diffusers import AutoencoderKLWan, WanVACEPipeline
from transformers import AutoTokenizer, UMT5EncoderModel

from assets import COMMON, read, save, sha
from dataset import frames, reference, stamp
from expert import BF
from online import assemble

_VAE_LOAD_LOCK = Lock()
_TEST_TEXT_VERSION = "umt5-bf16-full-accumulation-v1"


@contextmanager
def _umt5_full_accumulation():
    # Reduced BF16 reductions can change a prompt's embedding with the batch size.
    matmul = torch.backends.cuda.matmul
    previous = matmul.allow_bf16_reduced_precision_reduction
    if hasattr(matmul, "allow_bf16_reduced_precision_reduction_split_k"):
        previous = (previous, matmul.allow_bf16_reduced_precision_reduction_split_k)
    try:
        matmul.allow_bf16_reduced_precision_reduction = False
        yield
    finally:
        matmul.allow_bf16_reduced_precision_reduction = previous


def destination(cache, r, what):
    return cache / r["split"] / what / (r["id"] + ".pt")


def store(path, x, **metadata):
    path.parent.mkdir(exist_ok=True, parents=True)
    t = path.with_suffix(".part")
    torch.save(x, t)
    t.replace(path)
    save(path.with_suffix(".json"), dict(input=x["stamp"], sha=sha(path), **metadata))


@torch.no_grad()
def text(root, cache, rows):
    tok = AutoTokenizer.from_pretrained(root / "tokenizer", local_files_only=True)
    lm = (
        UMT5EncoderModel.from_pretrained(root / "text_encoder", dtype=BF, local_files_only=True)
        .to("cuda")
        .eval()
    )
    pipe = WanVACEPipeline(tokenizer=tok, text_encoder=lm, vae=None, scheduler=None)
    # Keep training inputs unchanged even if the final training batch is partial.
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    _encode_text(pipe, cache, train, inference=False)
    _encode_text(pipe, cache, test, inference=True)


def _encode_text(pipe, cache, rows, *, inference):
    metadata = {"encoder": _TEST_TEXT_VERSION} if inference else {}
    for a in range(0, len(rows), 8):
        batch = rows[a : a + 8]
        with _umt5_full_accumulation() if inference else nullcontext():
            ctx = pipe._get_t5_prompt_embeds(
                prompt=[r["prompt"] for r in batch], max_sequence_length=512, device="cuda", dtype=BF
            )
        assert torch.isfinite(ctx).all()
        for r, t in zip(batch, ctx, strict=True):
            n = int(t.abs().sum(1).ne(0).sum())
            assert 0 < n <= 512 and t[n:].count_nonzero() == 0
            feature = dict(ctx=t[:n].clone().cpu(), stamp=stamp(r))
            store(destination(cache, r, "text"), feature, **metadata)
        if a % 64 == 0:
            print("TEXT", a + len(batch), time.ctime(), flush=True)


def load_vae(root):
    # Accelerate temporarily patches nn.Module.register_parameter process-wide.
    # Overlapping loads can leave subsequent model parameters on the meta device.
    with _VAE_LOAD_LOCK:
        return AutoencoderKLWan.from_pretrained(
            root / "vae", torch_dtype=torch.float32, local_files_only=True
        ).eval()


@torch.no_grad()
def video(root, cache, rows, rank):
    torch.cuda.set_device(rank)
    vae = load_vae(root).cuda()
    mu = torch.tensor(vae.config.latents_mean, device="cuda").view(1, 16, 1, 1, 1)
    inv = 1.0 / torch.tensor(vae.config.latents_std, device="cuda").view(1, 16, 1, 1, 1)

    def lat(x):
        z = ((vae.encode(x).latent_dist.mode().float() - mu) * inv).to(BF).cpu()
        assert torch.isfinite(z).all()
        return z

    from PIL import Image

    pipe = WanVACEPipeline(tokenizer=None, text_encoder=None, vae=vae, scheduler=None)
    # All conditioning pixels are active, so Diffusers encodes an additional
    # all-zero video. Reuse just that deterministic posterior after proving
    # equality on two independent calls. Always encode real media afresh.
    zero_posteriors = {}
    original = vae.encode

    def encode_checked(x, *args, **kwargs):
        if args or kwargs or x.shape[2] == 1 or torch.count_nonzero(x).item():
            return original(x, *args, **kwargs)
        key = (tuple(x.shape), x.dtype)
        if key in zero_posteriors:
            obj, checked = zero_posteriors[key]
            if checked:
                return obj
        fresh = original(x)
        checked = key in zero_posteriors
        if checked:
            assert torch.equal(fresh.latent_dist.mode(), obj.latent_dist.mode())
        zero_posteriors[key] = (fresh, checked)
        return fresh

    vae.encode = encode_checked
    pipe.transformer = SimpleNamespace(config=SimpleNamespace(patch_size=(1, 2, 2)))

    def pil(seq):
        return [Image.fromarray(y) for y in seq]

    def unchanged(tensor, array):
        assert tuple(tensor.shape) == (1, 3, *array.shape[:3])
        got = ((tensor[0].permute(1, 2, 3, 0).float() + 1) * 127.5).round().to(torch.uint8).cpu()
        assert np.array_equal(got.numpy(), array)

    for i, r in enumerate(rows):
        t = time.monotonic()
        p = destination(cache, r, "video")
        w, h = r["size"]
        n = r["frames"]
        ref = reference(r)
        ctrl = frames(r, "control")
        train = r["split"] == "train"
        vid, mask, refs = pipe.preprocess_conditions(
            pil(ctrl), None, [ref], 1, h, w, n, torch.float32, torch.device("cuda")
        )
        unchanged(vid, ctrl)
        assert torch.all(mask == 1)
        official = pipe.prepare_video_latents(vid, mask, refs, device=torch.device("cuda"))
        cond = torch.cat([official, pipe.prepare_masks(mask, refs)], 1).to(BF).cpu()
        del vid, mask, refs, official
        gt = frames(r, "target") if train else None
        positive = None
        if train:
            tensor = pipe.video_processor.preprocess_video(pil(gt), h, w)
            unchanged(tensor, gt)
            positive = lat(tensor.to("cuda"))
            del tensor
        f = dict(
            stamp=stamp(r),
            ref=cond[:, :16, :1].clone(),
            zero=cond[:, :16, 1:].clone(),
            video=cond[:, 16:32, 1:].clone(),
            target=positive,
        )
        assert cond.shape == (1, 96, 1 + (n + 3) // 4, h // 8, w // 8)
        assert torch.isfinite(cond).all() and torch.equal(assemble(f), cond)
        assert not train or positive.shape == f["video"].shape
        assert f["video"].float().std() > 0.01 and not torch.equal(f["video"], f["zero"])
        store(p, f)
        if i % 25 == 0 or i + 1 == len(rows):
            print(
                "VAE", rank, i + 1, len(rows), r["id"], round(time.monotonic() - t, 2), flush=True
            )
        del ctrl, gt, f, positive, cond


def valid(cache, r, what):
    path = destination(cache, r, what)
    rec = path.with_suffix(".json")
    if not (path.is_file() and rec.is_file()):
        return False
    info = read(rec)
    if what == "text" and r["split"] == "test" and info.get("encoder") != _TEST_TEXT_VERSION:
        return False
    return info["input"] == stamp(r) and info["sha"] == sha(path)


def prepare_inputs(model_dir, cache, rows):
    root = model_dir / COMMON
    with ThreadPoolExecutor(8) as pool:

        def missing(what):
            ok = pool.map(lambda r: valid(cache, r, what), rows)
            return [r for r, ready in zip(rows, ok, strict=True) if not ready]

        prompts = missing("text")
        clips = missing("video")
        if prompts:
            text(root, cache, prompts)
            gc.collect()
            torch.cuda.empty_cache()
        if clips:
            workers = min(torch.cuda.device_count(), len(clips))
            jobs = [pool.submit(video, root, cache, clips[i::workers], i) for i in range(workers)]
            for job in jobs:
                job.result()
    gc.collect()
    torch.cuda.empty_cache()
    print(
        "Inputs ready", len(rows), "new prompts", len(prompts), "new videos", len(clips), flush=True
    )
