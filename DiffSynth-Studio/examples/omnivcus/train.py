"""One score-free current-policy negative per OmniVCus pair. Both VACE branches are trained directly."""
import argparse
import fcntl
import gc
import json
import math
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

import torch

from assets import (
    FRAMES,
    HERE,
    MODEL,
    OUTPUT,
    REVISION,
    cases,
    check_model,
    digest,
    read,
    run_args,
    save,
    sha,
)
from controls import check_baseline
from dataset import evaluation_rows, stamp, training_rows, verify_files
from encode import prepare_inputs
from expert import PER_ARM, TIMES, prepare, require_devices, say
from fulloptim import Slot, check_math, load, optimize, recovery, save_weights, shards_for, verify
from inference import generate, generate_baseline
from online import BETA, pair, rollout
from pipeline import Engine
from review import check_tools, evaluation_complete, save_videos, write_metrics
from schedule import BATCH, LR, SAVE_EVERY, SEED, checkpoints, plan, rate


def clear():
    gc.collect()
    for d in range(8):
        torch.cuda.synchronize(d)
    torch.cuda.empty_cache()


def peak():
    return [round(torch.cuda.max_memory_allocated(i) / 2**30, 2) for i in range(8)]


def config(args, rows, tests, batches):
    return dict(
        method="Online PhyGDPO",
        model=MODEL,
        version=REVISION,
        seed=SEED,
        group_size=1,
        negative="one fresh rollout per input",
        scorer=None,
        lora=False,
        reference="frozen high and low OmniVCus branches",
        trainable=["vace_blocks.*", "vace_patch_embedding.*"],
        params_per_expert=PER_ARM,
        tensors_per_expert=236,
        train_frames=FRAMES,
        precision="BF16 forward, FP32 gradients, master weights and AdamW moments",
        lr=args.lr,
        beta=args.beta,
        batch=args.batch_size,
        steps=len(batches),
        checkpoints=list(checkpoints(len(rows), args.batch_size, args.save_every)),
        schedule=list(TIMES),
        unique=len(rows),
        pad=len(batches) * args.batch_size - len(rows),
        train=digest([stamp(r) for r in rows]),
        test=digest([stamp(r) for r in tests]),
        plan=digest(batches),
        manifest=sha(HERE / "model_files.json"),
        files={p.name: sha(p) for p in sorted(HERE.glob("*.py")) if not p.name.startswith("test_")},
    )


def train(args, rows, tests, batches, cfg):
    output = args.output
    batch = args.batch_size

    def report(phase, **kw):
        save(output / "status.json", dict(phase=phase, when=time.ctime(), **kw))

    report("loading")
    torch.manual_seed(SEED)
    models = prepare(args.model_dir)
    engine = Engine(models, args.beta)
    try:
        # Do this only on fresh weights, before constructing master parameters or restoring AdamW.
        if tests:
            base = generate_baseline(args, engine, tests)
            save_videos(tests, base, output / "eval/vace-fast", "base")
        check_math()
        groups = [Slot(e) for e in models]
        shards = shards_for(groups)
        start = load(output, shards) if args.resume else 0

        def benchmark(k, path):
            if not tests:
                return
            report("evaluating", step=k)
            for group in groups:
                group.grads.clear()
            clear()
            state = read(path / "state.json")
            policy = generate(args, engine, tests, state["weights"])
            folder = output / "eval" / path.name
            save_videos(tests, policy, folder, "phygdpo")
            write_metrics(args, tests, folder / "metrics.json", base=base, policy=policy, state=state)
            verify(path, models, check_base=(k in (cfg["checkpoints"][0], len(batches))))
            clear()
            if k < len(batches):
                for group in groups:
                    group.allocate()

        if start:
            path = output / f"step-{start:04d}"
            verify(path, models, check_base=True)
            if tests and not evaluation_complete(output / "eval" / path.name, tests):
                benchmark(start, path)
        say("READY", start, peak())
        clear()
        for k in range(start + 1, len(batches) + 1):
            t = time.monotonic()
            lr = rate(k, len(batches), args.lr)
            for device in range(8):
                torch.cuda.reset_peak_memory_stats(device)
            slots = batches[k - 1]
            part = [rows[z["index"]] for z in slots]
            report("rollout", step=k, done=0, total=batch)
            with ThreadPoolExecutor(4) as pool:
                items = list(
                    pool.map(
                        lambda z: rollout(
                            args.cache_dir, rows[z["index"]], z["expert"] == 0, z["seed"]
                        ),
                        slots,
                    )
                )
            assert Counter(v["expert"] for v in items) == {0: batch // 2, 1: batch // 2}

            def tick(phase):
                def progress(row, n):
                    report(phase, step=k, done=n, total=batch)
                    if n % 4 == 0 or n == 1:
                        say(phase, k, n, "seconds", round(time.monotonic() - t, 2), "peak", peak())
                    if phase == "preference":
                        assert all(map(math.isfinite, row["stats"]))
                        if k == 1:
                            assert row["stats"][2:4] == row["stats"][4:6]
                        if n == 1:
                            say("PAIR", k, row["key"], row["stats"])

                return progress

            engine.infer(items, True, tick("rollout"))
            for item in items:
                pair(item)
            assert len(set(a["negative_sha256"] for a in items)) == batch
            elapsed = time.monotonic() - t
            report("preference", step=k, done=0, total=batch)
            engine.train(items, tick("preference"))
            grads = [group.inspect(batch // 2) for group in groups]
            grad = [g[0] for g in grads]
            results = [
                dict(
                    id=x["key"],
                    seed=x["seed"],
                    sigma=x["sigma"],
                    expert=x["expert"],
                    kind=x["kind"],
                    negative=x["negative_sha256"],
                    stats=x["stats"],
                    pad=z["pad"],
                )
                for x, z in zip(items, slots, strict=True)
            ]
            assert [z["id"] for z in results] == [r["id"] for r in part]
            assert all(math.isfinite(u) for x in results for u in x["stats"])
            if k == 1:
                diff = max(
                    abs(a - b) for r in results for a, b in zip(r["stats"][2:4], r["stats"][4:6])
                )
                say("ORIGINAL CONTROL MATCH", diff)
                assert diff < 1e-5
            del items, item
            report("adam", step=k)
            say("Full AdamW", k, grad, lr)
            updates = optimize(shards, engine.pool, k, [lr, lr], grad)
            changed = []
            for j, d in enumerate(updates):
                vals = list(d.values())
                total = sum(v[0] for v in vals)
                assert len(vals) == 236 and total > 0 and all(math.isfinite(v[1]) for v in vals)
                changed.append(
                    dict(
                        expert=models[j].arm,
                        grad_tensors=len(grads[j][1]),
                        bf16_changed_fraction=total / PER_ARM,
                        master_drift=(sum(v[1] for v in vals) / PER_ARM) ** 0.5,
                        bf16_tensors_changed=sum(v[0] > 0 for v in vals),
                        master_tensors_changed=sum(v[1] > 0 for v in vals),
                    )
                )
            save(
                output / f"control-update-{k:04d}.json",
                dict(gradient_norms=[g[1] for g in grads], delta=updates),
            )
            metrics = [mean(t) for t in zip(*(a["stats"] for a in results))]
            info = dict(
                step=k,
                samples=min(k * batch, len(rows)),
                slots=k * batch,
                padding=max(0, k * batch - len(rows)),
                seconds=round(time.monotonic() - t, 2),
                rollout_s=round(elapsed, 2),
                loss=metrics[0],
                margin=metrics[1],
                pos=metrics[2],
                neg=metrics[3],
                pos_base=metrics[4],
                neg_base=metrics[5],
                grad=grad,
                control=changed,
                lr=lr,
                peak=peak(),
                positive_margin=sum(r["stats"][1] > 0 for r in results) / len(results),
            )
            save(output / f"pairs-{k:04d}.json", results)
            save(output / f"step-{k:04d}.json", info)
            save(output / "latest.json", dict(step=k))
            say("UPDATE", json.dumps(info))
            if k in cfg["checkpoints"]:
                report("saving", step=k)
                clear()
                path = save_weights(output, k, models, cfg, info)
                recovery(output, k, shards)
                benchmark(k, path)
        record = [
            x for k in range(1, len(batches) + 1) for x in read(output / f"pairs-{k:04d}.json")
        ]
        assert [x["id"] for x in record if not x["pad"]] == [r["id"] for r in rows]
        assert len(set(x["negative"] for x in record)) == len(record) == len(batches) * batch
        report("complete", step=len(batches), unique=len(rows), online_negatives=len(record))
    finally:
        engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["dpo"], nargs="?", default="dpo")
    run_args(parser)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Restore both optimizer shards and weights in --output",
    )
    parser.add_argument("--batch-size", type=int, default=BATCH)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--beta", type=float, default=BETA)
    parser.add_argument(
        "--save-every",
        type=int,
        default=SAVE_EVERY,
        help="Number of input pairs between checkpoints",
    )
    parser.add_argument("--eval", choices=["panel", "all", "none"], default="panel")
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Check data order and print the schedule without GPUs or weights",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Cache frozen features without loading the experts",
    )
    args = parser.parse_args()
    if not all(math.isfinite(x) and x > 0 for x in (args.lr, args.beta)):
        parser.error("--lr and --beta must be positive and finite")
    rows = training_rows(args.data_dir)
    batches = plan(rows, args.batch_size)
    steps = checkpoints(len(rows), args.batch_size, args.save_every)
    say(
        "PLAN",
        len(rows),
        Counter(r["kind"] for r in rows),
        "batch",
        args.batch_size,
        "steps",
        len(batches),
        "padding",
        len(batches) * args.batch_size - len(rows),
        "save",
        steps,
    )
    if args.plan_only:
        return
    tests = (
        evaluation_rows(args.test_dir, cases(panel=args.eval == "panel", all=args.eval == "all"))
        if args.eval != "none"
        else []
    )
    cfg = config(args, rows, tests, batches)
    check_model(args.model_dir, verify=args.check_only)
    if args.check_only:
        verify_files(rows + tests)
        if tests:
            check_baseline(args.vace_dir)
        say("Verified inputs", len(rows), len(tests))
        return
    if tests and not args.prepare_only:
        check_tools(args)
    require_devices()
    if args.prepare_only:
        prepare_inputs(args.model_dir, args.cache_dir, rows + tests)
        return
    root = args.output
    root.mkdir(exist_ok=True, parents=True)
    with (root / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            if not (root / "resume.json").is_file() or read(root / "config.json") != cfg:
                parser.error(
                    "No matching recovery state. Check the output, inputs, settings and code version."
                )
        elif any(p.name != "train.lock" for p in root.iterdir()):
            parser.error(
                "Output is not empty. Use --resume for a saved run or choose a new --output."
            )
        prepare_inputs(args.model_dir, args.cache_dir, rows + tests)
        if not args.resume:
            save(root / "config.json", cfg)
            save(root / "plan.json", batches)
        train(args, rows, tests, batches, cfg)


if __name__ == "__main__":
    main()
