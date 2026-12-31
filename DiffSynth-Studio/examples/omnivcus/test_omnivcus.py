"""CPU regressions with synthetic features and the published split indices. No model downloads."""
import io
import math
import shutil
import tempfile
import unittest
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch
from diffusers import AutoencoderKLWan
from safetensors.torch import save_file

import download
import encode
import fulloptim
import inference
import review
from assets import CHECKPOINT, HERE, STUDIO, cases, csv_rows, read, save
from controls import baseline, diffusers_key, pai_controls
from dataset import stamp
from download import video_bytes
from encode import load_vae
from online import error, pair, preference, rollout
from pipeline import Engine
from schedule import LR, checkpoints, plan, rate


class RecipeTests(unittest.TestCase):
    def test_model_download_layout(self):
        root = STUDIO / "models/Wan2.2-OmniVCus-Fast-14B"
        hub = "Wan-2.2-OmniVCus-Fast-14B"
        self.assertEqual(
            CHECKPOINT,
            STUDIO / "models/pretrained/Wan2.2-OmniVCus-Fast-14B_PhyGDPO/step-0016",
        )
        with (
            patch("sys.argv", ["download.py", "model"]),
            patch.object(Path, "is_file", return_value=False),
            patch.object(download, "snapshot_download") as snapshot,
            patch.object(download, "check_model") as check,
            patch.object(download, "download_weights") as fetch,
        ):
            download.main()
        self.assertEqual(snapshot.call_args.args[0], "CaiYuanhao/OmniVCus")
        self.assertEqual(snapshot.call_args.kwargs["local_dir"], root)
        check.assert_called_once_with(root, verify=True)
        fetch.assert_called_once_with(f"{hub}/step-0016", CHECKPOINT)
        with (
            patch("sys.argv", ["download.py", "vace"]),
            patch("controls.check_baseline") as verify,
            patch.object(download, "download_weights") as fetch,
        ):
            download.main()
        fetch.assert_called_once_with(f"{hub}/vace", root / "vace")
        verify.assert_called_once_with(root / "vace")
        with (
            patch("sys.argv", ["download.py", "lightning"]),
            patch.object(download, "download_weights") as fetch,
        ):
            download.main()
        fetch.assert_called_once_with(f"{hub}/LightX2V", root / "LightX2V")

    def test_inference_precision_and_cache_invalidation(self):
        test = dict(id="case", split="test", prompt="subject")
        train = dict(test, split="train")
        seen = []

        def embed(*, prompt, **kwargs):
            seen.append((len(prompt), matmul.allow_bf16_reduced_precision_reduction))
            return torch.ones(len(prompt), 3, 4, dtype=torch.bfloat16)

        pipe = SimpleNamespace(_get_t5_prompt_embeds=embed)
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            encode.torch.backends.cuda, "matmul", SimpleNamespace(allow_bf16_reduced_precision_reduction=True)
        ) as matmul:
            cache = Path(tmp)
            for row, kind in [(test, "video"), (test, "text"), (train, "text")]:
                encode.store(encode.destination(cache, row, kind), dict(stamp=stamp(row)))
            self.assertFalse(encode.valid(cache, test, "text"))
            self.assertTrue(encode.valid(cache, test, "video"))
            self.assertTrue(encode.valid(cache, train, "text"))
            encode._encode_text(pipe, cache, [test, dict(test, id="b")], inference=True)
            encode._encode_text(pipe, cache, [test], inference=True)
            self.assertTrue(matmul.allow_bf16_reduced_precision_reduction)
            encode._encode_text(pipe, cache, [train], inference=False)
            self.assertEqual(seen, [(2, False), (1, False), (1, True)])
            self.assertTrue(encode.valid(cache, test, "text"))
            self.assertFalse(encode.valid(cache, dict(test, prompt="changed"), "text"))

    def test_umt5_precision_restored_on_error(self):
        matmul = SimpleNamespace(
            allow_bf16_reduced_precision_reduction=True,
            allow_bf16_reduced_precision_reduction_split_k=False,
        )
        with patch.object(encode.torch.backends.cuda, "matmul", matmul):
            with self.assertRaisesRegex(RuntimeError, "encode failed"), encode._umt5_full_accumulation():
                self.assertFalse(matmul.allow_bf16_reduced_precision_reduction)
                raise RuntimeError("encode failed")
            self.assertEqual(matmul.allow_bf16_reduced_precision_reduction, (True, False))

    def test_parallel_vae_loads_restore_parameter_registration(self):
        register = torch.nn.Module.register_parameter
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            AutoencoderKLWan(base_dim=4, num_res_blocks=1).save_pretrained(root / "vae")
            with ThreadPoolExecutor(4) as pool:
                for vae in pool.map(load_vae, [root] * 4):
                    self.assertFalse(next(vae.parameters()).is_meta)
        self.assertIs(torch.nn.Module.register_parameter, register)
        self.assertFalse(torch.nn.Linear(2, 2).weight.is_meta)

    def test_control_cases(self):
        full = cases(all=True)
        panel = cases(panel=True)
        self.assertEqual(len({r["id"] for r in full}), 176)
        self.assertEqual(panel, full[:50])
        for split, counts in [
            (full, {"depth": 108, "mask": 68}),
            (panel, {"depth": 30, "mask": 20}),
        ]:
            self.assertEqual(Counter(r["id"].split("-")[0] for r in split), counts)
            self.assertTrue(all("/single_subject/" in r["ref"] for r in split))
        self.assertEqual([r["id"] for r in cases(["006", "032"])], ["depth-25", "mask-38"])
        with self.assertRaises(ValueError):
            cases(["001", "1"])

    def test_inference_selects_one_model(self):
        rows = [dict(case="006", id="depth-25", kind="depth")]
        state = dict(step=16, weights={"high": "high", "low": "low"})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = root / "step-0016"
            ckpt.mkdir()
            save(ckpt / "state.json", state)
            for selection in (["--weights", "base"], ["--weights", "phygdpo"], ["--base-only"], []):
                base_only = selection in (["--weights", "base"], ["--base-only"])
                for check in (False, True):
                    argv = ["inference.py", *selection, "--output", str(root)]
                    if check:
                        argv.append("--check-only")
                    with (
                        self.subTest(selection=selection, check=check),
                        patch("sys.argv", argv),
                        patch.object(inference, "CHECKPOINT", root / "absent" if base_only else ckpt),
                        patch.object(inference, "evaluation_rows", return_value=rows),
                        patch.object(inference, "check_model"),
                        patch.object(inference, "verify_files"),
                        patch.object(inference, "check_baseline") as verify_base,
                        patch.object(inference, "load_policy", return_value=state) as load,
                        patch.object(inference, "require_devices"),
                        patch.object(inference, "prepare_inputs"),
                        patch.object(inference, "prepare"),
                        patch.object(inference, "Engine"),
                        patch.object(inference, "generate_baseline") as base,
                        patch.object(inference, "generate") as policy,
                        patch.object(review, "check_tools"),
                        patch.object(review, "save_videos") as export,
                        patch.object(review, "write_metrics") as score,
                    ):
                        inference.main()
                        self.assertEqual(verify_base.call_count, int(check and base_only))
                        self.assertEqual(load.call_count, int(not base_only))
                        self.assertEqual(base.call_count, int(not check and base_only))
                        self.assertEqual(policy.call_count, int(not check and not base_only))
                        score.assert_not_called()
                        if check:
                            export.assert_not_called()
                        else:
                            export.assert_called_once_with(
                                rows,
                                base.return_value if base_only else policy.return_value,
                                root,
                                "base" if base_only else "phygdpo",
                            )

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is required for MP4 export")
    def test_separate_videos_and_checkpoint_metrics(self):
        rows = [dict(case="006", id="depth-25", kind="depth")]
        args = SimpleNamespace(dino_dir=None, face_dir=None)
        state = dict(step=16, weights={})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "outputs"
            sources = {}
            for name, gray in (("phygdpo", 220), ("base", 120)):
                path = root / f"{name}.npy"
                np.save(path, np.full((3, 480, 832, 3), gray, np.uint8))
                sources[name] = {"depth-25": path}
                review.save_videos(rows, sources[name], folder, name)
                self.assertEqual(
                    {p.name for p in folder.iterdir()}, {f"006_{k}.mp4" for k in sources}
                )
                video = cv2.VideoCapture(str(folder / f"006_{name}.mp4"))
                try:
                    self.assertEqual(video.get(cv2.CAP_PROP_FRAME_COUNT), 3)
                    self.assertEqual(video.get(cv2.CAP_PROP_FPS), 16)
                    ok, frame = video.read()
                    self.assertTrue(ok)
                    self.assertEqual(frame.shape, (480, 832, 3))
                    np.testing.assert_allclose(frame, gray, atol=5)
                finally:
                    video.release()
            self.assertFalse(review.evaluation_complete(folder, rows))
            metrics = folder / "metrics.json"
            review.write_metrics(
                args, rows, metrics, base=sources["base"], policy=sources["phygdpo"], state=state
            )
            self.assertEqual(read(metrics)["summary"]["all"]["mae"], 100)
            self.assertTrue(review.evaluation_complete(folder, rows))
            (folder / "006_phygdpo.mp4").unlink()
            self.assertFalse(review.evaluation_complete(folder, rows))

    def test_denoising_progress(self):
        # Simulate two four-stage experts without loading model weights.
        def finish_step(row):
            row["level"] += 1
            return row

        engine = Engine([])
        self.addCleanup(engine.close)
        passthrough = SimpleNamespace(infer=lambda row: row)
        engine.stages = [passthrough, passthrough, passthrough, SimpleNamespace(infer=finish_step)] * 2
        for n in (0, 1, 2):
            steps, videos = [], []
            engine.infer(
                [{"level": 0} for _ in range(n)],
                progress=lambda row, count: videos.append((row["level"], count)),
                on_denoise=lambda done, total: steps.append((done, total)),
            )
            expected = [(i / 4, 4 * n) for i in range(16 * n + 1)] if n else []
            self.assertEqual(steps, expected)
            self.assertEqual(videos, [(4, i + 1) for i in range(n)])

    def test_full_pass_and_fresh_padding(self):
        idx = csv_rows(HERE / "train_pairs.csv")
        rows = [dict(id=x["id"], kind=x["kind"], split="train") for x in idx]
        self.assertEqual(Counter(r["kind"] for r in rows), {"depth": 2556, "mask": 2444})
        self.assertEqual(len({r["target_sha256"] for r in idx}), 5000)
        self.assertFalse(
            {r[k + "_sha256"] for r in idx for k in ("target", "control", "ref")}
            & {r[k + "_sha256"] for r in cases(all=True) for k in ("control", "ref")}
        )
        batches = plan(rows)
        self.assertEqual(len(batches), 157)
        self.assertEqual(checkpoints(5000), (*range(16, 157, 16), 157))
        self.assertEqual(sum(p["pad"] for p in batches[-1]), 24)
        slots = [s for b in batches for s in b]
        self.assertEqual([s["index"] for s in slots], list(range(5000)) + list(range(24)))
        self.assertEqual(len(set(s["seed"] for s in slots)), 5024)
        self.assertTrue(all(sum(s["expert"] for s in b) == 16 for b in batches))
        self.assertAlmostEqual(rate(4, 157), LR)
        self.assertAlmostEqual(rate(157, 157), LR / 4)
        with self.assertRaises(ValueError):
            plan([*rows[:-1], dict(rows[-1], split="test")])
        with self.assertRaises(ValueError):
            checkpoints(5000, 31)

    def test_unscored_pair(self):
        policy = torch.ones(2, requires_grad=True)
        frozen = torch.ones(2, requires_grad=True)
        loss, margin = preference(policy, frozen)
        loss.backward()
        self.assertAlmostEqual(loss.item(), math.log(2))
        self.assertEqual(margin.item(), 0)
        self.assertEqual(policy.grad.tolist(), [25, -25])
        self.assertIsNone(frozen.grad)

    def test_rollout_pair_and_condition(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            r = dict(id="sample", split="train", size=[32, 32], frames=17, seed=4, kind="mask")
            ref = torch.randn(1, 16, 1, 4, 4).bfloat16()
            gt = torch.randn(1, 16, 5, 4, 4).bfloat16()
            for name, fields in [
                ("text", dict(ctx=torch.ones(3, 8))),
                ("video", dict(ref=ref, video=gt, zero=gt * 0, target=gt)),
            ]:
                d = cache / "train" / name
                d.mkdir(parents=True)
                torch.save(dict(**fields, stamp=stamp(r)), d / "sample.pt")
            x = rollout(cache, r, True)
            y = rollout(cache, r, False, seed=10)
            self.assertGreaterEqual(x["sigma"], 0.875)
            self.assertLess(y["sigma"], 0.875)
            self.assertFalse(torch.equal(x["z"], y["z"]))
            self.assertEqual(x["control"].shape, (1, 96, 6, 4, 4))
            self.assertTrue(torch.equal(x["control"][:, :16, :1], ref))
            self.assertTrue(torch.equal(x["control"][:, 16:32, 1:], gt))
            self.assertTrue((x["control"][:, 32:, 1:] == 1).all())
            x.update(level=4, use_policy=True)
            noise = x["noise"]
            neg = x["z"][:, :, 1:]
            pair(x)
            self.assertEqual(x["z"].shape[0], 2)
            torch.testing.assert_close(
                x["velocity"] + torch.cat([gt.float(), neg]),
                noise[:, :, 1:].expand(2, -1, -1, -1, -1),
            )
            pred = torch.cat([torch.ones(2, 16, 1, 4, 4) * 1e5, x["velocity"]], dim=2)
            self.assertEqual(error(x, pred).tolist(), [0, 0])

    def test_compact_and_original_baselines(self):
        original = {
            f"vace_blocks.{n}.self_attn.o.weight": torch.tensor([n], dtype=torch.bfloat16)
            for n in range(236)
        }
        compact = {diffusers_key(k): t for k, t in original.items()}
        params = {k: torch.zeros_like(t) for k, t in compact.items()}
        with tempfile.TemporaryDirectory() as tmp, patch("controls.BASE_HASHES", {"high": "test"}):
            root = Path(tmp)
            path = root / "high_noise_model/diffusion_pytorch_model.safetensors"
            path.parent.mkdir()
            save_file(original, path)
            with patch("controls.digest", return_value="test") as first:
                pai_controls(root, "high", params)
            save_file(compact, root / "high.safetensors")
            with patch("controls.digest", return_value="test") as second, patch(
                "controls.diffusers_key", side_effect=AssertionError("Already converted")
            ):
                pai_controls(root, "high", params)
            self.assertEqual(first.call_args, second.call_args)
            self.assertTrue(all(torch.equal(params[k], t) for k, t in compact.items()))

    def test_baseline_is_transient(self):
        e = SimpleNamespace(
            arm="high",
            params={"x": torch.nn.Parameter(torch.tensor(3.0))},
            base={"x": torch.tensor(3.0)},
        )

        @torch.no_grad()
        def install(root, arm, params):
            params["x"].fill_(1)

        with patch("controls.pai_controls", side_effect=install):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                with baseline([e], None):
                    self.assertEqual(float(e.params["x"].detach()), 1)
                    self.assertEqual(float(e.base["x"]), 3)
                    raise RuntimeError("interrupted")
        self.assertTrue(torch.equal(e.params["x"], e.base["x"]))
        self.assertTrue(e.params["x"].requires_grad)
        self.assertEqual(
            diffusers_key("vace_blocks.2.self_attn.o.weight"), "vace_blocks.2.attn1.to_out.0.weight"
        )

    def test_recovery_from_complete_slot(self):
        # Use tiny CPU tensors. Saving state must not advance the policy.
        with tempfile.TemporaryDirectory() as tmp, patch("torch.cuda.set_device"), patch.object(
            fulloptim, "PER_ARM", 4
        ):
            root = Path(tmp)
            save(root / "config.json", dict(seed=1226))
            shards = []
            for i, arm in enumerate(("high", "low")):
                p = torch.nn.Parameter(torch.full((4,), float(i + 1), dtype=torch.bfloat16))
                expert = SimpleNamespace(arm=arm, devs=[p.device], params={"a": p})
                slot = SimpleNamespace(e=expert, weights={"a": p.detach().float()})
                shard = fulloptim.Shard(slot, 0)
                shard.moments["a"] = (torch.ones(4), torch.full((4,), 2.0))
                shards.append(shard)
            for step in (16, 32):
                fulloptim.recovery(root, step, shards)
            record = read(root / "resume.json")
            self.assertEqual(record["slot"], 1)
            self.assertEqual(record["path"], "recovery-1")
            self.assertEqual(read(root / "recovery-0/ready.json")["step"], 16)
            for s in shards:
                s.slot.weights["a"].zero_()
                s.slot.e.params["a"].detach().zero_()
                s.moments.clear()
            self.assertEqual(fulloptim.load(root, shards), 32)
            for i, s in enumerate(shards):
                self.assertTrue((s.slot.e.params["a"] == i + 1).all())
                self.assertTrue((s.slot.weights["a"] == i + 1).all())
                self.assertTrue((s.moments["a"][1] == 2).all())
            (root / "recovery-1/high-0.pt").write_bytes(b"incomplete")
            with self.assertRaises(ValueError):
                fulloptim.load(root, shards)

    def test_zip_member_range(self):
        blob = io.BytesIO()
        with zipfile.ZipFile(blob, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("item.mp4", b"content")
            size = archive.getinfo("item.mp4").compress_size
        raw = blob.getvalue()
        with patch("download.byte_range", side_effect=lambda repo, name, i, n: raw[i : i + n]):
            idx = dict(zip="part.zip", id="item", header=0, compressed=size)
            self.assertEqual(video_bytes(idx), b"content")
            with self.assertRaises(ValueError):
                video_bytes(dict(idx, id="wrong"))


if __name__ == "__main__":
    unittest.main()
