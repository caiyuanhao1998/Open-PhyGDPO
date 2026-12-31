"""CPU regressions for Kiwi training, sampling and video export."""
import csv
import hashlib
import io
import json
import math
import random
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import download
import fastwan
import inference
import numpy as np
import phygdpo_weights as weights
import torch
import video
from assets import BENCHMARKS, DEFAULT_DEMO_CASE, FASTWAN, SCENES, STUDIO, TEST_CASE
from model import Adapter, Kiwi
from prepare import cache_path, read_pairs
from torch import nn
from train import preference_loss


class RecipeTests(unittest.TestCase):
    def test_reco_training_order(self):
        with Path(__file__).with_name("reco_train.csv").open(newline="") as f:
            ids = [row["id"] for row in csv.DictReader(f)]
        self.assertEqual(len(ids), 48)
        self.assertEqual(len(set(ids)), 48)
        # Digest of the 24 original batches, two IDs per step.
        order = random.Random(721).sample(ids, len(ids))
        self.assertEqual(
            hashlib.sha256("\n".join(order).encode()).hexdigest(),
            "3003499af86f5b7887b3c487c36986c46fe4d77e6d79065d4563d01be79a86a2",
        )

    def test_released_weights(self):
        data = b"weights"
        prefix = "Wan2.2-Kiwi-Fast-5B"
        name = f"{prefix}/base/vae/config.json"
        adapter = f"{prefix}/step-024.safetensors"
        files = dict.fromkeys([name, adapter, f"{prefix}/other"], hashlib.sha256(data).hexdigest())

        def fetch(repo, filename, *, repo_type, revision, local_dir):
            self.assertEqual((repo, repo_type), ("CaiYuanhao/PhyGDPO", "model"))
            self.assertRegex(revision, r"^[a-f0-9]{40}$")
            dest = local_dir / filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            return str(dest)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(weights, "FILES", files),
            patch.object(weights, "hf_hub_download", side_effect=fetch) as hub,
            redirect_stdout(io.StringIO()),
        ):
            root = Path(tmp)
            weights.download_weights(prefix + "/base", root / "custom")
            self.assertEqual((root / "custom/vae/config.json").read_bytes(), data)
            self.assertEqual(hub.call_count, 1)
            dest = root / "step-024.safetensors"
            weights.download_weights(adapter, dest)
            weights.download_weights(adapter, dest)
            self.assertEqual(hub.call_count, 2)
            dest.write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                weights.download_weights(adapter, dest)

    def test_download_selection(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            with patch.object(download, "hf_hub_download") as fetch, patch.object(download, "check_hash"):
                download.test_data(root, ["016"])
                self.assertEqual([c.args[1] for c in fetch.call_args_list], [TEST_CASE["source"]])
                fetch.reset_mock()
                download.test_data(root, demo=True)
                self.assertCountEqual(
                    [c.args[1] for c in fetch.call_args_list],
                    [s[k] for s in SCENES.values() for k in ("source", "reference") if k in s],
                )

    def test_demo_examples(self):
        self.assertEqual(len(SCENES), 9)
        self.assertEqual(list(SCENES)[4], DEFAULT_DEMO_CASE)
        self.assertEqual(DEFAULT_DEMO_CASE, "r1-04")
        self.assertEqual(len({s["source_sha256"] for s in SCENES.values()}), 9)
        self.assertEqual(sum("reference" in s for s in SCENES.values()), 3)
        for scene in SCENES.values():
            self.assertIn(scene["dataset"], BENCHMARKS)
            self.assertTrue(scene["prompt"].strip())
            video.validate_size(scene["width"], scene["height"], scene["frames"])
            for field in ("source", "reference"):
                if field not in scene:
                    continue
                digest = scene[field + "_sha256"]
                self.assertRegex(digest, "^[a-f0-9]{64}$")

    def test_model_download_layout(self):
        with (
            patch("sys.argv", ["download.py", "model"]),
            patch.object(download, "download_weights") as fetch,
        ):
            download.main()
        self.assertEqual(
            [item.args for item in fetch.call_args_list],
            [
                ("Wan2.2-Kiwi-Fast-5B/base", download.BASE),
                ("Wan2.2-Kiwi-Fast-5B/FastWan", FASTWAN.parent),
                ("Wan2.2-Kiwi-Fast-5B/step-024.safetensors", download.ADAPTER),
            ],
        )

    def test_fastwan_comparison(self):
        with (
            patch.object(Path, "is_file", return_value=True),
            patch.object(inference, "check_hash") as verify,
            patch.object(inference.shutil, "which", return_value="ffmpeg"),
        ):
            args = inference.parse_args([])
            verify.assert_called_once_with(args.source, TEST_CASE["source_sha256"])
            baseline = inference.parse_args(["--base-only"])
        self.assertEqual(TEST_CASE["dataset"], "OpenVE-Bench")
        self.assertNotIn(TEST_CASE["source"], [s["source"] for s in SCENES.values()])
        self.assertIsNone(args.weights)
        root = STUDIO / "models/Wan2.2-Kiwi-Fast-5B"
        self.assertEqual(args.base, root / "base")
        self.assertEqual(FASTWAN.parent, root / "FastWan")
        self.assertEqual(
            args.adapter,
            STUDIO / "models/pretrained/Wan2.2-Kiwi-Fast-5B_PhyGDPO/step-024.safetensors",
        )
        self.assertEqual(args.output.name, "016_phygdpo.mp4")
        self.assertEqual(baseline.weights, "base")
        for opts in (args, baseline):
            self.assertEqual(opts.source.name, "0281_local_add_Overlay_an_animated.mp4")
            self.assertIn("reading glasses", opts.prompt)
            self.assertIsNone(opts.reference)
            self.assertEqual((opts.width, opts.height, opts.frames, opts.fps), (1280, 704, 81, 15))
            self.assertEqual((opts.fastwan_lora, opts.steps, opts.seed, opts.shift), (FASTWAN, 3, 0, 5))
            self.assertTrue(opts.fast_decode)
            self.assertEqual(opts.baseline_output.name, "016_base.mp4")

    def test_weights_select_one_model(self):
        for weights in ("base", "phygdpo"):
            with (
                self.subTest(weights=weights),
                patch.object(Path, "is_file", return_value=True),
                patch.object(inference, "check_hash"),
                patch.object(inference.shutil, "which", return_value="ffmpeg"),
                patch.object(inference, "adapter_rank", return_value=8) as rank,
                patch.object(inference, "read_video"),
                patch.object(inference, "conditions", return_value=(None, None, None)),
                patch.object(inference, "Kiwi") as kiwi,
                patch.object(inference, "release_memory"),
                patch.object(inference, "load_vae"),
                patch.object(inference, "write_video") as write,
                patch.object(torch.cuda, "max_memory_allocated", return_value=0),
                redirect_stdout(io.StringIO()),
            ):
                args = inference.parse_args(["--weights", weights])
                inference.run(args)
                model = kiwi.return_value
                model.sample.assert_called_once()
                model.active.assert_called_once_with(weights == "phygdpo")
                if weights == "base":
                    rank.assert_not_called()
                    model.load.assert_not_called()
                else:
                    model.load.assert_called_once_with(args.adapter)
                write.assert_called_once()
                self.assertEqual(write.call_args.args[3].name, f"016_{weights}.mp4")

    def test_sampler_options(self):
        edit = ["--base-only", "--source", "example.mp4", "--prompt", "Edit"]
        with patch.object(inference.shutil, "which", return_value="ffmpeg"):
            standard = inference.parse_args([*edit, "--no-fastwan"])
            self.assertIsNone(standard.fastwan_lora)
            self.assertEqual(standard.steps, 50)
            with patch.object(Path, "is_file", return_value=True):
                fast = inference.parse_args([*edit, "--fastwan-lora", "lora.pt", "--no-fast-decode"])
                self.assertEqual(fast.fastwan_lora, Path("lora.pt"))
                self.assertFalse(fast.fast_decode)
            with patch.object(Path, "is_file", return_value=False), redirect_stderr(io.StringIO()) as err:
                with self.assertRaises(SystemExit):
                    inference.parse_args(edit)
                self.assertIn("download.py fastwan", err.getvalue())
                with self.assertRaises(SystemExit):
                    inference.parse_args([*edit, "--steps", "50"])
                self.assertIn("--no-fastwan", err.getvalue())

    def test_sampling_progress_and_seeds(self):
        model = Kiwi.__new__(Kiwi)
        model.pipe = SimpleNamespace(
            _setup_scheduler=lambda n, shift: (torch.ones(n), torch.ones(n)),
            _model_forward=lambda x, *args: torch.zeros_like(x),
            _scheduler_step=lambda pred, sigmas, i, x: x,
        )
        src = torch.zeros(1, 2, 1, 2, 2)
        ctx = torch.ones(1, 2, 2)
        for fast, steps in ((False, 5), (True, 3)):
            model.fastwan = fast
            progress = Mock()
            out = model.sample(src, ctx, steps, [42, 8], on_step=progress)
            events = [call.args for call in progress.call_args_list]
            self.assertEqual(events, [(i + 1, steps) for i in range(steps)])
            torch.testing.assert_close(out[:1], model.sample(src, ctx, steps, [42]))
            self.assertFalse(torch.equal(out[0], out[1]))
            if not fast:
                expected = torch.randn(src.shape, generator=torch.Generator().manual_seed(42))
                torch.testing.assert_close(out[:1], expected.bfloat16())
        with self.assertRaises(ValueError):
            model.sample(src, ctx, 50, [42])

    def test_fastwan(self):
        sigmas, times = fastwan.schedule(5)
        torch.testing.assert_close(sigmas, torch.tensor([1.0, 0.93967235, 0.84520727]))
        torch.testing.assert_close(times, sigmas * 1000)
        self.assertEqual(fastwan.projection("blocks.0.cross_attn.o"), "blocks.0.attn2.to_out.0")
        self.assertEqual(fastwan.projection("blocks.11.ffn.0"), "blocks.11.ffn.net.0.proj")
        self.assertEqual(fastwan.projection("blocks.3.norm3"), "blocks.3.norm2")
        noise = Mock()
        x = torch.ones(1)
        result = fastwan.dmd_step(x, sigmas, 2, x, noise)
        torch.testing.assert_close(result, x * (1 - sigmas[2]))
        noise.assert_not_called()

    def test_gradio_events(self):
        log = io.StringIO()
        with patch.object(torch.cuda, "current_stream"), redirect_stdout(log):
            for i in range(1, 51):
                inference.report_step(i, 50)
            for i in range(1, 74, 4):
                inference.report_frames(i, 73)
        events = [json.loads(line.removeprefix("PROGRESS ")) for line in log.getvalue().splitlines()]
        values = [v for v, _ in events]
        self.assertEqual(len(events), 69)
        self.assertEqual(sorted(set(values)), values)
        self.assertIn("step 50 of 50", events[49][1])
        self.assertIn("73 of 73 frames", events[-1][1])
        self.assertLess(values[-1], 1.0)

    def test_export_reports_written_frames(self):
        vae = SimpleNamespace(conv2=nn.Conv3d(2, 2, 1).half())
        chunks = [np.zeros((n, 16, 16, 3), dtype=np.uint8) for n in (1, 4)]
        latent = torch.zeros(1, 2, 2, 1, 1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.mp4"
            partial = path.with_suffix(".part.mp4")
            ffmpeg = MagicMock(returncode=0)
            ffmpeg.__enter__.return_value = ffmpeg
            events = []
            with patch.object(video.subprocess, "Popen", return_value=ffmpeg), patch.object(
                video, "decode_chunks", return_value=chunks
            ) as decode:
                partial.write_bytes(b"video")
                video.write_video(None, vae, latent, path, 15, on_frames=lambda i, n: events.append((i, n)))
                self.assertEqual(decode.call_args.args[-1].dtype, torch.float16)
                self.assertEqual(events, [(1, 5), (5, 5)])
                self.assertEqual(path.read_bytes(), b"video")
                partial.write_bytes(b"incomplete")
                ffmpeg.returncode = 1
                with self.assertRaises(RuntimeError):
                    video.write_video(None, vae, latent, path, 15)
                self.assertFalse(partial.exists())
                self.assertEqual(path.read_bytes(), b"video")

    def test_decode_overflow_reuses_latents(self):
        args = SimpleNamespace(
            weights="phygdpo",
            base=None,
            adapter=None,
            source=None,
            reference=None,
            prompt="Edit",
            width=32,
            height=32,
            frames=5,
            steps=3,
            shift=5,
            seed=0,
            output=None,
            fastwan_lora=None,
            fast_decode=True,
            fps=15,
        )
        model = Mock()
        model.sample.return_value = torch.zeros(1, 2, 2, 2, 2)
        with (
            patch.object(inference, "adapter_rank", return_value=8),
            patch.object(inference, "read_video"),
            patch.object(inference, "conditions", return_value=(None, None, None)),
            patch.object(inference, "Kiwi", return_value=model),
            patch.object(inference, "release_memory"),
            patch.object(inference, "load_vae") as load,
            patch.object(inference, "write_video", side_effect=[FloatingPointError(), None]) as write,
            patch.object(torch.cuda, "max_memory_allocated", return_value=0),
            redirect_stdout(io.StringIO()),
        ):
            inference.run(args)
        model.sample.assert_called_once()
        self.assertEqual([c.kwargs["dtype"] for c in load.call_args_list], [torch.float16, torch.float32])
        self.assertIs(write.call_args_list[0].args[2], write.call_args_list[1].args[2])

    def test_group_loss_and_gradient(self):
        # The winner is index 0. At equal policies the total loser gradient must
        # cancel the winner gradient for any group size.
        for count in (1, 2, 4):
            policy = torch.arange(count + 1, dtype=torch.float32, requires_grad=True)
            reference = policy.detach().clone().requires_grad_()
            loss, margin = preference_loss(policy, reference, beta=50)
            loss.backward()
            self.assertAlmostEqual(loss.item(), math.log(2))
            torch.testing.assert_close(margin, torch.zeros(count))
            torch.testing.assert_close(policy.grad, torch.tensor([25.0] + [-25 / count] * count))
            self.assertIsNone(reference.grad)

    def test_adapter_switch(self):
        adapter = Adapter(nn.Linear(2, 2, bias=False).requires_grad_(False), rank=1)
        x = torch.ones(1, 2)
        with torch.no_grad():
            adapter.A.fill_(1)
            adapter.B.fill_(1)
            adapted = adapter(x)
            adapter.active = False
            torch.testing.assert_close(adapter(x), adapter.base(x))
            adapter.reference = (adapter.A.clone(), adapter.B.clone())
            adapter.B.zero_()
            torch.testing.assert_close(adapter(x), adapted)
            adapter.active = True
            torch.testing.assert_close(adapter(x), adapter.base(x))

    def test_only_training_pairs_are_cached(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "pairs.json"
            row = {
                "id": "train-1", "src": "source.mp4", "target": "target.mp4", "prompt": "Remove the hat."
            }
            manifest.write_text(json.dumps([{"id": "016", "split": "test"}, row]))
            (root / row["src"]).write_bytes(b"source")
            (root / row["target"]).write_bytes(b"target")
            (pair,) = read_pairs(root, manifest)
            self.assertEqual(pair["id"], row["id"])
            size = (832, 480, 17)
            key = cache_path(root, pair, size)
            self.assertNotEqual(key, cache_path(root, pair, (832, 480, 21)))
            self.assertNotEqual(key, cache_path(root, dict(pair, prompt="Another edit"), size))
            pair["target"].write_bytes(b"new target")
            self.assertNotEqual(key, cache_path(root, pair, size))


if __name__ == "__main__":
    unittest.main()
