"""Check Wan2.1 Fast preset selection and UMT5 precision without loading weights."""
import hashlib
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from evaluate import encode_prompt
import generate
import phygdpo_bench as bench
import settings


class FastInferenceTest(unittest.TestCase):
    def test_demo_downloads_starting_frames_and_presets(self):
        with (
            patch.object(sys, "argv", ["phygdpo_bench.py", "--demo"]),
            patch.object(sys, "stdout", io.StringIO()),
            patch.object(sys, "stderr", io.StringIO()),
            patch.object(bench, "frame_path") as frame,
            patch.object(bench, "demo_inputs") as inputs,
        ):
            bench.main()
        self.assertEqual([call.args[0] for call in frame.call_args_list], bench.demo_case_ids())
        inputs.assert_called_once_with()

    def stages(self, tmp, *options):
        case = "gymnastics-p1"
        argv = [
            "generate.py", "video", "--base", "--image", str(bench.frame_path(case, local_files_only=True)),
            "--prompt", bench.CASES[case]["prompt"], "--output", str(Path(tmp) / "test.mp4"), *options,
        ]
        with (
            patch.object(settings, "ROOT", Path(tmp)),
            patch.object(sys, "argv", argv),
            patch.object(sys, "stdout", io.StringIO()),
            patch.object(sys, "stderr", io.StringIO()),
            patch.object(generate, "verify_base"),
            patch.object(generate, "launch") as launch,
        ):
            generate.main()
        return [call.args[1] for call in launch.call_args_list]

    def test_fetch_only_missing_preset_files(self):
        files = {}

        def download(repo, filename, *, repo_type, revision, local_dir):
            self.assertEqual((repo, repo_type, revision), ("CaiYuanhao/PhyGDPO-Wan", "space", bench.SPACE["revision"]))
            path = local_dir / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(path.stem.encode())
            files[path.stem] = path
            return path

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(bench.SPACE["scenes"]["gymnastics-p1"], conditioning_sha256=hashlib.sha256(b"gymnastics-p1").hexdigest()),
            patch.dict(bench.SPACE, noise_sha256=hashlib.sha256(b"seed-0").hexdigest()),
            patch("huggingface_hub.hf_hub_download", side_effect=download) as fetch,
        ):
            self.assertEqual(self.stages(tmp, "--plan"), [])
            self.assertEqual(self.stages(tmp, "--seed", "1"), ["features", "generate"])
            fetch.assert_not_called()
            self.assertEqual(self.stages(tmp), ["generate"])
            self.assertEqual(set(files), {"gymnastics-p1", "seed-0"})
            self.assertEqual(self.stages(tmp), ["generate"])
            self.assertEqual(fetch.call_count, 2)
            for name in ("seed-0", "gymnastics-p1"):
                files[name].unlink()
                fetch.reset_mock()
                self.assertEqual(self.stages(tmp), ["generate"])
                self.assertEqual(fetch.call_count, 1)
                self.assertEqual(Path(fetch.call_args.args[1]).stem, name)
            files["gymnastics-p1"].write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                self.stages(tmp)

    def test_unavailable_preset_uses_local_encoders(self):
        with tempfile.TemporaryDirectory() as tmp:
            for failure in (ConnectionError("offline"), RuntimeError("transfer failed")):
                with patch("huggingface_hub.hf_hub_download", side_effect=failure) as fetch:
                    self.assertEqual(self.stages(tmp), ["features", "generate"])
                    fetch.assert_called_once()

    def test_umt5_restores_precision_even_on_error(self):
        matmul = torch.backends.cuda.matmul
        tokens = SimpleNamespace(input_ids=None, attention_mask=None)

        def encoder(ids, mask):
            self.assertFalse(matmul.allow_bf16_reduced_precision_reduction)
            if fail:
                raise RuntimeError("encoder failed")
            return SimpleNamespace(last_hidden_state="encoded")

        previous = matmul.allow_bf16_reduced_precision_reduction
        for fail in (False, True):
            if fail:
                with self.assertRaisesRegex(RuntimeError, "encoder failed"):
                    encode_prompt(encoder, tokens)
            else:
                self.assertEqual(encode_prompt(encoder, tokens), "encoded")
            self.assertEqual(matmul.allow_bf16_reduced_precision_reduction, previous)


if __name__ == "__main__":
    unittest.main()
