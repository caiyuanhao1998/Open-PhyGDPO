"""CPU regression tests for Wan2.1 T2V checkpoint layout and exact resumption."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch
from accelerate import Accelerator
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from diffsynth.trainers.utils import (
    DiffusionTrainingModule,
    ModelLogger_Steps_Resume,
    launch_training_task_steps_resume,
)


class TinyAdapter(DiffusionTrainingModule):
    def __init__(self):
        super().__init__()
        self.pipe = nn.Module()
        base = nn.Sequential(nn.Linear(8, 8, bias=False)).requires_grad_(False)
        self.pipe.dit = self.add_lora_to_model_dpo(base, ["0"], lora_rank=2)

    def forward(self, sample):
        return (self.pipe.dit(sample) - torch.rand_like(sample)).square().mean()


def train(directory, steps, seed):
    torch.manual_seed(42)
    model = TinyAdapter()
    accelerator = Accelerator(cpu=True, step_scheduler_with_optimizer=False)
    optimizer = torch.optim.AdamW(model.trainable_modules(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.8)
    logger = ModelLogger_Steps_Resume(
        directory, remove_prefix_in_ckpt="pipe.dit.", save_every_steps=2, lora_base_sources=["test"]
    )
    # Change the shuffle and noise seeds on restart to exercise RNG and cursor recovery.
    torch.manual_seed(seed)
    launch_training_task_steps_resume(
        [torch.full((1, 8), float(i)) for i in range(3)],
        model, logger, optimizer, scheduler,
        total_training_steps=steps, accelerator=accelerator, show_progress=False,
    )
    return model.state_dict(), optimizer.state_dict(), scheduler.state_dict(), torch.rand(4)


class CheckpointResumeTests(unittest.TestCase):
    def test_interrupted_step_replays_from_latest_complete_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            expected = train(root / "control", 4, 7)
            output = root / "Wan2.1-T2V-1.3B/phygdpo"
            train(output, 4, 7)
            last = output / "step-0000004"
            (last / "state-step-0000004/optimizer.bin").unlink()
            actual = train(output, 4, 999)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertTrue((last / "step-0000004.safetensors").is_file())
            self.assertTrue((last / "state-step-0000004/optimizer.bin").is_file())
            self.assertFalse(list(output.glob("step-*.safetensors")))

    def test_resume_flat_run_and_continue_in_new_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            expected = train(root / "control", 4, 7)
            old = root / "Wan2.1-T2V-14B_PhyGDPO"
            train(old, 2, 7)
            step = old / "step-0000002"
            for item in step.iterdir():
                item.rename(old / item.name)
            step.rmdir()
            output = root / "Wan2.1-T2V-14B/phygdpo"
            actual = train(output, 4, 999)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertTrue((old / "step-0000002.safetensors").is_file())
            self.assertFalse((output / "step-0000002").exists())
            progress = output / "step-0000004/state-step-0000004/training_progress.json"
            self.assertEqual(json.loads(progress.read_text())["optimizer_steps"], 4)


if __name__ == "__main__":
    unittest.main()
