"""Match the six public I2V examples to the evaluation prompts and starting frames."""
from phygdpo_bench import CASES, PLAN as PLAN, SPACE as SPACE, frame_path, matches_frame

TEMPLATES = {preset["label"]: {**CASES[key], **preset} for key, preset in SPACE["scenes"].items()}


def starting_frame(scene):
    return frame_path(TEMPLATES[scene]["case_id"])


def matching_template(prompt, image):
    for name, row in TEMPLATES.items():
        if prompt == row["prompt"] and matches_frame(row["case_id"], image):
            return name
    return None
