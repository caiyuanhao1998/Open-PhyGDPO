"""Encode H.264 with the settings used for the Wan Step 8 evaluation."""

import os

import imageio_ffmpeg
import numpy as np


def write_wan_mp4(target, frames, width, height, fps, count):
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(f".{target.stem}.{os.getpid()}.partial.mp4")
    writer = imageio_ffmpeg.write_frames(
        str(temp),
        (width, height),
        fps=fps,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        macro_block_size=1,
        quality=None,
        output_params=["-movflags", "+faststart", "-crf", "17", "-threads", "2"],
    )
    try:
        written = 0
        try:
            writer.send(None)
            for written, frame in enumerate(frames, 1):
                writer.send(np.ascontiguousarray(frame))
        finally:
            writer.close()
        if written != count:
            raise ValueError(f"Expected {count} decoded frames, received {written}.")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
