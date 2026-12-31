"""Export standalone RGB videos and compute evaluation metrics."""
import shutil
import subprocess
from statistics import mean, median

import cv2
import numpy as np

from assets import save
from controls import BASE_HASHES
from dataset import reference


def diagnostics(frames):
    y = np.stack([cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in frames])
    sharp = median([float(cv2.Laplacian(f, cv2.CV_32F).var()) for f in y[::8]])
    x = np.stack([cv2.resize(f, (416, 240), interpolation=cv2.INTER_AREA) for f in y]).astype("f")
    return dict(
        sharp=sharp,
        contrast=float(x.std(axis=(1, 2)).mean()),
        motion=float(np.abs(np.diff(x, axis=0)).mean()),
        flicker=float(np.abs(np.diff(x, n=2, axis=0)).mean()),
    )


class Similarity:
    def __init__(self, root):
        import torch
        from transformers import Dinov2Model

        self.torch = torch
        self.device = torch.device(
            "cuda:3" if torch.cuda.is_available() and torch.cuda.device_count() >= 4 else "cpu"
        )
        self.model = Dinov2Model.from_pretrained(root, local_files_only=True).eval().to(self.device)
        self.mu = torch.tensor([0.485, 0.456, 0.406], device=self.device).reshape(1, 3, 1, 1)
        self.sigma = torch.tensor([0.229, 0.224, 0.225], device=self.device).reshape(1, 3, 1, 1)

    def __call__(self, batch):
        torch = self.torch
        # Compare full-frame content. Do not crop the subject by running a detector or evaluate the training set.
        with torch.no_grad():
            x = np.stack(
                [cv2.resize(np.asarray(f), (224, 224), interpolation=cv2.INTER_AREA) for f in batch]
            )
            x = torch.from_numpy(x).permute(0, 3, 1, 2).to(self.device, dtype=torch.float32) / 255.0
            vec = (
                self.model(pixel_values=(x - self.mu) / self.sigma).last_hidden_state[:, 0].float()
            )
            return torch.nn.functional.normalize(vec, dim=-1).cpu().numpy()


class FaceMatch:
    def __init__(self, root):
        self.detector = cv2.FaceDetectorYN.create(
            str(root / "detector.onnx"), "", (320, 320), 0.70, 0.32, 80
        )
        self.recognizer = cv2.FaceRecognizerSF.create(str(root / "sface.onnx"), "")

    def faces(self, x, limit=5):
        h, w = x.shape[:2]
        scale = min(1.0, 512 / max(h, w))
        im = cv2.resize(x, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_LINEAR)
        im = cv2.copyMakeBorder(im, 16, 16, 16, 16, cv2.BORDER_REPLICATE)
        self.detector.setInputSize((im.shape[1], im.shape[0]))
        all_faces = self.detector.detect(im)[1]
        if all_faces is None:
            return []
        vecs = []
        for f in sorted(all_faces, key=lambda t: -t[2] * t[3] * t[-1])[:limit]:
            if f[2] < 15 or f[3] < 21:
                continue
            f = f.copy()
            f[0:2] -= 16
            f[4:14] -= 16
            f[:14] /= scale
            if not (0 <= f[0] + f[2] / 2 < w and 0 <= f[1] + f[3] / 2 < h):
                continue
            z = self.recognizer.feature(self.recognizer.alignCrop(x, f)).reshape(-1).copy()
            vecs.append(z / (np.linalg.norm(z) + 1e-9))
        return vecs

    def ref_faces(self, r):
        bgr = cv2.imread(r["ref"])
        h, w = bgr.shape[:2]
        m = min(1.0, 1024 / max(h, w))
        if m < 1:
            bgr = cv2.resize(bgr, (round(w * m), round(h * m)), interpolation=cv2.INTER_AREA)
        return self.faces(bgr, 8)

    def sface(self, rgb, ref):
        if not ref:
            return dict(sface=None, detected=None)
        vectors = [self.faces(cv2.cvtColor(f, cv2.COLOR_RGB2BGR)) for f in rgb[::8]]
        scores = [float(max((v @ u for u in ref for v in fs), default=0)) for fs in vectors]
        assert len(scores) == 7
        return dict(sface=mean(scores), detected=sum(bool(v) for v in vectors))


def check_tools(args):
    if not shutil.which("ffmpeg"):
        raise FileNotFoundError("Install FFmpeg with libx264 for MP4 export")
    if args.face_dir and not all(
        (args.face_dir / s).is_file() for s in ("detector.onnx", "sface.onnx")
    ):
        raise FileNotFoundError("Expected detector.onnx and sface.onnx in --face-dir")
    if args.dino_dir and not (args.dino_dir / "config.json").is_file():
        raise FileNotFoundError("Expected a DINOv2-small snapshot in --dino-dir")


def movie(path, rgb):
    """Write a single generated clip at its native resolution."""
    height, width = rgb.shape[1:3]
    temp = path.with_suffix(".part.mp4")
    command = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-framerate",
        "16",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "veryfast",
        "-crf",
        "15",
        "-g",
        "16",
        "-movflags",
        "+faststart",
        str(temp),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        with proc.stdin as out:
            for frame in rgb:
                out.write(frame.tobytes())
        if proc.wait():
            raise RuntimeError(f"Could not encode {path}")
    temp.replace(path)


def save_videos(rows, videos, root, name):
    root.mkdir(parents=True, exist_ok=True)
    for row in rows:
        path = root / f"{row['case']}_{name}.mp4"
        movie(path, np.load(videos[row["id"]], mmap_mode="r", allow_pickle=False))
        print("Saved", path, flush=True)


def summarize(rows):
    summary = {"n": len(rows)}
    for name in ("sharp", "contrast", "motion", "flicker"):
        vals = [x["policy"][name] / x["base"][name] for x in rows if x["base"][name] > 0]
        summary[name] = median(vals) if vals else None
    summary["mae"] = mean(r["mae"] for r in rows)
    for metric in ("similarity", "sface"):
        group = [r for r in rows if r["base"].get(metric) is not None]
        if group:
            summary[metric] = {
                key: mean(r[key][metric] for r in group) for key in ("base", "policy")
            }
            summary[metric]["n"] = len(group)
    return summary


def evaluation_complete(root, rows):
    return (root / "metrics.json").is_file() and all(
        (root / f"{row['case']}_phygdpo.mp4").is_file() for row in rows
    )


def write_metrics(args, rows, path, *, base=None, policy=None, state=None):
    """Paired metrics apply only when training evaluates both sets of RGB frames."""
    sources = {k: v for k, v in (("base", base), ("policy", policy)) if v is not None}
    dino = Similarity(args.dino_dir) if args.dino_dir else None
    faces = FaceMatch(args.face_dir) if args.face_dir else None
    records = []
    for row in rows:
        key = row["id"]
        record = dict(case=row["case"], id=key, kind=row["kind"])
        clips = {k: np.load(v[key], mmap_mode="r", allow_pickle=False) for k, v in sources.items()}
        for name, clip in clips.items():
            record[name] = diagnostics(clip)
        if len(clips) == 2:
            pairs = zip(clips["base"], clips["policy"], strict=True)
            record["mae"] = mean(float(cv2.absdiff(x, y).mean()) for x, y in pairs)
        if dino:
            v = dino([reference(row), *(frame for clip in clips.values() for frame in clip[::8])])
            offset = 1
            for name, clip in clips.items():
                end = offset + len(clip[::8])
                record[name]["similarity"] = float((v[offset:end] @ v[0]).mean())
                offset = end
        if faces:
            refs = faces.ref_faces(row)
            for name, clip in clips.items():
                record[name].update(faces.sface(clip, refs))
        records.append(record)
    summary = {}
    if len(sources) == 2:
        for kind in ("all", "depth", "mask"):
            group = [r for r in records if kind == "all" or r["kind"] == kind]
            if group:
                summary[kind] = summarize(group)
    data = dict(summary=summary, cases=records)
    if base is not None:
        data["baseline"] = BASE_HASHES
    if state is not None:
        data.update(step=state["step"], weights=state["weights"])
    save(path, data)
    print("Metrics", path, summary, flush=True)
