"""Fetch a pinned file or subtree of model weights from the PhyGDPO model repository."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import hf_hub_download

MODEL_REPO = "CaiYuanhao/PhyGDPO"
REVISION = "ed1cea7dbd108fa2cd071ba989c749a28e8aa9f0"
FILES = json.loads((Path(__file__).parent / "manifests/phygdpo_weights.json").read_text())


def download_weights(source, target):
    """Map an exact model path to its local name, including custom --base and --vace-dir."""
    selected = [name for name in FILES if name == source or name.startswith(source + "/")]
    if not selected:
        raise ValueError(f"Unknown PhyGDPO weight path: {source}")

    def fetch(name):
        dest = target / Path(name).relative_to(source)
        # Stage missing files on the same filesystem, without a second copy in the Hub cache.
        path = dest
        if not dest.is_file():
            staging = (target.parent if name == source else target) / ".downloads"
            path = Path(
                hf_hub_download(
                    MODEL_REPO, name, repo_type="model", revision=REVISION, local_dir=staging
                )
            )
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != FILES[name]:
                raise ValueError(f"SHA-256 mismatch for {path}")
        if path != dest:
            dest.parent.mkdir(parents=True, exist_ok=True)
            path.replace(dest)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, selected))
    print(f"Verified {len(selected)} file(s) in {target}")
