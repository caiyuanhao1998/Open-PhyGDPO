"""Read a pinned member of a Hugging Face dataset archive without downloading the whole file."""
import time

import requests
from huggingface_hub import hf_hub_url
from huggingface_hub.utils import build_hf_headers


def byte_range(repo, name, start, count):
    url = hf_hub_url(repo[0], filename=name, revision=repo[1], repo_type="dataset")
    end = start + count - 1
    headers = {**build_hf_headers(), "Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
    for i in range(5):
        try:
            with requests.get(url, stream=True, headers=headers, timeout=(15, 120)) as res:
                res.raise_for_status()
                if res.status_code != 206 or not res.headers.get("Content-Range", "").startswith(
                    f"bytes {start}-{end}/"
                ):
                    raise IOError(f"Expected a byte range for {name} at offset {start}")
                payload = res.content
                if len(payload) != count:
                    raise IOError(f"Incomplete range from {name}")
                return payload
        except OSError:
            if i == 4:
                raise
            time.sleep(2**i)
