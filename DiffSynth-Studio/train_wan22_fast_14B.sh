#!/usr/bin/env bash
set -euo pipefail
studio=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

torchrun --standalone --nproc_per_node=8 \
  "$studio/examples/wanvideo/wan22_fast_training/train.py" "$@"
