#!/usr/bin/env bash
set -euo pipefail
studio=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

# The trainer calls the PhyGDPO objective "dpo" internally.
if [[ ${1:-} == phygdpo ]]; then
    set -- dpo "${@:2}"
fi

torchrun --standalone --nproc_per_node=8 \
  "$studio/examples/wanvideo/wan22_fast_training/train.py" "$@"
