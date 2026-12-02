#!/usr/bin/env bash
set -euo pipefail
ltx=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

torchrun --standalone --nproc_per_node=8 "$ltx/train.py" "$@"
