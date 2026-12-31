#!/usr/bin/env bash
set -euo pipefail
studio=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

# The trainer calls the PhyGDPO objective "dpo" internally.
if [[ ${1:-} == phygdpo ]]; then
    set -- dpo "${@:2}"
fi
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
exec python -u "$studio/examples/omnivcus/train.py" "$@"
