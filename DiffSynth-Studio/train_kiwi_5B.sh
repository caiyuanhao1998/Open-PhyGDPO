#!/usr/bin/env bash
set -euo pipefail
studio=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

# The trainer calls the PhyGDPO objective "dpo" internally.
if [[ ${1:-} == phygdpo ]]; then
    set -- dpo "${@:2}"
fi
python "$studio/examples/kiwi_edit/train.py" "$@"
