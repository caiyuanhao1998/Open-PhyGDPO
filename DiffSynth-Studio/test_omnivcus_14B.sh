#!/usr/bin/env bash
set -euo pipefail
studio=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

case "${1:-}" in
    --base) set -- --weights base "${@:2}" ;;
    phygdpo|--phygdpo) set -- --weights phygdpo "${@:2}" ;;
esac

export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
exec python -u "$studio/examples/omnivcus/inference.py" "$@"
