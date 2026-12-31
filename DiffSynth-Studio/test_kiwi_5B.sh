#!/usr/bin/env bash
set -euo pipefail
studio=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

case "${1:-}" in
    --base)
        # Preserve --base PATH for callers supplying a custom Kiwi model.
        if [[ $# == 1 || ${2:-} == -* ]]; then
            set -- --weights base "${@:2}"
        fi
        ;;
    phygdpo|--phygdpo) set -- --weights phygdpo "${@:2}" ;;
esac

python "$studio/examples/kiwi_edit/inference.py" "$@"
