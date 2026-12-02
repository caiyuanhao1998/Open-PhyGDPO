#!/usr/bin/env bash
set -euo pipefail
ltx=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
upstream="$ltx/.upstream"
revision=c3a7efb18256cba2d76cc32f5b47811d7c9ad642

if [[ ! -d "$upstream/.git" ]]; then
  git init --quiet --initial-branch=main "$upstream"
  git -C "$upstream" remote add origin https://github.com/Lightricks/LTX-2.git
fi
if [[ "$(git -C "$upstream" rev-parse HEAD 2>/dev/null || true)" != "$revision" ]]; then
  git -C "$upstream" fetch --depth 1 origin "$revision"
  git -C "$upstream" checkout --detach "$revision"
fi

python -m pip install "$@" -r "$ltx/requirements.txt" \
  -e "$upstream/packages/ltx-core" \
  -e "$upstream/packages/ltx-pipelines" \
  -e "$upstream/packages/ltx-trainer"
