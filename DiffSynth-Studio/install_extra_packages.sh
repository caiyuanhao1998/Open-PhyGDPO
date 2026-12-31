#!/usr/bin/env bash
set -euo pipefail

studio=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python -m pip install \
  -e "$studio" \
  "gradio==6.17.3" \
  "xfuser==0.4.5" \
  "lightning==2.6.5" \
  "sentence-transformers==3.4.1"

# pip install vllm
# pip install -q -U google-genai
# pip install openai
