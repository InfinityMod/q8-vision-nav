#!/usr/bin/env bash
# Fetches Memor (FAIR Noncommercial Research License) for localization/memor_worker.py, with its own Python environment.
# Run it first, then get the 33 GB of weights by hand (ask for access at https://huggingface.co/facebook/memor):
#   hf download facebook/memor config.json model.safetensors --local-dir localization/third_party/memor/weights
set -euo pipefail

TARGET="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/third_party/memor"
COMMIT=48ce18ee97c96221959aabed68606dbe81d00c8e
if [[ -e "$TARGET" ]]; then
  echo "Refusing to overwrite existing path: $TARGET" >&2
  exit 1
fi
mkdir -p "$TARGET"
curl -fL "https://github.com/facebookresearch/memor/archive/$COMMIT.tar.gz" |
  tar -xz -C "$TARGET" --strip-components 1 "memor-$COMMIT/"{LICENSE,README.md,pyproject.toml,memor}
uv venv --python 3.12 "$TARGET/env"
uv pip install --python "$TARGET/env/bin/python" torch==2.16.0 "$TARGET" scipy opencv-python-headless pyyaml
