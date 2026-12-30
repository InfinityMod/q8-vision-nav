#!/usr/bin/env bash
# Fetches XFeat (Apache 2.0) for localization/room_map.py. Leaves the Python environment unchanged.
set -euo pipefail

TARGET="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/third_party/xfeat"
COMMIT=e92685f57f8318b18725c5c8c0bd28c7fe188d9a
if [[ -e "$TARGET" ]]; then
  echo "Refusing to overwrite existing path: $TARGET" >&2
  exit 1
fi
mkdir -p "$TARGET"
curl -fL "https://github.com/verlab/accelerated_features/archive/$COMMIT.tar.gz" |
  tar -xz -C "$TARGET" --strip-components 1 \
    "accelerated_features-$COMMIT/"{LICENSE,weights/xfeat.pt} \
    "accelerated_features-$COMMIT/modules/"{__init__,interpolator,model,xfeat}.py
echo "0f5187fd7bedd26c7fe6acc9685444493a165a35ecc087b33c2db3627f3ea10b  $TARGET/weights/xfeat.pt" | shasum -a 256 -c -
