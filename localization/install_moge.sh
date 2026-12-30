#!/usr/bin/env bash
# Fetches MoGe-2 for perception/q8_depth.py (code MIT, weights CC BY-NC-SA 4.0: not for commercial use).
# Leaves the Python environment unchanged.
set -euo pipefail

TARGET="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/third_party/moge"
MOGE=7ff472ddecc2f05fa2efc5396337b3e0de5f7247
UTILS3D=62f09d58509485564e24d5d9f6aac9ee9ebc0c37
if [[ -e "$TARGET" ]]; then
  echo "Refusing to overwrite existing path: $TARGET" >&2
  exit 1
fi
mkdir -p "$TARGET"
curl -fL "https://github.com/microsoft/MoGe/archive/$MOGE.tar.gz" |
  tar -xz -C "$TARGET" --strip-components 1 "MoGe-$MOGE/LICENSE" "MoGe-$MOGE/moge/"{__init__.py,model,utils}
curl -fL "https://github.com/EasternJournalist/utils3d-moge/archive/$UTILS3D.tar.gz" |
  tar -xz -C "$TARGET" --strip-components 1 "utils3d-moge-$UTILS3D/utils3d_moge"
curl -fL -o "$TARGET/model.pt" https://huggingface.co/microsoft/moge-2-vitb-normal/resolve/main/model.pt
echo "16b8110e86d5dc5a849db120ca96ef3a223fd30b0c9146d1d81db504073da5f6  $TARGET/model.pt" | shasum -a 256 -c -
