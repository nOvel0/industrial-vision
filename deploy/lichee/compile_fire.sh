#!/bin/sh
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
work=$(CDPATH= cd -- "${1:?Provide the export directory}" && pwd)
calibration=${2:-calib}
image=industrial-vision-hhb:3.2.3

test -s "$work/fire_smoke_hhb.onnx"
test -d "$work/$calibration"
test ! -e "$work/hhb_out"
test ! -e "$work/sdk"
docker build --platform linux/amd64 -t "$image" -f "$root/deploy/lichee/Dockerfile.hhb" "$root/deploy/lichee"
docker run --rm --platform linux/amd64 --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$work:/work" "$image" hhb -D \
  --model-file fire_smoke_hhb.onnx --data-scale-div 255 --pixel-format RGB \
  --board th1520 --input-name images --output-name 'box8;cls8;box16;cls16;box32;cls32' \
  --input-shape '1 3 640 640' --calibrate-dataset "$calibration" --calibrate-mode maxmin --quantization-scheme int8_asym \
  --without-preprocess -o hhb_out
docker run --rm --platform linux/amd64 --user "$(id -u):$(id -g)" \
  -v "$work:/work" "$image" cp -r /usr/local/lib/python3.10/site-packages/hhb/install_nn2/th1520 /work/sdk
test -s "$work/hhb_out/hhb.bm"
