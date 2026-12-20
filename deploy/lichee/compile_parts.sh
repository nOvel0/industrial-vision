#!/bin/sh
set -eu
work=$(cd "$1" && pwd)
docker run --rm --network none --platform linux/amd64 --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$work:/work" industrial-vision-hhb:3.2.3 hhb -D --model-file model.onnx \
    --board th1520 --input-name "$2" --input-shape "$3" --output-name "$4" \
    --calibrate-dataset calib --calibrate-mode maxmin --quantization-scheme int8_asym \
    --without-preprocess -o hhb_out
