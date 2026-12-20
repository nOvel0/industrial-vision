#!/bin/sh
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
work=$(CDPATH= cd -- "${1:?Provide the directory prepared by prepare_lichee_models}" && pwd)
shift
if [ "$#" -eq 0 ]; then
    set -- detector ppe fire_smoke spill
fi
image=industrial-vision-hhb:3.2.3
if ! docker image inspect "$image" >/dev/null 2>&1; then
    docker build --platform linux/amd64 -t "$image" -f "$root/deploy/lichee/Dockerfile.hhb" "$root/deploy/lichee"
fi
for role do
    case "$role" in detector|ppe|fire_smoke|spill) ;; *) echo "Unknown model: $role" >&2; exit 1 ;; esac
    model="$work/$role"
    test -s "$model/model.onnx"
    test -d "$model/calib"
    if [ -s "$model/hhb_out/hhb.bm" ] && [ -s "$model/hhb_out/model.c" ]; then
        printf '%s\n' "Already compiled: $role"
        continue
    fi
    outputs=$(python3 -c 'import json, sys; print(";".join(json.load(open(sys.argv[1]))["outputs"]))' "$model/model.json")
    backend=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["backend"])' "$model/model.json")
    hybrid=
    if [ "$backend" = hybrid ]; then
        hybrid=--hybrid-computing
    fi
    # Keep a failed attempt and its log separate from the final output.
    build=$(mktemp -d "$model/compile.XXXXXX")
    printf '%s\n' "Compiling $role, see $build/hhb.log"
    if ! docker run --rm --platform linux/amd64 --user "$(id -u):$(id -g)" -e HOME=/tmp \
      -v "$model:/work" "$image" hhb -D --model-file model.onnx \
      --data-scale-div 255 --pixel-format RGB --board th1520 ${hybrid:+"$hybrid"} --input-name images \
      --output-name "$outputs" --input-shape '1 3 640 640' --calibrate-dataset calib \
      --calibrate-mode maxmin --quantization-scheme int8_asym --without-preprocess \
      -o "${build##*/}/hhb_out" >"$build/hhb.log" 2>&1; then
        tail -40 "$build/hhb.log" >&2
        exit 1
    fi
    test -s "$build/hhb_out/hhb.bm"
    test -s "$build/hhb_out/model.c"
    mv "$build/hhb_out" "$model/hhb_out"
done
if [ ! -s "$work/sdk/lib/libshl_th1520.so" ]; then
    docker run --rm --platform linux/amd64 --user "$(id -u):$(id -g)" \
      -v "$work:/work" "$image" cp -r /usr/local/lib/python3.10/site-packages/hhb/install_nn2/th1520 /work/sdk
fi
