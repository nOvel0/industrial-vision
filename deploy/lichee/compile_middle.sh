#!/bin/sh
set -eu
work=$(CDPATH= cd -- "${1:-runs/lichee/npu_middle}" && pwd)
if [ "$#" -gt 0 ]; then shift; fi
if [ "$#" -eq 0 ]; then set -- detector ppe spill; fi
for role do
    case "$role" in
        detector|ppe|spill|ppe/11-16|ppe/17-21|spill/11-16|spill/17-21) ;;
        *) echo "Unknown model: $role" >&2; exit 1 ;;
    esac
    model="$work/$role"
    test -s "$model/model.onnx"
    if [ -s "$model/hhb_out/hhb.bm" ] && [ -s "$model/hhb_out/model.c" ]; then
        continue
    fi
    build=$(mktemp -d "$model/compile.XXXXXX")
    echo "HHB $role $build"
    inputs=$(python3 -c 'import json,sys; print(";".join(json.load(open(sys.argv[1]))["inputs"]))' "$model/model.json")
    shapes=$(python3 -c 'import json,sys; print(";".join(" ".join(map(str,s)) for s in json.load(open(sys.argv[1]))["input_shapes"]))' "$model/model.json")
    outputs=$(python3 -c 'import json,sys; print(";".join(json.load(open(sys.argv[1]))["outputs"]))' "$model/model.json")
    docker run --rm --network none --platform linux/amd64 --user "$(id -u):$(id -g)" -e HOME=/tmp \
        -v "$model:/work" industrial-vision-hhb:3.2.3 hhb -D --model-file model.onnx \
        --board th1520 --input-name "$inputs" --input-shape "$shapes" \
        --output-name "$outputs" --calibrate-dataset calib \
        --calibrate-mode maxmin --quantization-scheme int8_asym --without-preprocess \
        -o "${build##*/}/hhb_out" >"$build/hhb.log" 2>&1 || { tail -30 "$build/hhb.log"; exit 1; }
    test -s "$build/hhb_out/hhb.bm"
    test -s "$build/hhb_out/model.c"
    if ! grep -Fq 'CSINN_RM_NPU_GRAPH' "$build/hhb_out/model.c" ||
        grep -Fq 'CSINN_RM_CPU_BASE_HYBRID' "$build/hhb_out/model.c"; then
        echo "Expected a native NPU graph" >&2
        exit 1
    fi
    mv "$build/hhb_out" "$model/hhb_out"
done
