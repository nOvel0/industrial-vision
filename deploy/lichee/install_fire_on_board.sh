#!/bin/sh
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
work=$(CDPATH= cd -- "${1:?Provide the directory containing hhb_out and sdk}" && pwd)
runtime="$root/models/npu/lib"
destination="$root/models/npu/fire_smoke"

test "$(uname -m)" = riscv64
test -c /dev/vha0
test -s "$work/hhb_out/hhb.bm"
command -v gcc >/dev/null
test -r /usr/lib/libshl.so
mkdir -p "$runtime" "$destination"
cp /usr/lib/libshl.so "$runtime/libshl_th1520.so.3"
for name in libimgdnn.so libnnasession.so libimgcustom.so libnnahelper.so libimgdnn_execute.so libPVRScopeServicesNNA.so; do
    cp "/usr/lib/riscv64-linux-gnu/$name" "$runtime/$name"
done

compile() {
    gcc -O2 "$@" "$work/hhb_out/model.c" "$work/hhb_out/io.c" \
       -I"$work/hhb_out" -I"$work/sdk/include" -I"$work/sdk/include/csinn" \
       -I"$work/sdk/include/shl_public" -I"$work/sdk/include/graph" \
       -L"$work/sdk/lib" -lshl_th1520 -lstdc++ -lm
}

compile -shared -fPIC -o "$destination/libnpu_model.so" "$root/deploy/lichee/npu_model.c"
compile -o "$work/npu_run" "$root/deploy/lichee/npu_run.c" "$root/deploy/lichee/npu_model.c"
scratch=$(mktemp -d "$work/run.XXXXXX")
(cd "$scratch" && LD_LIBRARY_PATH="$runtime" "$work/npu_run" "$work/hhb_out/hhb.bm" 20)
test -s "$scratch/shl.hhb.bm"
cp "$scratch/shl.hhb.bm" "$destination/fire_smoke_int8.bm"
printf '%s\n' "NPU model: $destination/fire_smoke_int8.bm"
