#!/bin/sh
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
work=$(CDPATH= cd -- "${1:-npu_build}" && pwd)
destination="$root/models/${2:-npu}"
runtime="$root/models/npu/lib"
probe_timeout=${NPU_PROBE_TIMEOUT:-180s}
fallback=
if [ "$#" -ge 3 ]; then
    fallback=$(CDPATH= cd -- "$3" && pwd)
fi

test "$(uname -m)" = riscv64 || { echo "Run this script on Lichee Pi 4A (riscv64)." >&2; exit 1; }
test -c /dev/vha0 && test -r /dev/vha0 && test -w /dev/vha0 || {
    echo "The current user needs read/write access to /dev/vha0." >&2; exit 1;
}
command -v gcc >/dev/null
test -r /usr/lib/libshl.so
test -r "$work/sdk/lib/libshl_th1520.so"
[ -z "$fallback" ] || test -r "$fallback/sdk/lib/libshl_th1520.so"

mkdir -p "$runtime" "$destination"
cp /usr/lib/libshl.so "$runtime/libshl_th1520.so.3"
for name in libimgdnn.so libnnasession.so libimgcustom.so libnnahelper.so libimgdnn_execute.so libPVRScopeServicesNNA.so; do
    cp "/usr/lib/riscv64-linux-gnu/$name" "$runtime/$name"
done

allocator="$destination/libvision_shl_page_alloc.so"
gcc -O2 -Wall -Wextra -shared -fPIC -o "$allocator" "$root/deploy/lichee/shl_page_alloc.c"

install_role() (
    model_root=$1
    role=$2
    model="$model_root/$role"
    test -s "$model/hhb_out/hhb.bm" && test -s "$model/model.json" || exit 1
    target="$destination/$role"
    mkdir -p "$target" || exit 1
    build=$(mktemp -d "$target/build.XXXXXX") || exit 1
    compile() {
        gcc -O2 "$@" "$root/deploy/lichee/npu_model.c" "$model/hhb_out/model.c" "$model/hhb_out/io.c" \
           -I"$model/hhb_out" -I"$model_root/sdk/include" -I"$model_root/sdk/include/csinn" \
           -I"$model_root/sdk/include/shl_public" -I"$model_root/sdk/include/graph" \
           -L"$model_root/sdk/lib" -lshl_th1520 -lstdc++ -lm
    }
    compile -shared -fPIC -Wl,-Bsymbolic-functions -o "$build/libnpu_model.so" || exit 1
    compile -o "$build/npu_run" "$root/deploy/lichee/npu_run.c" || exit 1
    printf 'Проверка графа %s из %s\n' "$role" "${model_root##*/}"

    probe() {
        logfile="$build/$2.log"
        printf 'Лимит %s на этап. Журнал %s\n' "$probe_timeout" "$logfile"
        (cd "$build" && LD_LIBRARY_PATH="$runtime" LD_PRELOAD="$allocator" \
            timeout --kill-after=5s "$probe_timeout" ./npu_run "$1" 3) >"$logfile" 2>&1 || {
            status=$?
            grep 'SHL:' "$logfile" >&2 || true
            tail -8 "$logfile" >&2
            printf 'Граф %s не прошёл проверку, код %s\n' "$role" "$status" >&2
            exit "$status"
        }
        if grep -m 2 -E '(^|[[:space:]])FATAL:' "$logfile" >&2; then
            printf 'Граф %s отклонён из-за ошибки драйвера.\n' "$role" >&2
            exit 1
        fi
        grep 'SHL TH1520:' "$logfile" || exit 1
    }

    if grep -Fq 'CSINN_RM_CPU_BASE_HYBRID' "$model/hhb_out/model.c"; then
        # A RUN_ONLY hybrid graph is built by its C entry point from the HHB weights.
        cp "$model/hhb_out/hhb.bm" "$build/model_int8.bm" || exit 1
        probe model_int8.bm probe || exit 1
    else
        probe "$model/hhb_out/hhb.bm" compile || exit 1
        test -s "$build/shl.hhb.bm" || exit 1
        mv "$build/shl.hhb.bm" "$build/model_int8.bm" || exit 1
        probe model_int8.bm probe || exit 1
    fi
    cp "$model/model.json" "$build/model.json" &&
        mv "$build/libnpu_model.so" "$target/libnpu_model.so" &&
        mv "$build/model_int8.bm" "$target/model_int8.bm" &&
        mv "$build/model.json" "$target/model.json" || exit 1
    printf '%s\n' "Граф готов: $target/model_int8.bm"
)

failed=0
for role in detector ppe fire_smoke spill; do
    if install_role "$work" "$role"; then
        continue
    fi
    if [ -n "$fallback" ] && [ "$role" != fire_smoke ]; then
        printf 'Запасной граф для %s\n' "$role" >&2
        if install_role "$fallback" "$role"; then
            continue
        fi
    fi
    failed=1
done
exit "$failed"
