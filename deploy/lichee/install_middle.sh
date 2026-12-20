#!/bin/sh
# Install only the new feature graphs. Keep every v3 file untouched.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
cd "$root"
base="$root/models/npu_board_v3"
sdk="$root/npu_board_v3/sdk"
runtime="$root/models/npu/lib"
kind=middle
graphs="detector spill ppe"
case "${1:-}" in
    --v7)
        kind=v7
        graphs=$(cat "$root/npu_v7/graphs.txt")
        ;;
    --parts)
        kind=parts
        graphs=$(cat "$root/npu_parts/graphs.txt")
        ;;
    --split) kind=split; graphs="ppe/11-16 ppe/17-21 spill/11-16 spill/17-21" ;;
    "") ;;
    *) echo "Usage: $0 [--split|--parts|--v7]" >&2; exit 1 ;;
esac
work="$root/npu_$kind"
timeout_sec=${NPU_PROBE_TIMEOUT:-180s}
test "$(uname -m)" = riscv64 && test -c /dev/vha0 && test -r /dev/vha0 && test -w /dev/vha0 || {
    echo 'Нужна Lichee Pi 4A с доступом к /dev/vha0' >&2
    exit 1
}
command -v gcc >/dev/null
command -v timeout >/dev/null
test -s "$sdk/lib/libshl_th1520.so" && test -s "$base/libvision_shl_page_alloc.so" &&
    test -s "$runtime/libshl_th1520.so.3" || {
    echo 'Нужны распакованный npu_board_v3/sdk и уже установленный комплект v3.' >&2
    exit 1
}
(cd "$work" && sha256sum -c SHA256SUMS --quiet)
python3 - "$work" $graphs <<'PY'
import json
import sys
from pathlib import Path
for graph in sys.argv[2:]:
    role, _, section = graph.partition('/')
    old = json.loads((Path('models/npu_board_v3') / role / 'model.json').read_text())
    new = json.loads((Path(sys.argv[1]) / graph / 'model.json').read_text())
    if section and new.get('backend') != section:
        raise SystemExit(f'{graph}: неверный участок')
    if old['backend'] != 'backbone' or old['tail_start'] != 10 or old['sha256'] != new['sha256']:
        raise SystemExit(f'{role}: требуется совместимый backbone v3')
PY
stage=$(mktemp -d "$root/models/$kind.XXXXXX")
echo "Журналы и графы в $stage"
mkdir "$stage/checks"
install_graph() (
    role=$1
    case "$role" in
        */11-16) flag=-DSPLIT_FIRST ;;
        */17-21) flag=-DSPLIT_SECOND ;;
        */*) flag=-DIV_PART ;;
        *) flag=-DFULL_MIDDLE ;;
    esac
    echo "Проверяю $role"
    src="$work/$role"
    hhb="$src/hhb_out"
    target="$stage/checks/$role"
    mkdir -p "$target" "$(dirname "$stage/$role")" || exit 1
    compile() {
        gcc -O2 "$flag" "$@" "$root/deploy/lichee/middle.c" "$hhb/model.c" "$hhb/io.c" \
            -I"$hhb" -I"$sdk/include" -I"$sdk/include/csinn" -I"$sdk/include/graph" \
            -I"$sdk/include/shl_public" -L"$sdk/lib" -lshl_th1520 -lstdc++ -lm
    }
    compile -shared -fPIC -Wl,-Bsymbolic-functions -o "$target/libmiddle.so" || exit 1
    compile -DMIDDLE_PROBE -o "$target/probe" || exit 1
    probe() {
        log="$target/$1.log"
        echo "Лимит $timeout_sec, журнал $log"
        (cd "$target" && LD_LIBRARY_PATH="$runtime" LD_PRELOAD="$base/libvision_shl_page_alloc.so" \
            timeout --kill-after=5s "$timeout_sec" ./probe "$2" "$src/probe.bin") >"$log" 2>&1 || {
            status=$?
            grep -im 6 -E 'error|fatal|invalid|fail(ed|ure)|unsupported' "$log" >&2 || true
            tail -8 "$log" >&2
            echo "$role: проверка не пройдена, код $status. Рабочие графы v3 сохранены." >&2
            exit "$status"
        }
        if grep -im 2 -E 'FATAL:|ERROR:|Could not create network object' "$log" >&2; then
            echo "$role: драйвер отклонил граф." >&2
            exit 1
        fi
        grep 'Middle: output' "$log" || exit 1
        grep 'Middle: SHL' "$log" || exit 1
    }
    probe compile "$hhb/hhb.bm"
    test -s "$target/shl.hhb.bm" || exit 1
    mv "$target/shl.hhb.bm" "$target/model_int8.bm" || exit 1
    probe reload model_int8.bm
    cp "$src/model.json" "$target/model.json" || exit 1
    mv "$target" "$stage/$role" || exit 1
)
ready=
fallback=
# Only successfully reloaded graphs are visible to the application.
for role in $graphs; do
    if install_graph "$role"; then
        ready="$ready $role"
    else
        fallback="$fallback $role"
        echo "$role остаётся на CPU. Журналы в $stage/checks/$role" >&2
    fi
done
if [ -z "$ready" ]; then
    echo 'Ни один дополнительный граф не прошёл проверку. Предыдущая установка сохранена.' >&2
    exit 1
fi
# Relative link also resolves in the read-only Docker models mount.
ln -s "${stage##*/}" "$stage/current"
mv -Tf "$stage/current" "$root/models/npu_$kind"
if [ "$kind" = v7 ]; then
    echo "NPU:$ready"
    echo "CPU:$fallback"
    echo 'python3 scripts/compare_lichee.py --baseline fast --parts fast,v7,pool data/ppe3.mp4 45'
    exit 0
fi
if [ "$kind" = parts ]; then
    echo "NPU:$ready"
    if [ -n "$fallback" ]; then echo "CPU:$fallback"; fi
    echo 'Для сравнения выполните python3 scripts/compare_lichee.py --parts fast data/spill2.mp4 75'
    exit 0
fi
if [ "$kind" = split ]; then
    echo "NPU:$ready"
    if [ -n "$fallback" ]; then echo "CPU:$fallback"; fi
    echo 'Для сравнения выполните python3 scripts/compare_lichee.py --split both data/ppe3.mp4 45'
    exit 0
fi
echo "NPU 11–21:$ready"
if [ -n "$fallback" ]; then echo "Остались на v3:$fallback"; fi
echo 'Готово. Для сравнения выполните python3 scripts/compare_lichee.py --middle data/ppe3.mp4 45'
