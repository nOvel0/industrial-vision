#!/bin/sh
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
cd "$root"

mode=desktop
if [ "${1:-}" = --terminal ]; then
    mode=terminal
    shift
fi
parts=
if [ "${1:-}" = --parts ]; then
    parts=${2:?Choose fast, all or off}
    shift 2
fi
split=
if [ "${1:-}" = --split ]; then
    split=${2:?Choose off, first, second or both}
    shift 2
fi
middle=no
if [ "${1:-}" = --middle ]; then
    middle=yes
    shift
    if [ ! -d models/npu_middle ]; then
        echo "Сначала выполните sh deploy/lichee/install_middle.sh" >&2
        exit 1
    fi
fi
adaptive=no
if [ "${1:-}" = --adaptive-spill ]; then
    adaptive=yes
    shift
fi
model_dir=${1:-models/npu_board_v3}
source=${2:-}
max_frames=${3:-}
report=${4:-}
for role in detector ppe fire_smoke spill; do
    if [ ! -s "$model_dir/$role/model_int8.bm" ]; then
        echo "Не установлен граф $model_dir/$role/model_int8.bm" >&2
        exit 1
    fi
done

cameras=
if [ "$mode" = desktop ] || [ -z "$source" ]; then
    cameras=$(python3 src/capture/cameras.py)
fi
if [ -z "$source" ]; then
    set --
    for video in data/*; do
        [ -f "$video" ] || continue
        case "$video" in
            *.mp4|*.m4v|*.avi|*.mkv|*.mov|*.webm|*.mpg|*.ts|*.MP4|*.AVI|*.MKV|*.MOV)
                set -- "$@" "$video" ;;
        esac
    done
    # Keep existing video numbers. A numeric source is an OpenCV camera index.
    for index in $cameras; do
        set -- "$@" "$index"
    done
    if [ "$#" -eq 0 ]; then
        echo "Подключи камеру или скопируй видео в папку $root/data." >&2
        exit 1
    fi
    number=1
    for video do
        case "$video" in
            data/*) printf '%d. %s\n' "$number" "${video#data/}" ;;
            *) printf '%d. Открыть камеру %s (/dev/video%s)\n' "$number" "$video" "$video" ;;
        esac
        number=$((number + 1))
    done
    while [ -z "$source" ]; do
        printf 'Номер источника или q для выхода: '
        read -r choice || exit 0
        [ "$choice" != q ] || exit 0
        number=1
        for video do
            if [ "$choice" = "$number" ]; then
                source=$video
                break
            fi
            number=$((number + 1))
        done
    done
fi

export VISION_UID=$(id -u) VISION_GID=$(id -g) VHA_GID=$(stat -c %g /dev/vha0)
case "$source" in
    *[!0-9]*) [ "$mode" = desktop ] || cameras= ;;
    *)
        if [ ! -c "/dev/video$source" ]; then
            echo "Нет устройства /dev/video$source. Проверь подключение камеры." >&2
            exit 1
        fi
        if [ "$mode" = terminal ]; then
            cameras=$source
        else
            case " $cameras " in
                *" $source "*) ;;
                *) cameras="$cameras $source" ;;
            esac
        fi ;;
esac
auth_dir=$(mktemp -d)
trap 'rm -f "$auth_dir/cookie" "$auth_dir/camera.yml"; rmdir "$auth_dir"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
if [ -n "$cameras" ]; then
    # Desktop users can switch between cameras and videos in the same container.
    {
        printf 'services:\n  vision:\n    devices:\n'
        groups=$VHA_GID
        for index in $cameras; do
            device=/dev/video$index
            printf '      - "%s:%s"\n' "$device" "$device"
            gid=$(stat -c %g "$device")
            case " $groups " in
                *" $gid "*) ;;
                *) groups="$groups $gid" ;;
            esac
        done
        printf '    group_add:\n'
        for gid in $groups; do printf '      - "%s"\n' "$gid"; done
    } > "$auth_dir/camera.yml"
fi
mkdir -p logs runs events
run_vision() {
    set -- run --build --rm "$@"
    if [ -n "$cameras" ]; then set -- -f "$auth_dir/camera.yml" "$@"; fi
    docker compose -p vision-ilyushin \
        -f deploy/lichee/compose.yml -f deploy/lichee/compose.npu.yml \
        "$@"
}
set -- --npu-dir "$model_dir" --source "$source" --api-port 8010
[ "$middle" = no ] || set -- "$@" --middle
[ -z "$parts" ] || set -- "$@" --parts "$parts"
[ -z "$split" ] || set -- "$@" --split "$split"
[ "$adaptive" = no ] || set -- "$@" --adaptive-spill
[ -z "$report" ] || set -- "$@" --report "$report"
if [ -n "$max_frames" ]; then
    set -- "$@" --max-frames "$max_frames"
fi
if [ "$mode" = terminal ]; then
    run_vision vision "$@"
    exit
fi
if [ -z "${DISPLAY:-}" ] || ! command -v xauth >/dev/null; then
    echo "Открой терминал на рабочем столе платы. Нужны DISPLAY и xauth." >&2
    exit 1
fi

cookie_list=$(xauth nlist "$DISPLAY")
if [ -z "$cookie_list" ]; then
    echo "Не найден ключ доступа к дисплею $DISPLAY. Запусти команду в терминале рабочего стола." >&2
    exit 1
fi
# Local X11 authorization must also match the container's hostname.
touch "$auth_dir/cookie"
printf '%s\n' "$cookie_list" | sed 's/^..../ffff/' | xauth -f "$auth_dir/cookie" nmerge -

run_vision -e "DISPLAY=$DISPLAY" -e XAUTHORITY=/tmp/vision-xauth \
    -v /tmp/.X11-unix:/tmp/.X11-unix:ro -v "$auth_dir/cookie:/tmp/vision-xauth:ro" \
    vision --desktop "$@"
