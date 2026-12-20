#!/bin/sh
# Fresh USB kit. Never overwrite another installation.
set -eu
cd "$(dirname "$0")"
if [ -e models/npu_board_v3 ]; then
    echo "База v3 уже существует. Для повторной проверки используйте sh deploy/lichee/install_middle.sh" >&2
    exit 1
fi
echo 'Сверяю файлы архива'
sha256sum --quiet -c SHA256SUMS
echo 'Устанавливаю четыре базовых графа'
sh deploy/lichee/install_models_on_board.sh npu_board_v3 npu_board_v3
echo 'Проверяю дополнительные графы'
sh deploy/lichee/install_middle.sh
