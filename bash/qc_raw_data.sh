#!/usr/bin/env bash
set -euo pipefail

BASH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${BASH_DIR}/.." && pwd)"

DATA_DIR="/home/iflytek/work/tactile_lerobot/data"
HOST="127.0.0.1"
PORT="7800"
OPEN_BROWSER=true

CMD=(
    python
    "${PROJECT_DIR}/scripts/view_raw_data.py"
    --data "${DATA_DIR}"
    --host "${HOST}"
    --port "${PORT}"
)

if [[ "${OPEN_BROWSER}" == true ]]; then
    CMD+=(--open-browser)
fi

printf "Running:"
printf " %q" "${CMD[@]}"
printf "\n"
exec "${CMD[@]}"
