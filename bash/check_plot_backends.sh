#!/usr/bin/env bash
set -euo pipefail

BASH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${BASH_DIR}/.." && pwd)"
OUTPUT_DIR="${1:-${PROJECT_DIR}/assets/plot_backend_test}"

if [[ -n "${CONDA_ENV:-}" ]]; then
    CMD=(conda run -n "${CONDA_ENV}" python)
elif [[ -n "${PYTHON_BIN:-}" ]]; then
    CMD=("${PYTHON_BIN}")
else
    CMD=(python)
fi

printf "Testing plotting backends with:"
printf " %q" "${CMD[@]}"
printf "\nOutput directory: %s\n" "${OUTPUT_DIR}"

"${CMD[@]}" "${PROJECT_DIR}/scripts/check_plot_backends.py" --output "${OUTPUT_DIR}"
