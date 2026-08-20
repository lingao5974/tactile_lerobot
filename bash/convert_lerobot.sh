#!/usr/bin/env bash
set -euo pipefail

BASH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${BASH_DIR}/lerobot_config.sh"

if (( ${#INPUT_DIRS[@]} == 0 )); then
    fail "INPUT_DIRS is empty"
fi
if (( ${#OUTPUT_DIRS[@]} != ${#INPUT_DIRS[@]} )); then
    fail "OUTPUT_DIRS must contain exactly ${#INPUT_DIRS[@]} items, got ${#OUTPUT_DIRS[@]}"
fi
require_one_or_same_count "PROMPTS" "${#PROMPTS[@]}"
require_one_or_same_count "REPO_IDS" "${#REPO_IDS[@]}"

for input_dir in "${INPUT_DIRS[@]}"; do
    if [[ ! -d "${input_dir}" ]]; then
        fail "input directory does not exist: ${input_dir}"
    fi
done

PACKAGE_INPUT_DIRS=()
PACKAGE_OUTPUT_DIRS=()
PACKAGE_PROMPTS=()
PACKAGE_REPO_IDS=()

for input_index in "${!INPUT_DIRS[@]}"; do
    if [[ "${SKIP_COMPLETED_OUTPUTS}" == true ]]; then
        complete_reason=""
        if complete_reason="$(
            lerobot_output_complete \
                "${OUTPUT_DIRS[input_index]}" \
                "${ROBOT_COLUMNS[@]}" \
                "${TACTILE_FORCE_COLUMNS[@]}"
        )"; then
            newer_reason=""
            if newer_reason="$(
                prepared_data_newer_than_output \
                    "${INPUT_DIRS[input_index]}" \
                    "${ROBOT_FILE}" \
                    "${TACTILE_FORCE_FILE}" \
                    "${OUTPUT_DIRS[input_index]}"
            )"; then
                echo "will repackage ${OUTPUT_DIRS[input_index]}: ${newer_reason}"
            else
                echo "skip completed dataset ${OUTPUT_DIRS[input_index]}: ${complete_reason}"
                continue
            fi
        else
            echo "will package ${OUTPUT_DIRS[input_index]}: ${complete_reason}"
        fi
    fi

    PACKAGE_INPUT_DIRS+=("${INPUT_DIRS[input_index]}")
    PACKAGE_OUTPUT_DIRS+=("${OUTPUT_DIRS[input_index]}")
    if (( ${#PROMPTS[@]} == 1 )); then
        PACKAGE_PROMPTS+=("${PROMPTS[0]}")
    else
        PACKAGE_PROMPTS+=("${PROMPTS[input_index]}")
    fi
    if (( ${#REPO_IDS[@]} == 1 )); then
        PACKAGE_REPO_IDS+=("${REPO_IDS[0]}")
    else
        PACKAGE_REPO_IDS+=("${REPO_IDS[input_index]}")
    fi
done

if (( ${#PACKAGE_INPUT_DIRS[@]} == 0 )); then
    echo "all output datasets are complete; nothing to package."
    exit 0
fi

CMD=(
    python
    "${SCRIPT_DIR}/convert_to_lerobot.py"
    --input "${PACKAGE_INPUT_DIRS[@]}"
    --output "${PACKAGE_OUTPUT_DIRS[@]}"
    --prompt "${PACKAGE_PROMPTS[@]}"
    --repo-id "${PACKAGE_REPO_IDS[@]}"
    --task "${TASK}"
    --action-mode "${ACTION_MODE}"
    --action-chunk-size "${ACTION_CHUNK_SIZE}"
    --robot-file "${ROBOT_FILE}"
    --robot-columns "${ROBOT_COLUMNS[@]}"
    --tactile-force-file "${TACTILE_FORCE_FILE}"
    --tactile-force-columns "${TACTILE_FORCE_COLUMNS[@]}"
    --print-samples "${PRINT_SAMPLES}"
)

if [[ "${OVERWRITE}" == true ]]; then
    CMD+=(--overwrite)
fi
if [[ "${STRICT_INTEGRITY}" == true ]]; then
    CMD+=(--strict-integrity)
fi

if [[ "${USE_CONDA_RUN}" == true ]]; then
    CMD=(conda run -n "${CONDA_ENV}" "${CMD[@]}")
fi

printf "Running:"
printf " %q" "${CMD[@]}"
printf "\n"
"${CMD[@]}"
