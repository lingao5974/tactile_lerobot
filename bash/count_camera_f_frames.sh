#!/usr/bin/env bash
set -euo pipefail

BASH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${BASH_DIR}/.." && pwd)"
SCRIPT_DIR="${PROJECT_DIR}/scripts"

# 是否通过 conda run 固定使用 lerobot05 环境。
# 如果已经手动 conda activate lerobot05，可以改成 false。
USE_CONDA_RUN=true
CONDA_ENV="ftp"

# ============================================================
#  只需要修改这里：可填写一个或多个转换后的 LeRobot 数据目录
# ============================================================

DATASET_DIRS=(
    "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0624_banana"
    "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0704_banana"
    "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0705_banana"
    "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0706_banana"
    "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0709_banana"
    "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0629_garbage_bag"
    "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0707_garbage_bag"
    "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0708_garbage_bag"
    "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0711_garbage_bag"
    "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0604_grape"
    "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0713_grape"
    "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0716_grape"
    "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0718_grape"
    "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0719_grape"
    "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0720_cherry_tomato"
    "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0722_cherry_tomato"
    "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0723_cherry_tomato"
    "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0725_cherry_tomato"
    "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0727_senbei"
    "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0729_senbei"
    "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0801_senbei_1"
    "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0801_senbei_2"
    "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0728_bag"
    "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0730_bag"
    "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0731_bag_1"
    "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0731_bag_2"
    "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0803_chips"
    "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0804_chips_1"
    "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0804_chips_2"
    "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0805_chips_1"
    "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0805_chips_2"
    "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0806_chips"
    "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0805_chips_tang"
    "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0806_chips_tang"
    "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0807_chips_tang_1"
    "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0807_chips_tang_2"
)

# 是否打印每个 episode 的帧数: true / false
SHOW_EPISODES=true

# ============================================================
#  检查并执行
# ============================================================

fail() {
    echo "ERROR: $*" >&2
    exit 1
}

if (( ${#DATASET_DIRS[@]} == 0 )); then
    fail "DATASET_DIRS is empty"
fi

for dataset_dir in "${DATASET_DIRS[@]}"; do
    if [[ ! -d "${dataset_dir}" ]]; then
        fail "dataset directory does not exist: ${dataset_dir}"
    fi
done

CMD=(
    python
    "${SCRIPT_DIR}/count_lerobot_video_frames.py"
    "${DATASET_DIRS[@]}"
    --video-key "observation.images.camera_f"
)

if [[ "${SHOW_EPISODES}" == true ]]; then
    CMD+=(--show-episodes)
fi

if [[ "${USE_CONDA_RUN}" == true ]]; then
    CMD=(conda run -n "${CONDA_ENV}" "${CMD[@]}")
fi

printf "Running:"
printf " %q" "${CMD[@]}"
printf "\n"
exec "${CMD[@]}"
