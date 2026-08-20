#!/usr/bin/env bash

BASH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${BASH_DIR}/.." && pwd)"
SCRIPT_DIR="${PROJECT_DIR}/scripts"

# 是否通过 conda run 固定使用 lerobot05 环境。
# 如果你已经手动 conda activate lerobot05，也可以改成 false。
USE_CONDA_RUN=true
CONDA_ENV="ftp"

# ============================================================
#  日常只改这里
# ============================================================

# 输入目录：包含 episode_* 文件夹的路径，可写多个（空格分隔）
INPUT_DIRS=(
    ##___香蕉__5#
    "/workspace/mnt/lingao/sl_tactile/0624_抓香蕉_SL01_200"
    "/workspace/mnt/lingao/sl_tactile/0704_抓香蕉_SL01_600"
    "/workspace/mnt/lingao/sl_tactile/0705_抓香蕉_SL01_600"
    "/workspace/mnt/lingao/sl_tactile/0706_抓香蕉_SL01_600"
    "/workspace/mnt/lingao/sl_tactile/0709_抓香蕉_SL01_600"
    ##___垃圾袋__4#
    "/workspace/mnt/lingao/sl_tactile/0629_抓垃圾袋_SL01_200"
    "/workspace/mnt/lingao/sl_tactile/0707_抓垃圾袋_SL01_600"
    "/workspace/mnt/lingao/sl_tactile/0708_抓垃圾袋_SL01_600"
    "/workspace/mnt/lingao/sl_tactile/0711_抓垃圾袋_SL01_600"
    ##___葡萄__5#
    "/workspace/mnt/lingao/sl_tactile/0604_抓葡萄_SL01_648"
    "/workspace/mnt/lingao/sl_tactile/0713_抓葡萄_SL01_596"
    "/workspace/mnt/lingao/sl_tactile/0716_抓葡萄_SL01_564"
    "/workspace/mnt/lingao/sl_tactile/0718_抓葡萄_SL01_563"
    "/workspace/mnt/lingao/sl_tactile/0719_抓葡萄_SL01_566"
    ##___圣女果__4#
    "/workspace/mnt/lingao/sl_tactile/0720_抓圣女果_SL01_584"
    "/workspace/mnt/lingao/sl_tactile/0722_抓圣女果_SL01_595"
    "/workspace/mnt/lingao/sl_tactile/0723_抓圣女果_SL01_569"
    "/workspace/mnt/lingao/sl_tactile/0725_抓圣女果_SL01_585"
    ##___旺旺仙贝__5#
    "/workspace/mnt/lingao/sl_tactile/0727_抓旺旺仙贝_SL01_572"
    "/workspace/mnt/lingao/sl_tactile/0729_抓旺旺仙贝_SL01_587"
    "/workspace/mnt/lingao/sl_tactile/0730_抓旺旺仙贝_SL01_389"
    "/workspace/mnt/lingao/sl_tactile/0801_抓旺旺仙贝_SL01_554"
    "/workspace/mnt/lingao/sl_tactile/0801_抓旺旺仙贝_SL01_588"
    ##___盼盼面包__4#
    "/workspace/mnt/lingao/sl_tactile/0728_抓盼盼面包_SL01_571"
    "/workspace/mnt/lingao/sl_tactile/0730_抓盼盼面包_SL01_582"
    "/workspace/mnt/lingao/sl_tactile/0731_抓盼盼面包_SL01_596"
    "/workspace/mnt/lingao/sl_tactile/0731_抓盼盼面包_SL01_596"
    ##___薯片__4#
    "/workspace/mnt/lingao/sl_tactile/0805_抓薯片躺着_SL01_479"
    "/workspace/mnt/lingao/sl_tactile/0806_抓薯片躺着_SL01_596"
    "/workspace/mnt/lingao/sl_tactile/0807_抓薯片躺着_SL01_585"
    "/workspace/mnt/lingao/sl_tactile/0807_抓薯片躺着_SL01_600"
    ##___一次性杯子__5#
    "/workspace/mnt/lingao/sl_tactile/0810_抓一次性杯子_SL01_596"
    "/workspace/mnt/lingao/sl_tactile/0810_抓一次性杯子_SL01_600"
    "/workspace/mnt/lingao/sl_tactile/0811_抓一次性杯子_SL01_595"
    "/workspace/mnt/lingao/sl_tactile/0811_抓一次性杯子_SL01_597"
    "/workspace/mnt/lingao/sl_tactile/0812_抓一次性杯子_SL01_100"
    ##___鸡蛋__5#
    "/workspace/mnt/lingao/sl_tactile/0812_抓鸡蛋_SL01_500"
    "/workspace/mnt/lingao/sl_tactile/0812_抓鸡蛋_SL01_600"
    "/workspace/mnt/lingao/sl_tactile/0813_抓鸡蛋_SL01_599"
    "/workspace/mnt/lingao/sl_tactile/0813_抓鸡蛋_SL01_600"
    "/workspace/mnt/lingao/sl_tactile/0814_抓鸡蛋_SL01_600"
)

# 输出目录：必须与 INPUT_DIRS 一一对应，避免多个输入写到同一个目录
OUTPUT_DIRS=(
    ##___香蕉__5#
    "/workspace/mnt/lingao/sl_tactile_lerobot/0624_banana"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0704_banana"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0705_banana"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0706_banana"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0709_banana"
    ##___垃圾袋__4#
    "/workspace/mnt/lingao/sl_tactile_lerobot/0629_garbage_bag"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0707_garbage_bag"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0708_garbage_bag"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0711_garbage_bag"
    ##___葡萄__5#
    "/workspace/mnt/lingao/sl_tactile_lerobot/0604_grape"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0713_grape"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0716_grape"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0718_grape"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0719_grape"
    ##___圣女果__4#
    "/workspace/mnt/lingao/sl_tactile_lerobot/0720_cherry_tomato"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0722_cherry_tomato"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0723_cherry_tomato"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0725_cherry_tomato"
    ##___旺旺仙贝__5#
    "/workspace/mnt/lingao/sl_tactile_lerobot/0727_senbei"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0729_senbei"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0730_senbei"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0801_senbei_1"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0801_senbei_2"
    ##___盼盼面包__4#
    "/workspace/mnt/lingao/sl_tactile_lerobot/0728_bag"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0730_bag"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0731_bag_1"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0731_bag_2"
    ##___薯片__4#
    "/workspace/mnt/lingao/sl_tactile_lerobot/0805_chips_tang"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0806_chips_tang"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0807_chips_tang_1"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0807_chips_tang_2"
    ##___一次性杯子__5#
    "/workspace/mnt/lingao/sl_tactile_lerobot/0810_disposable_cup_1"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0810_disposable_cup_2"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0811_disposable_cup_1"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0811_disposable_cup_2"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0812_disposable_cup"
    ##___鸡蛋__5#
    "/workspace/mnt/lingao/sl_tactile_lerobot/0812_egg_1"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0812_egg_2"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0813_egg_1"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0813_egg_2"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0814_egg"
)

# Prompt / 指令文本：与 INPUT_DIRS 一一对应，或只写一个（所有输入共用）
PROMPTS=(
    ##___香蕉__5#
    "pick up the banana and put it on the plate"
    "pick up the banana and put it on the plate"
    "pick up the banana and put it on the plate"
    "pick up the banana and put it on the plate"
    "pick up the banana and put it on the plate"
    ##___垃圾袋__4#
    "pick up the garbage bag and put it on the plate"
    "pick up the garbage bag and put it on the plate"
    "pick up the garbage bag and put it on the plate"
    "pick up the garbage bag and put it on the plate"
    ##___葡萄__5#
    "pick up the grape and put it on the plate"
    "pick up the grape and put it on the plate"
    "pick up the grape and put it on the plate"
    "pick up the grape and put it on the plate"
    "pick up the grape and put it on the plate"
    ##___圣女果__4#
    "pick up the cherry tomato and put it on the plate"
    "pick up the cherry tomato and put it on the plate"
    "pick up the cherry tomato and put it on the plate"
    "pick up the cherry tomato and put it on the plate"
    ##___旺旺仙贝__5#
    "pick up the senbei and put it on the plate"
    "pick up the senbei and put it on the plate"
    "pick up the senbei and put it on the plate"
    "pick up the senbei and put it on the plate"
    "pick up the senbei and put it on the plate"
    ##___盼盼面包__4#
    "pick up the panpan bag and put it on the plate"
    "pick up the panpan bag and put it on the plate"
    "pick up the panpan bag and put it on the plate"
    "pick up the panpan bag and put it on the plate"
    ##___薯片__4#
    "pick up the chips and put it on the plate"
    "pick up the chips and put it on the plate"
    "pick up the chips and put it on the plate"
    "pick up the chips and put it on the plate"
    ##___一次性杯子__5#
    "pick up the disposable cup and put it on the plate"
    "pick up the disposable cup and put it on the plate"
    "pick up the disposable cup and put it on the plate"
    "pick up the disposable cup and put it on the plate"
    "pick up the disposable cup and put it on the plate"
    ##___鸡蛋__5#
    "pick up the egg and put it on the plate"
    "pick up the egg and put it on the plate"
    "pick up the egg and put it on the plate"
    "pick up the egg and put it on the plate"
    "pick up the egg and put it on the plate"
)

# 数据集 repo-id（写入 meta/info.json），本地训练/读取一般不用关心。
# 写一个即可，多个输入会共用；也可以写成与 INPUT_DIRS 一一对应。
REPO_IDS=(
    "local/tactile_lerobot"
)

# ============================================================
#  高级选项（一般不用改）
# ============================================================

TASK="tactile_robot_episode"
ACTION_MODE="same"
ACTION_CHUNK_SIZE=3

ROBOT_FILE="robot.csv"
ROBOT_COLUMNS=(
    joint_1 joint_2 joint_3 joint_4 joint_5 joint_6
    gripper
)
TACTILE_FORCE_FILE="tactile_force.csv"
TACTILE_FORCE_COLUMNS=(
    sensor_right_fx sensor_right_fy sensor_right_fz
    sensor_left_fx sensor_left_fy sensor_left_fz
)

# 打包只读取 robot.csv 和原始 tactile_force.csv。

# 是否覆盖已有输出目录: true / false。
OVERWRITE=true
# 输出目录已经是完整 LeRobot 数据集时，跳过最终打包。
SKIP_COMPLETED_OUTPUTS=true
PRINT_SAMPLES=1

# 原始数据存在性检查：robot.csv、tactile_force.csv、视频是否存在。
STRICT_INTEGRITY=false

fail() {
    echo "ERROR: $*" >&2
    exit 1
}

require_one_or_same_count() {
    local name="$1"
    local count="$2"
    if (( count != 1 && count != ${#INPUT_DIRS[@]} )); then
        fail "${name} must contain 1 item or ${#INPUT_DIRS[@]} items, got ${count}"
    fi
}

prepared_data_newer_than_output() {
    local input_dir="$1"
    local robot_file="$2"
    local tactile_force_file="$3"
    local output_dir="$4"
    python - "${input_dir}" "${robot_file}" "${tactile_force_file}" "${output_dir}/meta/info.json" <<'PY'
import sys
from pathlib import Path

input_dir = Path(sys.argv[1])
robot_file = sys.argv[2]
tactile_force_file = sys.argv[3]
stamp = Path(sys.argv[4])
if not stamp.exists():
    raise SystemExit(0)
stamp_mtime = stamp.stat().st_mtime_ns
for episode_dir in input_dir.glob("episode_*"):
    for source_name in (robot_file, tactile_force_file):
        source_path = episode_dir / source_name
        if source_path.exists() and source_path.stat().st_mtime_ns > stamp_mtime:
            print(f"raw source is newer: {source_path}")
            raise SystemExit(0)
raise SystemExit(1)
PY
}

lerobot_output_complete() {
    local output_dir="$1"
    shift
    python - "${output_dir}" "$@" <<'PY'
import json
import sys
from pathlib import Path

out_dir = Path(sys.argv[1])
expected_robot_columns = sys.argv[2:]
info_path = out_dir / "meta" / "info.json"
required_paths = [
    info_path,
    out_dir / "meta" / "tasks.parquet",
    out_dir / "meta" / "stats.json",
    out_dir / "meta" / "episodes" / "chunk-000" / "file-000.parquet",
]
missing = [path for path in required_paths if not path.exists()]
if missing:
    print(f"incomplete: missing required files: {[path.as_posix() for path in missing]}")
    raise SystemExit(1)

try:
    with info_path.open("r", encoding="utf-8") as f:
        info = json.load(f)
except (OSError, json.JSONDecodeError) as exc:
    print(f"incomplete: cannot read {info_path}: {exc}")
    raise SystemExit(1)

if info.get("codebase_version") != "v3.0":
    print(f"incomplete: unexpected codebase_version={info.get('codebase_version')!r}")
    raise SystemExit(1)

total_episodes = int(info.get("total_episodes") or 0)
total_frames = int(info.get("total_frames") or 0)
if total_episodes <= 0 or total_frames <= 0:
    print(f"incomplete: invalid totals episodes={total_episodes}, frames={total_frames}")
    raise SystemExit(1)

features = info.get("features") or {}
state_feature = features.get("observation.state") or {}
state_names = state_feature.get("names") or []
state_columns = state_names[1] if len(state_names) > 1 and isinstance(state_names[1], list) else []
if state_columns != expected_robot_columns:
    print(
        "incomplete: state schema changed: "
        f"got {state_columns}, expected {expected_robot_columns}"
    )
    raise SystemExit(1)

video_keys = [key for key, feature in features.items() if feature.get("dtype") == "video"]
for episode_index in range(total_episodes):
    data_path = out_dir / "data" / "chunk-000" / f"file-{episode_index:03d}.parquet"
    if not data_path.exists():
        print(f"incomplete: missing data file: {data_path}")
        raise SystemExit(1)
    for video_key in video_keys:
        video_path = out_dir / "videos" / video_key / "chunk-000" / f"file-{episode_index:03d}.mp4"
        if not video_path.exists():
            print(f"incomplete: missing video file: {video_path}")
            raise SystemExit(1)

print(f"complete: {total_episodes} episodes, {total_frames} frames")
PY
}
