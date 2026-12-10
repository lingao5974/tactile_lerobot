#!/usr/bin/env python3
"""Convert tactile robot episodes into a LeRobot-style dataset.

The converter samples one 30 Hz camera frame and packs the matching three
90 Hz robot/tactile rows into each dataset row. Contact labels are read from
robot_change.csv; original and enhanced deformation videos are both retained.
"""

from __future__ import annotations

import csv
import json
import math
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

DEFAULT_ROBOT_COLUMNS = [
    "joint_1",
    "joint_2",
    "joint_3",
    "joint_4",
    "joint_5",
    "joint_6",
    "gripper",
    "left_contact",
    "right_contact",
]

CONTACT_COLUMNS = ["left_contact", "right_contact"]

TACTILE_FORCE_COLUMNS = [
    "sensor_right_fx",
    "sensor_right_fy",
    "sensor_right_fz",
    "sensor_left_fx",
    "sensor_left_fy",
    "sensor_left_fz",
]

CAMERAS = ["camera_f", "camera_l"]
TACTILE_SENSORS = ["sensor_left", "sensor_right"]
TACTILE_STREAMS = ["defm", "defm_change", "depth", "raw", "shear"]
DATASET_FPS = 30
WINDOW_SIZE = 3


def camera_video_key(camera: str) -> str:
    return f"observation.images.{camera}"


def tactile_video_key(sensor: str, stream: str) -> str:
    return f"observation.tactile_videos.{sensor}.{stream}"


def video_sources_for_episode(episode_dir: Path) -> dict[str, Path]:
    sources = {camera_video_key(camera): episode_dir / "videos" / f"{camera}.mp4" for camera in CAMERAS}
    sources.update(
        {
            tactile_video_key(sensor, stream): episode_dir / "tactile_videos" / sensor / f"{stream}.mp4"
            for sensor in TACTILE_SENSORS
            for stream in TACTILE_STREAMS
        }
    )
    return sources


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_csv_with_header(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            return [], []
        return list(reader.fieldnames), list(reader)


def as_float(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    if value == "":
        return 0.0
    return float(value)


def vector_from_rows(
    robot_rows: list[dict[str, str]],
    tactile_rows: list[dict[str, str]],
    robot_columns: list[str],
    tactile_force_columns: list[str],
    start: int,
    window_size: int,
) -> list[float]:
    values: list[float] = []
    for offset in range(window_size):
        robot_row = robot_rows[start + offset]
        tactile_row = tactile_rows[start + offset]
        values.extend(as_float(robot_row, col) for col in robot_columns)
        values.extend(as_float(tactile_row, col) for col in tactile_force_columns)
    return values


def timestamps_from_rows(tactile_rows: list[dict[str, str]], start: int, window_size: int) -> list[float]:
    return [as_float(tactile_rows[start + offset], "timestamp") for offset in range(window_size)]


def frame_window(start: int, window_size: int) -> list[int]:
    return [start + offset for offset in range(window_size)]


def reshape(values: list[float], width: int) -> list[list[float]]:
    return [values[index : index + width] for index in range(0, len(values), width)]


def copy_video(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(f"missing video: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def maybe_probe_video(path: Path) -> dict[str, Any]:
    # MP4 recordings normally contain a complete frame index. Use it directly;
    # retain the decoding fallback for files without an indexed count.
    try:
        import av
    except ImportError:
        av = None
    if av is not None:
        with av.open(str(path)) as movie:
            stream = movie.streams.video[0]
            if stream.frames and stream.average_rate and stream.width and stream.height:
                return {
                    "width": stream.width,
                    "height": stream.height,
                    "fps": float(stream.average_rate),
                    "frames": stream.frames,
                    "codec": stream.codec_context.name,
                    "pix_fmt": stream.codec_context.pix_fmt,
                }
    ffprobe_meta: dict[str, Any] = {}
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_frames",
        "-show_entries",
        "stream=nb_frames,nb_read_frames,r_frame_rate,width,height",
        "-of",
        "json",
        str(path),
    ]
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        result = None

    if result is not None:
        try:
            payload = json.loads(result.stdout or "{}")
        except json.JSONDecodeError:
            payload = {}
        streams = payload.get("streams") or []
        if streams:
            stream = streams[0]
            ffprobe_meta = {
                "width": int(stream["width"]) if stream.get("width") else None,
                "height": int(stream["height"]) if stream.get("height") else None,
                "fps": fps_from_rate(stream.get("r_frame_rate", "")),
                "frames": frame_count_from_stream(stream),
            }
            if all(ffprobe_meta.get(key) for key in ("width", "height", "fps", "frames")):
                return ffprobe_meta

    cv2_meta = cv2_probe_video(path)
    return {
        "width": ffprobe_meta.get("width") or cv2_meta.get("width"),
        "height": ffprobe_meta.get("height") or cv2_meta.get("height"),
        "fps": ffprobe_meta.get("fps") or cv2_meta.get("fps"),
        "frames": ffprobe_meta.get("frames") or cv2_meta.get("frames"),
    }


def fps_from_rate(rate: str) -> float | None:
    try:
        if "/" in rate:
            numerator, denominator = rate.split("/", 1)
            denominator_value = float(denominator)
            if denominator_value == 0:
                return None
            return float(numerator) / denominator_value
        if rate:
            return float(rate)
    except (TypeError, ValueError):
        return None
    return None


def cv2_probe_video(path: Path) -> dict[str, Any]:
    try:
        import cv2
    except ImportError:
        return {}

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {}
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0) or None
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0) or None
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or None
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) or None
        return {
            "width": width,
            "height": height,
            "fps": fps,
            "frames": frames,
        }
    finally:
        cap.release()


def frame_count_from_stream(stream: dict[str, Any]) -> int | None:
    for key in ("nb_frames", "nb_read_frames"):
        value = stream.get(key)
        if str(value).isdigit():
            return int(value)
    return None


def video_frame_count(path: Path) -> int | None:
    return maybe_probe_video(path).get("frames")


def validate_numeric_csv(
    path: Path,
    required_columns: list[str],
    label: str,
    max_report_rows: int = 5,
) -> tuple[list[str], int]:
    issues: list[str] = []
    columns, rows = read_csv_with_header(path)
    if not columns:
        return [f"{label} csv has no header: {path}"], 0

    missing_columns = [column for column in required_columns if column not in columns]
    if missing_columns:
        issues.append(f"{label} missing columns={missing_columns}")

    duplicate_columns = sorted({column for column in columns if columns.count(column) > 1})
    if duplicate_columns:
        issues.append(f"{label} duplicate columns={duplicate_columns}")

    numeric_columns = [column for column in required_columns if column in columns]
    bad_values: list[str] = []
    for row_index, row in enumerate(rows):
        for column in numeric_columns:
            raw = row.get(column, "")
            try:
                value = float(raw)
            except (TypeError, ValueError):
                bad_values.append(f"row={row_index} column={column} value={raw!r}")
                continue
            if not math.isfinite(value):
                bad_values.append(f"row={row_index} column={column} value={raw!r}")
        if len(bad_values) >= max_report_rows:
            break
    if bad_values:
        issues.append(f"{label} non-numeric/invalid values: {bad_values}")

    if not rows:
        issues.append(f"{label} csv has no data rows: {path}")
    return issues, len(rows)


def validate_timestamps(path: Path, rows: list[dict[str, str]], label: str) -> list[str]:
    if "timestamp" not in (rows[0].keys() if rows else []):
        return []
    issues: list[str] = []
    previous: float | None = None
    for row_index, row in enumerate(rows):
        try:
            timestamp = float(row.get("timestamp", ""))
        except (TypeError, ValueError):
            continue
        if previous is not None and timestamp < previous:
            issues.append(f"{label} timestamp decreases at row {row_index}: {timestamp} < {previous} in {path}")
            break
        previous = timestamp
    return issues


def validate_episode_data(
    episode_dir: Path,
    robot_file: str,
    robot_columns: list[str],
    tactile_force_file: str,
    tactile_force_columns: list[str],
    action_mode: str,
    action_chunk_size: int,
) -> tuple[bool, str]:
    issues: list[str] = []
    robot_path = episode_dir / robot_file
    tactile_force_path = episode_dir / tactile_force_file
    missing_csvs = [path.as_posix() for path in (robot_path, tactile_force_path) if not path.exists()]
    if missing_csvs:
        issues.append(f"missing csv files={missing_csvs}")

    camera_paths = {camera: episode_dir / "videos" / f"{camera}.mp4" for camera in CAMERAS}
    tactile_paths = {
        f"{sensor}.{stream}": episode_dir / "tactile_videos" / sensor / f"{stream}.mp4"
        for sensor in TACTILE_SENSORS
        for stream in TACTILE_STREAMS
    }
    missing_paths = [path.as_posix() for path in [*camera_paths.values(), *tactile_paths.values()] if not path.exists()]
    if missing_paths:
        issues.append(f"missing video files={missing_paths}")

    robot_row_count = 0
    tactile_row_count = 0
    if robot_path.exists():
        csv_issues, robot_row_count = validate_numeric_csv(robot_path, robot_columns, "robot")
        issues.extend(csv_issues)
        _, robot_rows = read_csv_with_header(robot_path)
        issues.extend(validate_timestamps(robot_path, robot_rows, "robot"))
        for column in CONTACT_COLUMNS:
            if column not in robot_columns:
                continue
            for row_index, row in enumerate(robot_rows):
                try:
                    value = float(row.get(column, ""))
                except (TypeError, ValueError):
                    # Missing/non-numeric values are reported by validate_numeric_csv.
                    continue
                if value not in (0.0, 1.0):
                    issues.append(f"robot contact must be 0 or 1: row={row_index} column={column} value={value}")
                    break
    if tactile_force_path.exists():
        required_tactile_columns = ["timestamp", *tactile_force_columns]
        csv_issues, tactile_row_count = validate_numeric_csv(
            tactile_force_path,
            required_tactile_columns,
            "raw tactile force",
        )
        issues.extend(csv_issues)
        _, tactile_rows = read_csv_with_header(tactile_force_path)
        issues.extend(validate_timestamps(tactile_force_path, tactile_rows, "raw tactile force"))

    usable_rows = min(robot_row_count, tactile_row_count)
    action_offset = WINDOW_SIZE if action_mode == "next" else 0
    minimum_rows = max(WINDOW_SIZE, action_offset + action_chunk_size)
    if robot_row_count and tactile_row_count and usable_rows < minimum_rows:
        issues.append(
            f"not enough aligned 90Hz rows: robot={robot_row_count}, "
            f"raw_tactile_force={tactile_row_count}, need>={minimum_rows}"
        )

    if issues:
        return False, "; ".join(issues)
    return (
        True,
        f"ok raw schema: robot columns={len(robot_columns)}, "
        f"fx/fy/fz columns={len(tactile_force_columns)}, aligned rows={usable_rows}",
    )


def video_meta_for_episode(episode_dir: Path) -> dict[str, Any]:
    return {key: maybe_probe_video(path) for key, path in video_sources_for_episode(episode_dir).items()}


def build_episode_rows(
    episode_dir: Path,
    episode_index: int,
    global_start_index: int,
    action_mode: str,
    action_chunk_size: int,
    prompt: str,
    robot_file: str,
    robot_columns: list[str],
    tactile_force_file: str,
    tactile_force_columns: list[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    robot_rows = read_csv(episode_dir / robot_file)
    tactile_rows = read_csv(episode_dir / tactile_force_file)
    state_columns = robot_columns + tactile_force_columns

    usable_len = min(len(robot_rows), len(tactile_rows))
    robot_rows = robot_rows[:usable_len]
    tactile_rows = tactile_rows[:usable_len]

    video_meta = video_meta_for_episode(episode_dir)
    rows: list[dict[str, Any]] = []
    action_offset = WINDOW_SIZE if action_mode == "next" else 0
    max_start = usable_len - max(WINDOW_SIZE, action_offset + action_chunk_size)
    camera_sample_count = max_start // WINDOW_SIZE + 1 if max_start >= 0 else 0

    for camera_frame in range(camera_sample_count):
        start = camera_frame * WINDOW_SIZE
        action_start = start + action_offset

        row: dict[str, Any] = {
            "episode_index": episode_index,
            "frame_index": len(rows),
            "index": global_start_index + len(rows),
            "timestamp": as_float(tactile_rows[start], "timestamp"),
            "task_index": 0,
            "task": prompt,
            "prompt": prompt,
            "observation.state": vector_from_rows(
                robot_rows,
                tactile_rows,
                robot_columns,
                tactile_force_columns,
                start,
                WINDOW_SIZE,
            ),
            "action": vector_from_rows(
                robot_rows,
                tactile_rows,
                robot_columns,
                tactile_force_columns,
                action_start,
                action_chunk_size,
            ),
            "observation.state_columns": state_columns * WINDOW_SIZE,
            "action_columns": state_columns * action_chunk_size,
            "observation.state_timestamps": timestamps_from_rows(tactile_rows, start, WINDOW_SIZE),
            "action_timestamps": timestamps_from_rows(tactile_rows, action_start, action_chunk_size),
            "action_chunk_size": action_chunk_size,
            "next.done": False,
            "next.reward": 0.0,
            "next.success": False,
        }

        rows.append(row)

    if rows:
        rows[-1]["next.done"] = True

    episode_meta = {
        "episode_index": episode_index,
        "episode_name": episode_dir.name,
        "length": len(rows),
        "source_rows_90hz": usable_len,
        "state_dim": len(state_columns) * WINDOW_SIZE,
        "state_window_size": WINDOW_SIZE,
        "state_columns": state_columns,
        "action_dim": len(state_columns) * action_chunk_size,
        "action_chunk_size": action_chunk_size,
        "action_mode": action_mode,
        "robot_file": robot_file,
        "robot_columns": robot_columns,
        "tactile_force_file": tactile_force_file,
        "tactile_force_columns": tactile_force_columns,
        "prompt": prompt,
        "videos": video_meta,
    }
    return rows, episode_meta


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")


def feature_stats(values: Any) -> dict[str, Any]:
    try:
        import numpy as np
    except ImportError as exc:
        raise SystemExit("numpy is required to write LeRobot stats") from exc

    array = np.asarray(values, dtype=np.float32)
    return {
        "min": np.min(array, axis=0).tolist(),
        "max": np.max(array, axis=0).tolist(),
        "mean": np.mean(array, axis=0).tolist(),
        "std": np.std(array, axis=0).tolist(),
        "count": [int(array.shape[0])],
        "q01": np.quantile(array, 0.01, axis=0).astype(np.float32).tolist(),
        "q10": np.quantile(array, 0.10, axis=0).astype(np.float32).tolist(),
        "q50": np.quantile(array, 0.50, axis=0).astype(np.float32).tolist(),
        "q90": np.quantile(array, 0.90, axis=0).astype(np.float32).tolist(),
        "q99": np.quantile(array, 0.99, axis=0).astype(np.float32).tolist(),
    }


def write_lerobot_v3_stats(path: Path, state_batches: list[Any], action_batches: list[Any]) -> None:
    try:
        import numpy as np
    except ImportError as exc:
        raise SystemExit("numpy is required to write LeRobot stats") from exc

    if not state_batches or not action_batches:
        return

    stats = {
        "observation.state": feature_stats(np.concatenate(state_batches, axis=0)),
        "action": feature_stats(np.concatenate(action_batches, axis=0)),
    }
    write_json(path, stats)


def lerobot_v3_rows(rows: list[dict[str, Any]], feature_dim: int) -> list[dict[str, Any]]:
    if not rows:
        return []

    v3_rows: list[dict[str, Any]] = []
    for row in rows:
        v3_rows.append(
            {
                "episode_index": int(row["episode_index"]),
                "frame_index": int(row["frame_index"]),
                "index": int(row["index"]),
                # LeRobot queries the copied CFR videos using this timestamp:
                # camera frame i and tactile frame 3*i share media time i/30.
                # Raw capture clocks may drift and remain in the source rows/CSV.
                "timestamp": int(row["frame_index"]) / DATASET_FPS,
                "task_index": int(row["task_index"]),
                "observation.state": reshape(row["observation.state"], feature_dim),
                "action": reshape(row["action"], feature_dim),
            }
        )
    return v3_rows


def write_lerobot_v3_data_file(path: Path, rows: list[dict[str, Any]], feature_dim: int) -> None:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SystemExit("pyarrow is required to write LeRobot 0.5/v3.0 datasets") from exc

    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(lerobot_v3_rows(rows, feature_dim))
    pq.write_table(table, path)


def numeric_batches_for_stats(rows: list[dict[str, Any]], feature_dim: int) -> tuple[Any, Any]:
    try:
        import numpy as np
    except ImportError as exc:
        raise SystemExit("numpy is required to write LeRobot stats") from exc

    states = [reshape(row["observation.state"], feature_dim) for row in rows]
    actions = [reshape(row["action"], feature_dim) for row in rows]
    return np.asarray(states, dtype=np.float32), np.asarray(actions, dtype=np.float32)


def write_lerobot_v3_tasks(path: Path, task: str) -> None:
    try:
        import pandas as pd
    except ImportError as exc:
        raise SystemExit("pandas is required to write LeRobot 0.5/v3.0 metadata") from exc

    path.parent.mkdir(parents=True, exist_ok=True)
    tasks = pd.DataFrame({"task_index": [0]}, index=pd.Index([task], name="task"))
    tasks.to_parquet(path)


def video_feature_from_meta(meta: dict[str, Any], fps: int) -> dict[str, Any]:
    height = int(meta.get("height") or 0)
    width = int(meta.get("width") or 0)
    return {
        "dtype": "video",
        "shape": [height, width, 3],
        "names": ["height", "width", "channels"],
        "info": None,
        "video.fps": fps,
        "video.codec": meta.get("codec") or "unknown",
        "video.pix_fmt": meta.get("pix_fmt") or "unknown",
        "video.is_depth_map": False,
        "has_audio": False,
    }


def copy_lerobot_v3_videos(out_dir: Path, episode_dir: Path, episode_index: int) -> None:
    for key, src in video_sources_for_episode(episode_dir).items():
        dst = out_dir / "videos" / key / "chunk-000" / f"file-{episode_index:03d}.mp4"
        copy_video(src, dst)


def write_lerobot_v3_metadata(
    out_dir: Path,
    repo_id: str,
    prompt: str,
    all_episode_meta: list[dict[str, Any]],
) -> None:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SystemExit("pyarrow is required to write LeRobot 0.5/v3.0 metadata") from exc

    state_columns = all_episode_meta[0]["state_columns"]
    features: dict[str, Any] = {
        "observation.state": {
            "dtype": "float32",
            "shape": [WINDOW_SIZE, len(state_columns)],
            "names": [None, state_columns],
        },
        "action": {
            "dtype": "float32",
            "shape": [all_episode_meta[0]["action_chunk_size"], len(state_columns)],
            "names": [None, state_columns],
        },
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
    }
    first_videos = all_episode_meta[0]["videos"]
    video_keys = list(first_videos)
    for key in video_keys:
        meta = first_videos.get(key, {})
        features[key] = video_feature_from_meta(meta, int(round(meta.get("fps") or DATASET_FPS)))

    total_frames = sum(item["length"] for item in all_episode_meta)
    info = {
        "codebase_version": "v3.0",
        "robot_type": "tactile_robot",
        "total_episodes": len(all_episode_meta),
        "total_frames": total_frames,
        "total_tasks": 1,
        "chunks_size": 1000,
        "data_files_size_in_mb": 100,
        "video_files_size_in_mb": 200,
        "fps": DATASET_FPS,
        "splits": {"train": f"0:{len(all_episode_meta)}"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": features,
        "repo_id": repo_id,
        "default_prompt": prompt,
    }
    write_json(out_dir / "meta" / "info.json", info)
    write_lerobot_v3_tasks(out_dir / "meta" / "tasks.parquet", prompt)

    episodes_rows: list[dict[str, Any]] = []
    dataset_from_index = 0
    for file_index, meta in enumerate(all_episode_meta):
        length = int(meta["length"])
        episode_row: dict[str, Any] = {
            "episode_index": int(meta["episode_index"]),
            "tasks": [prompt],
            "length": length,
            "dataset_from_index": dataset_from_index,
            "dataset_to_index": dataset_from_index + length,
            "data/chunk_index": 0,
            "data/file_index": file_index,
        }
        fallback_duration = length / DATASET_FPS
        for key in video_keys:
            video_meta = meta["videos"].get(key, {})
            video_fps = float(video_meta.get("fps") or 0.0)
            video_frames = int(video_meta.get("frames") or 0)
            duration = video_frames / video_fps if video_fps > 0 and video_frames > 0 else fallback_duration
            episode_row[f"videos/{key}/chunk_index"] = 0
            episode_row[f"videos/{key}/file_index"] = file_index
            episode_row[f"videos/{key}/from_timestamp"] = 0.0
            episode_row[f"videos/{key}/to_timestamp"] = duration
        episodes_rows.append(episode_row)
        dataset_from_index += length

    episodes_path = out_dir / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    episodes_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(episodes_rows), episodes_path)


def output_is_complete(
    out_dir: Path,
    state_columns: list[str] | None = None,
    action_chunk_size: int | None = None,
) -> tuple[bool, str]:
    info_path = out_dir / "meta" / "info.json"
    required_paths = [
        info_path,
        out_dir / "meta" / "tasks.parquet",
        out_dir / "meta" / "stats.json",
        out_dir / "meta" / "episodes" / "chunk-000" / "file-000.parquet",
    ]
    missing = [path.as_posix() for path in required_paths if not path.exists()]
    if missing:
        return False, f"missing required files: {missing}"

    try:
        with info_path.open("r", encoding="utf-8") as f:
            info = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"cannot read {info_path}: {exc}"

    if info.get("codebase_version") != "v3.0":
        return False, f"unexpected codebase_version={info.get('codebase_version')!r}"

    total_episodes = int(info.get("total_episodes") or 0)
    total_frames = int(info.get("total_frames") or 0)
    if total_episodes <= 0 or total_frames <= 0:
        return False, f"invalid totals episodes={total_episodes}, frames={total_frames}"

    features = info.get("features") or {}
    expected_columns = state_columns if state_columns is not None else DEFAULT_ROBOT_COLUMNS + TACTILE_FORCE_COLUMNS
    for key, window in (("observation.state", WINDOW_SIZE), ("action", action_chunk_size)):
        feature = features.get(key) or {}
        names = feature.get("names") or []
        columns = names[1] if len(names) > 1 and isinstance(names[1], list) else []
        if columns != expected_columns:
            return False, f"{key} schema changed: got {columns}, expected {expected_columns}"
        shape = feature.get("shape") or []
        if (
            len(shape) != 2
            or shape[1] != len(expected_columns)
            or not isinstance(shape[0], int)
            or shape[0] <= 0
            or (window is not None and shape[0] != window)
        ):
            return False, f"{key} shape changed: got {shape}, expected [{window}, {len(expected_columns)}]"
    video_keys = [key for key, feature in features.items() if feature.get("dtype") == "video"]
    required_video_keys = set(video_sources_for_episode(Path(".")))
    missing_video_keys = sorted(required_video_keys - set(video_keys))
    if missing_video_keys:
        return False, f"missing video features: {missing_video_keys}"
    for episode_index in range(total_episodes):
        data_path = out_dir / "data" / "chunk-000" / f"file-{episode_index:03d}.parquet"
        if not data_path.exists():
            return False, f"missing data file: {data_path}"
        for video_key in video_keys:
            video_path = out_dir / "videos" / video_key / "chunk-000" / f"file-{episode_index:03d}.mp4"
            if not video_path.exists():
                return False, f"missing video file: {video_path}"

    return True, f"complete: {total_episodes} episodes, {total_frames} frames"


def check_dataset_integrity(
    input_dir: Path,
    robot_file: str,
    robot_columns: list[str],
    tactile_force_file: str,
    tactile_force_columns: list[str],
    action_mode: str,
    action_chunk_size: int,
    strict: bool,
) -> tuple[list[Path], list[dict[str, str]]]:
    episode_dirs = sorted(path for path in input_dir.glob("episode_*") if path.is_dir())
    if not episode_dirs:
        raise SystemExit(f"no episode_* directories found under {input_dir}")

    valid_episode_dirs: list[Path] = []
    skipped_episodes: list[dict[str, str]] = []
    for episode_dir in episode_dirs:
        is_valid, validation_reason = validate_episode_data(
            episode_dir=episode_dir,
            robot_file=robot_file,
            robot_columns=robot_columns,
            tactile_force_file=tactile_force_file,
            tactile_force_columns=tactile_force_columns,
            action_mode=action_mode,
            action_chunk_size=action_chunk_size,
        )
        if not is_valid:
            skipped_episodes.append({"episode_name": episode_dir.name, "reason": validation_reason})
            if not strict:
                print(f"skip invalid episode {episode_dir.name}: {validation_reason}")
            continue
        print(f"integrity ok {episode_dir.name}: {validation_reason}")
        valid_episode_dirs.append(episode_dir)

    if skipped_episodes and strict:
        message_lines = [
            f"data integrity check failed for robot_file={robot_file!r}, tactile_force_file={tactile_force_file!r}:"
        ]
        for item in skipped_episodes:
            message_lines.append(f"- {item['episode_name']}: {item['reason']}")
        raise SystemExit("\n".join(message_lines))
    if not valid_episode_dirs:
        raise SystemExit("no valid episodes found; all input episodes failed validation")
    return valid_episode_dirs, skipped_episodes


def convert_one_dataset(
    input_dir: Path,
    output_dir: Path,
    repo_id: str,
    task: str,
    prompt: str,
    args: SimpleNamespace,
) -> bool:
    tactile_force_file = args.tactile_force_file
    robot_file = args.robot_file
    robot_columns = args.robot_columns

    if output_dir.exists() and not args.overwrite:
        complete, reason = output_is_complete(
            output_dir,
            robot_columns + args.tactile_force_columns,
            args.action_chunk_size,
        )
        if complete:
            print(f"skip completed dataset {output_dir}: {reason}")
            return False
        raise SystemExit(f"{output_dir} exists but is incomplete ({reason}); pass --overwrite to replace it")

    all_episode_meta: list[dict[str, Any]] = []
    global_index = 0
    first_preview: dict[str, Any] | None = None
    state_batches: list[Any] = []
    action_batches: list[Any] = []

    valid_episode_dirs, skipped_episodes = check_dataset_integrity(
        input_dir=input_dir,
        robot_file=robot_file,
        robot_columns=robot_columns,
        tactile_force_file=tactile_force_file,
        tactile_force_columns=args.tactile_force_columns,
        action_mode=args.action_mode,
        action_chunk_size=args.action_chunk_size,
        strict=args.strict_integrity,
    )

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    for episode_dir in valid_episode_dirs:
        episode_index = len(all_episode_meta)
        rows, episode_meta = build_episode_rows(
            episode_dir=episode_dir,
            episode_index=episode_index,
            global_start_index=global_index,
            action_mode=args.action_mode,
            action_chunk_size=args.action_chunk_size,
            prompt=prompt,
            robot_file=robot_file,
            robot_columns=robot_columns,
            tactile_force_file=tactile_force_file,
            tactile_force_columns=args.tactile_force_columns,
        )
        global_index += len(rows)
        all_episode_meta.append(episode_meta)
        if first_preview is None and rows:
            first_preview = rows[0]

        write_lerobot_v3_data_file(
            output_dir / "data" / "chunk-000" / f"file-{episode_index:03d}.parquet",
            rows,
            len(episode_meta["state_columns"]),
        )
        state_batch, action_batch = numeric_batches_for_stats(rows, len(episode_meta["state_columns"]))
        state_batches.append(state_batch)
        action_batches.append(action_batch)
        copy_lerobot_v3_videos(output_dir, episode_dir, episode_index)
        if len(all_episode_meta) == 1 or len(all_episode_meta) % 10 == 0 or len(all_episode_meta) == len(valid_episode_dirs):
            print(f"LeRobot packing: {len(all_episode_meta)}/{len(valid_episode_dirs)} episodes", flush=True)

    write_lerobot_v3_metadata(output_dir, repo_id, prompt, all_episode_meta)
    write_lerobot_v3_stats(output_dir / "meta" / "stats.json", state_batches, action_batches)
    complete, complete_reason = output_is_complete(
        output_dir,
        robot_columns + args.tactile_force_columns,
        args.action_chunk_size,
    )
    if not complete:
        raise SystemExit(f"output integrity check failed: {complete_reason}")
    print(
        f"wrote {len(all_episode_meta)} episodes and {sum(item['length'] for item in all_episode_meta)} samples to {output_dir}"
    )
    print(f"output integrity ok: {complete_reason}")
    print(f"task={task!r}, prompt={prompt!r}, robot_file={robot_file!r}, tactile_force_file={tactile_force_file!r}")
    if skipped_episodes:
        print(f"skipped {len(skipped_episodes)} invalid episodes")
    print("LeRobot 0.5/v3.0 dataset written")

    if args.print_samples and first_preview is not None:
        preview_columns = all_episode_meta[0]["state_columns"]
        preview = {
            "episode_index": first_preview["episode_index"],
            "frame_index": first_preview["frame_index"],
            "prompt": first_preview["prompt"],
            "state_shape": [WINDOW_SIZE, len(preview_columns)],
            "action_shape": [first_preview["action_chunk_size"], len(preview_columns)],
            "state_columns": preview_columns,
            "state_first_row_values": first_preview["observation.state"][: len(preview_columns)],
            "action_first_row_values": first_preview["action"][: len(preview_columns)],
            "action_mode": args.action_mode,
        }
        print(json.dumps(preview, ensure_ascii=False, indent=2))

    return True
