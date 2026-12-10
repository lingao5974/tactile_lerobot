#!/usr/bin/env python3
"""Read-only acceptance checks for tactile_lerobot's one-episode-per-file layout.

Only --report is written. No source/dataset files are changed, videos are not
decoded, and full video hashes are deliberately left to separate sample checks.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import sys
import traceback
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROBOT_COLUMNS = [f"joint_{i}" for i in range(1, 7)] + ["gripper", "left_contact", "right_contact"]
FORCE_COLUMNS = [f"sensor_{side}_f{axis}" for side in ("right", "left") for axis in "xyz"]
COLUMNS = ROBOT_COLUMNS + FORCE_COLUMNS
VIDEO_SOURCES = {
    **{f"observation.images.{name}": (f"videos/{name}.mp4", 30) for name in ("camera_f", "camera_l")},
    **{
        f"observation.tactile_videos.sensor_{side}.{stream}": (f"tactile_videos/sensor_{side}/{stream}.mp4", 90)
        for side in ("left", "right")
        for stream in ("defm", "defm_change", "depth", "raw", "shear")
    },
}
SCALAR_DTYPES = {
    "episode_index": "int64",
    "frame_index": "int64",
    "index": "int64",
    "timestamp": "float32",
    "task_index": "int64",
}
PARQUET_COLUMNS = set(SCALAR_DTYPES) | {"observation.state", "action"}


def json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [json_safe(item) for item in value]
    return value


class Acceptance:
    def __init__(self, args):
        self.args = args
        self.source = args.source.resolve()
        self.dataset = args.dataset.resolve()
        self.errors = []
        self.error_count = 0
        self.report = {
            "started_at_utc": dt.datetime.now(dt.UTC).isoformat(),
            "source": str(self.source),
            "dataset": str(self.dataset),
            "expected": {
                "episodes": args.expected_episodes,
                "source_rows": args.expected_source_rows,
                "frames": args.expected_frames,
                "videos": args.expected_episodes * len(VIDEO_SOURCES),
                "prompt": args.prompt,
            },
            "checks": {
                "all_csv_numeric_elements": "exact float64 equality against stored Parquet values",
                "timestamp": "episode-local frame_index / 30, never global index or capture time",
                "timestamp_tolerance_s": args.timestamp_tolerance,
                "video_copy": "all expected paths present, nonempty, and source/output byte sizes equal",
                "video_headers": "all encoded dimensions, frame rates, frame counts and durations",
                "video_decode": False,
                "all_video_hashes": False,
            },
            "episodes": [],
        }

    def require(self, condition, scope, message, **details):
        if condition:
            return True
        self.error_count += 1
        if len(self.errors) < 200:
            self.errors.append({"scope": scope, "message": message, **details})
        return False

    def same_array(self, actual, expected, scope):
        if not self.require(
            actual.shape == expected.shape,
            scope,
            "shape mismatch",
            actual_shape=list(actual.shape),
            expected_shape=list(expected.shape),
        ):
            return
        mismatch = np.argwhere(actual != expected)
        if mismatch.size:
            examples = [
                {
                    "coordinate": coordinate.tolist(),
                    "actual": float(actual[tuple(coordinate)]),
                    "expected": float(expected[tuple(coordinate)]),
                }
                for coordinate in mismatch[:5]
            ]
            self.require(
                condition=False,
                scope=scope,
                message="numeric values differ",
                unequal_elements=len(mismatch),
                examples=examples,
            )

    def csv_values(self, path, columns):
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            missing = set(columns) - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"{path}: missing CSV columns {sorted(missing)}")
            values = np.asarray([[float(row[column]) for column in columns] for row in reader], dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != len(columns) or not np.isfinite(values).all():
            raise ValueError(f"{path}: empty, malformed, or nonfinite numeric values")
        return values

    def validate_info(self, info):
        for key, expected in {
            "codebase_version": "v3.0",
            "robot_type": "tactile_robot",
            "fps": 30,
            "total_episodes": self.args.expected_episodes,
            "total_frames": self.args.expected_frames,
            "total_tasks": 1,
            "repo_id": self.args.repo_id,
            "default_prompt": self.args.prompt,
            "splits": {"train": f"0:{self.args.expected_episodes}"},
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        }.items():
            self.require(
                info.get(key) == expected, "meta/info.json", f"incorrect {key}", actual=info.get(key), expected=expected
            )
        features = info["features"]
        self.require(
            set(features) == PARQUET_COLUMNS | set(VIDEO_SOURCES),
            "meta/info.json",
            "feature coverage mismatch",
            actual_features=sorted(features),
        )
        for key in ("observation.state", "action"):
            feature = features.get(key, {})
            self.require(
                feature.get("dtype") == "float32"
                and feature.get("shape") == [3, 15]
                and feature.get("names") == [None, COLUMNS],
                "meta/info.json",
                f"incorrect {key} schema",
                actual=feature,
            )
        for key, dtype in SCALAR_DTYPES.items():
            feature = features.get(key, {})
            self.require(
                feature.get("dtype") == dtype and feature.get("shape") == [1] and feature.get("names") is None,
                "meta/info.json",
                f"incorrect {key} schema",
                actual=feature,
            )
        for key, (_, fps) in VIDEO_SOURCES.items():
            feature = features.get(key, {})
            shape = feature.get("shape", [])
            self.require(
                feature.get("dtype") == "video"
                and feature.get("video.fps") == fps
                and len(shape) == 3
                and all(isinstance(x, int) and x > 0 for x in shape)
                and shape[-1] == 3
                and feature.get("names") == ["height", "width", "channels"],
                "meta/info.json",
                f"incorrect {key} video schema",
                actual=feature,
            )

    def run(self):
        info = json.loads((self.dataset / "meta/info.json").read_text(encoding="utf-8"))
        self.validate_info(info)
        tasks = pq.read_table(self.dataset / "meta/tasks.parquet").to_pylist()
        self.require(
            tasks == [{"task_index": 0, "task": self.args.prompt}],
            "meta/tasks.parquet",
            "task/prompt mismatch",
            actual=tasks,
        )
        stats = json.loads((self.dataset / "meta/stats.json").read_text(encoding="utf-8"))
        self.require(
            set(stats) == {"observation.state", "action"}, "meta/stats.json", "stats feature coverage mismatch"
        )
        for key in ("observation.state", "action"):
            for name in ("min", "max", "mean", "std"):
                values = np.asarray(stats[key][name], dtype=np.float64)
                self.require(
                    values.shape == (3, 15) and np.isfinite(values).all(),
                    "meta/stats.json",
                    f"invalid {key}/{name}",
                    actual_shape=list(values.shape),
                )
            self.require(
                stats[key].get("count") == [self.args.expected_frames],
                "meta/stats.json",
                f"incorrect {key}/count",
                actual=stats[key].get("count"),
            )
        metadata_files = sorted((self.dataset / "meta/episodes").glob("chunk-*/*.parquet"))
        episode_rows = [row for path in metadata_files for row in pq.read_table(path).to_pylist()]
        self.require(
            len(episode_rows) == self.args.expected_episodes,
            "episode metadata",
            "episode count mismatch",
            actual=len(episode_rows),
        )
        by_index = {}
        for row in episode_rows:
            index = int(row["episode_index"])
            self.require(index not in by_index, "episode metadata", "duplicate episode index", episode_index=index)
            by_index[index] = row
        self.require(
            set(by_index) == set(range(self.args.expected_episodes)), "episode metadata", "index coverage mismatch"
        )
        sources = sorted(path for path in self.source.iterdir() if path.is_dir() and path.name.startswith("episode_"))
        self.require(
            len(sources) == self.args.expected_episodes,
            "source",
            "episode directory count mismatch",
            actual=len(sources),
        )
        expected_data, expected_videos = set(), set()
        frame_total = robot_total = force_total = video_bytes = checked_videos = compared_values = 0
        timestamp_max_error = 0.0
        for episode_index, source in enumerate(sources):
            scope = f"episode {episode_index}: {source.name}"
            errors_before = self.error_count
            summary = {"episode_index": episode_index, "source_episode": source.name}
            try:
                robot = self.csv_values(source / "robot_change.csv", ROBOT_COLUMNS)
                force = self.csv_values(source / "tactile_force.csv", FORCE_COLUMNS)
                robot_total += len(robot)
                force_total += len(force)
                self.require(
                    len(robot) == len(force),
                    scope,
                    "CSV row counts differ",
                    robot_rows=len(robot),
                    force_rows=len(force),
                )
                self.require(np.isin(robot[:, 7:9], [0, 1]).all(), scope, "nonbinary source contacts")
                source_rows = min(len(robot), len(force))
                length = source_rows // 3
                frame_start = frame_total
                frame_total += length
                expected = np.concatenate((robot[: length * 3], force[: length * 3]), axis=1).reshape(length, 3, 15)
                relative = Path("data/chunk-000") / f"file-{episode_index:03d}.parquet"
                expected_data.add(relative.as_posix())
                table = pq.read_table(self.dataset / relative)
                self.require(
                    set(table.column_names) == PARQUET_COLUMNS,
                    scope,
                    "Parquet column coverage mismatch",
                    actual=table.column_names,
                )
                self.require(
                    table.num_rows == length,
                    scope,
                    "Parquet row count differs from CSV grouping",
                    actual=table.num_rows,
                    expected=length,
                )
                for key in ("episode_index", "frame_index", "index", "task_index"):
                    self.require(
                        pa.types.is_int64(table.schema.field(key).type), scope, f"{key} must be stored as int64"
                    )
                for key in ("observation.state", "action"):
                    self.same_array(np.asarray(table[key].to_pylist(), dtype=np.float64), expected, f"{scope}/{key}")
                compared_values += expected.size * 2
                steps = np.arange(length, dtype=np.int64)
                for key, expected_values in {
                    "episode_index": np.full(length, episode_index, np.int64),
                    "frame_index": steps,
                    "index": steps + frame_start,
                    "task_index": np.zeros(length, np.int64),
                }.items():
                    self.same_array(
                        np.asarray(table[key].to_pylist(), dtype=np.int64), expected_values, f"{scope}/{key}"
                    )
                timestamps = np.asarray(table["timestamp"].to_pylist(), dtype=np.float64)
                if self.require(timestamps.shape == steps.shape, scope, "timestamp count mismatch"):
                    error = np.abs(timestamps - steps / 30)
                    episode_max_error = float(error.max(initial=0))
                    timestamp_max_error = max(timestamp_max_error, episode_max_error)
                    self.require(
                        np.isfinite(timestamps).all() and episode_max_error <= self.args.timestamp_tolerance,
                        scope,
                        "noncanonical timestamps",
                        max_error_s=episode_max_error,
                    )
                metadata = by_index[episode_index]
                for key, expected_value in {
                    "length": length,
                    "dataset_from_index": frame_start,
                    "dataset_to_index": frame_start + length,
                    "data/chunk_index": 0,
                    "data/file_index": episode_index,
                    "tasks": [self.args.prompt],
                }.items():
                    self.require(
                        metadata.get(key) == expected_value,
                        scope,
                        f"episode metadata {key} mismatch",
                        actual=metadata.get(key),
                        expected=expected_value,
                    )
                processing_path = source / "processing_summary.json"
                processing = json.loads(processing_path.read_text(encoding="utf-8")) if processing_path.exists() else {}
                for key, (source_relative, fps) in VIDEO_SOURCES.items():
                    relative = Path("videos") / key / "chunk-000" / f"file-{episode_index:03d}.mp4"
                    expected_videos.add(relative.as_posix())
                    source_size = (source / source_relative).stat().st_size
                    output_size = (self.dataset / relative).stat().st_size
                    self.require(
                        source_size > 0 and output_size == source_size,
                        scope,
                        f"video size mismatch: {key}",
                        source_bytes=source_size,
                        output_bytes=output_size,
                    )
                    video_bytes += output_size
                    checked_videos += 1
                    for suffix, expected_value in (
                        ("chunk_index", 0),
                        ("file_index", episode_index),
                        ("from_timestamp", 0.0),
                    ):
                        self.require(
                            metadata.get(f"videos/{key}/{suffix}") == expected_value,
                            scope,
                            f"incorrect video metadata {key}/{suffix}",
                        )
                    duration = float(metadata[f"videos/{key}/to_timestamp"])
                    self.require(
                        np.isfinite(duration) and duration + 1e-6 >= length / 30,
                        scope,
                        f"video metadata does not cover all samples: {key}",
                        duration_s=duration,
                        required_s=length / 30,
                    )
                    with av.open(str(self.dataset / relative)) as movie:
                        video = movie.streams.video[0]
                        shape = info["features"][key]["shape"]
                        self.require(
                            video.average_rate == fps
                            and [video.height, video.width, 3] == shape
                            and abs(video.frames - duration * fps) < 1e-3
                            and video.frames >= (length if fps == 30 else length * 3),
                            scope,
                            f"encoded stream disagrees with metadata or sample window: {key}",
                            rate=str(video.average_rate),
                            frames=video.frames,
                        )
                    implied_frames = duration * fps
                    self.require(
                        abs(implied_frames - round(implied_frames)) < 1e-3,
                        scope,
                        f"video metadata duration is not a whole frame count: {key}",
                        implied_frames=implied_frames,
                    )
                    if key.endswith(".defm_change"):
                        side = "left" if "sensor_left" in key else "right"
                        source_meta = processing.get("videos", {}).get(side)
                        if source_meta:
                            self.require(
                                source_meta.get("frames") == round(implied_frames),
                                scope,
                                f"enhanced-video duration disagrees with source processing metadata: {key}",
                            )
                            shape = info["features"][key]["shape"]
                            self.require(
                                source_meta.get("fps") == fps
                                and source_meta.get("height") == shape[0]
                                and source_meta.get("width") == shape[1],
                                scope,
                                f"enhanced-video schema disagrees with source processing metadata: {key}",
                            )
                summary.update(
                    robot_rows=len(robot),
                    force_rows=len(force),
                    frames=length,
                    discarded_tail_rows=source_rows - length * 3,
                )
            except Exception as exc:  # noqa: BLE001 - include the failure in the acceptance report
                self.require(
                    condition=False,
                    scope=scope,
                    message="validation exception",
                    exception=f"{type(exc).__name__}: {exc}",
                )
            summary["passed"] = self.error_count == errors_before
            self.report["episodes"].append(summary)
        actual_data = {
            path.relative_to(self.dataset).as_posix() for path in (self.dataset / "data").glob("chunk-*/*.parquet")
        }
        actual_videos = {path.relative_to(self.dataset).as_posix() for path in (self.dataset / "videos").rglob("*.mp4")}
        for scope, actual, expected in (
            ("data coverage", actual_data, expected_data),
            ("video coverage", actual_videos, expected_videos),
        ):
            self.require(
                actual == expected,
                scope,
                "missing or unexpected output paths",
                missing=sorted(expected - actual)[:20],
                unexpected=sorted(actual - expected)[:20],
            )
        for key, actual, expected in (
            ("robot_rows", robot_total, self.args.expected_source_rows),
            ("force_rows", force_total, self.args.expected_source_rows),
            ("frames", frame_total, self.args.expected_frames),
            ("videos_checked", checked_videos, self.args.expected_episodes * len(VIDEO_SOURCES)),
        ):
            self.require(actual == expected, "totals", f"{key} mismatch", actual=actual, expected=expected)
        self.report["actual"] = {
            "source_episodes": len(sources),
            "metadata_episodes": len(episode_rows),
            "robot_rows": robot_total,
            "force_rows": force_total,
            "frames": frame_total,
            "parquet_files": len(actual_data),
            "video_files": len(actual_videos),
            "videos_checked": checked_videos,
            "video_bytes": video_bytes,
            "compared_state_action_numeric_elements": compared_values,
            "timestamp_max_abs_error_s": timestamp_max_error,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--expected-episodes", type=int, required=True)
    parser.add_argument("--expected-source-rows", type=int, required=True)
    parser.add_argument("--expected-frames", type=int, required=True)
    parser.add_argument("--repo-id", default="local/tactile_lerobot")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--timestamp-tolerance", type=float, default=1e-6)
    args = parser.parse_args()
    if args.report.suffix != ".json" or any(
        args.report.resolve().is_relative_to(path.resolve()) for path in (args.source, args.dataset)
    ):
        parser.error("--report must be a JSON file outside both input directories")
    acceptance = Acceptance(args)
    try:
        acceptance.run()
    except Exception as exc:  # noqa: BLE001 - include the failure in the acceptance report
        acceptance.require(
            condition=False,
            scope="fatal",
            message="validation could not finish",
            exception=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(),
        )
    acceptance.report.update(
        finished_at_utc=dt.datetime.now(dt.UTC).isoformat(),
        passed=acceptance.error_count == 0,
        error_count=acceptance.error_count,
        errors=acceptance.errors,
        errors_truncated=acceptance.error_count > len(acceptance.errors),
    )
    acceptance.report = json_safe(acceptance.report)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("w", encoding="utf-8") as handle:
        json.dump(acceptance.report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(
        json.dumps(
            {
                "passed": acceptance.report["passed"],
                "error_count": acceptance.error_count,
                "report": str(args.report),
                "actual": acceptance.report.get("actual"),
            },
            ensure_ascii=False,
        )
    )
    return 0 if acceptance.report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
