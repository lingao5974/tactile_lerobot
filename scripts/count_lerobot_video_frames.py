#!/usr/bin/env python3
"""Count LeRobot v0.5.0 video frames from dataset metadata."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq


DEFAULT_VIDEO_KEY = "observation.images.camera_f"

# Used when no dataset path is provided on the command line.
DATASET_PATHS = [
    "/home/iflytek/work/tactile_lerobot/lerobot_dataset",
]


def read_info(dataset_dir: Path) -> dict[str, Any]:
    info_path = dataset_dir / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"missing LeRobot metadata: {info_path}")
    with info_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def video_fps(info: dict[str, Any], video_key: str) -> float:
    feature = info.get("features", {}).get(video_key)
    if not isinstance(feature, dict) or feature.get("dtype") != "video":
        raise KeyError(f"video feature not found in meta/info.json: {video_key}")
    fps = feature.get("video.fps")
    if not isinstance(fps, (int, float)) or fps <= 0:
        raise ValueError(f"invalid video.fps for {video_key}: {fps!r}")
    return float(fps)


def read_episode_lengths(dataset_dir: Path) -> list[tuple[int, int]]:
    paths = sorted((dataset_dir / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    if not paths:
        raise FileNotFoundError(
            f"no LeRobot v0.5.0 episode metadata found under {dataset_dir / 'meta' / 'episodes'}"
        )

    episodes: list[tuple[int, int]] = []
    for path in paths:
        table = pq.read_table(path, columns=["episode_index", "length"])
        episodes.extend(
            (int(episode_index), int(length))
            for episode_index, length in zip(
                table.column("episode_index").to_pylist(),
                table.column("length").to_pylist(),
                strict=True,
            )
        )
    return sorted(episodes)


def count_dataset(
    dataset_dir: Path, video_key: str
) -> tuple[int, list[tuple[int, int]], float, float]:
    info = read_info(dataset_dir)
    dataset_fps = float(info["fps"])
    feature_fps = video_fps(info, video_key)
    ratio = feature_fps / dataset_fps

    frame_counts = [
        (episode_index, round(length * ratio))
        for episode_index, length in read_episode_lengths(dataset_dir)
    ]
    return sum(frames for _, frames in frame_counts), frame_counts, dataset_fps, feature_fps


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Count LeRobot v0.5.0 video frames from Parquet metadata"
    )
    parser.add_argument(
        "datasets",
        nargs="*",
        type=Path,
        help="LeRobot dataset directories (defaults to DATASET_PATHS in this file)",
    )
    parser.add_argument(
        "--video-key",
        default=DEFAULT_VIDEO_KEY,
        help=f"Video feature to count (default: {DEFAULT_VIDEO_KEY})",
    )
    parser.add_argument(
        "--show-episodes",
        action="store_true",
        help="Print each episode frame count",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    datasets = args.datasets or [Path(path) for path in DATASET_PATHS]
    grand_total = 0
    grand_hours = 0.0

    for dataset in datasets:
        dataset_dir = dataset.expanduser().resolve()
        total, episode_counts, dataset_fps, feature_fps = count_dataset(
            dataset_dir, args.video_key
        )
        grand_total += total
        hours = total / feature_fps / 3600
        grand_hours += hours

        print(dataset_dir)
        print(f"  video_key: {args.video_key}")
        print(f"  episodes: {len(episode_counts)}")
        print(f"  frames: {total}")
        print(f"  fps: {feature_fps:g} (dataset fps: {dataset_fps:g})")
        print(f"  hours: {hours:.6f}")
        print("  source: meta/episodes/**/*.parquet")
        if args.show_episodes:
            for episode_index, frames in episode_counts:
                print(f"    episode_{episode_index:06d}: {frames}")

    if len(datasets) > 1:
        print(f"total_frames: {grand_total}")
        print(f"total_hours: {grand_hours:.6f}")


if __name__ == "__main__":
    main()
