#!/usr/bin/env python3
"""Count camera_f video frames across one or more raw dataset roots."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path


def count_frames(video_path: Path) -> int:
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise RuntimeError("ffprobe not found; install ffmpeg in the current environment")

    command = [
        ffprobe,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_frames",
        "-show_entries",
        "stream=nb_read_frames,nb_frames",
        "-of",
        "json",
        str(video_path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        message = result.stderr.strip() or f"ffprobe exited with code {result.returncode}"
        raise RuntimeError(message)

    try:
        streams = json.loads(result.stdout).get("streams", [])
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"invalid ffprobe output: {exc}") from exc

    if not streams:
        raise RuntimeError("no video stream found")

    stream = streams[0]
    for field in ("nb_read_frames", "nb_frames"):
        value = stream.get(field)
        if value not in (None, "N/A"):
            return int(value)
    raise RuntimeError("ffprobe did not return a frame count")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Count all camera_f.mp4 frames")
    parser.add_argument(
        "roots",
        nargs="*",
        type=Path,
        default=[Path("data")],
        help="Raw dataset roots (default: data)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    total_frames = 0
    video_count = 0
    failures: list[tuple[Path, str]] = []

    for root in args.roots:
        videos = sorted(root.glob("episode_*/videos/camera_f.mp4"))
        print(f"\n[{root}] camera_f videos: {len(videos)}")
        for video_path in videos:
            try:
                frames = count_frames(video_path)
            except (OSError, RuntimeError, ValueError) as exc:
                failures.append((video_path, str(exc)))
                print(f"  FAIL  {video_path}: {exc}")
                continue

            video_count += 1
            total_frames += frames
            print(f"  {frames:8d}  {video_path}")

    print("\nSummary")
    print(f"  successfully read videos: {video_count}")
    print(f"  total camera_f frames:     {total_frames}")
    print(f"  failed videos:             {len(failures)}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
