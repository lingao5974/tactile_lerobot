#!/usr/bin/env python3
"""Inspect a LeRobot v0.5/v3.0 tactile dataset with the official loader."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


os.environ.setdefault("HF_DATASETS_CACHE", "/tmp/hf_datasets_cache")
os.environ.setdefault("HF_HOME", "/tmp/hf_home")


DEFAULT_REPO_ID = "local/tactile_lerobot"
TACTILE_STREAMS = ["defm", "depth", "raw", "shear"]


def tensor_summary(value: Any) -> Any:
    if hasattr(value, "shape"):
        return {"shape": list(value.shape), "dtype": str(getattr(value, "dtype", ""))}
    return value


def tensor_preview(value: Any, max_rows: int = 3) -> Any:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist"):
        data = value.tolist()
        if isinstance(data, list):
            return data[:max_rows]
        return data
    return value


def episode_start_index(dataset, episode_index: int) -> int:
    episodes = dataset.meta.episodes
    if episode_index < 0 or episode_index >= len(episodes):
        raise IndexError(f"episode_index {episode_index} out of range 0..{len(episodes) - 1}")
    return int(episodes[episode_index]["dataset_from_index"])


def load_item(dataset_dir: Path, repo_id: str, episode_index: int, frame_index: int, decode_videos: bool):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(repo_id, root=dataset_dir)
    absolute_index = episode_start_index(dataset, episode_index) + frame_index
    if absolute_index < 0 or absolute_index >= len(dataset):
        raise IndexError(f"frame_index {frame_index} out of range for episode {episode_index}")

    if decode_videos:
        item = dataset[absolute_index]
    else:
        item = dataset.hf_dataset[absolute_index]
        task_idx = int(item["task_index"].item() if hasattr(item["task_index"], "item") else item["task_index"])
        item["task"] = dataset.meta.tasks.iloc[task_idx].name

    return dataset, item


def preview_for_print(dataset, item: dict[str, Any]) -> dict[str, Any]:
    video_shapes = {key: tensor_summary(item[key]) for key in dataset.meta.video_keys if key in item}
    return {
        "episode_index": tensor_preview(item["episode_index"]),
        "frame_index": tensor_preview(item["frame_index"]),
        "timestamp": tensor_preview(item["timestamp"]),
        "task": item.get("task", ""),
        "features": list(dataset.features),
        "video_keys": dataset.meta.video_keys,
        "state": {
            "summary": tensor_summary(item["observation.state"]),
            "names": dataset.meta.features["observation.state"].get("names"),
            "preview": tensor_preview(item["observation.state"]),
        },
        "action": {
            "summary": tensor_summary(item["action"]),
            "names": dataset.meta.features["action"].get("names"),
            "preview": tensor_preview(item["action"]),
        },
        "videos": video_shapes,
        "stats_keys": list(dataset.meta.stats) if dataset.meta.stats is not None else [],
    }


def chw_tensor_to_bgr_image(tensor):
    import cv2
    import numpy as np

    if hasattr(tensor, "detach"):
        tensor = tensor.detach().cpu().numpy()
    array = np.asarray(tensor)
    if array.ndim == 3 and array.shape[0] in {1, 3}:
        array = array.transpose(1, 2, 0)
    array = np.clip(array, 0.0, 1.0)
    array = (array * 255.0).astype(np.uint8)
    if array.ndim == 2:
        array = cv2.cvtColor(array, cv2.COLOR_GRAY2BGR)
    else:
        array = cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
    return array


def labeled_frame(frame, label: str, size: tuple[int, int]):
    import cv2
    import numpy as np

    width, height = size
    resized = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    banner = np.zeros((34, width, 3), dtype=np.uint8)
    banner[:] = (24, 31, 42)
    cv2.putText(
        banner,
        label,
        (8, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (245, 247, 250),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([banner, resized])


def save_preview(path: Path, dataset, item: dict[str, Any], tile_size: tuple[int, int]) -> None:
    import cv2
    import numpy as np

    frames = []
    for key in dataset.meta.video_keys:
        if key not in item:
            continue
        label = key.removeprefix("observation.")
        frames.append(labeled_frame(chw_tensor_to_bgr_image(item[key]), label, tile_size))

    if not frames:
        raise RuntimeError("no decoded video frames available; remove --no-decode-videos")

    columns = 2
    while len(frames) % columns:
        frames.append(np.zeros_like(frames[0]))
    rows = [np.hstack(frames[index : index + columns]) for index in range(0, len(frames), columns)]
    image = np.vstack(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"failed to write preview image: {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("lerobot_dataset"))
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--episode-index", type=int, default=0)
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--no-decode-videos", action="store_true", help="print numeric sample only")
    parser.add_argument("--preview-output", type=Path, help="save a decoded video-frame preview image")
    parser.add_argument("--tile-width", type=int, default=320)
    parser.add_argument("--tile-height", type=int, default=240)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    decode_videos = not args.no_decode_videos or args.preview_output is not None
    dataset, item = load_item(
        dataset_dir=args.dataset,
        repo_id=args.repo_id,
        episode_index=args.episode_index,
        frame_index=args.frame_index,
        decode_videos=decode_videos,
    )
    print(json.dumps(preview_for_print(dataset, item), ensure_ascii=False, indent=2))
    if args.preview_output is not None:
        save_preview(args.preview_output, dataset, item, (args.tile_width, args.tile_height))
        print(f"preview saved: {args.preview_output}")


if __name__ == "__main__":
    main()
