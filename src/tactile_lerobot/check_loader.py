#!/usr/bin/env python3
"""Read representative local samples using LeRobot and compare twelve streams to the source videos."""

import json

import cv2
import numpy as np
import pyarrow.parquet as pq
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from .converter import video_sources_for_episode


def check(dataset, source, prepared):
    info = json.loads((dataset / "meta/info.json").read_text())
    episodes = json.loads((dataset / "meta/source_episodes.json").read_text())["episodes"]
    ds = LeRobotDataset(info["repo_id"], root=dataset, video_backend="pyav")
    assert ds.num_episodes == len(episodes) and len(ds) == info["total_frames"]
    samples = []
    for idx in sorted({0, len(episodes) // 2, len(episodes) - 1}):
        episode = episodes[idx]["source_episode"]
        start = int(ds.meta.episodes[idx]["dataset_from_index"])
        length = episodes[idx]["frames_30hz"]
        numeric = pq.read_table(dataset / f"data/chunk-000/file-{idx:03d}.parquet")
        paths = video_sources_for_episode(source / episode)
        for f in sorted({0, length // 2, length - 1}):
            row = ds[start + f]
            assert row["task"] == info["default_prompt"]
            for feature in ("observation.state", "action"):
                np.testing.assert_allclose(
                    row[feature].numpy(),
                    numeric[feature][f].as_py(),
                    rtol=1e-6,
                    atol=1e-7,
                )
            for key, path in paths.items():
                if path.name == "defm_change.mp4":
                    path = prepared / episode / path.relative_to(source / episode)
                capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
                try:
                    frame = f if key.startswith("observation.images.") else 3 * f
                    capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                    ok, pix = capture.read()
                    if not ok:
                        raise ValueError(f"Cannot decode {path}, frame {frame}")
                    rgb = cv2.cvtColor(pix, cv2.COLOR_BGR2RGB).astype(np.int16)
                    actual = np.rint(255 * row[key].numpy().transpose(1, 2, 0)).astype(np.int16)
                    np.testing.assert_allclose(actual, rgb, atol=1, rtol=0, err_msg=f"{episode} {key} {frame}")
                finally:
                    capture.release()
            samples.append({"episode": episode, "frame": f, "decoded_streams": len(paths)})
    return {"episodes": ds.num_episodes, "frames": len(ds), "samples": samples}
