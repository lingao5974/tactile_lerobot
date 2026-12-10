import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from tactile_lerobot import converter
from tactile_lerobot.pipeline import discover_batches, pack


def snapshot(directory):
    return {
        path.relative_to(directory).as_posix(): (path.stat().st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest())
        for path in directory.rglob("*")
        if path.is_file()
    }


def write_csv(path, cols, rows):
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(cols)
        writer.writerows(rows)


def write_video(path, fps, images):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (32, 32))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create test recording {path}")
    try:
        for image in images:
            writer.write(image)
    finally:
        writer.release()


class TestPublicPack(unittest.TestCase):
    def test_discovery_keeps_batches_separate_and_accepts_single_episode(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "采集 数据"
            episodes = [source / name / "episode_001" for name in ("SL01", "SL02")]
            for episode in episodes:
                episode.mkdir(parents=True)
                (episode / "robot.csv").touch()
            self.assertEqual(discover_batches(source), [episode.parent for episode in episodes])
            self.assertEqual(discover_batches(episodes[0].parent), [episodes[0].parent])
            self.assertEqual(discover_batches(episodes[0]), [episodes[0]])
            with self.assertRaisesRegex(ValueError, "does not exist"):
                discover_batches(source / "missing")

    def test_symlinked_workspace_cannot_write_to_raw_episode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "raw/episode_001"
            source.mkdir(parents=True)
            original = source / "robot.csv"
            original.write_text("original robot capture\n")
            destination = root / "work/episode_001"
            destination.parent.mkdir()
            destination.symlink_to(source, target_is_directory=True)
            from tactile_lerobot.enhance import process_episode

            with self.assertRaisesRegex(ValueError, "overlaps the raw episode"):
                process_episode(source, destination, {})
            self.assertEqual(list(source.iterdir()), [original])
            self.assertEqual(original.read_text(), "original robot capture\n")
            destination.unlink()
            sensor = source / "tactile_videos/sensor_left"
            sensor.mkdir(parents=True)
            (destination / "tactile_videos").mkdir(parents=True)
            (destination / "tactile_videos/sensor_left").symlink_to(sensor, target_is_directory=True)
            before = snapshot(source)
            with self.assertRaisesRegex(ValueError, "escapes its work directory"):
                process_episode(source, destination, {})
            self.assertEqual(snapshot(source), before)

    def test_raw_to_validated_dataset_with_missing_episode_and_native_contact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "raw"
            ep = source / "episode_001"
            ep.mkdir(parents=True)
            (source / "episode_002").mkdir()
            n = 10
            write_csv(
                ep / "robot.csv",
                ["sample_index", "timestamp", *converter.DEFAULT_ROBOT_COLUMNS[:-2]],
                [[i, 100 + i / 90, *([i / 10] * 7)] for i in range(n)],
            )
            write_csv(
                ep / "tactile_force.csv",
                ["sample_index", "timestamp", *converter.TACTILE_FORCE_COLUMNS],
                [[i, 110 + i / 90, *range(6)] for i in range(n)],
            )
            write_csv(
                ep / "sync_index.csv",
                [
                    "sample_index",
                    "timestamp",
                    "camera_f_video_frame",
                    "camera_l_video_frame",
                ],
                [[i, 100 + i / 90, *([i // 3 if i % 3 == 0 else ""] * 2)] for i in range(n)],
            )
            for key, path in converter.video_sources_for_episode(ep).items():
                if path.name == "defm_change.mp4":
                    continue
                camera = key.startswith("observation.images.")
                imgs = np.zeros((4 if camera else n, 32, 32, 3), np.uint8)
                if path.name == "defm.mp4":
                    if "sensor_left" in key:
                        imgs[3:6, 8:20, 8:20] = 255
                    else:
                        imgs[6:9, 8:20, 8:20] = 255
                write_video(path, 30 if camera else 90, imgs)
            # Existing derivatives in the recording tree must also stay untouched.
            (ep / "robot_change.csv").write_text("previous contact labels\n")
            (ep / "tactile_videos/sensor_left/defm_change.mp4").write_bytes(b"previous enhancement")
            original = snapshot(source)
            work = root / "work"
            out = root / "dataset"
            with self.assertRaisesRegex(ValueError, "missing inputs"):
                pack(source, out, work, "pick up", "local/test", 1, False)
            self.assertFalse(out.exists())
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "tactile_lerobot",
                    str(source),
                    "--output",
                    str(out),
                    "--work-dir",
                    str(work),
                    "--prompt",
                    "pick up",
                    "--repo-id",
                    "local/test",
                    "--workers",
                    "1",
                    "--skip-incomplete",
                ],
                check=True,
            )
            self.assertEqual(snapshot(source), original)
            prepared = work / "prepared/episode_001"
            before_retry = snapshot(prepared)
            pack(source, root / "retried", work, "pick up", "local/test", 1, True)
            self.assertEqual(snapshot(prepared), before_retry)
            self.assertEqual(snapshot(source), original)
            meta = json.loads((out / "meta/source_episodes.json").read_text())
            self.assertEqual(meta["episodes"][0]["tail_rows"], 1)
            self.assertEqual(meta["skipped"][0]["episode"], "episode_002")
            table = pq.read_table(out / "data/chunk-000/file-000.parquet")
            state = np.asarray(table["observation.state"].to_pylist())
            np.testing.assert_equal(state.shape, (3, 3, 15))
            np.testing.assert_equal(
                state[:, :, 7:9],
                np.repeat(np.array([[[0, 0]], [[1, 0]], [[0, 1]]]), 3, axis=1),
            )
            np.testing.assert_equal(table["action"].to_pylist(), state)
            np.testing.assert_allclose(table["timestamp"].to_pylist(), np.arange(3) / 30)
            with self.assertRaises(FileExistsError):
                pack(source, out, work, "pick up", "local/test", 1, True)
            # A modified derivative must fail before the new output becomes visible.
            p = work / "prepared/episode_001/robot_change.csv"
            with p.open("a") as fd:
                fd.write("\n")
            with self.assertRaisesRegex(RuntimeError, "episodes failed"):
                pack(
                    source,
                    root / "invalid",
                    work,
                    "pick up",
                    "local/test",
                    1,
                    True,
                )
            self.assertFalse((root / "invalid").exists())
            self.assertEqual(snapshot(source), original)


if __name__ == "__main__":
    unittest.main()
