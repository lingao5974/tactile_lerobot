"""Regression checks for contact, video copying and 30/90 Hz alignment."""

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tactile_lerobot import converter


class ContactPackagingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.episode = self.root / "episode_test"
        self.episode.mkdir()
        self.robot_columns = converter.DEFAULT_ROBOT_COLUMNS
        self.columns = self.robot_columns + converter.TACTILE_FORCE_COLUMNS
        self.robot_rows = []
        self.force_rows = []
        for i in range(12):
            robot = {name: i + j / 10 for j, name in enumerate(self.robot_columns)}
            robot.update(timestamp=10 + i / 90, left_contact=i % 2, right_contact=(i // 2) % 2)
            self.robot_rows.append(robot)
            force = {name: 100 + i + j / 10 for j, name in enumerate(converter.TACTILE_FORCE_COLUMNS)}
            force["timestamp"] = 10 + i / 90
            self.force_rows.append(force)
        self.write_csv(self.episode / "robot_change.csv", self.robot_rows)
        self.write_csv(self.episode / "tactile_force.csv", self.force_rows)
        for key, path in converter.video_sources_for_episode(self.episode).items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(key.encode())

    def write_csv(self, path, rows):
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def validate(self):
        return converter.validate_episode_data(
            self.episode,
            "robot_change.csv",
            self.robot_columns,
            "tactile_force.csv",
            converter.TACTILE_FORCE_COLUMNS,
            "same",
            3,
        )

    def test_defaults_select_processed_robot_and_contacts(self):
        self.assertEqual(converter.DEFAULT_ROBOT_COLUMNS[-2:], ["left_contact", "right_contact"])
        self.assertTrue(self.validate()[0])

    def test_invalid_contact_missing_column_and_video_are_reported(self):
        self.robot_rows[3]["left_contact"] = 0.5
        self.write_csv(self.episode / "robot_change.csv", self.robot_rows)
        valid, reason = self.validate()
        self.assertFalse(valid)
        self.assertIn("contact must be 0 or 1", reason)
        for row in self.robot_rows:
            del row["left_contact"]
        self.write_csv(self.episode / "robot_change.csv", self.robot_rows)
        valid, reason = self.validate()
        self.assertFalse(valid)
        self.assertIn("missing columns=['left_contact']", reason)
        (self.episode / "tactile_videos/sensor_left/defm_change.mp4").unlink()
        self.assertIn("defm_change.mp4", self.validate()[1])

    def test_contacts_follow_state_and_action_windows(self):
        for mode, chunk in [("same", 3), ("next", 6)]:
            with self.subTest(mode=mode), patch("tactile_lerobot.converter.video_meta_for_episode", return_value={}):
                rows, meta = converter.build_episode_rows(
                    self.episode,
                    0,
                    0,
                    mode,
                    chunk,
                    "test",
                    "robot_change.csv",
                    self.robot_columns,
                    "tactile_force.csv",
                    converter.TACTILE_FORCE_COLUMNS,
                )
                self.assertEqual(meta["state_dim"], 45)
                self.assertEqual(meta["action_dim"], chunk * 15)
                for row_index, row in enumerate(rows):
                    for key, start, length in [
                        ("observation.state", row_index * 3, 3),
                        ("action", row_index * 3 + (3 if mode == "next" else 0), chunk),
                    ]:
                        matrix = converter.reshape(row[key], 15)
                        self.assertEqual(len(matrix), length)
                        for offset, vector in enumerate(matrix):
                            source = start + offset
                            expected = [self.robot_rows[source][col] for col in self.robot_columns]
                            expected += [self.force_rows[source][col] for col in converter.TACTILE_FORCE_COLUMNS]
                            self.assertEqual(vector, expected)
                converted = converter.lerobot_v3_rows(rows, 15)
                self.assertEqual(len(converted[0]["observation.state"]), 3)
                self.assertEqual(len(converted[0]["action"]), chunk)

    def test_original_and_changed_video_bytes_are_retained(self):
        output = self.root / "copied"
        converter.copy_lerobot_v3_videos(output, self.episode, 0)
        videos = list(output.glob("videos/*/chunk-000/*.mp4"))
        self.assertEqual(len(videos), 12)
        for key, source in converter.video_sources_for_episode(self.episode).items():
            self.assertEqual((output / "videos" / key / "chunk-000/file-000.mp4").read_bytes(), source.read_bytes())

    def test_video_timestamps_ignore_capture_clock_drift_and_reset_per_episode(self):
        for episode_index, global_index, clock_origin in [(0, 0, 10.0), (7, 500, 87250.0)]:
            with self.subTest(episode_index=episode_index):
                # A strictly increasing capture clock with a slower rate and
                # alternating jitter must not change which CFR frame is loaded.
                for i, force in enumerate(self.force_rows):
                    force["timestamp"] = clock_origin + i / 75 + (i % 2) * 0.001
                self.write_csv(self.episode / "tactile_force.csv", self.force_rows)
                source_csv = {
                    name: (self.episode / name).read_bytes() for name in ["robot_change.csv", "tactile_force.csv"]
                }
                with patch("tactile_lerobot.converter.video_meta_for_episode", return_value={}):
                    rows, _ = converter.build_episode_rows(
                        self.episode,
                        episode_index,
                        global_index,
                        "same",
                        3,
                        "test",
                        "robot_change.csv",
                        self.robot_columns,
                        "tactile_force.csv",
                        converter.TACTILE_FORCE_COLUMNS,
                    )
                converted = converter.lerobot_v3_rows(rows, 15)
                self.assertEqual(converted[0]["timestamp"], 0.0)
                self.assertNotAlmostEqual(
                    rows[-1]["timestamp"] - rows[0]["timestamp"],
                    converted[-1]["timestamp"],
                )
                for i, (source, output) in enumerate(zip(rows, converted, strict=True)):
                    self.assertEqual(output["episode_index"], episode_index)
                    self.assertEqual(output["index"], global_index + i)
                    self.assertEqual(output["frame_index"], i)
                    self.assertAlmostEqual(output["timestamp"], i / 30)
                    self.assertEqual(round(output["timestamp"] * 30), i)
                    self.assertEqual(round(output["timestamp"] * 90), i * 3)
                    self.assertEqual(source["timestamp"], self.force_rows[i * 3]["timestamp"])
                    self.assertEqual(
                        source["observation.state_timestamps"],
                        [row["timestamp"] for row in self.force_rows[i * 3 : i * 3 + 3]],
                    )
                    self.assertEqual(source["action_timestamps"], source["observation.state_timestamps"])
                    self.assertEqual(output["observation.state"], converter.reshape(source["observation.state"], 15))
                    self.assertEqual(output["action"], converter.reshape(source["action"], 15))
                for name, original_bytes in source_csv.items():
                    self.assertEqual((self.episode / name).read_bytes(), original_bytes)

    def test_video_timestamps_keep_frame_origin_when_converting_row_slice(self):
        with patch("tactile_lerobot.converter.video_meta_for_episode", return_value={}):
            rows, _ = converter.build_episode_rows(
                self.episode,
                3,
                200,
                "same",
                3,
                "test",
                "robot_change.csv",
                self.robot_columns,
                "tactile_force.csv",
                converter.TACTILE_FORCE_COLUMNS,
            )
        converted = converter.lerobot_v3_rows(rows[1:], 15)
        self.assertEqual(converted[0]["frame_index"], 1)
        self.assertAlmostEqual(converted[0]["timestamp"], 1 / 30)

    def complete_output(self):
        output = self.root / "output"
        for relative in [
            "meta/tasks.parquet",
            "meta/stats.json",
            "meta/episodes/chunk-000/file-000.parquet",
            "data/chunk-000/file-000.parquet",
        ]:
            path = output / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        features = {
            key: {"dtype": "float32", "shape": [3, 15], "names": [None, self.columns]}
            for key in ["observation.state", "action"]
        }
        for key in converter.video_sources_for_episode(self.episode):
            features[key] = {"dtype": "video"}
        info = {"codebase_version": "v3.0", "total_episodes": 1, "total_frames": 4, "features": features}
        converter.write_json(output / "meta/info.json", info)
        converter.copy_lerobot_v3_videos(output, self.episode, 0)
        return output, info

    def test_old_schemas_and_missing_enhanced_video_force_repackaging(self):
        output, info = self.complete_output()
        self.assertTrue(converter.output_is_complete(output)[0])
        info["features"]["action"]["names"] = [None, self.columns[:7] + self.columns[9:]]
        converter.write_json(output / "meta/info.json", info)
        self.assertIn("action schema changed", converter.output_is_complete(output)[1])
        info["features"]["action"]["names"] = [None, self.columns]
        del info["features"]["observation.tactile_videos.sensor_left.defm_change"]
        converter.write_json(output / "meta/info.json", info)
        self.assertIn("missing video features", converter.output_is_complete(output)[1])


if __name__ == "__main__":
    unittest.main()
