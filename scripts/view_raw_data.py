#!/usr/bin/env python3
"""Online frame-by-frame viewer for raw tactile robot episodes."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import threading
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse


CAMERAS = ["camera_f", "camera_l"]
TACTILE_SENSORS = ["sensor_left", "sensor_right"]
TACTILE_STREAMS = ["defm"]
ROBOT_COLUMNS = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "gripper"]
FORCE_SUFFIXES = ("fx", "fy", "fz", "mx", "my", "mz")
WINDOW_SIZE = 3


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def csv_columns(path: Path) -> list[str]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        return next(reader, [])


def as_float(row: dict[str, str], key: str) -> float | None:
    value = row.get(key, "")
    if value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def as_int(row: dict[str, str], key: str) -> int | None:
    value = row.get(key, "")
    if value == "":
        return None
    try:
        return int(float(value))
    except ValueError:
        return None


def safe_float(row: dict[str, str], key: str) -> float:
    value = as_float(row, key)
    return 0.0 if value is None else value


def maybe_probe_video(path: Path) -> dict:
    try:
        import cv2
    except ImportError as exc:
        raise SystemExit("opencv-python is required: python -m pip install opencv-python") from exc

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"exists": path.exists(), "opened": False, "frames": 0, "fps": 0.0, "width": 0, "height": 0}
    meta = {
        "exists": True,
        "opened": True,
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
        "fps": float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
    }
    cap.release()
    return meta


def read_video_frame(path: Path, frame_index: int):
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"failed to open video: {path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"failed to read frame {frame_index} from {path}")
    return frame


def encode_jpg(frame) -> bytes:
    import cv2

    ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise RuntimeError("failed to encode frame as jpg")
    return encoded.tobytes()


def resize_to_width(frame, max_width: int):
    import cv2

    height, width = frame.shape[:2]
    if width <= max_width:
        return frame
    scale = max_width / width
    return cv2.resize(frame, (max_width, int(height * scale)), interpolation=cv2.INTER_AREA)


class RawEpisode:
    def __init__(self, root: Path, index: int, path: Path) -> None:
        self.root = root
        self.index = index
        self.path = path
        self.name = path.name
        self.robot_rows = read_csv(path / "robot.csv")
        self.force_rows = read_csv(path / "tactile_force.csv")
        if not self.force_rows:
            self.force_rows = read_csv(path / "tactile.csv")
        self.sync_rows = read_csv(path / "sync_index.csv")
        if not self.sync_rows:
            self.sync_rows = read_csv(path / "sync.csv")

        robot_cols = csv_columns(path / "robot.csv")
        force_cols = csv_columns(path / "tactile_force.csv") or csv_columns(path / "tactile.csv")
        self.robot_columns = [col for col in ROBOT_COLUMNS if col in robot_cols]
        self.force_columns = [
            col
            for col in force_cols
            if any(col.endswith(f"_{suffix}") or col == suffix for suffix in FORCE_SUFFIXES)
        ]
        self.state_columns = self.robot_columns + self.force_columns

        self.videos = {
            camera: maybe_probe_video(path / "videos" / f"{camera}.mp4")
            for camera in CAMERAS
        }
        self.tactile_videos = {
            sensor: {
                stream: maybe_probe_video(path / "tactile_videos" / sensor / f"{stream}.mp4")
                for stream in TACTILE_STREAMS
            }
            for sensor in TACTILE_SENSORS
        }
        self.camera_frames = min([meta["frames"] for meta in self.videos.values() if meta["frames"]] or [0])
        source_90hz_rows = min(len(self.robot_rows), len(self.force_rows))
        self.length = min(self.camera_frames, source_90hz_rows // WINDOW_SIZE)

    def video_path(self, source: str) -> Path:
        if source in CAMERAS:
            return self.path / "videos" / f"{source}.mp4"
        side, stream = source.split("_", 1)
        sensor = f"sensor_{side}"
        return self.path / "tactile_videos" / sensor / f"{stream}.mp4"

    def frame_indices(self, camera_frame: int) -> list[int]:
        start = camera_frame * WINDOW_SIZE
        return [start + offset for offset in range(WINDOW_SIZE)]

    def rows_for_window(self, camera_frame: int) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
        indices = self.frame_indices(camera_frame)
        robot_rows = [self.robot_rows[i] for i in indices if i < len(self.robot_rows)]
        force_rows = [self.force_rows[i] for i in indices if i < len(self.force_rows)]
        return robot_rows, force_rows

    def values_for_window(self, camera_frame: int) -> list[float]:
        robot_rows, force_rows = self.rows_for_window(camera_frame)
        values: list[float] = []
        for row_index in range(min(len(robot_rows), len(force_rows))):
            values.extend(safe_float(robot_rows[row_index], col) for col in self.robot_columns)
            values.extend(safe_float(force_rows[row_index], col) for col in self.force_columns)
        return values

    def timestamps_for_window(self, camera_frame: int) -> list[float | None]:
        _, force_rows = self.rows_for_window(camera_frame)
        return [as_float(row, "timestamp") for row in force_rows]

    def sync_for_camera_frame(self, camera_frame: int) -> dict:
        sync_index = camera_frame * WINDOW_SIZE
        row = self.sync_rows[sync_index] if sync_index < len(self.sync_rows) else {}
        return {
            "sync_row": sync_index,
            "timestamp": as_float(row, "timestamp"),
            "camera_f_video_frame": as_int(row, "camera_f_video_frame"),
            "camera_f_timestamp": as_float(row, "camera_f_timestamp"),
            "camera_l_video_frame": as_int(row, "camera_l_video_frame"),
            "camera_l_timestamp": as_float(row, "camera_l_timestamp"),
            "sensor_right_fid": as_int(row, "sensor_right_fid"),
            "sensor_left_fid": as_int(row, "sensor_left_fid"),
        }

    def sample(self, camera_frame: int) -> dict:
        if camera_frame < 0 or camera_frame >= self.length:
            raise IndexError(f"frame {camera_frame} out of range 0..{self.length - 1}")
        tactile_frames = self.frame_indices(camera_frame)
        return {
            "episode_index": self.index,
            "episode_name": self.name,
            "episode_length": self.length,
            "frame_index": camera_frame,
            "timestamp": self.timestamps_for_window(camera_frame)[0],
            "sync": self.sync_for_camera_frame(camera_frame),
            "camera": {
                camera: {
                    "frame": camera_frame,
                    "fps": self.videos[camera]["fps"],
                    "frames": self.videos[camera]["frames"],
                }
                for camera in CAMERAS
            },
            "tactile": {
                sensor: {
                    stream: {
                        "frames": tactile_frames,
                        "fps": self.tactile_videos[sensor][stream]["fps"],
                        "total_frames": self.tactile_videos[sensor][stream]["frames"],
                    }
                    for stream in TACTILE_STREAMS
                }
                for sensor in TACTILE_SENSORS
            },
            "state": {
                "shape": [WINDOW_SIZE, len(self.state_columns)],
                "columns": self.state_columns,
                "timestamps": self.timestamps_for_window(camera_frame),
                "values": self.values_for_window(camera_frame),
            },
        }

    def summary(self) -> dict:
        return {
            "index": self.index,
            "name": self.name,
            "length": self.length,
            "camera_frames": self.camera_frames,
            "rows_90hz": min(len(self.robot_rows), len(self.force_rows)),
            "camera": self.videos,
            "tactile": self.tactile_videos,
        }


class RawDataset:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.lock = threading.Lock()
        self.decision_log = data_dir / "qc_decisions.jsonl"
        self.reviewed_names = self.read_reviewed_names()
        all_episode_dirs = sorted(path for path in data_dir.glob("episode_*") if path.is_dir())
        episode_dirs = [
            path
            for path in all_episode_dirs
            if path.name not in self.reviewed_names
        ]
        if not all_episode_dirs:
            raise FileNotFoundError(f"no episode_* directories found under {data_dir}")
        self.episode_paths = episode_dirs
        self.cache: dict[str, RawEpisode] = {}

    def read_reviewed_names(self) -> set[str]:
        if not self.decision_log.exists():
            return set()
        reviewed: set[str] = set()
        with self.decision_log.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                name = record.get("episode_name")
                if isinstance(name, str):
                    reviewed.add(name)
        return reviewed

    def reindex_cache(self) -> None:
        for index, path in enumerate(self.episode_paths):
            episode = self.cache.get(path.name)
            if episode is not None:
                episode.index = index

    def append_decision(self, episode: RawEpisode, action: str) -> None:
        record = {
            "time": datetime.now().isoformat(timespec="seconds"),
            "action": action,
            "episode_name": episode.name,
            "episode_path": episode.path.as_posix(),
        }
        with self.decision_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def episode(self, index: int) -> RawEpisode:
        if index < 0 or index >= len(self.episode_paths):
            raise IndexError(f"episode {index} out of range 0..{len(self.episode_paths) - 1}")
        path = self.episode_paths[index]
        episode = self.cache.get(path.name)
        if episode is None:
            episode = RawEpisode(self.data_dir, index, path)
            self.cache[path.name] = episode
        else:
            episode.index = index
        return episode

    def lightweight_summary(self, index: int, path: Path) -> dict:
        cached = self.cache.get(path.name)
        if cached is not None:
            return cached.summary()
        return {
            "index": index,
            "name": path.name,
            "length": None,
            "camera_frames": None,
            "rows_90hz": None,
            "camera": {},
            "tactile": {},
        }

    def decide(self, index: int, action: str) -> dict:
        if action not in {"pass", "delete"}:
            raise ValueError("action must be pass or delete")
        with self.lock:
            episode = self.episode(index)
            episode_path = episode.path
            if episode_path.parent.resolve() != self.data_dir.resolve():
                raise ValueError(f"refusing to modify path outside dataset root: {episode_path}")
            self.append_decision(episode, action)
            if action == "delete":
                shutil.rmtree(episode_path)
            remaining_paths = [path for path in self.episode_paths if path.name != episode.name and path.exists()]
            self.reviewed_names.add(episode.name)
            self.cache.pop(episode.name, None)
            self.episode_paths = remaining_paths
            self.reindex_cache()
            next_index = min(index, len(self.episode_paths) - 1) if self.episode_paths else None
            return {
                "action": action,
                "episode_name": episode.name,
                "remaining": len(self.episode_paths),
                "next_index": next_index,
            }

    def summary(self) -> dict:
        return {
            "data_dir": self.data_dir.as_posix(),
            "decision_log": self.decision_log.as_posix(),
            "reviewed": len(self.reviewed_names),
            "episodes": [
                self.lightweight_summary(index, path)
                for index, path in enumerate(self.episode_paths)
                if path.exists()
            ],
        }


def html_page() -> bytes:
    return """<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Raw Tactile Data Viewer</title>
  <style>
    :root { color-scheme: light; font-family: Arial, sans-serif; }
    body { margin: 0; background: #f5f6f8; color: #1f2933; }
    header { height: 52px; display: flex; align-items: center; padding: 0 18px; background: #fff; border-bottom: 1px solid #d6dde6; }
    main { padding: 14px 18px 22px; display: grid; gap: 12px; }
    .toolbar { display: flex; flex-wrap: wrap; align-items: end; gap: 10px; padding: 12px; background: #fff; border: 1px solid #d6dde6; border-radius: 8px; }
    label { display: grid; gap: 4px; font-size: 12px; color: #52606d; }
    select, input, button { height: 34px; border: 1px solid #bcccdc; border-radius: 6px; padding: 0 9px; background: #fff; color: #1f2933; }
    input[type=range] { width: min(560px, 75vw); padding: 0; }
    button { cursor: pointer; min-width: 38px; }
    button.primary { background: #1769aa; color: #fff; border-color: #1769aa; }
    button.pass { background: #0f8b5f; color: #fff; border-color: #0f8b5f; font-weight: 700; }
    button.delete { background: #b42318; color: #fff; border-color: #b42318; font-weight: 700; }
    button:disabled { cursor: wait; opacity: 0.65; }
    .status { min-height: 18px; color: #52606d; font-size: 13px; }
    .stats { display: grid; grid-template-columns: repeat(6, minmax(110px, 1fr)); gap: 10px; }
    .stat { background: #fff; border: 1px solid #d6dde6; border-radius: 8px; padding: 9px 10px; font-size: 12px; color: #52606d; }
    .stat strong { display: block; color: #1f2933; font-size: 18px; margin-top: 3px; }
    .camera-grid { display: grid; grid-template-columns: repeat(2, minmax(180px, 1fr)); gap: 10px; max-width: 760px; }
    .camera-grid .panel { padding: 8px; }
    .camera-grid img { max-height: 240px; }
    .tactile-grid { display: grid; grid-template-columns: repeat(2, minmax(360px, 1fr)); gap: 14px; }
    .frames { display: grid; grid-template-columns: repeat(3, minmax(180px, 1fr)); gap: 10px; }
    .defm-panel img { min-height: 260px; }
    .panel { background: #fff; border: 1px solid #d6dde6; border-radius: 8px; padding: 10px; min-width: 0; }
    .panel h2 { margin: 0 0 8px; font-size: 15px; font-weight: 700; }
    .panel h3 { margin: 0 0 8px; font-size: 13px; color: #52606d; font-weight: 700; }
    .tile { display: grid; gap: 5px; }
    .caption { font-size: 12px; color: #52606d; min-height: 16px; }
    img { width: 100%; background: #111827; border-radius: 6px; aspect-ratio: 4 / 3; object-fit: contain; display: block; }
    .table-wrap { overflow: auto; max-height: 360px; border: 1px solid #d6dde6; border-radius: 6px; }
    table { border-collapse: collapse; width: max-content; min-width: 100%; font-size: 12px; }
    th, td { border-bottom: 1px solid #e8edf3; border-right: 1px solid #e8edf3; padding: 5px 7px; text-align: right; white-space: nowrap; }
    th { position: sticky; top: 0; background: #edf2f7; z-index: 1; }
    td:first-child, th:first-child { position: sticky; left: 0; background: #f8fafc; text-align: left; z-index: 2; }
    pre { margin: 0; max-height: 260px; overflow: auto; white-space: pre-wrap; font-size: 12px; line-height: 1.45; }
    @media (max-width: 920px) { .stats, .camera-grid, .tactile-grid, .frames { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <header><strong>Raw Tactile Data Viewer</strong></header>
  <main>
    <section class="toolbar">
      <label>Episode <select id="episode"></select></label>
      <button id="prev">Prev</button>
      <button id="next">Next</button>
      <button id="play" class="primary">Play</button>
      <label>Frame <input id="frame" type="number" min="0" value="0"></label>
      <label>Seek <input id="seek" type="range" min="0" value="0"></label>
      <label>Play Hz <input id="rate" type="number" min="1" max="30" value="10"></label>
      <button id="load">Load</button>
      <button id="passEpisode" class="pass">通过保留</button>
      <button id="deleteEpisode" class="delete">不通过删除</button>
      <div id="qcStatus" class="status"></div>
    </section>
    <section class="stats">
      <div class="stat">待检数据<strong id="remainingEpisodes">-</strong></div>
      <div class="stat">Episode frames<strong id="episodeFrames">-</strong></div>
      <div class="stat">Camera frame<strong id="cameraFrame">-</strong></div>
      <div class="stat">Tactile frames<strong id="tactileFrames">-</strong></div>
      <div class="stat">Timestamp<strong id="timestamp">-</strong></div>
      <div class="stat">State shape<strong id="stateShape">-</strong></div>
    </section>
    <section class="camera-grid">
      <div class="panel"><h2>camera_f 30Hz</h2><img id="cameraF"></div>
      <div class="panel"><h2>camera_l 30Hz</h2><img id="cameraL"></div>
    </section>
    <section class="panel defm-panel"><h2>defm</h2><div class="tactile-grid"><div><h3>sensor_left 90Hz</h3><div class="frames"><div class="tile"><img id="leftDefm0"><div id="leftDefmCap0" class="caption"></div></div><div class="tile"><img id="leftDefm1"><div id="leftDefmCap1" class="caption"></div></div><div class="tile"><img id="leftDefm2"><div id="leftDefmCap2" class="caption"></div></div></div></div><div><h3>sensor_right 90Hz</h3><div class="frames"><div class="tile"><img id="rightDefm0"><div id="rightDefmCap0" class="caption"></div></div><div class="tile"><img id="rightDefm1"><div id="rightDefmCap1" class="caption"></div></div><div class="tile"><img id="rightDefm2"><div id="rightDefmCap2" class="caption"></div></div></div></div></div></section>
    <section class="panel">
      <h2>state: robot + tactile force, 3 rows at 90Hz</h2>
      <div id="stateTable" class="table-wrap"></div>
    </section>
    <section class="panel">
      <h2>sync</h2>
      <pre id="sync"></pre>
    </section>
  </main>
<script>
let dataset = null;
let sample = null;
let timer = null;
let playing = false;

function fmt(value) {
  if (value === null || value === undefined) return "-";
  if (typeof value !== "number") return value;
  return Math.abs(value) >= 1000 ? value.toFixed(3) : value.toFixed(6);
}
function selectedEpisode() {
  return Number(document.getElementById("episode").value || 0);
}
function selectedFrame() {
  return Number(document.getElementById("frame").value || 0);
}
function maxFrame() {
  const episode = dataset.episodes[selectedEpisode()];
  if (!episode || episode.length === null || episode.length === undefined) return 0;
  return Math.max(0, episode.length - 1);
}
function imageUrl(source, offset = 0) {
  return `/api/frame.jpg?episode=${selectedEpisode()}&frame=${selectedFrame()}&source=${source}&offset=${offset}&_=${Date.now()}`;
}
function setImage(id, url) {
  const img = document.getElementById(id);
  img.onerror = () => {
    document.getElementById("qcStatus").textContent = "图片加载失败，请查看启动器日志中的 OpenCV/视频路径错误";
  };
  img.src = url;
}
function setFrame(value) {
  const frame = Math.max(0, Math.min(maxFrame(), value));
  document.getElementById("frame").value = frame;
  document.getElementById("seek").value = frame;
}
function renderTable(block) {
  const rows = block.shape[0];
  const cols = block.shape[1];
  let html = "<table><thead><tr><th>row</th><th>timestamp</th>";
  for (const col of block.columns) html += `<th>${col}</th>`;
  html += "</tr></thead><tbody>";
  for (let r = 0; r < rows; r++) {
    html += `<tr><td>${r}</td><td>${fmt(block.timestamps[r])}</td>`;
    for (let c = 0; c < cols; c++) html += `<td>${fmt(block.values[r * cols + c])}</td>`;
    html += "</tr>";
  }
  html += "</tbody></table>";
  document.getElementById("stateTable").innerHTML = html;
}
async function loadDataset() {
  const res = await fetch("/api/episodes");
  dataset = await res.json();
  const select = document.getElementById("episode");
  select.innerHTML = "";
  if (!dataset.episodes.length) {
    document.getElementById("qcStatus").textContent = "全部数据已质检完成";
    document.getElementById("remainingEpisodes").textContent = "0";
    document.getElementById("stateTable").innerHTML = "";
    document.getElementById("sync").textContent = "";
    return;
  }
  for (const episode of dataset.episodes) {
    const option = document.createElement("option");
    option.value = episode.index;
    const frames = episode.length === null || episode.length === undefined ? "未加载" : `${episode.length} frames`;
    option.textContent = `${episode.index}: ${episode.name} (${frames})`;
    select.appendChild(option);
  }
  configureEpisode();
  await loadSample();
}
function configureEpisode() {
  const episode = dataset.episodes[selectedEpisode()];
  document.getElementById("remainingEpisodes").textContent = dataset.episodes.length;
  const max = episode.length === null || episode.length === undefined ? 0 : Math.max(0, episode.length - 1);
  document.getElementById("seek").max = max;
  document.getElementById("frame").max = max;
  setFrame(0);
}
async function loadSample() {
  const res = await fetch(`/api/sample?episode=${selectedEpisode()}&frame=${selectedFrame()}`);
  sample = await res.json();
  if (!res.ok) {
    document.getElementById("sync").textContent = JSON.stringify(sample, null, 2);
    return;
  }
  dataset.episodes[selectedEpisode()].length = sample.episode_length;
  document.getElementById("seek").max = Math.max(0, sample.episode_length - 1);
  document.getElementById("frame").max = Math.max(0, sample.episode_length - 1);
  setImage("cameraF", imageUrl("camera_f"));
  setImage("cameraL", imageUrl("camera_l"));
  const leftFrames = sample.tactile.sensor_left.defm.frames;
  const rightFrames = sample.tactile.sensor_right.defm.frames;
  for (let i = 0; i < 3; i++) {
    setImage(`leftDefm${i}`, imageUrl("left_defm", i));
    setImage(`rightDefm${i}`, imageUrl("right_defm", i));
    document.getElementById(`leftDefmCap${i}`).textContent = `defm frame ${leftFrames[i]}`;
    document.getElementById(`rightDefmCap${i}`).textContent = `defm frame ${rightFrames[i]}`;
  }
  document.getElementById("episodeFrames").textContent = sample.episode_length;
  document.getElementById("cameraFrame").textContent = sample.frame_index;
  document.getElementById("tactileFrames").textContent = leftFrames.join(", ");
  document.getElementById("timestamp").textContent = fmt(sample.timestamp);
  document.getElementById("stateShape").textContent = sample.state.shape.join(" x ");
  document.getElementById("sync").textContent = JSON.stringify(sample.sync, null, 2);
  renderTable(sample.state);
}
function setQcBusy(busy) {
  document.getElementById("passEpisode").disabled = busy;
  document.getElementById("deleteEpisode").disabled = busy;
}
async function decideEpisode(action) {
  stopPlayback();
  setQcBusy(true);
  const episodeIndex = selectedEpisode();
  const episodeName = dataset.episodes[episodeIndex]?.name || "";
  document.getElementById("qcStatus").textContent = action === "pass" ? "已通过，正在切换..." : "正在删除并切换...";
  try {
    const res = await fetch("/api/qc", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({episode: episodeIndex, action})
    });
    const payload = await res.json();
    if (!res.ok) throw new Error(payload.error || "QC request failed");
    await loadDataset();
    if (payload.next_index !== null && dataset.episodes.length) {
      document.getElementById("episode").value = String(payload.next_index);
      configureEpisode();
      await loadSample();
    }
    document.getElementById("qcStatus").textContent = `${episodeName} 已处理，剩余 ${payload.remaining}`;
  } catch (error) {
    document.getElementById("qcStatus").textContent = `质检操作失败: ${error.message}`;
  } finally {
    setQcBusy(false);
  }
}
function stopPlayback() {
  playing = false;
  if (timer) clearTimeout(timer);
  timer = null;
  document.getElementById("play").textContent = "Play";
}
async function playStep() {
  if (!playing) return;
  const nextFrame = selectedFrame() + 1;
  if (nextFrame > maxFrame()) {
    stopPlayback();
    return;
  }
  setFrame(nextFrame);
  await loadSample();
  if (!playing) return;
  const delay = 1000 / Math.max(1, Number(document.getElementById("rate").value || 10));
  timer = setTimeout(playStep, delay);
}
function togglePlayback() {
  if (playing) {
    stopPlayback();
    return;
  }
  playing = true;
  const play = document.getElementById("play");
  play.textContent = "Pause";
  timer = setTimeout(playStep, 0);
}
document.getElementById("episode").onchange = async () => { stopPlayback(); configureEpisode(); await loadSample(); };
document.getElementById("load").onclick = loadSample;
document.getElementById("prev").onclick = async () => { setFrame(selectedFrame() - 1); await loadSample(); };
document.getElementById("next").onclick = async () => { setFrame(selectedFrame() + 1); await loadSample(); };
document.getElementById("play").onclick = togglePlayback;
document.getElementById("passEpisode").onclick = () => decideEpisode("pass");
document.getElementById("deleteEpisode").onclick = () => decideEpisode("delete");
document.getElementById("seek").oninput = async event => { setFrame(Number(event.target.value)); await loadSample(); };
document.getElementById("frame").addEventListener("keydown", async event => {
  if (event.key === "Enter") { setFrame(selectedFrame()); await loadSample(); }
});
loadDataset();
</script>
</body>
</html>
""".encode("utf-8")


class ViewerHandler(BaseHTTPRequestHandler):
    dataset: RawDataset

    def write_body(self, body: bytes) -> bool:
        try:
            self.wfile.write(body)
            return True
        except (BrokenPipeError, ConnectionResetError):
            return False

    def send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
        except (BrokenPipeError, ConnectionResetError):
            return
        self.write_body(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            body = html_page()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.write_body(body)
            return

        if parsed.path == "/api/episodes":
            self.send_json(self.dataset.summary())
            return

        if parsed.path == "/api/sample":
            query = parse_qs(parsed.query)
            try:
                episode_index = int(query.get("episode", ["0"])[0])
                frame_index = int(query.get("frame", ["0"])[0])
                self.send_json(self.dataset.episode(episode_index).sample(frame_index))
            except Exception as exc:
                self.send_json({"error": str(exc)}, status=400)
            return

        if parsed.path == "/api/frame.jpg":
            query = parse_qs(parsed.query)
            try:
                episode_index = int(query.get("episode", ["0"])[0])
                frame_index = int(query.get("frame", ["0"])[0])
                offset = int(query.get("offset", ["0"])[0])
                source = query.get("source", ["camera_f"])[0]
                episode = self.dataset.episode(episode_index)
                if source in CAMERAS:
                    video_frame = frame_index
                    frame = resize_to_width(read_video_frame(episode.video_path(source), video_frame), 480)
                else:
                    video_frame = episode.frame_indices(frame_index)[offset]
                    frame = read_video_frame(episode.video_path(source), video_frame)
                body = encode_jpg(frame)
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.write_body(body)
            except Exception as exc:
                self.send_json({"error": str(exc)}, status=400)
            return

        self.send_error(404)

    def handle(self) -> None:
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError):
            return

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/qc":
            try:
                content_length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(content_length) or b"{}")
                episode_index = int(payload.get("episode", 0))
                action = str(payload.get("action", ""))
                self.send_json(self.dataset.decide(episode_index, action))
            except Exception as exc:
                self.send_json({"error": str(exc)}, status=400)
            return

        self.send_error(404)

    def log_message(self, fmt: str, *args) -> None:
        return


def run_viewer(data_dir: Path, host: str, port: int, open_browser: bool) -> None:
    dataset = RawDataset(data_dir)

    class BoundViewerHandler(ViewerHandler):
        pass

    BoundViewerHandler.dataset = dataset
    try:
        server = ThreadingHTTPServer((host, port), BoundViewerHandler)
    except OSError as exc:
        if exc.errno in {98, 48}:
            raise SystemExit(f"{host}:{port} is already in use; choose another port with --port") from exc
        raise

    url = f"http://{host}:{server.server_port}"
    print(f"viewer: {url}", flush=True)
    print(f"episodes: {len(dataset.episode_paths)} from {data_dir}", flush=True)
    if open_browser:
        threading.Timer(0.3, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("viewer stopped")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"), help="directory containing episode_* folders")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7800)
    parser.add_argument("--open-browser", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_viewer(args.data, args.host, args.port, args.open_browser)


if __name__ == "__main__":
    main()
