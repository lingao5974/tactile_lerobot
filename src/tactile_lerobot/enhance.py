#!/usr/bin/env python3
"""Enhance raw episode defm streams and append aligned binary contact labels."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import multiprocessing
import os
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2

from .converter import CAMERAS

ENHANCEMENT = {
    "noise_threshold": 20,
    "min_feature_area": 2,
    "gain": 4.0,
    "gamma": 0.7,
    "point_radius": 2,
}
CONTACT = {"diff_threshold": 18, "min_blob_area": 2, "min_contact_pixels": 6}
VIDEO_ENCODING = {
    "codec": "libx264",
    "preset": "veryfast",
    "crf": 18,
    "pixel_format": "yuv420p",
    "threads": 1,
}
SIDES = ("left", "right")
INPUT_NAMES = (
    "robot.csv",
    *(f"tactile_videos/sensor_{side}/defm.mp4" for side in SIDES),
)
OUTPUT_NAMES = (
    "robot_change.csv",
    *(f"tactile_videos/sensor_{side}/defm_change.mp4" for side in SIDES),
)


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(data)
    return result.hexdigest()


def atomic_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def validate_clocks(episode):
    counts = []
    for name in ("robot.csv", "tactile_force.csv", "sync_index.csv"):
        with (episode / name).open(newline="", encoding="utf-8-sig") as f:
            previous = -math.inf
            count = 0
            for i, row in enumerate(csv.DictReader(f)):
                timestamp = float(row["timestamp"])
                if int(row["sample_index"]) != i or not math.isfinite(timestamp) or timestamp < previous:
                    raise ValueError(f"Invalid sample index or clock: {episode.name}/{name} row {i}")
                if name == "sync_index.csv":
                    expected = str(i // 3) if i % 3 == 0 else ""
                    for camera in CAMERAS:
                        if row[f"{camera}_video_frame"] != expected:
                            raise ValueError(f"Unexpected camera alignment: {episode.name}/{camera} row {i}")
                previous = timestamp
                count += 1
        counts.append(count)
    if len(set(counts)) != 1 or counts[0] < 3:
        raise ValueError(f"Unaligned CSV row counts: {episode} {counts}")
    return counts[0]


def source_manifest(episode):
    result = {}
    for name in INPUT_NAMES:
        path = episode / name
        stat = path.stat()
        result[name] = {
            "bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "sha256": sha256(path),
        }
    return result


def open_video(path):
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    if not capture.isOpened():
        raise ValueError(f"Cannot decode video: {path}")
    return capture


def video_info(capture):
    return {
        "width": round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": capture.get(cv2.CAP_PROP_FPS),
        "frames": round(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
    }


def verify_outputs(source, destination, summary, *, decode=True):

    if summary["enhancement"] != ENHANCEMENT or summary["contact"] != CONTACT:
        raise ValueError("Saved enhancement/contact settings differ from the VTLA profile")
    if source_manifest(source) != summary["inputs"]:
        raise ValueError(f"Original inputs changed: {source}")
    with (source / "robot.csv").open(newline="") as stream:
        original = list(csv.reader(stream))
    with (destination / "robot_change.csv").open(newline="") as stream:
        changed = list(csv.reader(stream))
    if changed[0] != original[0] + ["left_contact", "right_contact"] or len(changed) != len(original):
        raise ValueError("Output CSV columns/row count mismatch")
    counts = {"left": 0, "right": 0, "both": 0}
    for before, after in zip(original[1:], changed[1:], strict=True):
        if after[:-2] != before or any(value not in ("0", "1") for value in after[-2:]):
            raise ValueError("Original CSV values changed or invalid contact labels")
        for index, side in enumerate(SIDES):
            counts[side] += int(after[-2 + index])
        counts["both"] += int(after[-2:] == ["1", "1"])
    if counts != summary["contact_rows"] or changed[1][-2:] != ["0", "0"]:
        raise ValueError("Contact count or initial baseline mismatch")
    for side in SIDES:
        capture = open_video(destination / f"tactile_videos/sensor_{side}/defm_change.mp4")
        try:
            expected, actual = summary["videos"][side], video_info(capture)
            if any(actual[key] != expected[key] for key in ("width", "height", "frames")) or not math.isclose(
                actual["fps"], expected["fps"], abs_tol=1e-5
            ):
                raise ValueError(f"Video metadata mismatch: {side}")
            if decode:
                frames = 0
                while True:
                    ok, image = capture.read()
                    if not ok:
                        break
                    if image.shape != (expected["height"], expected["width"], 3):
                        raise ValueError("Output frame dimensions changed")
                    frames += 1
                if frames != len(original) - 1:
                    raise ValueError(f"Output decode ended early: {frames}/{len(original) - 1}")
        finally:
            capture.release()
    if {name: sha256(destination / name) for name in OUTPUT_NAMES} != summary["output_sha256"]:
        raise ValueError("Output checksums changed")
    return counts


def process_episode(source, destination, package_signature):

    from tactile_overlay import DefmEnhancementConfig, OverlayConfig, TactileProcessor

    raw, target = source.resolve(), destination.resolve()
    if target.is_relative_to(raw) or raw.is_relative_to(target):
        raise ValueError(f"Enhancement output overlaps the raw episode: {destination}")
    if not target.is_relative_to(destination.parent.resolve()) or any(
        not (destination / name).resolve().is_relative_to(target) for name in (*OUTPUT_NAMES, "processing_summary.json")
    ):
        raise ValueError(f"Enhancement output escapes its work directory: {destination}")
    begun = time.monotonic()
    validate_clocks(source)
    inputs = source_manifest(source)
    contract = {
        "inputs": inputs,
        "enhancement": ENHANCEMENT,
        "contact": CONTACT,
        "encoding": VIDEO_ENCODING,
        "package": package_signature,
    }
    signature = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    marker = destination / "processing_summary.json"
    if marker.exists():
        saved = json.loads(marker.read_text())
        if saved.get("signature") == signature:
            verify_outputs(source, destination, saved)
            return {
                "episode": source.name,
                "worker_pid": os.getpid(),
                "status": "skipped_verified",
                "rows": saved["rows"],
                "contact_rows": saved["contact_rows"],
                "seconds": round(time.monotonic() - begun, 3),
            }
        raise ValueError(f"Existing processing profile differs: {marker}")
    with (source / "robot.csv").open(newline="") as stream:
        reader = csv.reader(stream)
        header, rows = next(reader), list(reader)
    if (
        not rows
        or "left_contact" in header
        or "right_contact" in header
        or any(len(row) != len(header) for row in rows)
    ):
        raise ValueError("Empty or invalid original robot.csv")
    destination.mkdir(parents=True, exist_ok=True)
    captures, encoders, specs = {}, {}, {}
    contacts = []
    processor = TactileProcessor(
        OverlayConfig(**CONTACT),
        color_order="BGR",
        enhancement=DefmEnhancementConfig(**ENHANCEMENT),
        outputs=("features",),
    )
    try:
        with (
            tempfile.TemporaryDirectory(prefix=".defm_contact_", dir=destination) as temporary_dir,
            ExitStack() as stack,
        ):
            temporary = Path(temporary_dir)
            logs = {}
            for side in SIDES:
                capture = captures[side] = open_video(source / f"tactile_videos/sensor_{side}/defm.mp4")
                info = specs[side] = video_info(capture)
                if info["frames"] != len(rows) or info["fps"] <= 0:
                    raise ValueError(
                        f"Input video/robot alignment mismatch: {source.name} {side} {info} csv={len(rows)}"
                    )
                if side == "right" and not math.isclose(info["fps"], specs["left"]["fps"], abs_tol=1e-5):
                    raise ValueError("Left/right source frame rates differ")
                output = temporary / f"tactile_videos/sensor_{side}/defm_change.mp4"
                output.parent.mkdir(parents=True)
                logs[side] = stack.enter_context((temporary / (side + ".ffmpeg.log")).open("w+b"))
                encoders[side] = subprocess.Popen(
                    [
                        "ffmpeg",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-nostdin",
                        "-f",
                        "rawvideo",
                        "-pixel_format",
                        "bgr24",
                        "-video_size",
                        f"{info['width']}x{info['height']}",
                        "-framerate",
                        f"{info['fps']:.12g}",
                        "-i",
                        "pipe:0",
                        "-an",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "veryfast",
                        "-crf",
                        "18",
                        "-threads",
                        "1",
                        "-pix_fmt",
                        "yuv420p",
                        "-movflags",
                        "+faststart",
                        "-n",
                        str(output),
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=logs[side],
                )
            try:
                for index in range(len(rows)):
                    images = []
                    for side in SIDES:
                        ok, image = captures[side].read()
                        if not ok:
                            raise ValueError(f"Input video ended early: {side} frame {index}")
                        images.append(image)
                    result = processor(*images)
                    contacts.append([result["contact"][side] for side in SIDES])
                    for side in SIDES:
                        encoders[side].stdin.write(result["defm"][side]["features"].tobytes())
                for side in SIDES:
                    if captures[side].read()[0]:
                        raise ValueError(f"Input video contains extra frames: {side}")
                    encoders[side].stdin.close()
                for side in SIDES:
                    if encoders[side].wait(timeout=90):
                        logs[side].seek(0)
                        raise RuntimeError(logs[side].read().decode(errors="replace"))
            except BrokenPipeError as error:
                details = []
                for side in SIDES:
                    logs[side].seek(0)
                    details.append(logs[side].read().decode(errors="replace"))
                raise RuntimeError("ffmpeg pipe failed: " + " | ".join(details)) from error
            with (temporary / "robot_change.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow([*header, "left_contact", "right_contact"])
                for row, bits in zip(rows, contacts, strict=True):
                    writer.writerow(row + bits)
            counts = {side: sum(bits[i] for bits in contacts) for i, side in enumerate(SIDES)}
            counts["both"] = sum(bits == [1, 1] for bits in contacts)
            summary = {
                "signature": signature,
                "source": str(source),
                "destination": str(destination),
                "rows": len(rows),
                **contract,
                "baseline": "Each side uses its own frame 0 as non-contact reference",
                "alignment": "video frame i = robot.csv row i (zero-based data rows, excluding header)",
                "enhancement_output": "features (elliptical dilation after fixed tone curve)",
                "contact_rows": counts,
                "videos": specs,
                "output_sha256": {name: sha256(temporary / name) for name in OUTPUT_NAMES},
            }
            verify_outputs(source, temporary, summary)
            for name in OUTPUT_NAMES:
                target = destination / name
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(temporary / name, target)
            summary["elapsed_seconds"] = round(time.monotonic() - begun, 3)
            atomic_json(marker, summary)
    finally:
        for encoder in encoders.values():
            if encoder.poll() is None:
                encoder.kill()
                encoder.wait()
            if encoder.stdin and not encoder.stdin.closed:
                encoder.stdin.close()
        for capture in captures.values():
            capture.release()
    return {
        "episode": source.name,
        "worker_pid": os.getpid(),
        "status": "ok",
        "rows": len(rows),
        "contact_rows": counts,
        "seconds": round(time.monotonic() - begun, 3),
    }


def package_signature():
    package = Path(__file__).resolve().parents[1] / "tactile_overlay"
    return {p.name: sha256(p) for p in sorted(package.glob("*.py"))}


def automatic_workers():
    """Budget roughly three CPU threads per episode: processing plus two encoders."""
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            cpus = min(cpus, max(1, math.ceil(int(quota) / int(period))))
    except (OSError, ValueError, ZeroDivisionError):
        pass
    return max(1, min(16, cpus // 3))


@contextmanager
def single_threaded_workers():
    # Spawn inherits these values before importing OpenCV/NumPy in each worker.
    names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    previous = {name: os.environ.get(name) for name in names}
    try:
        os.environ.update(dict.fromkeys(names, "1"))
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def enhance_batch(source, prepared, workers, episodes):
    """Validate and enhance independent episodes in separate CPU processes."""
    source, prepared = Path(source).resolve(), Path(prepared).resolve()
    if source == prepared or source in prepared.parents or prepared in source.parents:
        raise ValueError("Raw and prepared directories must be separate")
    if not episodes or workers < 0:
        raise ValueError("Expected episode_* directories and nonnegative workers (0=auto)")
    workers = min(workers or automatic_workers(), len(episodes))
    prepared.mkdir(parents=True, exist_ok=True)
    signature = package_signature()
    results = []
    begun = time.monotonic()
    report_path = prepared / "enhancement_report.json"
    print(f"Enhancement: {len(episodes)} episodes, {workers} CPU processes; one thread per decoder/encoder", flush=True)
    with (
        single_threaded_workers(),
        ProcessPoolExecutor(
            max_workers=workers,
            initializer=cv2.setNumThreads,
            initargs=(1,),
            mp_context=multiprocessing.get_context("spawn"),
        ) as pool,
    ):
        futures = {pool.submit(process_episode, ep, prepared / ep.name, signature): ep for ep in episodes}
        for future in as_completed(futures):
            ep = futures[future]
            try:
                results.append(future.result())
            except Exception as error:  # noqa: BLE001 - report failures per episode
                results.append({"episode": ep.name, "status": "error", "error": str(error)})
                logging.getLogger(__name__).error("%s: %s", ep.name, error)
            if len(results) == 1 or len(results) % 10 == 0 or len(results) == len(episodes):
                elapsed = time.monotonic() - begun
                errors = sum(item["status"] == "error" for item in results)
                reused = sum(item["status"] == "skipped_verified" for item in results)
                eta = elapsed / len(results) * (len(episodes) - len(results))
                print(
                    f"{source.name}: {len(results)}/{len(episodes)} | "
                    f"reused={reused} errors={errors} | elapsed={elapsed:.1f}s ETA={eta:.1f}s",
                    flush=True,
                )
                atomic_json(
                    report_path,
                    {
                        "workers": workers,
                        "total": len(episodes),
                        "completed": len(results),
                        "elapsed_seconds": round(elapsed, 3),
                        "worker_pids": sorted({item["worker_pid"] for item in results if "worker_pid" in item}),
                        "episodes": sorted(results, key=lambda item: item["episode"]),
                        "errors": errors,
                    },
                )
    results.sort(key=lambda item: item["episode"])
    failures = [item for item in results if item["status"] == "error"]
    if failures:
        raise RuntimeError(f"{len(failures)} episodes failed; see {report_path}")
    return results
