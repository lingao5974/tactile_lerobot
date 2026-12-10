#!/usr/bin/env python3
"""Enhance raw Daimon episodes and publish a validated local LeRobot v3 dataset."""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

from . import converter, enhance


def original_files(episode):
    videos = converter.video_sources_for_episode(episode)
    return [episode / name for name in ("robot.csv", "sync_index.csv", "tactile_force.csv")] + [
        path for path in videos.values() if path.name != "defm_change.mp4"
    ]


def inventory(source):
    selected, skipped = [], []
    episodes = (
        [source] if (source / "robot.csv").is_file() else sorted(p for p in source.glob("episode_*") if p.is_dir())
    )
    for episode in episodes:
        missing = [
            p.relative_to(episode).as_posix()
            for p in original_files(episode)
            if not p.is_file() or p.stat().st_size == 0
        ]
        if missing:
            skipped.append({"episode": episode.name, "missing_or_empty": missing})
        else:
            selected.append(episode)
    return selected, skipped


def link_inputs(episode, prepared, view):
    for source in original_files(episode):
        dest = view / source.relative_to(episode)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(source)
    for name in (*enhance.OUTPUT_NAMES, "processing_summary.json"):
        (view / name).symlink_to(prepared / name)


def pack(source, output, work, prompt, repo_id, workers=0, skip_incomplete=True):
    import fcntl

    source, output, work = (p.resolve() for p in (source, output, work))
    paths = (source, output, work)
    if any(a.is_relative_to(b) for i, a in enumerate(paths) for j, b in enumerate(paths) if i != j):
        raise ValueError("Source, final dataset, and work directory must be separate trees")
    if workers < 0 or not source.is_dir():
        raise ValueError("Need an existing raw batch and nonnegative worker count (0 selects automatically)")
    if output.exists():
        raise FileExistsError(f"Dataset already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    with (work / ".pack.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        selected, skipped = inventory(source)
        enhance.atomic_json(
            work / "inventory.json",
            {"selected": [p.name for p in selected], "skipped": skipped},
        )
        if not selected:
            raise ValueError(f"No complete episodes found; see {work / 'inventory.json'}")
        if skipped and not skip_incomplete:
            raise ValueError(
                f"{len(skipped)} episodes have missing inputs; use --skip-incomplete or see {work / 'inventory.json'}"
            )
        if skipped:
            print(
                f"Skipping {len(skipped)} incomplete episodes; processing {len(selected)} complete episodes. "
                f"Details: {work / 'inventory.json'}",
                flush=True,
            )
        derivatives = work / "prepared"
        results = enhance.enhance_batch(source, derivatives, workers, episodes=selected)
        row_counts = {item["episode"]: item["rows"] for item in results}
        counts = [row_counts[ep.name] for ep in selected]
        signature = enhance.package_signature()
        # Put the publication staging directory on the same filesystem as its destination.
        with (
            tempfile.TemporaryDirectory(dir=work, prefix="view-") as view_dir,
            tempfile.TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as staging_dir,
        ):
            view = Path(view_dir)
            staged = Path(staging_dir) / "dataset"
            for ep in selected:
                location = derivatives / ep.name
                summary = json.loads((location / "processing_summary.json").read_text())
                if summary["package"] != signature or summary["encoding"] != enhance.VIDEO_ENCODING:
                    raise ValueError(f"Prepared data uses a different processing profile: {ep.name}")
                link_inputs(ep, location, view / ep.name)
            config = SimpleNamespace(
                robot_file="robot_change.csv",
                robot_columns=converter.DEFAULT_ROBOT_COLUMNS,
                tactile_force_file="tactile_force.csv",
                tactile_force_columns=converter.TACTILE_FORCE_COLUMNS,
                action_mode="same",
                action_chunk_size=3,
                strict_integrity=True,
                overwrite=False,
                print_samples=0,
            )
            print(f"Packing {len(selected)} enhanced episodes into LeRobot v3", flush=True)
            converter.convert_one_dataset(view, staged, repo_id, prompt, prompt, config)
            report = work / "validation.json"
            print(f"Validating dataset; report: {report}", flush=True)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "tactile_lerobot.validate",
                    "--source",
                    str(view),
                    "--dataset",
                    str(staged),
                    "--report",
                    str(report),
                    "--expected-episodes",
                    str(len(selected)),
                    "--expected-source-rows",
                    str(sum(counts)),
                    "--expected-frames",
                    str(sum(n // 3 for n in counts)),
                    "--prompt",
                    prompt,
                    "--repo-id",
                    repo_id,
                ],
                check=True,
            )
            mapping = {
                "source_batch": source.name,
                "episodes": [
                    {
                        "episode_index": i,
                        "source_episode": ep.name,
                        "rows_90hz": counts[i],
                        "frames_30hz": counts[i] // 3,
                        "tail_rows": counts[i] % 3,
                    }
                    for i, ep in enumerate(selected)
                ],
                "skipped": skipped,
                "enhancement": enhance.ENHANCEMENT,
                "contact": enhance.CONTACT,
            }
            converter.write_json(staged / "meta/source_episodes.json", mapping)
            if output.exists():
                raise FileExistsError(output)
            staged.rename(output)
            validation = json.loads(report.read_text())
            validation.update(source=str(source), dataset=str(output), prepared=str(derivatives))
            enhance.atomic_json(report, validation)
            print(
                f"Published {len(selected)} episodes to {output}; exclusions: {len(skipped)}",
                flush=True,
            )


DEFAULT_PROMPT = "Manipulate the object using visual and tactile feedback."


def discover_batches(source):
    """Accept an episode, a batch of episodes, or a directory of batches."""
    if not source.is_dir():
        raise ValueError(f"Input directory does not exist: {source}")
    if (source / "robot.csv").is_file() or any(p.is_dir() for p in source.glob("episode_*")):
        return [source]
    batches = sorted(p for p in source.iterdir() if p.is_dir())
    if not batches or any(not any(ep.is_dir() for ep in p.glob("episode_*")) for p in batches):
        raise ValueError(f"Expected episode_* recordings or batches containing them: {source}")
    return batches


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="recording episode, batch, or directory containing batches")
    p.add_argument("--output", type=Path, help="output directory (default: INPUT_lerobot, alongside input)")
    p.add_argument(
        "--work-dir",
        type=Path,
        help="derivatives and reports (default: INPUT_work, alongside input)",
    )
    p.add_argument("--prompt", default=DEFAULT_PROMPT, help="task text saved in every output dataset")
    p.add_argument("--repo-id", default="local/tactile_lerobot")
    p.add_argument(
        "--workers",
        "--enhance-workers",
        type=int,
        default=0,
        help="enhancement worker processes (default: auto, at most 16; 1 runs one worker)",
    )
    completeness = p.add_mutually_exclusive_group()
    completeness.add_argument(
        "--skip-incomplete",
        dest="skip_incomplete",
        action="store_true",
        help="skip episodes with missing files and record them in the manifest (default)",
    )
    completeness.add_argument(
        "--strict-incomplete",
        dest="skip_incomplete",
        action="store_false",
        help="stop before enhancement if any episode has missing files",
    )
    p.set_defaults(skip_incomplete=True)
    args = p.parse_args()
    source = args.input.resolve()
    try:
        batches = discover_batches(source)
        output = args.output or source.with_name(source.name + "_lerobot")
        work = args.work_dir or source.with_name(source.name + "_work")
        roots = [source, output.resolve(), work.resolve()]
        if any(a.is_relative_to(b) for i, a in enumerate(roots) for j, b in enumerate(roots) if i != j):
            raise ValueError("Input, output and work directories must be separate trees")
        if args.workers < 0 or not args.prompt.strip():
            raise ValueError("Need nonnegative workers (0=auto) and a nonempty prompt")
        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            raise ValueError("Install FFmpeg with libx264 and ensure ffmpeg/ffprobe are on PATH")
        if len(batches) > 1 or batches[0] != source:
            # Check all destinations before starting a batch so a later collision fails early.
            for destination in (output / batch.name for batch in batches):
                if destination.exists():
                    raise FileExistsError(f"Dataset already exists: {destination}")
        for batch in batches:
            direct = batch == source
            destination = output if direct else output / batch.name
            workspace = work if direct else work / batch.name
            print(f"Processing {batch}\nOutput {destination}\nWorkspace {workspace}", flush=True)
            pack(
                batch,
                destination,
                workspace,
                args.prompt,
                args.repo_id,
                args.workers,
                args.skip_incomplete,
            )
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        p.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
