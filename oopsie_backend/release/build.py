"""Write the release folders of the plan: ``repos/<repo>/<lab>/<GGG>/<NNNNNN>/``.

Each episode folder holds ``episode.h5`` and one ``<name>.mp4`` per released camera, named by its
unified camera name. Videos come from the blur repo where the plan names a blurred replacement,
else from the mirror. A blurred copy must have the plan's sha256; an original is hashed only when
its size differs from the plan's. The h5 is a copy of the mirror's whose
``observations/video_paths`` maps each unified name to its video and whose robot profile lists the unified names as ``camera_names``.

``episode.h5`` is written last, so an episode folder with it is complete and later runs skip it.

Usage:
    uv run oopsie release build --release-dir <dir> --data-dir <mirror> [--workers 32]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import polars as pl

from oopsie_backend.common.h5 import _s
from oopsie_dataset.progress import Progress
from oopsie_backend.common.repos import episode_path
from oopsie_backend.pipeline.registry import files_fingerprint
from oopsie_backend.release.config import DEFAULT_CONFIG, blurs_dir, load_config, release_root, repo_folder
from oopsie_backend.release.plan import H5_NAME, PLAN, read_plan

STRING = h5py.string_dtype(encoding="utf-8")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def copy(src: Path, dst: Path, size: int, sha: str, always_hash: bool) -> None:
    """Copy ``src`` to ``dst`` if it has the plan's sha256; without ``always_hash``, a copy of the
    plan's size is accepted unhashed."""
    if dst.is_file() and dst.stat().st_size == size:
        return
    tmp = dst.with_name(f".{dst.name}.tmp")
    shutil.copyfile(src, tmp)
    if (always_hash or tmp.stat().st_size != size) and sha256(tmp) != sha:
        tmp.unlink()
        raise RuntimeError(f"{src} does not match the plan's sha256 (plan size {size}, file size {src.stat().st_size})")
    tmp.replace(dst)


def rewrite_h5(path: Path, videos: list[dict]) -> None:
    """Point ``observations/video_paths`` at the released videos and list their names in the robot profile."""
    with h5py.File(path, "r+") as f:
        obs = f.require_group("observations")
        if "video_paths" in obs:
            del obs["video_paths"]
        group = obs.create_group("video_paths")
        for v in videos:
            group.create_dataset(v["name"], data=f"{v['name']}.mp4", dtype=STRING)
        raw = _s(f.attrs.get("robot_profile"))
        if raw:
            profile = json.loads(raw)
            profile["camera_names"] = [v["name"] for v in videos]
            f.attrs.create("robot_profile", json.dumps(profile), dtype=STRING)


def build_episode(row: dict, root: Path, data_dir: Path) -> None:
    out = repo_folder(root, row["release_repo"]) / row["release_path"]
    if (out / H5_NAME).is_file():
        return
    out.mkdir(parents=True, exist_ok=True)
    for v in row["release_videos"]:
        if v["blurred_path"]:
            copy(blurs_dir(root) / v["blurred_path"], out / f"{v['name']}.mp4", v["size"], v["sha256"], True)
        else:
            copy(episode_path(data_dir, row["dataset_repo"], v["source_path"]), out / f"{v['name']}.mp4", v["size"], v["sha256"], False)
    tmp = out / f".{H5_NAME}.tmp"
    shutil.copyfile(episode_path(data_dir, row["dataset_repo"], row["repo_path"]), tmp)
    rewrite_h5(tmp, row["release_videos"])
    tmp.replace(out / H5_NAME)


def build(root: Path, data_dir: Path, workers: int) -> str:
    """Write every episode folder of the plan; returns the plan's fingerprint once all are complete."""
    plan = read_plan(root).filter(pl.col("release_skip").is_null())
    rows = plan.to_dicts()
    progress = Progress(len(rows), "episodes")
    failed = []

    def one(row: dict) -> None:
        try:
            build_episode(row, root, data_dir)
        except Exception as exc:
            failed.append(f"{row['release_repo']}/{row['release_path']} ({row['dataset_repo']}/{row['repo_path']}): {exc}")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for n, _ in enumerate(pool.map(one, rows), 1):
            progress.tick(n)
    if failed:
        for line in failed[:20]:
            print(f"  {line}", file=sys.stderr)
        raise RuntimeError(f"{len(failed)} episode folder(s) failed; rerun to retry them")
    return files_fingerprint([root / PLAN])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--release-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args(argv)
    root = release_root(args.release_dir, load_config(args.config))
    build(root, args.data_dir, args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
