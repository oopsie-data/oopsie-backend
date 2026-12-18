"""Pipeline stages of the public release; all manual.

``public_release`` downloads the blur repo, writes the plan and the index's ``release_*``
columns, builds the release folders and writes the release index, all under
``<release_dir>/<name>/`` for inspection. ``public_release_upload`` then creates the private Hub
repos and uploads the folders and the release index.
"""

from __future__ import annotations

import sys
from pathlib import Path

from oopsie_backend.index.store import columns_fingerprint
from oopsie_backend.pipeline.registry import files_fingerprint, stage
from oopsie_backend.release import blurs, build, plan, upload
from oopsie_backend.release import release_index as index_file
from oopsie_backend.release.config import load_config, release_root


def _root(public_release_config_path: str, release_dir: str) -> Path:
    return release_root(Path(release_dir), load_config(Path(public_release_config_path)))


@stage(always_run=True, manual=True)
def public_release_config(public_release_config_path: str) -> str:
    """Fingerprint of ``configs/public_release.yaml``."""
    return files_fingerprint([Path(public_release_config_path)])


@stage(manual=True)
def release_blurs(public_release_config: str, public_release_config_path: str, release_dir: str, use_hub: bool) -> str:
    """The blur repo at its pinned revision and the h5 listing of the snapshot; returns the blur repo's commit."""
    if not use_hub:
        raise ValueError("the release reads the blur repo and the snapshot from the Hub; it needs use_hub=true")
    cfg = load_config(Path(public_release_config_path))
    root = release_root(Path(release_dir), cfg)
    commit = blurs.download(root, cfg)
    blurs.snapshot_h5(root)
    return commit


@stage(manual=True)
def release_plan(
    release_blurs: str,
    critical_episodes: str,
    eval_split: str,
    annotation_flags: str,
    unified_camera_names: str,
    public_release_config_path: str,
    release_dir: str,
    index_path: str,
) -> str:
    """``plan.parquet``, written once, and the index's ``release_*`` columns; returns their fingerprint."""
    cfg = load_config(Path(public_release_config_path))
    root = release_root(Path(release_dir), cfg)
    plan.write_plan(root, Path(index_path), cfg)
    print(plan.summary(plan.read_plan(root)), file=sys.stderr)
    return columns_fingerprint(Path(index_path), plan.COLUMNS)


@stage(manual=True)
def release_folders(release_plan: str, public_release_config_path: str, release_dir: str, data_dir: str, workers: int) -> str:
    """Every episode folder of the plan; returns the plan's fingerprint once all are complete."""
    return build.build(_root(public_release_config_path, release_dir), Path(data_dir), workers)


@stage(manual=True)
def release_index(
    release_folders: str,
    annotation_flags: str,
    unified_embodiments: str,
    unified_policies: str,
    public_release_config_path: str,
    release_dir: str,
    index_path: str,
) -> str:
    """``release_index.parquet``; returns its fingerprint."""
    return index_file.write_release_index(_root(public_release_config_path, release_dir), Path(index_path))


@stage(manual=True)
def release_upload(release_index: str, public_release_config_path: str, release_dir: str, use_hub: bool) -> str:
    """Uploads the release folders and the release index to private Hub repos; returns the fingerprint of their commits."""
    if not use_hub:
        raise ValueError("the upload needs use_hub=true")
    cfg = load_config(Path(public_release_config_path))
    return upload.upload(release_root(Path(release_dir), cfg), cfg, workers=16)
