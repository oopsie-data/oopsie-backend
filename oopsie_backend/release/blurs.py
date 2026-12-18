"""The blur repo: face-blurred replacement videos and the privacy decision of every snapshot video.

``privacy_decisions.parquet`` holds one row per video of the frozen snapshot, keyed by
``source_repo_id`` and ``source_path``, with its ``source_sha256`` and ``release_action``:
``replace_with_blur`` (use ``blurred_path`` of the blur repo), ``keep_source`` or
``source_unreadable``. ``face_blur_manifest.parquet`` adds the size and sha256 of each blurred
video, and ``source_repositories.csv`` the frozen commit of every source repo.

Usage:
    uv run oopsie release blurs [--config configs/public_release.yaml] --release-dir <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import polars as pl
from huggingface_hub import HfApi, snapshot_download

from oopsie_backend.common.h5 import is_h5
from oopsie_backend.common.hf import hub_files
from oopsie_backend.release.config import DEFAULT_CONFIG, ReleaseConfig, blurs_dir, load_config, release_root

REPLACE = "replace_with_blur"
KEEP = "keep_source"
UNREADABLE = "source_unreadable"
COMMIT_FILE = "blurs.commit"
SNAPSHOT_H5 = "snapshot_h5.parquet"


def download(root: Path, cfg: ReleaseConfig) -> str:
    """Download the blur repo at ``blur_revision`` into ``blurs/`` and check its metadata files; returns the commit."""
    api = HfApi()
    commit = api.dataset_info(cfg.blur_repo, revision=cfg.blur_revision).sha
    record = root / COMMIT_FILE
    if record.is_file() and record.read_text() != commit:
        raise RuntimeError(f"{record} holds {record.read_text()}, but {cfg.blur_revision} is now {commit}")
    out = blurs_dir(root)
    snapshot_download(cfg.blur_repo, repo_type="dataset", revision=commit, local_dir=out, max_workers=16)
    expected = json.loads((out / "release.json").read_text())["file_sha256"]
    for name, sha in expected.items():
        if hashlib.sha256((out / name).read_bytes()).hexdigest() != sha:
            raise RuntimeError(f"{out / name} does not match the sha256 in release.json")
    root.mkdir(parents=True, exist_ok=True)
    record.write_text(commit)
    return commit


def decisions(root: Path) -> pl.DataFrame:
    """One row per snapshot video: repo, path, sha256, action, and for blurred videos their path, size and sha256."""
    out = blurs_dir(root)
    manifest = pl.read_parquet(out / "face_blur_manifest.parquet").select(
        "source_repo_id", "source_path", "blurred_sha256", "blurred_size_bytes"
    )
    return (
        pl.read_parquet(out / "privacy_decisions.parquet")
        .select("source_repo_id", "source_path", "source_sha256", "release_action", "blurred_path")
        .join(manifest, on=["source_repo_id", "source_path"], how="left")
    )


def source_revisions(root: Path) -> dict[str, str]:
    """Frozen commit of every source repo of the snapshot."""
    df = pl.read_csv(blurs_dir(root) / "source_repositories.csv")
    return dict(zip(df["source_repo_id"], df["source_revision"]))


def snapshot_h5(root: Path) -> pl.DataFrame:
    """``dataset_repo``, ``repo_path`` and ``h5_sha256`` of every h5 at the frozen commits; listed once."""
    path = root / SNAPSHOT_H5
    if not path.is_file():
        api = HfApi()
        rows = [
            {"dataset_repo": repo, "repo_path": p, "h5_sha256": f["sha256"]}
            for repo, revision in sorted(source_revisions(root).items())
            for p, f in hub_files(api, repo, revision).items()
            if is_h5(p)
        ]
        schema = {"dataset_repo": pl.String, "repo_path": pl.String, "h5_sha256": pl.String}
        tmp = path.with_suffix(".tmp")
        pl.DataFrame(rows, schema=schema).write_parquet(tmp)
        tmp.replace(path)
    return pl.read_parquet(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--release-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    root = release_root(args.release_dir, cfg)
    print(f"{cfg.blur_repo}@{download(root, cfg)} in {blurs_dir(root)}")
    print(f"{snapshot_h5(root).height} snapshot h5 files listed in {root / SNAPSHOT_H5}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
