"""Settings and output folders of the public release (``configs/public_release.yaml``).

Everything a release writes lives in ``<release_dir>/<name>/``:

    blurs/                    the blur repo at ``blur_revision``
    blurs.commit              its resolved commit
    snapshot_h5.parquet       the sha256 of every h5 at the snapshot's frozen commits
    plan.parquet              every index episode, with its release folder or why it is left out
    repos/<repo name>/<lab>/<GGG>/<NNNNNN>/   episode.h5 and one <camera>.mp4 per unified camera name
    release_index.parquet     one row per released episode, with the public columns and annotations
    uploaded.json             the Hub commit of every uploaded repo
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from oopsie_backend.common.repos import CONFIG_DIR

DEFAULT_CONFIG = CONFIG_DIR / "public_release.yaml"
TRAIN = "train"
EVAL = "eval"


@dataclass(frozen=True)
class ReleaseConfig:
    name: str
    blur_repo: str
    blur_revision: str
    repo_prefix: str
    eval_repo_prefix: str
    index_repo: str
    first_repo_number: int
    max_repo_bytes: int
    max_repo_files: int
    excluded_path_parts: list[str] = field(default_factory=list)

    def prefix(self, group: str) -> str:
        return self.eval_repo_prefix if group == EVAL else self.repo_prefix


def load_config(path: Path = DEFAULT_CONFIG) -> ReleaseConfig:
    return ReleaseConfig(**(yaml.safe_load(Path(path).read_text()) or {}))


def release_root(release_dir: Path, cfg: ReleaseConfig) -> Path:
    return Path(release_dir) / cfg.name


def blurs_dir(root: Path) -> Path:
    return root / "blurs"


def repos_dir(root: Path) -> Path:
    return root / "repos"


def repo_folder(root: Path, repo_id: str) -> Path:
    return repos_dir(root) / repo_id.split("/", 1)[1]
