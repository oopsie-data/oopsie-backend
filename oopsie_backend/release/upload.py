"""Upload the release folders and the release index to private Hub dataset repos.

Every repo of the plan is created as a private dataset repo, given a README and uploaded with
``upload_large_folder``, which resumes an interrupted upload. ``release_index.parquet`` goes to
``index_repo``. The upload refuses unless every planned episode folder is complete and the release
index exists. ``uploaded.json`` records the Hub commit of every repo.

Usage:
    uv run oopsie release upload --release-dir <dir> [--workers 16]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl
from huggingface_hub import HfApi

from oopsie_backend.pipeline.registry import files_fingerprint
from oopsie_backend.release.config import DEFAULT_CONFIG, ReleaseConfig, load_config, release_root, repo_folder
from oopsie_backend.release.plan import H5_NAME, read_plan
from oopsie_backend.release.release_index import RELEASE_INDEX

UPLOADED = "uploaded.json"


def readme(cfg: ReleaseConfig, repo_id: str, labs: list[str]) -> str:
    return (
        f"# {repo_id.split('/', 1)[1]}\n\n"
        f"Part of the OopsieData release `{cfg.name}`. Each episode is a folder `<lab>/<GGG>/<NNNNNN>/`\n"
        f"(episode NNNNNN of the lab, in groups GGG of 1000) with\n"
        f"`{H5_NAME}` and one `<camera>.mp4` per camera, named by its unified camera name. Faces are blurred.\n"
        f"The release index, one row per episode of all release repos, is in `{cfg.index_repo}`.\n\n"
        f"Labs: {', '.join(labs)}\n"
    )


def incomplete(root: Path, plan: pl.DataFrame) -> list[str]:
    return [
        f"{repo}/{path}"
        for repo, path in zip(plan["release_repo"], plan["release_path"])
        if not (repo_folder(root, repo) / path / H5_NAME).is_file()
    ]


def upload(root: Path, cfg: ReleaseConfig, workers: int) -> str:
    plan = read_plan(root).filter(pl.col("release_skip").is_null())
    missing = incomplete(root, plan)
    if missing:
        raise RuntimeError(f"{len(missing)} episode folder(s) are not built, e.g. {missing[0]}; run the build first")
    if not (root / RELEASE_INDEX).is_file():
        raise RuntimeError(f"{root / RELEASE_INDEX} is missing; write the release index first")
    api = HfApi()
    commits = {}
    for repo_id, labs in plan.group_by("release_repo").agg(pl.col("release_lab").unique().sort()).sort("release_repo").iter_rows():
        folder = repo_folder(root, repo_id)
        (folder / "README.md").write_text(readme(cfg, repo_id, labs))
        api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
        api.upload_large_folder(repo_id, folder, repo_type="dataset", num_workers=workers)
        commits[repo_id] = api.dataset_info(repo_id).sha
        print(f"{repo_id}@{commits[repo_id]}")
    api.create_repo(cfg.index_repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_file(
        path_or_fileobj=root / RELEASE_INDEX,
        path_in_repo=f"{cfg.name}/{RELEASE_INDEX}",
        repo_id=cfg.index_repo,
        repo_type="dataset",
        commit_message=f"Release index of {cfg.name}",
    )
    commits[cfg.index_repo] = api.dataset_info(cfg.index_repo).sha
    out = root / UPLOADED
    out.write_text(json.dumps(commits, indent=2, sort_keys=True) + "\n")
    return files_fingerprint([out])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--release-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    upload(release_root(args.release_dir, cfg), cfg, args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
