"""Upload the release folders and the release index to private Hub dataset repos and tag them.

Every repo of the plan is created as a private dataset repo, given a README, uploaded with
``upload_large_folder``, which resumes an interrupted upload, and tagged with the release name.
``index_repo`` then gets one commit with ``<name>/release_index.parquet`` and
``<name>/release.json``, the manifest that pins every release repo to its commit, and that
commit is tagged with the release name too. A tag that already points at another commit is an
error, and so is an index repo whose tag holds a different manifest: a published release
never changes. The upload refuses unless every planned episode folder is complete and the release index
exists. ``uploaded.json`` is a local copy of the manifest.

Usage:
    uv run oopsie release upload --release-dir <dir> [--workers 16]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import polars as pl
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

from oopsie_backend.pipeline.registry import files_fingerprint
from oopsie_backend.release.config import (
    DEFAULT_CONFIG,
    EVAL,
    TRAIN,
    ReleaseConfig,
    load_config,
    release_root,
    repo_folder,
)
from oopsie_backend.release.plan import GROUP_SIZE, H5_NAME, read_plan
from oopsie_backend.release.release_index import RELEASE_INDEX

UPLOADED = "uploaded.json"
MANIFEST = "release.json"
LAYOUT = "<lab>/<GGG>/<NNNNNN>/episode.h5 and <camera>.mp4"


def readme(cfg: ReleaseConfig, repo_id: str, labs: list[str]) -> str:
    return (
        f"# {repo_id.split('/', 1)[1]}\n\n"
        f"Part of the OopsieData release `{cfg.name}`, tagged `{cfg.name}`. Each episode is a folder\n"
        f"`<lab>/<GGG>/<NNNNNN>/`: episode NNNNNN of the lab, in groups GGG of {GROUP_SIZE}. It holds\n"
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


def tag(api: HfApi, repo_id: str, name: str, commit: str) -> None:
    """Tag ``commit`` of ``repo_id`` with ``name``; an existing tag must point at ``commit``."""
    tags = {t.name: t.target_commit for t in api.list_repo_refs(repo_id, repo_type="dataset").tags}
    if name in tags:
        if tags[name] != commit:
            raise RuntimeError(f"{repo_id} already tags {tags[name]} as {name}, not {commit}")
        return
    api.create_tag(repo_id, tag=name, revision=commit, repo_type="dataset")


def published_manifest(api: HfApi, cfg: ReleaseConfig) -> dict | None:
    """The manifest the index repo's tag ``name`` holds, or None before the first upload."""
    tags = {t.name for t in api.list_repo_refs(cfg.index_repo, repo_type="dataset").tags}
    if cfg.name not in tags:
        return None
    path = hf_hub_download(cfg.index_repo, f"{cfg.name}/{MANIFEST}", repo_type="dataset", revision=cfg.name)
    return json.loads(Path(path).read_text())


def manifest(cfg: ReleaseConfig, commits: dict[str, dict[str, str]], index: Path) -> dict:
    return {
        "name": cfg.name,
        "index": RELEASE_INDEX,
        "index_sha256": hashlib.sha256(index.read_bytes()).hexdigest(),
        "layout": LAYOUT,
        "group_size": GROUP_SIZE,
        "repos": commits,
    }


def upload(root: Path, cfg: ReleaseConfig, workers: int) -> str:
    plan = read_plan(root).filter(pl.col("release_skip").is_null())
    missing = incomplete(root, plan)
    if missing:
        raise RuntimeError(f"{len(missing)} episode folder(s) are not built, e.g. {missing[0]}; run the build first")
    index = root / RELEASE_INDEX
    if not index.is_file():
        raise RuntimeError(f"{index} is missing; write the release index first")
    api = HfApi()
    commits: dict[str, dict[str, str]] = {TRAIN: {}, EVAL: {}}
    repos = plan.group_by("release_group", "release_repo").agg(pl.col("release_lab").unique().sort()).sort("release_repo")
    for group, repo_id, labs in repos.iter_rows():
        folder = repo_folder(root, repo_id)
        (folder / "README.md").write_text(readme(cfg, repo_id, labs))
        api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
        api.upload_large_folder(repo_id, folder, repo_type="dataset", num_workers=workers)
        commit = api.dataset_info(repo_id).sha
        tag(api, repo_id, cfg.name, commit)
        commits[group][repo_id] = commit
        print(f"{repo_id}@{commit}")
    content = manifest(cfg, commits, index)
    out = root / UPLOADED
    out.write_text(json.dumps(content, indent=2, sort_keys=True) + "\n")
    api.create_repo(cfg.index_repo, repo_type="dataset", private=True, exist_ok=True)
    published = published_manifest(api, cfg)
    if published is not None:
        if published != content:
            raise RuntimeError(f"{cfg.index_repo} already holds a different {cfg.name}; publish changes as a new release")
        return files_fingerprint([out])
    info = api.create_commit(
        cfg.index_repo,
        [
            CommitOperationAdd(f"{cfg.name}/{RELEASE_INDEX}", index),
            CommitOperationAdd(f"{cfg.name}/{MANIFEST}", out),
        ],
        commit_message=f"Release index of {cfg.name}",
        repo_type="dataset",
    )
    tag(api, cfg.index_repo, cfg.name, info.oid)
    print(f"{cfg.index_repo}@{info.oid}")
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
