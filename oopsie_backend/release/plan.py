"""The release plan: which episodes are released, into which repo, lab folder and number.

An episode is released when it is in the public stats (``public``), on disk and readable, not a
duplicate copy, not critical, not excluded by an annotation flag, not in the ``excluded`` eval
split, not under one of ``excluded_path_parts``, and unchanged since the frozen snapshot: its h5
has the sha256 of the snapshot commit and every video has a privacy decision for its sha256.
Episodes with an unreadable video are left out. Every other episode records why in
``release_skip``.

Each released episode keeps the cameras with a unified name (``unified_cameras``); its videos
are the blurred replacements where the decision is ``replace_with_blur``, else the originals.
Held-out eval episodes (``eval_split`` in the eval splits) go to the eval repos, all others to
the train repos. Within each, the episodes of a lab (canonical ``lab_id``) are numbered from 0
in ``(dataset_repo, repo_path)`` order, in folders
``<lab>/<GGG>/<NNNNNN>`` of at most ``GROUP_SIZE`` episodes, and labs are packed into repos of at most
``max_repo_bytes`` and ``max_repo_files``: a lab that fits into one repo is never split, a
larger lab fills repos of its own with consecutive numbers.

The plan is written once to ``plan.parquet``; the index columns ``release_repo``,
``release_path``, ``release_videos`` and ``release_skip`` are written from it on every run.

Usage:
    uv run oopsie release plan --release-dir <dir> --index episode_index.parquet
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict
from pathlib import Path, PurePosixPath

import polars as pl

from oopsie_backend.index.camera_names import UNIFIED_TYPE
from oopsie_backend.index.store import KEY, read_index, update_columns
from oopsie_backend.pipeline.registry import write_once
from oopsie_backend.release.blurs import COMMIT_FILE, REPLACE, UNREADABLE, decisions, snapshot_h5
from oopsie_backend.release.config import (
    DEFAULT_CONFIG,
    EVAL,
    TRAIN,
    ReleaseConfig,
    load_config,
    release_root,
)
from oopsie_backend.splits.eval_split import EXCLUDED, SPLITS

PLAN = "plan.parquet"
# Episodes per folder of a lab, so no folder holds more entries than the Hub handles well.
GROUP_SIZE = 1000
H5_NAME = "episode.h5"

PLAN_VIDEO = pl.Struct(
    {
        "camera": pl.String,
        "name": pl.String,
        "source_path": pl.String,
        "blurred_path": pl.String,
        "size": pl.Int64,
        "sha256": pl.String,
    }
)
PLAN_SCHEMA = {
    KEY: pl.String,
    "dataset_repo": pl.String,
    "repo_path": pl.String,
    "h5_size": pl.Int64,
    "release_skip": pl.String,
    "release_group": pl.String,
    "release_repo": pl.String,
    "release_lab": pl.String,
    "release_number": pl.Int64,
    "release_path": pl.String,
    "release_videos": pl.List(PLAN_VIDEO),
}
INDEX_VIDEO = pl.Struct({"camera": pl.String, "name": pl.String, "path": pl.String, "blurred_path": pl.String})
COLUMNS = ["release_repo", "release_path", "release_videos", "release_skip"]

OPTIONAL = {
    "duplicate_of": pl.String,
    "critical": pl.Boolean,
    "eval_split": pl.String,
    "annotation_excluded": pl.Boolean,
    "unified_cameras": UNIFIED_TYPE,
}
INDEX_COLUMNS = [
    "dataset_repo", "repo_path", "public", "on_disk", "read_error", "lab_id", "h5_size", "h5_sha256", "videos",
]


def lab_folder(lab_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", lab_id).strip("_.") or "unknown"


def episode_videos(row: dict, decided: dict, snapshot: dict) -> tuple[str | None, list[dict]]:
    """``(skip reason, released videos)`` of an episode that passed the index filters."""
    sha = snapshot.get((row["dataset_repo"], row["repo_path"]))
    if sha is None or sha != row["h5_sha256"]:
        return "after_snapshot", []
    found = []
    for v in row["videos"] or []:
        d = decided.get((row["dataset_repo"], v["path"]))
        if d is None or d["source_sha256"] != v["sha256"]:
            return "after_snapshot", []
        found.append((v, d))
    if any(d["release_action"] == UNREADABLE for _, d in found):
        return "unreadable_video", []
    if row["unified_cameras"] is None:
        return "no_camera_names", []
    names = {e["camera"]: e["name"] for e in row["unified_cameras"]}
    out = []
    for v, d in found:
        name = names.get(v["camera"])
        if not name:
            continue
        blurred = d["release_action"] == REPLACE
        if blurred and not d["blurred_path"]:
            return "missing_blur", []
        out.append(
            {
                "camera": v["camera"],
                "name": name,
                "source_path": v["path"],
                "blurred_path": d["blurred_path"] if blurred else None,
                "size": d["blurred_size_bytes"] if blurred else v["size"],
                "sha256": d["blurred_sha256"] if blurred else v["sha256"],
            }
        )
    if len({v["name"] for v in out}) < len(out):
        return "camera_name_conflict", []
    if not out:
        return "no_video", []
    return None, sorted(out, key=lambda v: v["name"])


def index_skip(df: pl.DataFrame, cfg: ReleaseConfig) -> pl.Series:
    """Reason from the index columns alone, null where the episode passes them."""
    parts = set(cfg.excluded_path_parts)
    excluded_path = df["repo_path"].map_elements(
        lambda p: bool(parts.intersection(PurePosixPath(p).parts)), return_dtype=pl.Boolean
    )
    return df.select(
        pl.when(~pl.col("public").fill_null(False)).then(pl.lit("not_public"))
        .when(~pl.col("on_disk").fill_null(False)).then(pl.lit("not_on_disk"))
        .when(pl.col("read_error").is_not_null()).then(pl.lit("read_error"))
        .when(pl.col("duplicate_of").is_not_null()).then(pl.lit("duplicate"))
        .when(pl.col("critical").fill_null(False)).then(pl.lit("critical"))
        .when(pl.col("annotation_excluded").fill_null(False)).then(pl.lit("annotation_excluded"))
        .when(pl.col("eval_split") == EXCLUDED).then(pl.lit("eval_excluded"))
        .when(excluded_path).then(pl.lit("excluded_path"))
        .otherwise(None)
        .alias("release_skip")
    )["release_skip"]


def pack(labs: dict[str, list[dict]], cfg: ReleaseConfig) -> list[list[tuple[str, list[dict]]]]:
    """Repos as lists of ``(lab, episodes)``; each episode has ``bytes`` and ``files``."""

    def total(items: list[dict]) -> tuple[int, int]:
        return sum(e["bytes"] for e in items), sum(e["files"] for e in items)

    repos: list[dict] = []

    def place(lab: str, items: list[dict]) -> None:
        b, f = total(items)
        for repo in repos:
            if repo["bytes"] + b <= cfg.max_repo_bytes and repo["files"] + f <= cfg.max_repo_files:
                break
        else:
            repo = {"bytes": 0, "files": 0, "parts": []}
            repos.append(repo)
        repo["bytes"] += b
        repo["files"] += f
        repo["parts"].append((lab, items))

    for lab in sorted(labs, key=lambda name: (-total(labs[name])[0], name)):
        items = labs[lab]
        chunk: list[dict] = []
        b = f = 0
        for e in items:
            if e["bytes"] > cfg.max_repo_bytes or e["files"] > cfg.max_repo_files:
                raise ValueError(f"episode {e[KEY]} alone exceeds the repo limits")
            if b + e["bytes"] > cfg.max_repo_bytes or f + e["files"] > cfg.max_repo_files:
                repos.append({"bytes": b, "files": f, "parts": [(lab, chunk)]})
                chunk, b, f = [], 0, 0
            chunk.append(e)
            b += e["bytes"]
            f += e["files"]
        place(lab, chunk)
    return [r["parts"] for r in repos]


def build_plan(index: pl.DataFrame, decided: pl.DataFrame, snapshot: pl.DataFrame, cfg: ReleaseConfig) -> pl.DataFrame:
    decided_by = {(r["source_repo_id"], r["source_path"]): r for r in decided.iter_rows(named=True)}
    snapshot_by = {(r["dataset_repo"], r["repo_path"]): r["h5_sha256"] for r in snapshot.iter_rows(named=True)}
    index = index.with_columns(index_skip(index, cfg)).sort("dataset_repo", "repo_path")
    rows, groups = [], {TRAIN: {}, EVAL: {}}
    for r in index.iter_rows(named=True):
        skip, videos = r["release_skip"], []
        if skip is None:
            skip, videos = episode_videos(r, decided_by, snapshot_by)
        row = {
            KEY: r[KEY],
            "dataset_repo": r["dataset_repo"],
            "repo_path": r["repo_path"],
            "h5_size": r["h5_size"],
            "release_skip": skip,
            "release_videos": videos or None,
        }
        rows.append(row)
        if skip is None:
            group = EVAL if r["eval_split"] in SPLITS else TRAIN
            row["release_group"] = group
            row["release_lab"] = lab_folder(r["lab_id"])
            row["bytes"] = r["h5_size"] + sum(v["size"] for v in videos)
            row["files"] = 1 + len(videos)
            groups[group].setdefault(row["release_lab"], []).append(row)
    for group, labs in groups.items():
        for i, parts in enumerate(pack(labs, cfg)):
            repo = f"{cfg.prefix(group)}{cfg.first_repo_number + i}"
            for lab, items in parts:
                for e in items:
                    e["release_repo"] = repo
        for lab, items in labs.items():
            for n, e in enumerate(items):
                e["release_number"] = n
                e["release_path"] = f"{lab}/{n // GROUP_SIZE:03d}/{n:06d}"
    return pl.DataFrame([{c: r.get(c) for c in PLAN_SCHEMA} for r in rows], schema=PLAN_SCHEMA)


def read_plan(root: Path) -> pl.DataFrame:
    return pl.read_parquet(root / PLAN)


def plan_inputs(root: Path, cfg: ReleaseConfig) -> str:
    return json.dumps({"config": asdict(cfg), "blurs_commit": (root / COMMIT_FILE).read_text()}, sort_keys=True)


def write_plan(root: Path, index_path: Path, cfg: ReleaseConfig) -> str:
    """Write ``plan.parquet`` once, then the release columns of the index; returns the plan's fingerprint."""
    out = root / PLAN

    def create() -> None:
        index = read_index(index_path, INDEX_COLUMNS, optional=OPTIONAL)
        plan = build_plan(index, decisions(root), snapshot_h5(root), cfg)
        tmp = out.with_suffix(".tmp")
        plan.write_parquet(tmp)
        tmp.replace(out)

    fingerprint = write_once(out, plan_inputs(root, cfg), create)
    write_index_columns(read_plan(root), index_path)
    return fingerprint


def write_index_columns(plan: pl.DataFrame, index_path: Path) -> None:
    keys = read_index(index_path, [])
    plan = plan.join(keys, on=KEY, how="semi").with_columns(
        pl.col("release_videos")
        .list.eval(
            pl.struct(
                pl.element().struct.field("camera"),
                pl.element().struct.field("name"),
                pl.concat_str(pl.element().struct.field("name"), pl.lit(".mp4")).alias("path"),
                pl.element().struct.field("blurred_path"),
            )
        )
        .cast(pl.List(INDEX_VIDEO))
    )
    update_columns(index_path, plan, COLUMNS, clear_missing=True)


def summary(plan: pl.DataFrame) -> str:
    released = plan.filter(pl.col("release_skip").is_null())
    lines = [f"{released.height} of {plan.height} episodes released"]
    for r in plan.group_by("release_skip").len().drop_nulls().sort("len", descending=True).iter_rows():
        lines.append(f"  skipped {r[0]}: {r[1]}")
    sizes = released.with_columns(
        bytes=pl.col("h5_size") + pl.col("release_videos").list.eval(pl.element().struct.field("size")).list.sum(),
        files=1 + pl.col("release_videos").list.len(),
    )
    for r in sizes.group_by("release_repo").agg(
        pl.len(), pl.col("bytes").sum(), pl.col("files").sum(), pl.col("release_lab").n_unique()
    ).sort("release_repo").iter_rows(named=True):
        lines.append(
            f"  {r['release_repo']}: {r['len']} episodes, {r['release_lab']} labs, "
            f"{r['bytes'] / 1e9:.1f} GB, {r['files']} files"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--release-dir", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    root = release_root(args.release_dir, cfg)
    if not (root / COMMIT_FILE).is_file():
        print(f"error: no blur repo in {root}; run oopsie release blurs first")
        return 1
    write_plan(root, args.index, cfg)
    print(summary(read_plan(root)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

