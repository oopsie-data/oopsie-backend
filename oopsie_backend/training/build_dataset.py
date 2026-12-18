"""Build a training dataset from a YAML recipe, the episode index and the mirror.

The recipe format, the unification of episodes and the output formats live in
``oopsie_dataset.training`` (the public ``oopsie-dataset`` package). This module selects from
the episode index: it leaves out episodes not on disk or unreadable, duplicate copies, episodes
the annotation flags exclude, and critical episodes outside the held-out eval splits. It reads
the episodes from the mirror, staging them chunk by chunk on fast storage with ``--stage-dir``,
splits the work across the nodes of a multi-node job, and records the recipe in the index's
``training_sets`` column. Run with ``oopsie training materialize``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl
from oopsie_dataset.pools import process_pool
from oopsie_dataset.progress import Progress
from oopsie_dataset.training import materialize as core
from oopsie_dataset.training.recipe import load_recipe
from oopsie_dataset.training.select_episodes import EPISODE_SCHEMA, select_episodes

from oopsie_backend.common import shards
from oopsie_backend.common.repos import DEFAULT_DATA_DIR, episode_path
from oopsie_backend.common.staging import chunks, stage_episodes, unstage_episodes
from oopsie_backend.index.camera_names import UNIFIED_TYPE
from oopsie_backend.index.store import DEFAULT_INDEX, KEY, read_index, update_columns
from oopsie_backend.splits.eval_split import SPLITS

TRAINING_COLUMN = "training_sets"
TRAINING_SCHEMA = {KEY: pl.String, TRAINING_COLUMN: pl.List(pl.String)}
OPTIONAL = {
    "duplicate_of": pl.String,
    "critical": pl.Boolean,
    "eval_split": pl.String,
    "annotation_excluded": pl.Boolean,
    "unified_cameras": UNIFIED_TYPE,
}
COLUMNS = [
    "dataset_repo", "repo_path", "repo_kind", "on_disk", "read_error", "episode_id", "lab_id", "robot_name",
    "gripper_name", "policy_name", "biarm", "binary_gripper", "dexterous_hand", "num_steps", "duration_seconds",
    "control_freq", "language_instruction", "task", "annotations",
]


def index_episodes(index: pl.DataFrame, data_dir: Path) -> pl.DataFrame:
    """The episode table (``EPISODE_SCHEMA``) of the index episodes a recipe may use."""
    usable = index.filter(
        pl.col("on_disk"),
        pl.col("read_error").is_null(),
        pl.col("duplicate_of").is_null(),
        ~pl.col("critical").fill_null(False) | pl.col("eval_split").is_in(SPLITS).fill_null(False),
        ~pl.col("annotation_excluded").fill_null(False),
    )
    paths = [str(episode_path(data_dir, d, p)) for d, p in zip(usable["dataset_repo"], usable["repo_path"])]
    return usable.with_columns(
        pl.col("eval_split").fill_null("train").alias("split"),
        pl.Series("path", paths, dtype=pl.String),
    ).select(list(EPISODE_SCHEMA))


def unify_staged(
    rows: list[dict], recipe: dict, uhash: str, ranges: dict, data_dir: Path, episodes_dir: Path, workers: int, stage_dir: Path
) -> list[dict]:
    """``unify_episode`` of every row, in order, staging the episodes in ``stage_dir`` chunk by chunk."""
    results: list[dict] = []
    progress = Progress(len(rows), "episode(s) unified")
    with process_pool(max_workers=workers) as pool:
        for chunk in chunks(rows):
            episodes = [(r["dataset_repo"], r["repo_path"]) for r in chunk]
            read_dir = stage_episodes(data_dir, stage_dir, episodes, workers)
            if not results:
                progress.restart()
            jobs = [
                core.unify_job(r, episode_path(read_dir, *e), episodes_dir, recipe, uhash, ranges)
                for r, e in zip(chunk, episodes)
            ]
            try:
                core.run_unify(pool, jobs, results, progress)
            finally:
                unstage_episodes(data_dir, stage_dir, episodes)
    return results


def unify_rows(
    rows: list[dict], recipe: dict, uhash: str, ranges: dict, data_dir: Path, episodes_dir: Path, workers: int, stage_dir: Path | None
) -> list[dict]:
    if stage_dir is None:
        return core.unify_rows(rows, recipe, uhash, ranges, episodes_dir, workers)
    return unify_staged(rows, recipe, uhash, ranges, data_dir, episodes_dir, workers, stage_dir)


def run_shard(shard_dir: Path) -> None:
    """One node's share of a sharded phase: gripper extents or unification."""
    job = shards.read_input(shard_dir)
    items = shards.mine(job["items"])
    positions = [i for i, _ in items]
    if job["phase"] == "extents":
        out = core.gripper_extents([j for _, j in items], job["workers"])
    else:
        out = unify_rows(
            [r for _, r in items], job["recipe"], job["uhash"], job["ranges"], job["data_dir"],
            job["episodes_dir"], job["workers"], job["stage_dir"],
        )
    shards.write_result(shard_dir, dict(zip(positions, out)))


def sharded(shard_dir: Path, phase: str, items: list, **payload) -> list:
    """``phase`` of ``run_shard`` over ``items`` on every node of the job; results in order."""
    shards.clear(shard_dir)
    shards.write_input(shard_dir, {"phase": phase, "items": list(enumerate(items)), **payload})
    rc = shards.run("oopsie_backend.training.build_dataset", [], shard_dir)
    out: dict[int, object] = {}
    for _, part in shards.results(shard_dir):
        out |= part
    shards.clear(shard_dir)
    if rc or len(out) != len(items):
        raise RuntimeError(f"training shards ({phase}) exited {rc} with {len(out)}/{len(items)} episode(s) done")
    return [out[i] for i in range(len(items))]


def unify_all(
    selected: pl.DataFrame,
    recipe: dict,
    data_dir: Path,
    episodes_dir: Path,
    workers: int,
    stage_dir: Path | None = None,
    shard_dir: Path | None = None,
) -> pl.DataFrame:
    """Unify every selected episode and return the manifest; with ``shard_dir``, on every node of the job.

    The gripper extents pass reads only the gripper datasets, straight from ``data_dir``; staging
    would copy every h5 and its videos for it.
    """
    if shard_dir is None:
        def extents(jobs):
            return core.gripper_extents(jobs, workers)

        def unify(rows, recipe, uhash, ranges):
            return unify_rows(rows, recipe, uhash, ranges, data_dir, episodes_dir, workers, stage_dir)
    else:
        def extents(jobs):
            return sharded(shard_dir, "extents", jobs, workers=workers)

        def unify(rows, recipe, uhash, ranges):
            return sharded(
                shard_dir, "unify", rows, recipe=recipe, uhash=uhash, ranges=ranges, data_dir=data_dir,
                episodes_dir=episodes_dir, workers=workers, stage_dir=stage_dir,
            )
    return core.unify_selected(selected, recipe, episodes_dir, workers, extents, unify)


def update_training_sets(index: Path, name: str, included: list[str]) -> None:
    df = read_index(index, [TRAINING_COLUMN], optional={TRAINING_COLUMN: pl.List(pl.String)})
    chosen = set(included)
    rows = []
    for key, sets in zip(df[KEY].to_list(), df[TRAINING_COLUMN].to_list()):
        new = sorted((set(sets or []) - {name}) | ({name} if key in chosen else set()))
        if new != sorted(sets or []):
            rows.append({KEY: key, TRAINING_COLUMN: new or None})
    if rows or TRAINING_COLUMN not in pl.read_parquet_schema(index):
        update_columns(index, pl.DataFrame(rows, schema=TRAINING_SCHEMA), [TRAINING_COLUMN])


def materialize(
    recipe_path: Path, data_dir: Path, index: Path, out: Path, work_dir: Path, workers: int, stage_dir: Path | None = None
) -> Path:
    recipe = load_recipe(recipe_path)
    name = recipe["name"]
    work = work_dir / name
    df = read_index(index, COLUMNS, optional=OPTIONAL)
    selected = select_episodes(index_episodes(df, data_dir), recipe)
    print(f"{name}: {selected.height} episode(s) selected from {df.height}", file=sys.stderr)
    shard_dir = work / "shards" if shards.node_count() > 1 else None
    manifest = unify_all(selected, recipe, data_dir, work / "episodes", workers, stage_dir, shard_dir)
    dest, included = core.finish(recipe, work, out, manifest)
    update_training_sets(index, name, included[KEY].to_list())
    return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipe", help="A recipe file, or the name of a recipe oopsie-dataset bundles")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--out", type=Path, help="Where the finished dataset is kept")
    parser.add_argument("--work-dir", type=Path, default=None, help="Where it is built; default: --out")
    parser.add_argument("--stage-dir", type=Path, default=None, help="Copy the selected episodes here chunk by chunk and read them there")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--shard-dir", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.shard_dir is not None:
        run_shard(args.shard_dir)
        return 0
    if args.recipe is None or args.out is None:
        parser.error("--recipe and --out are required")
    materialize(args.recipe, args.data_dir, args.index, args.out, args.work_dir or args.out, args.workers, args.stage_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
