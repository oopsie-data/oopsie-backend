"""The release index: one row per released episode, for the users of the release repos.

``release_index.parquet`` holds the episode's repo and folder, the public columns of the episode
index, the released camera names and the split (``train`` or the eval split), and two kinds of
annotations: ``lab_annotations``, the lab's own from the h5, and ``annotator_annotations``, the
current record of every annotator who returned the episode, without the annotator's names and the
hashes the backend matches records with. QA, duplicate and critical columns stay internal.

Usage:
    uv run oopsie release index --release-dir <dir> --index episode_index.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from oopsie_backend.annotation.columns import ANNOTATION_RECORD, current_records
from oopsie_backend.index.store import KEY, read_index
from oopsie_backend.pipeline.registry import files_fingerprint
from oopsie_backend.release.config import DEFAULT_CONFIG, load_config, release_root
from oopsie_backend.release.plan import read_plan

RELEASE_INDEX = "release_index.parquet"
PUBLIC_COLUMNS = [
    "lab_id", "language_instruction", "task", "timestamp", "robot_name", "gripper_name", "policy_name",
    "control_freq", "uses_mobile_base", "biarm", "binary_gripper", "dexterous_hand", "gripper_dof",
    "action_space", "robot_state_keys", "num_steps",
    "duration_seconds", "unified_arm", "unified_end_effector", "end_effector_type", "embodiment",
    "policy_family", "policy_class", "frontier_group",
]
INTERNAL_RECORD_FIELDS = {"annotator", "name", "content_hash", "videos"}
PUBLIC_RECORD = pl.Struct([f for f in ANNOTATION_RECORD.fields if f.name not in INTERNAL_RECORD_FIELDS])
OPTIONAL = {"eval_split": pl.String, "annotation_records": pl.List(ANNOTATION_RECORD)}


def public_records(records: list[dict] | None, videos: list[dict] | None) -> list[dict]:
    current, _ = current_records(records, videos)
    return [{k: v for k, v in r.items() if k not in INTERNAL_RECORD_FIELDS} for r in current]


def build_release_index(plan: pl.DataFrame, index: pl.DataFrame) -> pl.DataFrame:
    released = plan.filter(pl.col("release_skip").is_null()).select(
        KEY,
        "release_repo",
        "release_path",
        pl.col("release_lab").alias("lab"),
        pl.col("release_number").alias("episode"),
        pl.col("release_videos").list.eval(pl.element().struct.field("name")).alias("cameras"),
    )
    df = released.join(index, on=KEY, how="left")
    annotations = [public_records(r, v) for r, v in zip(df["annotation_records"].to_list(), df["videos"].to_list())]
    return (
        df.with_columns(
            pl.Series("annotator_annotations", annotations, dtype=pl.List(PUBLIC_RECORD)),
            pl.when(pl.col("eval_split").is_null()).then(pl.lit("train")).otherwise(pl.col("eval_split")).alias("split"),
        )
        .rename({"annotations": "lab_annotations"})
        .select(
            KEY, "release_repo", "release_path", "lab", "episode", *PUBLIC_COLUMNS, "cameras", "split",
            "lab_annotations", "annotator_annotations",
        )
        .sort("release_repo", "release_path")
    )


def write_release_index(root: Path, index_path: Path) -> str:
    """Write ``release_index.parquet`` from the plan and the current index; returns its fingerprint."""
    columns = [*PUBLIC_COLUMNS, "annotations", "videos"]
    index = read_index(index_path, columns, optional=OPTIONAL)
    out = root / RELEASE_INDEX
    tmp = out.with_suffix(".tmp")
    build_release_index(read_plan(root), index).write_parquet(tmp)
    tmp.replace(out)
    return files_fingerprint([out])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--release-dir", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    args = parser.parse_args(argv)
    root = release_root(args.release_dir, load_config(args.config))
    write_release_index(root, args.index)
    print(f"wrote {root / RELEASE_INDEX}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
