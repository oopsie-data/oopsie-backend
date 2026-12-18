import hashlib
import json
from pathlib import Path

import h5py
import polars as pl
import pytest

from oopsie_backend.annotation.columns import ANNOTATION_RECORD
from oopsie_backend.index.core import ANNOTATION_STRUCT
from oopsie_backend.index.store import KEY, episode_key, read_index
from oopsie_backend.release import build, plan, release_index
from oopsie_backend.release.blurs import COMMIT_FILE, SNAPSHOT_H5
from oopsie_backend.release.config import ReleaseConfig, blurs_dir, repo_folder

ORG = "OopsieData-Submissions"
FILE = pl.Struct({"camera": pl.String, "path": pl.String, "size": pl.Int64, "sha256": pl.String, "git_oid": pl.String})
UNIFIED = pl.List(pl.Struct({"camera": pl.String, "name": pl.String}))


def write_episode(repo_dir, path, cameras):
    h5 = repo_dir / path
    h5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(h5, "w") as f:
        f.attrs["robot_profile"] = json.dumps({"camera_names": list(cameras)})
        group = f.create_group("observations/video_paths")
        for cam in cameras:
            group[cam] = f"{h5.stem}_{cam}.mp4"
            (h5.parent / f"{h5.stem}_{cam}.mp4").write_bytes(f"{path}{cam}".encode() * 10)
    return h5


@pytest.fixture
def release(tmp_path):
    mirror, root = tmp_path / "mirror", tmp_path / "release" / "test"
    episodes = {
        # (repo, path): (lab, eval_split, cameras, decision per camera)
        ("LabA", "a1.h5"): ("Lab A", None, ["front", "ir"], ["keep_source", "keep_source"]),
        ("LabA", "a2.h5"): ("Lab A", None, ["front"], ["replace_with_blur"]),
        ("LabA", "a3.h5"): ("Lab A", None, ["front"], ["keep_source"]),
        ("LabB", "b1.h5"): ("LabB", "id", ["front"], ["keep_source"]),
        ("LabB", "pending_review/b2.h5"): ("LabB", None, ["front"], ["keep_source"]),
        ("LabB", "b3.h5"): ("LabB", None, ["front"], ["source_unreadable"]),
        ("LabB", "b4.h5"): ("LabB", None, ["front"], None),
    }
    rows, decisions, manifest, snapshot = [], [], [], []
    for (repo, path), (lab, split, cameras, actions) in episodes.items():
        dataset = f"{ORG}/{repo}"
        h5 = write_episode(mirror / ORG / repo, path, cameras)
        videos = []
        for cam, action in zip(cameras, actions or [None] * len(cameras)):
            rel = str((h5.parent / f"{h5.stem}_{cam}.mp4").relative_to(mirror / ORG / repo))
            size = (h5.parent / f"{h5.stem}_{cam}.mp4").stat().st_size
            videos.append({"camera": cam, "path": rel, "size": size, "sha256": f"sha-{rel}", "git_oid": None})
            if action is None:
                continue
            blurred = f"labs/{repo}/{rel}" if action == "replace_with_blur" else None
            decisions.append(
                {"source_repo_id": dataset, "source_path": rel, "source_sha256": f"sha-{rel}",
                 "release_action": action, "blurred_path": blurred}
            )
            if blurred:
                data = b"blurred"
                (blurs_dir(root) / blurred).parent.mkdir(parents=True, exist_ok=True)
                (blurs_dir(root) / blurred).write_bytes(data)
                manifest.append(
                    {"source_repo_id": dataset, "source_path": rel,
                     "blurred_sha256": hashlib.sha256(data).hexdigest(), "blurred_size_bytes": len(data)}
                )
        snapshot.append({"dataset_repo": dataset, "repo_path": path, "h5_sha256": f"h5-{path}"})
        record = {
            "annotator": "alice", "name": "alice", "timestamp": "1", "outcome": "success", "failure_category": [],
            "severity": None, "episode_description": "ok", "additional_notes": None, "temporal_segments": [],
            "language_instruction": None, "content_hash": "c",
            "videos": [{"camera": v["camera"], "sha256": v["sha256"]} for v in videos],
        }
        rows.append(
            {
                KEY: episode_key(dataset, path), "dataset_repo": dataset, "repo_path": path, "public": True,
                "on_disk": True, "read_error": None, "lab_id": lab, "h5_size": h5.stat().st_size,
                "h5_sha256": f"h5-{path}", "videos": videos, "duplicate_of": None, "critical": False,
                "eval_split": split, "annotation_excluded": False,
                "unified_cameras": [{"camera": c, "name": None if c == "ir" else "exterior_front"} for c in cameras],
                "annotations": [], "annotation_records": [record],
                **{c: None for c in release_index.PUBLIC_COLUMNS if c != "lab_id"},
            }
        )
    schema = {
        "videos": pl.List(FILE), "unified_cameras": UNIFIED, "annotations": pl.List(ANNOTATION_STRUCT),
        "annotation_records": pl.List(ANNOTATION_RECORD), "critical": pl.Boolean, "eval_split": pl.String,
        "duplicate_of": pl.String, "read_error": pl.String,
    }
    index = tmp_path / "index.parquet"
    pl.DataFrame(rows, schema_overrides=schema, infer_schema_length=None).write_parquet(index)
    blurs = blurs_dir(root)
    blurs.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(decisions).write_parquet(blurs / "privacy_decisions.parquet")
    pl.DataFrame(manifest).write_parquet(blurs / "face_blur_manifest.parquet")
    pl.DataFrame(snapshot).write_parquet(root / SNAPSHOT_H5)
    (root / COMMIT_FILE).write_text("commit")
    cfg = ReleaseConfig(
        name="test", blur_repo="blurs", blur_revision="v1", repo_prefix=f"{ORG}/rel-",
        eval_repo_prefix=f"{ORG}/rel-eval-", index_repo=f"{ORG}/rel-index", first_repo_number=1,
        max_repo_bytes=10**9, max_repo_files=4, excluded_path_parts=["pending_review"],
    )
    return cfg, root, mirror, index


def test_plan_build_and_release_index(release):
    cfg, root, mirror, index = release
    plan.write_plan(root, index, cfg)
    p = plan.read_plan(root).sort("dataset_repo", "repo_path")
    skips = dict(zip(p["repo_path"], p["release_skip"]))
    assert skips == {
        "a1.h5": None, "a2.h5": None, "a3.h5": None, "b1.h5": None,
        "pending_review/b2.h5": "excluded_path", "b3.h5": "unreadable_video", "b4.h5": "after_snapshot",
    }
    released = p.filter(pl.col("release_skip").is_null())
    paths = dict(zip(released["repo_path"], zip(released["release_repo"], released["release_path"])))
    # Lab A (three episodes of two files) is larger than one repo, so it fills two with consecutive numbers; the eval episode has its own repo.
    assert paths["a1.h5"] == (f"{ORG}/rel-1", "Lab_A/000/000000")
    assert paths["a3.h5"] == (f"{ORG}/rel-2", "Lab_A/000/000002")
    assert paths["b1.h5"] == (f"{ORG}/rel-eval-1", "LabB/000/000000")

    build.build(root, mirror, workers=2)
    a1 = repo_folder(root, f"{ORG}/rel-1") / "Lab_A/000/000000"
    assert sorted(f.name for f in a1.iterdir()) == ["episode.h5", "exterior_front.mp4"]
    with h5py.File(a1 / "episode.h5") as f:
        assert {k: f["observations/video_paths"][k][()].decode() for k in f["observations/video_paths"]} == {
            "exterior_front": "exterior_front.mp4"
        }
        assert json.loads(f.attrs["robot_profile"])["camera_names"] == ["exterior_front"]
    a2 = repo_folder(root, paths["a2.h5"][0]) / paths["a2.h5"][1]
    assert (a2 / "exterior_front.mp4").read_bytes() == b"blurred"

    cols = read_index(index, plan.COLUMNS).sort(KEY)
    assert cols.filter(pl.col("release_skip").is_null()).height == 4
    blurred = cols.filter(pl.col("release_path") == paths["a2.h5"][1])["release_videos"][0][0]
    assert blurred["blurred_path"] == "labs/LabA/a2_front.mp4" and blurred["path"] == "exterior_front.mp4"

    release_index.write_release_index(root, index)
    ri = pl.read_parquet(root / release_index.RELEASE_INDEX)
    assert ri.height == 4
    assert dict(zip(ri["release_path"], ri["split"]))["LabB/000/000000"] == "id"
    record = ri["annotator_annotations"][0][0]
    assert "annotator" not in record and record["outcome"] == "success"


def test_plan_is_written_once(release):
    cfg, root, _, index = release
    plan.write_plan(root, index, cfg)
    changed = ReleaseConfig(**{**cfg.__dict__, "max_repo_bytes": cfg.max_repo_bytes * 10})
    with pytest.raises(RuntimeError, match="other inputs"):
        plan.write_plan(root, index, changed)


class FakeApi:
    """The HfApi calls of the upload, with tags and the index repo's files kept in memory."""

    def __init__(self, store):
        self.store = store

    def create_repo(self, repo_id, **_):
        self.store["repos"].setdefault(repo_id, {"commit": None, "tags": {}, "files": {}})

    def upload_large_folder(self, repo_id, folder, **_):
        self.store["repos"][repo_id]["commit"] = f"c-{repo_id}"

    def dataset_info(self, repo_id):
        return type("Info", (), {"sha": self.store["repos"][repo_id]["commit"]})

    def list_repo_refs(self, repo_id, **_):
        tags = [type("Tag", (), {"name": n, "target_commit": c}) for n, c in self.store["repos"][repo_id]["tags"].items()]
        return type("Refs", (), {"tags": tags})

    def create_tag(self, repo_id, tag, revision, **_):
        self.store["repos"][repo_id]["tags"][tag] = revision

    def create_commit(self, repo_id, operations, **_):
        repo = self.store["repos"][repo_id]
        repo["commit"] = f"c{len(self.store['commits'])}"
        self.store["commits"].append([op.path_in_repo for op in operations])
        for op in operations:
            repo["files"][op.path_in_repo] = Path(op.path_or_fileobj).read_bytes()
        return type("Info", (), {"oid": repo["commit"]})


def test_upload_pins_and_tags_every_repo(release, monkeypatch, tmp_path):
    from oopsie_backend.release import upload

    cfg, root, mirror, index = release
    plan.write_plan(root, index, cfg)
    build.build(root, mirror, workers=2)
    release_index.write_release_index(root, index)
    store = {"repos": {}, "commits": []}
    monkeypatch.setattr(upload, "HfApi", lambda: FakeApi(store))

    def download(repo_id, filename, **_):
        path = tmp_path / "hub" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(store["repos"][repo_id]["files"][filename])
        return str(path)

    monkeypatch.setattr(upload, "hf_hub_download", download)
    upload.upload(root, cfg, workers=1)
    manifest = json.loads(store["repos"][cfg.index_repo]["files"]["test/release.json"])
    assert manifest["repos"] == {
        "train": {f"{ORG}/rel-1": f"c-{ORG}/rel-1", f"{ORG}/rel-2": f"c-{ORG}/rel-2"},
        "eval": {f"{ORG}/rel-eval-1": f"c-{ORG}/rel-eval-1"},
    }
    assert all(r["tags"] == {"test": r["commit"]} for r in store["repos"].values())

    upload.upload(root, cfg, workers=1)
    assert len(store["commits"]) == 1
