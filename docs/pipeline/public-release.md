# Public release

The public release copies the curated episodes, with faces blurred, into private Hub dataset repos that are built for downloading. A [data release](release.md) pins the labs' own repos; the public release instead lays out every episode the same way: `<repo>/<lab>/<GGG>/<NNNNNN>/` holds `episode.h5` and one `<camera>.mp4` per camera, named by its [unified camera name](camera-names.md). A release index lists every released episode with its public columns and annotations.

| Stage | Target | Runs after | Writes |
|---|---|---|---|
| `public_release_config` (manual) | `public_release` | | fingerprint of `configs/public_release.yaml` |
| `release_blurs` (manual) | `public_release` | `public_release_config` | `blurs/`, `blurs.commit`, `snapshot_h5.parquet` |
| `release_plan` (manual) | `public_release` | `release_blurs`, `critical_episodes`, `eval_split`, `annotation_flags`, `unified_camera_names` | `plan.parquet`, `release_repo`, `release_path`, `release_videos`, `release_skip` |
| `release_folders` (manual) | `public_release` | `release_plan` | `repos/<repo>/<lab>/<GGG>/<NNNNNN>/` |
| `release_index` (manual) | `public_release` | `release_folders`, `annotation_flags`, `unified_embodiments`, `unified_policies` | `release_index.parquet` |
| `release_upload` (manual) | `public_release_upload` | `release_index` | the Hub repos, `uploaded.json` |

Every output lives in `<release_dir>/<name>/` (`release_dir` in `configs/pipeline.yaml`, `name` in `configs/public_release.yaml`). The `public_release` target stops before anything reaches the Hub, so the plan, the folders and the release index can be inspected first; `public_release_upload` then creates the repos and uploads them.

```bash
sbatch slurm/pipeline.slurm public_release            # on LS6: plan, folders and release index
sbatch slurm/pipeline.slurm public_release_upload     # after inspection: create the repos and upload
uv run oopsie release plan --release-dir <dir> --index episode_index.parquet   # one step on its own
```

## Face blurring

The blur repo (`blur_repo` at `blur_revision`) holds the face-blurred replacement videos of a frozen snapshot of the contributor repos, and `privacy_decisions.parquet`, a decision for every video of that snapshot: `replace_with_blur`, `keep_source` or `source_unreadable`. A video is matched to its decision by repo, path and sha256, so a video that changed after the snapshot has none. A blurred replacement is copied only when its sha256 matches the blur repo's manifest; a missing replacement never falls back to the original.

## Which episodes are released

An episode is released when all of these hold; otherwise `release_skip` names the first that fails:

| `release_skip` | The episode |
|---|---|
| `not_public` | is not in the public stats: an imported dataset or a placeholder lab id |
| `not_on_disk`, `read_error` | is missing from the mirror or unreadable |
| `duplicate` | is a duplicate copy (`duplicate_of`) |
| `critical` | is [critical](critical-episodes.md), held-out eval episodes included |
| `annotation_excluded` | is excluded by an [annotation flag](annotation/flags.md) |
| `eval_excluded` | is in the `excluded` part of the [eval split](eval-split.md), held out from both train and eval |
| `excluded_path` | lies under a folder of `excluded_path_parts`, such as `pending_review` |
| `after_snapshot` | changed or appeared after the snapshot: its h5 differs from the snapshot commit's, or a video has no decision |
| `unreadable_video` | has a video the blur pass could not read |
| `missing_blur` | has a video marked for blurring without a replacement |
| `no_camera_names`, `camera_name_conflict`, `no_video` | has no unified camera names, two released cameras with the same name, or no camera with a unified name |

Cameras without a unified name, such as infrared cameras, are left out of the released episode.

## Layout

Held-out eval episodes (`id`, `od_task_id_scene`, `od_task_od_scene`) go to the eval repos (`eval_repo_prefix`), all others to the train repos (`repo_prefix`); repos are numbered from `first_repo_number`. In each, the episodes of a lab, by canonical `lab_id`, are numbered from `000000` in repo and path order and grouped into folders of 1,000: episode 12345 of a lab is `<lab>/012/012345/`. Labs are packed into repos of at most `max_repo_bytes` and `max_repo_files`. A lab that fits into one repo is never split; a larger lab fills repos of its own, and its numbers continue from one repo to the next.

The released `episode.h5` is the mirror's h5 with two changes: `observations/video_paths` maps each unified camera name to `<name>.mp4`, and the robot profile's `camera_names` lists the unified names. The folder build writes `episode.h5` last, so a rerun skips complete episodes and redoes interrupted ones.

## The plan is written once

`plan.parquet` fixes, for every index episode, its repo, lab folder and number, or why it is left out. It is written on the first run and kept: later runs only rewrite the index columns from it, and a changed `configs/public_release.yaml` or blur commit makes the run fail rather than renumber the release. A later release uses a new `name` and starts at a new `first_repo_number`.

## Release index

`release_index.parquet` has one row per released episode:

| Column | Content |
|---|---|
| `episode_key` | the key of the episode index |
| `release_repo`, `release_path` | the repo and the episode folder in it |
| `lab`, `episode` | the lab folder and the episode number |
| `lab_id`, `language_instruction`, `task`, `timestamp`, `robot_name`, `gripper_name`, `policy_name`, `control_freq`, `uses_mobile_base`, `biarm`, `binary_gripper`, `dexterous_hand`, `gripper_dof`, `action_space`, `robot_state_keys`, `num_steps`, `duration_seconds` | from the [episode index](episode-index.md) |
| `unified_arm`, `unified_end_effector`, `end_effector_type`, `embodiment`, `policy_family`, `policy_class`, `frontier_group` | from the [embodiments](embodiments.md) and [policies](policies.md) |
| `cameras` | the unified names of the released videos |
| `split` | `train`, or the eval split of a held-out episode |
| `lab_annotations` | the lab's own annotations from the h5 |
| `annotator_annotations` | each annotator's current record: labels, segments and corrected instruction, without the annotator's name |

The release index is rewritten on every run, so it picks up new annotations while the plan stays fixed until the release is published.

## Hub repos

All release repos are created private. Each data repo is uploaded and its commit tagged with the release name. The index repo then gets one commit with `<name>/release_index.parquet` and `<name>/release.json`, which is tagged with the release name as well. `release.json` pins the release:

| Key | Content |
|---|---|
| `name` | the release name, also the tag of every repo |
| `index`, `index_sha256` | the release index file and its sha256 |
| `layout`, `group_size` | the episode folder layout and the episodes per group folder |
| `repos` | `train` and `eval`, each mapping a data repo to its commit |

A published release never changes: a rerun of the upload with the same manifest does nothing, and one with a different manifest, or a tag that points elsewhere, fails. Changes are published as a new release.

The release repos' ids start with `OopsieData-Submissions/oopsie-data-release-`, which `configs/repositories.yaml` lists under `infra_prefixes`, so the sync never downloads them and the stats never count their episodes twice. The blur repo is listed as infra as well.
