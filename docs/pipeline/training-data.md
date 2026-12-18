# Training data

Episodes from different labs record different action spaces, control rates, joint counts and cameras. A training set needs one consistent layout, so training data is materialized by **recipes**: YAML files in `configs/training/` that name which episodes to use, how to unify them, and which output formats to write. Nothing is materialized nightly; every recipe is built on request.

| Stage | Target | Runs after | Writes |
|---|---|---|---|
| `training_data` (manual) | `training` | `critical_episodes`, `eval_split`, `annotation_flags`, `unified_camera_names`, `training_recipe_state` | `<training_dir>/<recipe>/`, `training_sets` |

```bash
uv run oopsie pipeline run training --set training_recipe=configs/training/droid_joint_velocity.yaml
sbatch slurm/pipeline.slurm training --set training_recipe=configs/training/all_native.yaml   # on LS6
uv run oopsie training materialize --recipe configs/training/eef_quat.yaml \
    --data-dir <mirror> --index episode_index.parquet --out <training dir>
```

The pipeline target first brings the index, QA, critical flags, eval split and annotation flags up to date, then materializes the recipe. `oopsie training materialize` uses the index as it is.

## Steps

1. **Select** episodes from the index. These are always left out:
   - episodes not on disk, or unreadable;
   - duplicate copies;
   - episodes the [annotation flags](annotation/flags.md) exclude (`annotation_excluded`);
   - critical episodes, except those of a held-out eval split (`id`, `od_task_id_scene`, `od_task_od_scene`). Those were chosen among episodes that were not critical, so later changes to QA or `configs/critical.yaml` cannot shrink the eval set.

   The recipe's `selection` then filters the rest. `selection.splits` picks the eval split: `train` (the default) takes the episodes the eval split does not hold out, and `id`, `od_task_id_scene`, `od_task_od_scene` or `excluded` take the held-out ones, so a recipe can materialize the eval set.
2. **Compute** each robot's gripper range from the mirror.
3. **Unify** each episode into `episodes/<episode_key>.h5`, with one video per camera role in `episodes/<episode_key>/`. An episode that cannot be unified under the recipe is skipped, and the manifest records why. With `node_stage_dir` set, the episodes and their videos are copied there 1,000 at a time and each chunk's copies are removed once it is unified. In a multi-node job, the gripper ranges and the unification are split across the nodes.
4. **Write** `manifest.parquet`, `layout.json`, `recipe.yaml` and every format in `formats`.
5. **Record** the recipe in the index's `training_sets` column for every included episode.

The dataset is built in `<training_work_dir>/<recipe name>/`. If `training_dir` differs, the finished dataset is copied to `<training_dir>/<recipe name>/`, replacing the earlier copy. The unified episodes are copied only for the `hdf5` format. On LS6, the work directory is on `$SCRATCH` and the training directory on corral.

A unified episode is reused when all of these are unchanged since it was written:
- its source file;
- the recipe's unification settings (`rate_hz`, `upsample`, `actions`, `state`, `cameras`);
- the unification code;
- its robot's gripper range.

A change of `selection` or `formats` therefore only rewrites the outputs. The labels of the episodes live in the manifest, so new annotations do not require unifying again either.

## Recipes, unification and formats

The recipe format, the unification of actions, states, rates and cameras, and the output formats are shared with the public [`oopsie-dataset`](https://github.com/oopsie-data/oopsie-dataset) package, which holds the training code; see its [training docs](https://github.com/oopsie-data/oopsie-dataset/blob/main/docs/training.md). The backend adds the curation filters of the steps above, reads the mirror instead of a release, and also accepts `selection.repo_kinds` (`contributor`, `external`) and `selection.datasets` / `exclude_datasets` (dataset repo ids). Recipes are files, as in `configs/training/`, or the names of the recipes `oopsie-dataset` bundles.

Camera roles match the [unified camera names](camera-names.md) of the index's `unified_cameras` column. A camera that is left out or marked `unknown` has no unified name and fills no role. An episode the camera names stage has not seen is skipped, and the unified episodes record the camera names they were written with, so a changed name rewrites them.

### Image-only RLDS

In target mode, `actions.keys` and `state.keys` each select what to export.
The `sample_images_rlds` recipe leaves both unset, so the build reads camera
paths from HDF5 metadata and timing from the index's `num_steps` and `control_freq`.
Each step has RGB images, a camera mask, the reward, the discount, episode
flags and the language instruction. The export omits robot states and actions.

```bash
release=data/releases/2026-11-08
cp -n "$release/episode_index_sample.parquet" "$release/episode_index_images.parquet"
uv run oopsie index camera-names --index "$release/episode_index_images.parquet"
uv run oopsie training materialize \
    --recipe configs/training/sample_images_rlds.yaml \
    --data-dir "$release/sample_data" \
    --index "$release/episode_index_images.parquet" \
    --out "$release/training"
```

The camera mask follows the slot order `wrist_1`, `wrist_2`, `exterior_1`.
Each slot is a 180×320 RGB image. The role patterns use the index's
`unified_cameras` names. The exterior slot prefers front, side, top, then
back views. A head or body view fills the slot when no fixed exterior view
matches. Missing or unreadable views get black frames with a false mask entry.
An episode needs at least one readable assigned view. The manifest's `camera_sources` column
maps output roles back to source camera names.

`cameras.roles` controls the number of images per step. `rate_hz` controls
temporal sampling, and episode lengths remain variable.

Preview the assignment for a representative episode from each camera setup.

```bash
uv run oopsie index camera-sheet \
    --recipe configs/training/sample_images_rlds.yaml \
    --data-dir "$release/sample_data" \
    --index "$release/episode_index_images.parquet" \
    --out "$release/analysis/sample_images_camera_sheet.html"
```

Use TensorFlow Datasets to read a step and check its camera mask.

```python
import tensorflow_datasets as tfds

builder = tfds.builder_from_directory(
    "data/releases/2026-11-08/training/sample_images_rlds/rlds/sample_images_rlds/1.0.0"
)
episode = next(iter(builder.as_dataset(split="train")))
observation = next(iter(episode["steps"]))["observation"]
image = observation["exterior_1"]
image_is_present = observation["camera_mask"][2]
```
