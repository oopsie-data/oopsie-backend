# Training dataset preparation

The training code (recipes, unification of actions, states, rates and cameras, and the HDF5, LeRobot and RLDS writers) lives in the public [`oopsie-dataset`](https://github.com/oopsie-data/oopsie-dataset) package, `oopsie_dataset.training`, so users of a release and the backend build training data the same way. Its [training docs](https://github.com/oopsie-data/oopsie-dataset/blob/main/docs/training.md) describe the recipe settings and formats.

This folder holds what only the backend needs:

| File | Responsibility |
|---|---|
| [build_dataset.py](build_dataset.py) | Selects from the episode index (on disk, readable, not a duplicate, not excluded by an annotation flag, not critical outside the eval splits), reads the mirror, stages episodes on fast storage, splits the work across the nodes of a multi-node job, and records the recipe in the index's `training_sets` column. CLI `oopsie training materialize`. |
| [pipeline_stages.py](pipeline_stages.py) | The manual `training_data` stage and the fingerprint of its recipe. |

## Run a recipe

```bash
uv run oopsie training materialize \
  --recipe configs/training/droid_joint_velocity.yaml \
  --data-dir /path/to/mirror \
  --index /path/to/episode_index.parquet \
  --out /path/to/training
```

`--recipe` takes a file, as in [configs/training](../../configs/training), or the name of a recipe `oopsie-dataset` bundles. `--workers N` sets parallelism, `--work-dir PATH` keeps reusable unified episodes on scratch storage, and `--stage-dir PATH` copies source episodes there in chunks before reading them.

To bring the upstream stages up to date first, run the pipeline target:

```bash
uv run oopsie pipeline run training --set training_recipe=configs/training/droid_joint_velocity.yaml
```

On Slurm: `sbatch slurm/pipeline.slurm training --set training_recipe=configs/training/droid_joint_velocity.yaml`. Training is manual; the nightly pipeline does not run it.
