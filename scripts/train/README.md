Please see our [training instructions](../../docs/training.md).

## Load OpenFold ShortMonomers

The [data-only config](configs/openfold_short_data.yaml) loads local OpenFold
structures and compressed A3Ms on demand. Its manifest stores entry metadata.
The loader caps each source alignment at 4,096 unique rows in source order
before Boltz samples up to 128 rows for the batch. The config uses uniform
sampling and has no validation split.
Both OpenFold configs set `cropper: null` to preserve the full monomer.

Run these commands from the repository root in the training environment.
Rebuild the index when the local archive changes.

```bash
python -m pip install -e '.[openfold]'
python scripts/process/index_openfold_short.py data/openfold3_short
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m experiments.scratch.benchmark_dataloader \
  --config scripts/train/configs/openfold_short_data.yaml --workers 0 2 4 8
```

The config expects a local Boltz-1 CCD dictionary at `openfold_ccd_path`.
The benchmark reads CPU batches and reports startup and steady-state
performance. Use the YAML's `data:` section in a Boltz-1 fine-tuning config.

## Fine-tune Boltz-1 with OpenFold GGF

The [OpenFold GGF config](configs/ggf_harmonic_rbf_openfold.yaml) initializes
from `weights/boltz1.ckpt` and uses a separate harmonic proposal cutoff for
each chain length in the OpenFold manifest. Regenerate the schedule report
after changing the indexed dataset.

```bash
python -m experiments.scratch.openfold_eigenfold_schedule \
  --output data/openfold3_short/eigenfold_schedule.json
```

The config uses the report's `by_length[N].tmax` values and a proposal floor of
0.01. EigenFold's active-mode setting applies when computing the schedule.
GGF samples its log-uniform proposal times from the configured bounds.

## Set the checkpoint interval

Set `checkpoint_every_n_epochs` or `checkpoint_every_n_train_steps` at the top
level of the YAML, or pass one as a command-line override. Training steps count
optimizer updates. By default, the trainer saves every epoch.

```bash
python scripts/train/train.py --config scripts/train/configs/ggf_harmonic_rbf.yaml checkpoint_every_n_train_steps=100
```

The harmonic RBF config writes `checkpoints/step_N.ckpt` inside each run
directory. Its `checkpoints/last.ckpt` points to the latest saved step.

## Submit training with Slurm

Run the submitter with the Python environment you use for training.

```text
python scripts/train/submit_slurm.py [sbatch flags...] -- CONFIG [key=value ...]
```

Set `trainer.num_nodes` and `trainer.devices` to positive integers in the YAML or with
overrides. `trainer.devices` is the number of GPUs per node. Slurm launches one rank per GPU.
Use flags before `--` for your account, partition, or resource overrides. The defaults are
8 CPUs per task, 32G of memory per node, and 2 hours.

With a configured training YAML, this command requests two nodes with four GPUs each.

```bash
python scripts/train/submit_slurm.py \
  --account="$SLURM_ACCOUNT" --partition="$SLURM_PARTITION" \
  -- scripts/train/configs/structure.yaml trainer.num_nodes=2 trainer.devices=4
```

Submission reserves the managed run directory and snapshots the resolved configuration.
The job uses that snapshot when it starts. Slurm writes `slurm-<job ID>.out` and
`slurm-<job ID>.err` inside the run directory. A queued or canceled job can have a reserved
directory before training writes its logs.

To resume, pass `resume=/path/to/checkpoints/last.ckpt` after the config path. A checkpoint
from a managed run reuses that run directory.
