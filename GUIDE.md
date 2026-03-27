# Training Guide

## Quick Start

All commands are run from the project root with `uv run`.

```bash
# Fresh start with an experiment config
uv run python -m src.train experiment=lewm_misato_1000_v3

# Override any config value on the command line
uv run python -m src.train experiment=lewm_misato_1000_v3 optimizer.lr=3e-4 trainer.batch_size=128
```

## Resuming a Run

Pass the path to a checkpoint with `resume=`. Training continues from the next epoch.

```bash
uv run python -m src.train experiment=lewm_misato_1000_v3 \
  +resume=outputs/checkpoints/lewm_misato_1000_v3/epoch_0014.pt
```

> **Note:** The `+` prefix is required because `resume` is not defined in `configs/config.yaml`. Without it, Hydra raises an error about an unknown key.

Checkpoints are saved at `outputs/checkpoints/<experiment.name>/epoch_NNNN.pt`.
To find the latest checkpoint for a run:

```bash
ls outputs/checkpoints/lewm_misato_1000_v3/
```

The checkpoint stores: model weights, optimizer state, epoch number, global step, and best val loss — so the LR schedule and optimizer momentum resume correctly.

## Config Layout

Configs use [Hydra](https://hydra.cc/) with a composition system. The root config is `configs/config.yaml`; it loads sub-configs from five groups:

```
configs/
  config.yaml            ← root, sets defaults list
  data/
    villin.yaml          ← Villin protein (simulated trajectories)
    misato.yaml          ← MISATO dataset (HDF5)
  model/
    lewm.yaml            ← BioLeWM for Villin
    lewm_misato.yaml     ← BioLeWM for MISATO (different input dims)
    autoencoder.yaml     ← Autoencoder baseline
  optimizer/
    adamw.yaml           ← AdamW (lr, weight_decay, betas, warmup_epochs)
  trainer/
    default.yaml         ← batch_size, num_epochs, checkpointing, logging
  experiment/
    lewm_misato_1000_v3.yaml  ← overrides all groups for a specific run
    lewm_misato_1000_v2.yaml
    lewm_misato_1000.yaml
    lewm_villin.yaml
    ...
```

### Key Config Values

**`configs/trainer/default.yaml`**
| Key | Default | Meaning |
|-----|---------|---------|
| `batch_size` | 176 | Training batch size |
| `num_epochs` | 50 | Total epochs |
| `gradient_clip_norm` | 1.0 | Grad clip |
| `log_every_n_steps` | 100 | MLflow step logging frequency |
| `val_every_n_epochs` | 1 | Validation frequency |
| `checkpoint_every_n_epochs` | 5 | Periodic checkpoint frequency |

**`configs/optimizer/adamw.yaml`**
| Key | Default | Meaning |
|-----|---------|---------|
| `lr` | 1e-4 | Peak learning rate |
| `weight_decay` | 0.05 | AdamW weight decay |
| `betas` | [0.9, 0.999] | Adam betas |
| `warmup_epochs` | 5 | Linear warmup before cosine decay |

**`configs/model/lewm_misato.yaml`** (encoder section)
| Key | Value | Meaning |
|-----|-------|---------|
| `input_channels` | 2 | Distance map channels |
| `image_size` | 64 | Spatial resolution of contact map |
| `patch_size` | 8 | ViT patch size |
| `hidden_dim` | 192 | Encoder embedding dim |
| `num_layers` | 12 | Transformer depth |
| `projector_dim` | 192 | Projection head dim |

**`configs/data/misato.yaml`** (dataset section)
| Key | Value | Meaning |
|-----|-------|---------|
| `hdf5_path` | `outputs/data/misato_*/raw/MD.hdf5` | HDF5 trajectory file |
| `train_split` / `val_split` | `.txt` split files | Lists of molecule IDs |
| `sub_trajectory_length` | 4 | Frames per training sample (context + targets) |
| `map_size` | 64 | Contact map size |

### Experiment Files

Experiment configs use `# @package _global_` so their keys override the global config. They typically:
1. Override data/model/optimizer/trainer groups via `defaults`
2. Set `experiment.name` (used for checkpoint dir and MLflow run name)
3. Override specific dataset paths or hyperparameters

```yaml
# @package _global_
defaults:
  - override /model: lewm_misato
  - override /data: misato

experiment:
  name: lewm_misato_1000_v3
  seed: 42

data:
  dataset:
    hdf5_path: ${output_dir}/data/misato_1000/raw/MD.hdf5
```

## Creating a New Experiment

Copy the most recent experiment config and bump the name:

```bash
cp configs/experiment/lewm_misato_1000_v3.yaml configs/experiment/lewm_misato_1000_v4.yaml
# Edit name and any changed hyperparameters
uv run python -m src.train experiment=lewm_misato_1000_v4
```

## Outputs

All outputs land under `outputs/` (relative to CWD):

```
outputs/
  checkpoints/<experiment.name>/epoch_NNNN.pt
  mlruns/                        ← MLflow tracking data
  data/                          ← downloaded datasets
```

View MLflow metrics locally:

```bash
uv run mlflow ui --backend-store-uri outputs/mlruns
# Open http://localhost:5000
```

## LR Schedule

The schedule is cosine decay with linear warmup, computed per step:

- Steps 0 → `warmup_epochs * steps_per_epoch`: linear ramp from 0 to `lr`
- After warmup: cosine decay from `lr` to 0 over remaining steps

`steps_per_epoch = len(train_dataset) // batch_size`

When resuming, `global_step` is restored from the checkpoint so the schedule continues correctly.
