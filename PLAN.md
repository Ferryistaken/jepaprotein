# BioLeWM: A JEPA World Model for Protein Conformational Dynamics

## Project Overview

Build a latent world model that learns to predict protein conformational dynamics, trained on molecular dynamics (MD) simulation data. The architecture follows LeWorldModel (LeWM) — a Joint Embedding Predictive Architecture (JEPA) with SIGReg regularization — adapted from robotics to molecular biology.

**Core mapping:** (protein conformation, temperature) → next protein conformation, learned entirely in latent space.

**Single-protein focus:** We start with ONE protein — the villin headpiece subdomain (PDB: 1VII, 35 residues) — and prove the approach works before generalizing. Villin is the most studied fast-folding protein in MD literature, with millisecond-scale reference trajectories from D.E. Shaw Research available for validation.

**Falsifiable hypothesis:** A JEPA world model with SIGReg regularization learns latent representations of protein conformational dynamics that (a) encode physically meaningful structural properties recoverable by linear probes, (b) detect physically implausible conformational transitions, and (c) produce multi-step rollouts that remain physically valid longer than a naive baseline, all without reconstruction loss or pretrained encoders.

---

## Stack & Tooling

```
uv       → environment management + script execution
Hydra    → config-driven experiments
tinygrad → training
MLflow   → experiment tracking
```

### Rules
- Reproducible from config + code
- No manual experiment tracking
- No unnamed checkpoints
- No script duplication
- No hardcoded hyperparameters
- Every run tracked in MLflow

### Mental model
- uv: run
- Hydra: config
- tinygrad: train
- MLflow: track

---

## Background: What LeWM Does

LeWorldModel (Maes et al., 2026, arXiv:2603.19312) learns a latent world model from raw pixels:

- **Encoder:** ViT-Tiny (~5M params). Maps 224×224 images → 192-dim latent vectors z via [CLS] token + projection MLP with BatchNorm.
- **Predictor:** Transformer (~10M params) with causal masking. Takes (z_t, a_t) → ẑ_{t+1}. Actions injected via Adaptive Layer Normalization (AdaLN) with zero-initialized parameters.
- **Loss:** `L = MSE(ẑ_{t+1}, z_{t+1}) + λ · SIGReg(Z)` with λ=0.1
- **SIGReg:** Projects embeddings onto M=1024 random unit directions, applies Epps-Pulley normality test to each 1D projection, averages. By Cramér-Wold theorem, this provably enforces isotropic Gaussian embedding distribution → prevents collapse without EMA, stop-gradient, or pretrained encoders.
- **Planning:** Cross-Entropy Method (CEM) optimizes action sequences in latent space via Model Predictive Control (MPC).

We adapt this to protein MD.

**Key competitor:** Ianeselli et al. (bioRxiv 2025.03.26.645554) built a *generative* world model for protein folding using evolution strategy + dihedral rotations. They decode back to atomistic structures and validate against equilibrium MD. Our JEPA approach is non-generative (predicts in latent space, never reconstructs) with provable anti-collapse — a fundamentally different paradigm that should be compared head-to-head.

---

## Falsifiable Experiments

These are the experiments that determine whether the project works. Each has a clear pass/fail criterion defined BEFORE running.

### Experiment 1: Latent Space Probing (does the encoder learn physics?)

**Hypothesis:** Linear probes trained on frozen LeWM embeddings can recover physical quantities (RMSD-to-native, radius of gyration, native contact fraction) with Pearson r > 0.85.

**Baselines:**
- Random encoder (untrained ViT-Tiny with same architecture): establishes floor
- PCA of distance maps (top-k principal components): tests whether a linear compression already captures physics
- Autoencoder (same encoder architecture but trained with reconstruction loss): tests whether JEPA representations are better or worse than reconstruction-based ones

**Protocol:**
1. Freeze trained encoder
2. Encode all test frames → z vectors
3. Compute ground-truth RMSD, Rg, native contacts, SASA from raw coordinates (via mdtraj)
4. Train linear probe (single Linear layer) and MLP probe (2-layer, ReLU) on z → physical quantity
5. Report MSE and Pearson r on held-out test set
6. Compare all methods on same train/test split

**Pass criterion:** LeWM linear probe r > 0.85 for RMSD and Rg, AND LeWM outperforms random encoder AND PCA baselines on at least 2 of 4 quantities.

**Fail criterion:** If PCA of raw distance maps achieves higher r than LeWM, the learned representations aren't adding value beyond trivial compression.

### Experiment 2: Violation of Expectation (does the predictor learn dynamics?)

**Hypothesis:** The predictor assigns significantly higher surprise (prediction error) to physically implausible transitions than to normal dynamics.

**Perturbation types:**
- **Structural teleportation:** mid-trajectory, replace conformation with one from a completely different part of the simulation (large RMSD jump)
- **Time reversal:** reverse the order of frames in a sub-trajectory (dynamics run backwards)
- **Temperature mismatch:** feed a 500K trajectory but label it as 300K (wrong action conditioning)

**Protocol:**
1. Take unperturbed test trajectories
2. Roll out predictor autoregressively, measure surprise = MSE(ẑ_{t+1}, z_{t+1}) at each step
3. Apply each perturbation at a known timestep
4. Compare surprise distributions: perturbed vs unperturbed
5. Statistical test: paired t-test at perturbation frame, significance threshold p < 0.01

**Pass criterion:** Structural teleportation produces a significant surprise spike (p < 0.01). Temperature mismatch produces a detectable but smaller effect.

**Fail criterion:** If surprise is indistinguishable between perturbed and unperturbed trajectories, the predictor hasn't learned meaningful dynamics.

### Experiment 3: Rollout Validity (can we simulate forward?)

**Hypothesis:** Autoregressive latent rollouts remain physically valid (measured by decoded distance map plausibility) for at least 10 steps, outperforming a "repeat last frame" baseline.

**Baselines:**
- **Repeat-last-frame:** predict z_{t+1} = z_t (no dynamics). This is the trivial baseline.
- **Linear extrapolation:** predict z_{t+1} = z_t + (z_t - z_{t-1}). Constant velocity in latent space.
- **Autoencoder predictor:** same architecture but encoder trained with reconstruction loss instead of SIGReg.

**Protocol:**
1. Encode a starting frame z_1 from test set
2. Autoregressively predict: z_1 → ẑ_2 → ẑ_3 → ... → ẑ_H for H = 5, 10, 20, 50
3. Also encode actual ground-truth frames from the same trajectory
4. Measure: (a) MSE between ẑ_t and z_t as function of t, (b) physical validity of decoded distance maps (triangle inequality violations, distance range plausibility), (c) cosine similarity of predicted vs actual embeddings over time
5. Compare rollout divergence curves across all methods

**Pass criterion:** LeWM rollouts have lower MSE than repeat-last-frame AND linear extrapolation for at least 10 steps. Decoded distance maps satisfy triangle inequality for at least 10 steps.

**Fail criterion:** If repeat-last-frame is competitive with LeWM for >5 steps, the dynamics are too slow at the chosen frame-skip and we need to increase it.

### Experiment 4: Comparison with Generative World Model (is JEPA better than generative?)

**Hypothesis:** LeWM's latent rollouts produce lower prediction error and encode more physical information than a reconstruction-based world model (autoencoder + predictor).

**Baseline:** An autoencoder world model with identical encoder and predictor architecture, but trained with reconstruction loss instead of SIGReg. This is the fairest apples-to-apples comparison: same capacity, same data, different training objective.

**Protocol:**
1. Train both models on identical data splits
2. Compare on Experiments 1-3 metrics
3. Also compare: training stability (loss curve smoothness), training speed (wall-clock to convergence), and embedding quality (how much of the embedding dimensions are actively used, measured by effective dimensionality)

**Pass criterion:** LeWM matches or outperforms the autoencoder baseline on at least 3 of 4 experiments while having smoother training curves.

---

## Project Structure

```
biolewm/
├── pyproject.toml              # uv project definition + dependencies
├── PLAN.md                     # This file
├── README.md
├── configs/                    # Hydra config tree
│   ├── config.yaml             # Top-level defaults
│   ├── model/
│   │   ├── lewm.yaml           # LeWM (JEPA + SIGReg)
│   │   └── autoencoder.yaml    # Reconstruction baseline
│   ├── data/
│   │   ├── villin.yaml         # Villin headpiece settings
│   │   └── trpcage.yaml        # (future) Trp-cage settings
│   ├── optimizer/
│   │   ├── adamw.yaml
│   │   └── sgd.yaml
│   ├── trainer/
│   │   └── default.yaml        # Epochs, batch size, logging freq
│   └── experiment/
│       ├── lewm_villin.yaml    # Main experiment
│       ├── autoencoder_villin.yaml  # Reconstruction baseline
│       └── ablation_lambda.yaml     # SIGReg weight sweep
├── src/
│   ├── __init__.py
│   ├── train.py                # Single entrypoint (Hydra + tinygrad)
│   ├── model/
│   │   ├── __init__.py
│   │   ├── encoder.py          # ViT encoder for distance maps
│   │   ├── predictor.py        # Transformer predictor with AdaLN
│   │   ├── sigreg.py           # SIGReg regularization
│   │   ├── lewm.py             # Full JEPA model
│   │   ├── autoencoder.py      # Reconstruction baseline model
│   │   └── projector.py        # MLP projection head
│   ├── data/
│   │   ├── __init__.py
│   │   ├── simulate.py         # OpenMM MD simulation runner
│   │   ├── process.py          # Trajectory → distance maps
│   │   └── dataset.py          # Dataset class (tinygrad-compatible)
│   └── eval/
│       ├── __init__.py
│       ├── probing.py          # Experiment 1: linear/MLP probes
│       ├── surprise.py         # Experiment 2: violation of expectation
│       ├── rollout.py          # Experiment 3: autoregressive rollouts
│       └── visualize.py        # t-SNE, latent trajectory plots
├── scripts/
│   ├── generate_data.sh        # Batch data generation
│   └── run_experiments.sh      # Run all 4 experiments
└── notebooks/                  # Analysis and figures
    └── results.ipynb
```

---

## Phase 0: Environment Setup

### pyproject.toml

```toml
[project]
name = "biolewm"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = [
    "tinygrad",
    "hydra-core>=1.3",
    "omegaconf",
    "mlflow",
    "numpy",
    "scipy",
    "openmm>=8.0",
    "mdtraj>=1.9",
    "pdbfixer",
    "matplotlib",
    "scikit-learn",
]

[tool.uv]
dev-dependencies = [
    "jupyter",
    "ipykernel",
]
```

### Commands

```bash
# Setup
uv sync

# Generate MD data
uv run python -m src.data.simulate protein=villin

# Train
uv run python -m src.train experiment=lewm_villin

# Override hyperparams
uv run python -m src.train experiment=lewm_villin optimizer.lr=3e-4 model.sigreg.lambda_weight=0.05

# Evaluate
uv run python -m src.eval.probing checkpoint=runs/lewm_villin/best.safetensors data=villin
uv run python -m src.eval.surprise checkpoint=runs/lewm_villin/best.safetensors data=villin
uv run python -m src.eval.rollout checkpoint=runs/lewm_villin/best.safetensors data=villin

# View experiment results
mlflow ui
```

---

## Phase 1: Data Generation (Villin Headpiece Only)

### 1.1 Target Protein

| Property | Value |
|----------|-------|
| Name | Villin headpiece subdomain (HP35) |
| PDB ID | 1VII |
| Residues | 35 |
| Fold type | Three-helix bundle |
| Folding time | ~5 μs |
| Why this one | Most studied fast-folder in MD literature. D.E. Shaw published millisecond-scale reference trajectories. Tons of published data to validate against. |

### 1.2 Simulation Protocol

**File: `src/data/simulate.py`**

The simulation protocol is configurable via Hydra (`configs/data/villin.yaml`).

```yaml
# configs/data/villin.yaml
protein:
  name: villin
  pdb_id: 1VII
  n_residues: 35

simulation:
  forcefield: amber14-all  # AMBER ff14SB
  water_model: tip3p
  box_padding_nm: 1.0
  ionic_strength_M: 0.15   # 150 mM NaCl

  integrator: LangevinMiddle
  timestep_fs: 2.0
  friction_ps: 1.0

  temperatures_K: [300, 350, 400, 450, 500]
  runs_per_temperature: 10
  equilibration_ns: 1.0
  production_ns: 100.0
  save_interval_ps: 10.0   # Save every 10 ps = every 5000 steps

processing:
  frame_skip: 10            # Take every 10th saved frame → 100 ps resolution
  distance_map_size: 64     # Resize to 64x64
  normalize_distance_nm: 2.0  # Divide distances by this for [0,1]-ish range
```

**Per simulation run:**
1. Fetch PDB with pdbfixer (handle missing atoms)
2. Solvate in TIP3P water, cubic box, 1.0 nm padding
3. Add ions: neutralize + 150 mM NaCl
4. Energy minimize (tolerance 10 kJ/mol/nm)
5. Equilibrate 1 ns (NPT, discard)
6. Produce 100 ns, save Cα coordinates every 10 ps → 10,000 frames per run

**Total data budget:**
- 5 temperatures × 10 runs × 10,000 frames = 500,000 raw frames
- After frame-skip of 10: ~50,000 training frames
- Storage: ~50,000 × 64 × 64 × 4 bytes ≈ 800 MB

**GPU time estimate:** ~3 hours per 100ns run on consumer GPU. 50 runs = ~150 GPU-hours = ~6 days continuous.

**Implicit solvent fallback:** If explicit solvent is too slow, switch to GBSA implicit solvent (10-100× faster). Each run becomes ~10-30 min. Total: ~1 day. Less realistic dynamics but sufficient for architecture validation.

### 1.3 Distance Map Representation

**File: `src/data/process.py`**

For each saved frame:
1. Extract Cα coordinates → (35, 3)
2. Compute pairwise Euclidean distance matrix → (35, 35)
3. Normalize: divide by 2.0 nm
4. Bilinear interpolate to 64×64
5. Store as single-channel float32

**Why distance maps:**
- Rotation/translation invariant (no wasted capacity learning SE(3))
- Naturally 2D → ViT processes as image
- Well-established in structural biology

### 1.4 Action Representation

Temperature, normalized:
```
a_t = (T_kelvin - 400) / 100
```
Shape: (1,). Constant within a trajectory, varies across trajectories.

### 1.5 Dataset Class

**File: `src/data/dataset.py`**

Each training sample is a sub-trajectory:
```
obs:     (T, 1, 64, 64)  — T consecutive distance maps
actions: (T, 1)           — T action scalars
```
Where T = 4 (sub-trajectory length, following LeWM).

Split by simulation run: 8 train / 1 val / 1 test per temperature (40/5/5 runs total).

---

## Phase 2: Model Architecture

All architecture choices configurable via Hydra.

### 2.1 Encoder (`src/model/encoder.py`)

```yaml
# configs/model/lewm.yaml (encoder section)
encoder:
  input_channels: 1
  image_size: 64
  patch_size: 8           # 8×8 = 64 patches
  hidden_dim: 192
  num_layers: 12
  num_heads: 3
  mlp_ratio: 4
  activation: gelu
  projector_dim: 192
  projector_bn: true      # Critical for SIGReg compatibility
```

ViT-Tiny: patches → linear embed → positional embeddings → 12 transformer layers → [CLS] token → projection MLP with BatchNorm → 192-dim z. ~5M params.

Note: The BatchNorm in the projector is essential. The final ViT layer uses LayerNorm, which constrains output statistics and prevents SIGReg from working. BatchNorm undoes this.

### 2.2 Predictor (`src/model/predictor.py`)

```yaml
# configs/model/lewm.yaml (predictor section)
predictor:
  hidden_dim: 192
  num_layers: 6
  num_heads: 16
  dropout: 0.1
  history_length: 3
  action_dim: 1
  adaLN_zero_init: true
  projector_dim: 192
  projector_bn: true
```

Transformer with causal masking. Actions injected via AdaLN at each layer: action → MLP → (γ, β) that modulate LayerNorm. AdaLN weights initialized to zero so actions have no effect at training start (stabilizes early training). ~10M params.

### 2.3 SIGReg (`src/model/sigreg.py`)

```yaml
sigreg:
  num_projections: 1024
  num_knots: 17
  knot_range: [0.2, 4.0]
  lambda_weight: 0.1
```

Implementation sketch (tinygrad):
```python
def sigreg(Z, M=1024, num_knots=17):
    """Z: (N, D) embeddings → scalar loss"""
    N, D = Z.shape

    # Random unit directions
    U = Tensor.randn(D, M)
    U = U / (U * U).sum(axis=0, keepdim=True).sqrt()

    # Project
    H = Z @ U  # (N, M)

    # Quadrature knots
    t = Tensor.linspace(0.2, 4.0, num_knots)

    # Empirical CF
    phase = H.unsqueeze(2) * t.reshape(1, 1, -1)  # (N, M, K)
    ecf_real = phase.cos().mean(axis=0)  # (M, K)
    ecf_imag = phase.sin().mean(axis=0)  # (M, K)

    # Target CF for N(0,1)
    target = (-0.5 * t * t).exp()

    # |ecf - target|^2 weighted by w(t) = exp(-t^2/2)
    diff_sq = (ecf_real - target.reshape(1, -1)).square() + ecf_imag.square()
    w = (-0.5 * t * t).exp()
    dt = (4.0 - 0.2) / (num_knots - 1)

    ep_stat = (diff_sq * w.reshape(1, -1)).sum(axis=1) * dt
    return ep_stat.mean()
```

Applied step-wise per timestep then averaged (following LeWM):
```python
sigreg_loss = sum(sigreg(emb[:, t, :]) for t in range(T)) / T
```

### 2.4 Full Model (`src/model/lewm.py`)

```python
class BioLeWM:
    def __call__(self, obs, actions):
        B, T = obs.shape[0], obs.shape[1]
        emb = self.encoder(obs.reshape(B*T, 1, 64, 64)).reshape(B, T, -1)
        next_emb = self.predictor(emb, actions)
        pred_loss = (next_emb[:, :-1] - emb[:, 1:]).square().mean()
        sig_loss = sum(sigreg(emb[:, t, :]) for t in range(T)) / T
        total = pred_loss + self.lambda_sigreg * sig_loss
        return {"pred_loss": pred_loss, "sigreg_loss": sig_loss, "total_loss": total}
```

### 2.5 Autoencoder Baseline (`src/model/autoencoder.py`)

Same encoder + predictor architecture, but with a decoder and reconstruction loss instead of SIGReg:
```
L = MSE(ẑ_{t+1}, z_{t+1}) + μ · MSE(decode(z_t), o_t)
```

---

## Phase 3: Training

### 3.1 Config

```yaml
# configs/trainer/default.yaml
trainer:
  batch_size: 128
  num_epochs: 50
  gradient_clip_norm: 1.0
  log_every_n_steps: 100
  val_every_n_epochs: 1
  checkpoint_every_n_epochs: 5

# configs/optimizer/adamw.yaml
optimizer:
  name: adamw
  lr: 1e-4
  weight_decay: 0.05
  betas: [0.9, 0.999]
  scheduler: cosine
  warmup_epochs: 5
```

### 3.2 Single Entrypoint (`src/train.py`)

```python
"""
Usage:
    uv run python -m src.train experiment=lewm_villin
    uv run python -m src.train experiment=lewm_villin optimizer.lr=3e-4
    uv run python -m src.train experiment=autoencoder_villin
"""
@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg):
    with mlflow.start_run(run_name=cfg.experiment.name):
        mlflow.log_params(flatten_config(cfg))
        model = build_model(cfg.model)
        dataset = build_dataset(cfg.data)
        optimizer = build_optimizer(model, cfg.optimizer)

        for epoch in range(cfg.trainer.num_epochs):
            for batch in dataset.train_loader():
                losses = model(batch.obs, batch.actions)
                losses["total_loss"].backward()
                clip_gradients(model, cfg.trainer.gradient_clip_norm)
                optimizer.step()
                optimizer.zero_grad()

                if step % cfg.trainer.log_every_n_steps == 0:
                    for k, v in losses.items():
                        mlflow.log_metric(k, v.item(), step=step)

            val_loss = evaluate(model, dataset.val_loader())
            mlflow.log_metric("val_loss", val_loss, step=epoch)

            if epoch % cfg.trainer.checkpoint_every_n_epochs == 0:
                save_checkpoint(model, optimizer, epoch, cfg)
                mlflow.log_artifact(checkpoint_path)
```

### 3.3 Diagnostics (log to MLflow)

- `pred_loss` — should decrease steadily
- `sigreg_loss` — should drop sharply early, plateau near 0
- `total_loss` — smooth, monotonic decrease
- `emb_variance` — should stay ~1.0 (collapse = drops toward 0)
- `emb_covariance` — mean |off-diagonal| should stay ~0
- `grad_norm_encoder`, `grad_norm_predictor`

### 3.4 Experiment Configs

```yaml
# configs/experiment/lewm_villin.yaml
defaults:
  - /model: lewm
  - /data: villin
  - /optimizer: adamw
  - /trainer: default
experiment:
  name: lewm_villin
  seed: 42
```

```yaml
# configs/experiment/ablation_lambda.yaml
defaults:
  - /model: lewm
  - /data: villin
  - /optimizer: adamw
  - /trainer: default
experiment:
  name: ablation_lambda
hydra:
  sweeper:
    params:
      model.sigreg.lambda_weight: 0.01, 0.05, 0.1, 0.2, 0.5
```

---

## Phase 4: Evaluation

All eval scripts take checkpoint + config from CLI.

### 4.1 Probing (Experiment 1) — `src/eval/probing.py`

Physical quantities (computed via mdtraj from raw coordinates):
- RMSD to native (how folded?)
- Radius of gyration Rg (how compact?)
- Native contact fraction Q (what fraction of native contacts formed?)
- Solvent-accessible surface area SASA

Probes: Linear(192→1) and MLP(192→64→1) trained with MSE + Adam for 100 epochs.

### 4.2 Surprise (Experiment 2) — `src/eval/surprise.py`

Perturbations applied mid-trajectory: structural teleportation, time reversal, temperature mismatch. Measure surprise = MSE(ẑ_{t+1}, z_{t+1}) per step, compare perturbed vs unperturbed.

### 4.3 Rollout (Experiment 3) — `src/eval/rollout.py`

Autoregressive rollout for H = 5, 10, 20, 50 steps. Compare MSE divergence against repeat-last-frame and linear extrapolation baselines.

### 4.4 Head-to-head (Experiment 4)

Run experiments 1-3 for both lewm_villin and autoencoder_villin, compare results.

---

## Phase 5: Decoder (Diagnostic Only)

Trained AFTER the world model on frozen embeddings. Never part of LeWM training.

Cross-attention decoder: 192-dim z → 64 learnable query tokens → cross-attention layers → 64×64 distance map. Trained with MSE reconstruction.

Used to decode latent rollouts for visual inspection and physical validity checks (triangle inequality, distance ranges).

---

## Implementation Order

Each step produces a testable artifact.

1. **Data pipeline:** `simulate.py`, `process.py`, `dataset.py`, villin config. Test: 1 short trajectory, verify distance maps.
2. **SIGReg:** `sigreg.py`. Test: Gaussian input → loss ≈ 0, constant input → loss large.
3. **Encoder:** `encoder.py`, `projector.py`. Test: forward pass, verify shape (B, 192).
4. **Predictor:** `predictor.py`. Test: forward pass with encoder outputs + actions.
5. **Full model + training loop:** `lewm.py`, `train.py`, configs. Test: 100 steps on tiny data, losses decrease.
6. **Generate full dataset:** All 50 simulations (start early — takes days).
7. **Train LeWM:** Full training, monitor in MLflow, tune λ if needed.
8. **Train baseline:** `autoencoder.py`, train on same data.
9. **Run experiments 1-4:** probing, surprise, rollout, comparison.
10. **Decoder (optional):** Visual inspection of rollouts.

---

## Key Risks and Mitigations

| Risk | Mitigation |
|------|-----------|
| MD simulations too slow | Implicit solvent (GBSA) fallback. Or use published D.E. Shaw villin trajectories. |
| Dynamics too stochastic at frame-skip | Increase frame-skip from 10 to 50-100. Experiment 3 diagnoses this: if repeat-last-frame wins, frame-skip too small. |
| SIGReg dimensionality mismatch | Villin conformational space may be low-dimensional. Ablate embedding dim: 32, 64, 128, 192. |
| tinygrad ViT implementation | ViT is simple: matmul, layernorm, gelu, softmax. No exotic ops. |
| Distance maps lose information | If probing fails, try φ/ψ angles or contact maps as alternative representations. |
| Collapse despite SIGReg | Verify projector BatchNorm is correct — this is the critical detail from the LeWM paper. |

---

## Success Criteria Summary

| Experiment | Pass | Fail |
|-----------|------|------|
| 1. Probing | r > 0.85 for RMSD/Rg AND beats random + PCA | PCA matches or exceeds LeWM |
| 2. Surprise | Teleportation spike p < 0.01 | No detectable surprise difference |
| 3. Rollout | Beats repeat-last-frame for ≥10 steps | Repeat-last-frame competitive at 5 steps |
| 4. Comparison | Matches/beats autoencoder on ≥3/4 metrics | Autoencoder dominates all metrics |

If 1-3 pass: architecture works for protein dynamics.
If 4 also passes: JEPA + SIGReg is demonstrably better than reconstruction for this domain.

---

## References

- LeWorldModel: Maes et al., 2026. arXiv:2603.19312v1
- SIGReg / LeJEPA: Balestriero & LeCun, 2025. arXiv:2511.08544
- Generative World Model for protein folding: Ianeselli et al., 2025. bioRxiv 2025.03.26.645554
- VICReg: Bardes et al., 2022. ICLR.
- OpenMM: Eastman et al., 2017. PLOS Comp Bio.
- AMBER ff14SB: Maier et al., 2015. JCTC.
- mdtraj: McGibbon et al., 2015. Biophysical Journal.
- Villin headpiece MD: Lindorff-Larsen et al., 2011. Science.
