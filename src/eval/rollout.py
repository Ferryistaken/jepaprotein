"""
Experiment 3: Rollout Validity.

Tests whether autoregressive latent rollouts remain valid longer
than naive baselines (repeat-last-frame, linear extrapolation).

Pass criterion: LeWM rollouts have lower MSE than repeat-last-frame
AND linear extrapolation for at least 10 steps.

Usage:
    uv run python -m src.eval.rollout checkpoint=outputs/checkpoints/lewm_villin/epoch_0049.pt
"""
import logging
from pathlib import Path

import hydra
import mlflow
import numpy as np
import torch
from omegaconf import DictConfig

from src.data.dataset import ProteinTrajectoryDataset
from src.model.lewm import BioLeWM
from src.train import build_model, load_checkpoint

log = logging.getLogger(__name__)


@torch.no_grad()
def autoregressive_rollout(model: BioLeWM, z_init: np.ndarray, actions: np.ndarray,
                            horizon: int, device: torch.device) -> np.ndarray:
    """Roll out the predictor autoregressively from an initial embedding.

    Args:
        z_init: (B, D) initial embedding
        actions: (B, 1) action (constant temperature)
        horizon: number of steps to predict
        device: torch device

    Returns:
        z_pred: (B, horizon, D) predicted embeddings
    """
    model.eval()
    B, D = z_init.shape
    predictions = []

    z_current = z_init
    for step in range(horizon):
        z_in = torch.from_numpy(z_current.reshape(B, 1, D)).to(device)
        act_in = torch.from_numpy(actions.reshape(B, 1, -1)).to(device)

        z_next = model.predictor(z_in, act_in)  # (B, 1, D)
        z_next_np = z_next[:, 0, :].cpu().numpy()
        predictions.append(z_next_np)
        z_current = z_next_np

    return np.stack(predictions, axis=1)  # (B, horizon, D)


def repeat_last_frame_baseline(z_init: np.ndarray, horizon: int) -> np.ndarray:
    """Predict z_{t+k} = z_t for all k."""
    B, D = z_init.shape
    return np.tile(z_init[:, None, :], (1, horizon, 1))


def linear_extrapolation_baseline(z_init: np.ndarray, z_prev: np.ndarray,
                                   horizon: int) -> np.ndarray:
    """Predict z_{t+k} = z_t + k * (z_t - z_{t-1})."""
    B, D = z_init.shape
    velocity = z_init - z_prev
    steps = np.arange(1, horizon + 1).reshape(1, -1, 1)
    return z_init[:, None, :] + steps * velocity[:, None, :]


def compute_rollout_mse(predicted: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """Compute MSE at each step. Returns: (H,)"""
    return ((predicted - actual) ** 2).mean(axis=(0, 2))


def compute_cosine_similarity(predicted: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """Compute cosine similarity at each step. Returns: (H,)"""
    dot = (predicted * actual).sum(axis=-1)
    norm_p = np.sqrt((predicted ** 2).sum(axis=-1))
    norm_a = np.sqrt((actual ** 2).sum(axis=-1))
    cos = dot / (norm_p * norm_a + 1e-8)
    return cos.mean(axis=0)


@hydra.main(config_path="../../configs", config_name="config", version_base=None)
def main(cfg: DictConfig):
    checkpoint = cfg.get("checkpoint", None)
    if checkpoint is None:
        log.error("Must specify checkpoint=<path>")
        return

    dcfg = cfg.data
    data_root = Path(cfg.output_dir)
    horizons = [5, 10, 20, 50]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log.info(f"Running rollout experiment with checkpoint: {checkpoint}")

    model = build_model(cfg).to(device)
    load_checkpoint(model, checkpoint)

    # Load longer sub-trajectories for rollout evaluation
    max_horizon = max(horizons)
    seq_len = max_horizon + 2

    test_ds = ProteinTrajectoryDataset(
        data_root=data_root, protein_name=dcfg.protein.name,
        sub_trajectory_length=min(seq_len, 50),
        train_runs=dcfg.dataset.train_runs_per_temp,
        val_runs=dcfg.dataset.val_runs_per_temp,
        test_runs=dcfg.dataset.test_runs_per_temp,
        split="val",
    )

    # Collect and encode all test trajectories
    all_emb = []
    all_actions = []
    model.eval()

    with torch.no_grad():
        for obs_np, act_np in test_ds.get_batches(batch_size=32, shuffle=False):
            obs = torch.from_numpy(obs_np).to(device)
            emb = model.encode(obs)  # (B, T, D)
            all_emb.append(emb.cpu().numpy())
            all_actions.append(act_np)

    if not all_emb:
        log.error("No test data available")
        return

    embeddings = np.concatenate(all_emb, axis=0)
    actions = np.concatenate(all_actions, axis=0)
    T_avail = embeddings.shape[1]

    log.info(f"Test data: {embeddings.shape[0]} trajectories, {T_avail} steps, {embeddings.shape[2]}-dim")

    mlflow.set_tracking_uri(f"file://{cfg.output_dir}/mlruns")
    mlflow.set_experiment("rollout")

    with mlflow.start_run(run_name="rollout"):
        for H in horizons:
            if H + 2 > T_avail:
                log.warning(f"Skipping horizon={H}: not enough frames (have {T_avail})")
                continue

            log.info(f"\n{'='*60}")
            log.info(f"Horizon: {H} steps")
            log.info(f"{'='*60}")

            z_prev = embeddings[:, 0, :]
            z_init = embeddings[:, 1, :]
            z_actual = embeddings[:, 2:2+H, :]
            act = actions[:, 1, :]

            z_lewm = autoregressive_rollout(model, z_init, act, H, device)
            z_repeat = repeat_last_frame_baseline(z_init, H)
            z_linear = linear_extrapolation_baseline(z_init, z_prev, H)

            mse_lewm = compute_rollout_mse(z_lewm, z_actual)
            mse_repeat = compute_rollout_mse(z_repeat, z_actual)
            mse_linear = compute_rollout_mse(z_linear, z_actual)

            cos_lewm = compute_cosine_similarity(z_lewm, z_actual)
            cos_repeat = compute_cosine_similarity(z_repeat, z_actual)

            log.info(f"  MSE at step 1:  LeWM={mse_lewm[0]:.6f}, Repeat={mse_repeat[0]:.6f}, Linear={mse_linear[0]:.6f}")
            log.info(f"  MSE at step {H}: LeWM={mse_lewm[-1]:.6f}, Repeat={mse_repeat[-1]:.6f}, Linear={mse_linear[-1]:.6f}")
            log.info(f"  Mean MSE:       LeWM={mse_lewm.mean():.6f}, Repeat={mse_repeat.mean():.6f}, Linear={mse_linear.mean():.6f}")

            beats_repeat = np.sum(mse_lewm < mse_repeat)
            beats_linear = np.sum(mse_lewm < mse_linear)
            log.info(f"  LeWM beats repeat-last-frame: {beats_repeat}/{H} steps")
            log.info(f"  LeWM beats linear extrap:     {beats_linear}/{H} steps")

            mlflow.log_metrics({
                f"H{H}/lewm_mse_mean": float(mse_lewm.mean()),
                f"H{H}/repeat_mse_mean": float(mse_repeat.mean()),
                f"H{H}/linear_mse_mean": float(mse_linear.mean()),
                f"H{H}/lewm_cos_mean": float(cos_lewm.mean()),
                f"H{H}/beats_repeat": int(beats_repeat),
                f"H{H}/beats_linear": int(beats_linear),
            })

        # Summary
        log.info(f"\n{'='*60}")
        log.info("SUMMARY")
        log.info(f"{'='*60}")

        if 10 + 2 <= T_avail:
            z_init_10 = embeddings[:, 1, :]
            z_actual_10 = embeddings[:, 2:12, :]
            act_10 = actions[:, 1, :]
            z_lewm_10 = autoregressive_rollout(model, z_init_10, act_10, 10, device)
            z_repeat_10 = repeat_last_frame_baseline(z_init_10, 10)
            z_linear_10 = linear_extrapolation_baseline(z_init_10, embeddings[:, 0, :], 10)

            mse_l = compute_rollout_mse(z_lewm_10, z_actual_10)
            mse_r = compute_rollout_mse(z_repeat_10, z_actual_10)
            mse_e = compute_rollout_mse(z_linear_10, z_actual_10)

            passes = (mse_l < mse_r).all() and (mse_l < mse_e).all()
            log.info(f"  H=10: LeWM < repeat at all steps: {(mse_l < mse_r).all()}")
            log.info(f"  H=10: LeWM < linear at all steps: {(mse_l < mse_e).all()}")
            log.info(f"  EXPERIMENT 3: {'PASS' if passes else 'FAIL'}")
            mlflow.log_metric("pass", 1.0 if passes else 0.0)
        else:
            log.warning("  Cannot evaluate H=10 pass criterion (insufficient data)")
            mlflow.log_metric("pass", 0.0)


if __name__ == "__main__":
    main()
