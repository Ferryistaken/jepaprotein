"""
Experiment 2: Violation of Expectation.

Tests whether the predictor assigns higher surprise (prediction error)
to physically implausible transitions than to normal dynamics.

Perturbation types:
- Structural teleportation: replace frame with one from distant trajectory region
- Time reversal: reverse frame order in a sub-trajectory
- Temperature mismatch: feed wrong temperature action

Pass criterion: Teleportation produces surprise spike at p < 0.01.

Usage:
    uv run python -m src.eval.surprise checkpoint=outputs/checkpoints/lewm_villin/epoch_0049.pt
"""
import logging
from pathlib import Path

import hydra
import mlflow
import numpy as np
import torch
from omegaconf import DictConfig
from scipy import stats

from src.data.dataset import ProteinTrajectoryDataset
from src.model.lewm import BioLeWM
from src.train import build_model, load_checkpoint

log = logging.getLogger(__name__)


@torch.no_grad()
def compute_surprise(model: BioLeWM, obs: np.ndarray, actions: np.ndarray,
                     device: torch.device) -> np.ndarray:
    """Compute per-timestep surprise (prediction error) for a batch.

    Args:
        obs: (B, T, C, H, W)
        actions: (B, T, action_dim)

    Returns:
        surprise: (B, T-1)
    """
    model.eval()
    obs_t = torch.from_numpy(obs).to(device)
    act_t = torch.from_numpy(actions).to(device)

    emb = model.encode(obs_t)
    pred_emb = model.predictor(emb, act_t)

    diff = (pred_emb[:, :-1] - emb[:, 1:]).square().mean(dim=-1)  # (B, T-1)
    return diff.cpu().numpy()


def perturbation_teleportation(obs: np.ndarray, actions: np.ndarray,
                                perturb_step: int, rng: np.random.Generator):
    obs_p = obs.copy()
    B, T = obs.shape[0], obs.shape[1]
    donor_indices = rng.integers(0, B, size=B)
    donor_steps = rng.integers(0, T, size=B)
    for i in range(B):
        obs_p[i, perturb_step] = obs[donor_indices[i], donor_steps[i]]
    return obs_p, actions.copy()


def perturbation_time_reversal(obs: np.ndarray, actions: np.ndarray):
    return obs[:, ::-1].copy(), actions[:, ::-1].copy()


def perturbation_temperature_mismatch(obs: np.ndarray, actions: np.ndarray):
    actions_p = actions.copy()
    actions_p = actions_p + 2.0
    return obs.copy(), actions_p


@hydra.main(config_path="../../configs", config_name="config", version_base=None)
def main(cfg: DictConfig):
    checkpoint = cfg.get("checkpoint", None)
    if checkpoint is None:
        log.error("Must specify checkpoint=<path>")
        return

    dcfg = cfg.data
    data_root = Path(cfg.output_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log.info(f"Running surprise experiment with checkpoint: {checkpoint}")

    model = build_model(cfg).to(device)
    load_checkpoint(model, checkpoint)

    test_ds = ProteinTrajectoryDataset(
        data_root=data_root, protein_name=dcfg.protein.name,
        sub_trajectory_length=dcfg.dataset.sub_trajectory_length,
        train_runs=dcfg.dataset.train_runs_per_temp,
        val_runs=dcfg.dataset.val_runs_per_temp,
        test_runs=dcfg.dataset.test_runs_per_temp,
        split="val",
    )

    all_obs, all_actions = [], []
    for obs_np, act_np in test_ds.get_batches(batch_size=64, shuffle=False):
        all_obs.append(obs_np)
        all_actions.append(act_np)

    if not all_obs:
        log.error("No test data available")
        return

    obs = np.concatenate(all_obs, axis=0)
    actions = np.concatenate(all_actions, axis=0)
    log.info(f"Test data: {obs.shape[0]} sub-trajectories of length {obs.shape[1]}")

    rng = np.random.default_rng(42)
    T = obs.shape[1]
    perturb_step = T // 2

    log.info("Computing baseline surprise...")
    baseline_surprise = compute_surprise(model, obs, actions, device)
    log.info(f"  Baseline mean surprise: {baseline_surprise.mean():.6f}")

    mlflow.set_tracking_uri(f"file://{cfg.output_dir}/mlruns")
    mlflow.set_experiment("surprise")

    with mlflow.start_run(run_name="surprise"):
        results = {}

        # 1. Structural teleportation
        log.info("\n1. Structural Teleportation:")
        obs_tp, act_tp = perturbation_teleportation(obs, actions, perturb_step, rng)
        tp_surprise = compute_surprise(model, obs_tp, act_tp, device)

        if perturb_step < baseline_surprise.shape[1]:
            base_at_perturb = baseline_surprise[:, perturb_step]
            tp_at_perturb = tp_surprise[:, perturb_step]
            t_stat, p_value = stats.ttest_rel(tp_at_perturb, base_at_perturb)

            log.info(f"  Baseline surprise at step {perturb_step}: {base_at_perturb.mean():.6f}")
            log.info(f"  Teleport surprise at step {perturb_step}: {tp_at_perturb.mean():.6f}")
            log.info(f"  Paired t-test: t={t_stat:.4f}, p={p_value:.6f}")
            log.info(f"  {'PASS' if p_value < 0.01 else 'FAIL'}: p {'<' if p_value < 0.01 else '>='} 0.01")

            results["teleportation"] = {"t_stat": float(t_stat), "p_value": float(p_value),
                                        "baseline_mean": float(base_at_perturb.mean()),
                                        "perturbed_mean": float(tp_at_perturb.mean())}
            mlflow.log_metrics({
                "teleport/t_stat": float(t_stat),
                "teleport/p_value": float(p_value),
                "teleport/surprise_ratio": float(tp_at_perturb.mean() / max(base_at_perturb.mean(), 1e-10)),
            })

        # 2. Time reversal
        log.info("\n2. Time Reversal:")
        obs_tr, act_tr = perturbation_time_reversal(obs, actions)
        tr_surprise = compute_surprise(model, obs_tr, act_tr, device)

        tr_mean = tr_surprise.mean()
        base_mean = baseline_surprise.mean()
        t_stat, p_value = stats.ttest_rel(tr_surprise.mean(axis=1), baseline_surprise.mean(axis=1))

        log.info(f"  Baseline mean surprise: {base_mean:.6f}")
        log.info(f"  Reversed mean surprise: {tr_mean:.6f}")
        log.info(f"  Paired t-test: t={t_stat:.4f}, p={p_value:.6f}")

        results["time_reversal"] = {"t_stat": float(t_stat), "p_value": float(p_value),
                                     "baseline_mean": float(base_mean),
                                     "perturbed_mean": float(tr_mean)}
        mlflow.log_metrics({
            "reversal/t_stat": float(t_stat),
            "reversal/p_value": float(p_value),
        })

        # 3. Temperature mismatch
        log.info("\n3. Temperature Mismatch:")
        obs_tm, act_tm = perturbation_temperature_mismatch(obs, actions)
        tm_surprise = compute_surprise(model, obs_tm, act_tm, device)

        tm_mean = tm_surprise.mean()
        t_stat, p_value = stats.ttest_rel(tm_surprise.mean(axis=1), baseline_surprise.mean(axis=1))

        log.info(f"  Baseline mean surprise: {base_mean:.6f}")
        log.info(f"  Mismatch mean surprise: {tm_mean:.6f}")
        log.info(f"  Paired t-test: t={t_stat:.4f}, p={p_value:.6f}")

        results["temperature_mismatch"] = {"t_stat": float(t_stat), "p_value": float(p_value),
                                            "baseline_mean": float(base_mean),
                                            "perturbed_mean": float(tm_mean)}
        mlflow.log_metrics({
            "temp_mismatch/t_stat": float(t_stat),
            "temp_mismatch/p_value": float(p_value),
        })

        # Summary
        log.info(f"\n{'='*60}")
        log.info("SUMMARY")
        log.info(f"{'='*60}")
        tp_pass = results.get("teleportation", {}).get("p_value", 1.0) < 0.01
        log.info(f"  Teleportation p < 0.01: {'PASS' if tp_pass else 'FAIL'}")
        log.info(f"  EXPERIMENT 2: {'PASS' if tp_pass else 'FAIL'}")
        mlflow.log_metric("pass", 1.0 if tp_pass else 0.0)


if __name__ == "__main__":
    main()
