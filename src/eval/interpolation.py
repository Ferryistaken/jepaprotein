"""
Experiment: Temperature Interpolation Test

The falsifiable claim: "The world model learned temperature-dependent protein dynamics,
not just trajectory memorization."

Protocol:
  1. Train on 4 temperatures: 300K, 350K, 450K, 500K (hold out 400K)
  2. Evaluate prediction error at all 5 temperatures
  3. If the model learned physics: error at 400K ~ error at seen temperatures
  4. If it memorized: error at 400K >> error at seen temperatures

Additionally, test temperature sensitivity:
  - Feed 300K trajectory but tell model temperature is 500K
  - If model uses temperature: predictions should differ from correct-temperature predictions
  - If model ignores temperature: predictions will be identical regardless of action

Usage:
    uv run python -m src.eval.interpolation +checkpoint=path/to/model.pt
"""
import logging
import math
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig

log = logging.getLogger(__name__)


@torch.no_grad()
def prediction_error_by_temperature(model, data_root, protein_name, temperatures, runs,
                                     device, sub_traj_len=4):
    """Compute mean prediction MSE for each temperature."""
    from src.data.dataset import ProteinTrajectoryDataset

    model.eval()
    errors = {}
    for temp_K in temperatures:
        temp_dir = Path(data_root) / "data" / protein_name / f"T{temp_K}"
        if not temp_dir.exists():
            log.warning(f"No data for T={temp_K}K")
            continue

        obs_list = []
        act_list = []
        action_value = (temp_K - 400.0) / 100.0

        for run_idx in runs:
            run_dir = temp_dir / f"run{run_idx:02d}"
            features_path = run_dir / "features.npy"
            dmaps_path = run_dir / "distance_maps.npy"

            if features_path.exists():
                data = np.load(features_path)
            elif dmaps_path.exists():
                data = np.load(dmaps_path)[:, None, :, :]
            else:
                continue

            for start in range(data.shape[0] - sub_traj_len + 1):
                obs_list.append(data[start : start + sub_traj_len])
                act_list.append(np.full((sub_traj_len, 1), action_value, dtype=np.float32))

        if not obs_list:
            log.warning(f"No data loaded for T={temp_K}K")
            continue

        obs_all = np.stack(obs_list)
        act_all = np.stack(act_list)

        pred_errors = []
        batch_size = 32

        for i in range(0, len(obs_all), batch_size):
            obs = torch.from_numpy(obs_all[i : i + batch_size]).to(device)
            actions = torch.from_numpy(act_all[i : i + batch_size]).to(device)

            emb = model.encode(obs)
            pred = model.predictor(emb[:, :-1], actions[:, :-1])
            target = emb[:, 1:]
            mse = ((pred - target).square()).mean().item()
            pred_errors.append(mse)

        errors[temp_K] = np.mean(pred_errors)
        log.info(f"  T={temp_K}K: pred_error={errors[temp_K]:.6f} ({len(obs_list)} sub-trajectories)")

    return errors


@torch.no_grad()
def temperature_sensitivity_test(model, data_root, protein_name, device,
                                  run_idx=0, sub_traj_len=4):
    """Test whether the model's predictions actually change with temperature."""
    model.eval()

    temp_dir = Path(data_root) / "data" / protein_name / "T300"
    features_path = temp_dir / f"run{run_idx:02d}" / "features.npy"
    dmaps_path = temp_dir / f"run{run_idx:02d}" / "distance_maps.npy"

    if features_path.exists():
        data = np.load(features_path)
    elif dmaps_path.exists():
        data = np.load(dmaps_path)[:, None, :, :]
    else:
        log.error("No data for T=300K sensitivity test")
        return {}

    obs_np = data[:sub_traj_len][None]  # (1, T, C, H, W)
    obs = torch.from_numpy(obs_np).to(device)
    emb = model.encode(obs)

    results = {}
    test_temps = [300, 350, 400, 450, 500]
    predictions_at_temp = {}

    for temp_K in test_temps:
        action_value = (temp_K - 400.0) / 100.0
        actions = torch.from_numpy(
            np.full((1, sub_traj_len, 1), action_value, dtype=np.float32)
        ).to(device)
        pred = model.predictor(emb[:, :-1], actions[:, :-1])
        predictions_at_temp[temp_K] = pred.cpu().numpy()

    ref_pred = predictions_at_temp[300]
    for temp_K in test_temps:
        diff = np.mean((predictions_at_temp[temp_K] - ref_pred) ** 2)
        results[temp_K] = diff
        log.info(f"  Pred diff (300K vs {temp_K}K action): {diff:.6f}")

    return results


@hydra.main(config_path="../../configs", config_name="config", version_base=None)
def main(cfg: DictConfig):
    from src.train import build_model, load_checkpoint

    checkpoint = cfg.get("checkpoint", None)
    if not checkpoint:
        log.error("No checkpoint specified. Use +checkpoint=path/to/model.pt")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log.info(f"=== Temperature Interpolation Test ===")
    log.info(f"Checkpoint: {checkpoint}")

    model = build_model(cfg).to(device)
    load_checkpoint(model, checkpoint)

    data_root = Path(cfg.output_dir)

    # --- Test 1: Prediction error by temperature ---
    log.info("\n1. Prediction Error by Temperature")
    log.info("   (400K was held out during training)")

    val_runs = list(range(
        cfg.data.dataset.train_runs_per_temp,
        cfg.data.dataset.train_runs_per_temp + cfg.data.dataset.val_runs_per_temp
    ))

    errors = prediction_error_by_temperature(
        model, data_root, cfg.data.protein.name,
        temperatures=[300, 350, 400, 450, 500],
        runs=val_runs,
        device=device,
        sub_traj_len=cfg.data.dataset.sub_trajectory_length,
    )

    if errors:
        seen_temps = [300, 350, 450, 500]
        seen_errors = [errors[t] for t in seen_temps if t in errors]
        held_out_error = errors.get(400, None)

        if seen_errors and held_out_error is not None:
            mean_seen = np.mean(seen_errors)
            ratio = held_out_error / mean_seen if mean_seen > 0 else float("inf")

            log.info(f"\n  Mean error (seen temps): {mean_seen:.6f}")
            log.info(f"  Error (400K held-out):   {held_out_error:.6f}")
            log.info(f"  Ratio (held-out / seen): {ratio:.3f}")

            if ratio < 1.5:
                log.info("  PASS: Model generalizes to unseen temperature (ratio < 1.5)")
            elif ratio < 2.0:
                log.info("  MARGINAL: Some generalization (1.5 < ratio < 2.0)")
            else:
                log.info("  FAIL: Model does not generalize (ratio >= 2.0)")

    # --- Test 2: Temperature sensitivity ---
    log.info("\n2. Temperature Sensitivity Test")
    log.info("   (Same 300K trajectory, different temperature actions)")

    sensitivity = temperature_sensitivity_test(
        model, data_root, cfg.data.protein.name,
        device=device,
        run_idx=val_runs[0] if val_runs else 0,
        sub_traj_len=cfg.data.dataset.sub_trajectory_length,
    )

    if sensitivity:
        max_diff = max(sensitivity.values())
        if max_diff > 1e-4:
            log.info(f"  PASS: Predictions change with temperature (max diff={max_diff:.6f})")
        else:
            log.info(f"  FAIL: Predictions identical regardless of temperature (max diff={max_diff:.6f})")
            log.info("  -> Model is ignoring the action/temperature input")


if __name__ == "__main__":
    main()
