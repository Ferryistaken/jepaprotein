"""
Falsifiable tests for MISATO world model.

Three tests that prove the model learned protein-ligand binding dynamics:

1. LIGAND DISCRIMINATION
   Same protein pocket, two different ligands. The model should predict
   different dynamics for different ligands. If predictions are identical,
   the model is ignoring the ligand (action) entirely.

2. HELD-OUT COMPLEX GENERALIZATION
   Train on 80 complexes, predict dynamics for 10 unseen complexes.
   Compare prediction error on seen vs unseen complexes. If comparable,
   the model generalizes. If much worse, it memorized.

3. ACTION ABLATION
   Run the model with correct actions vs shuffled/zeroed actions.
   If prediction quality drops with wrong actions, the model genuinely
   uses the ligand information. If unchanged, it ignores actions.

Usage:
    uv run python -m src.eval.misato_test +checkpoint=path/to/model.pt
"""
import logging
from pathlib import Path

import numpy as np
import torch

log = logging.getLogger(__name__)


@torch.no_grad()
def test_ligand_discrimination(model, hdf5_path, split_file, device,
                                sub_traj_len=4, map_size=64):
    """Test 1: Does the model predict different dynamics for different ligands?"""
    from src.data.misato_dataset import MISATODataset

    ds = MISATODataset(hdf5_path, split_file, sub_traj_len, map_size)
    model.eval()

    n_test = min(10, len(ds.obs_chunks))
    predictions = []

    for i in range(n_test):
        obs_np = ds.obs_chunks[i][:sub_traj_len][None]
        act_np = ds.action_chunks[i][:sub_traj_len][None]

        obs = torch.from_numpy(obs_np).to(device)
        actions = torch.from_numpy(act_np).to(device)

        emb = model.encode(obs)
        pred = model.predictor(emb[:, :-1], actions[:, :-1])
        predictions.append(pred.cpu().numpy())

    # Compare all pairs
    diffs = []
    for i in range(n_test):
        for j in range(i + 1, n_test):
            diff = np.mean((predictions[i] - predictions[j]) ** 2)
            diffs.append(diff)

    mean_diff = np.mean(diffs)
    log.info(f"  Mean prediction divergence between complexes: {mean_diff:.6f}")

    # Also test: same pocket, swapped actions
    swap_diffs = []
    for i in range(min(5, n_test)):
        obs_np = ds.obs_chunks[i][:sub_traj_len][None]
        obs = torch.from_numpy(obs_np).to(device)
        emb = model.encode(obs)

        act_own = torch.from_numpy(ds.action_chunks[i][:sub_traj_len][None]).to(device)
        pred_own = model.predictor(emb[:, :-1], act_own[:, :-1]).cpu().numpy()

        j = (i + 1) % n_test
        act_other = torch.from_numpy(ds.action_chunks[j][:sub_traj_len][None]).to(device)
        pred_other = model.predictor(emb[:, :-1], act_other[:, :-1]).cpu().numpy()

        diff = np.mean((pred_own - pred_other) ** 2)
        swap_diffs.append(diff)

    mean_swap = np.mean(swap_diffs)
    log.info(f"  Mean prediction change with swapped actions: {mean_swap:.6f}")

    if mean_swap > 1e-4:
        log.info("  PASS: Model predictions change with different ligand actions")
        return True
    else:
        log.info("  FAIL: Model ignores ligand actions (predictions identical)")
        return False


@torch.no_grad()
def test_action_ablation(model, hdf5_path, split_file, device,
                          sub_traj_len=4, map_size=64):
    """Test 3: Does zeroing/shuffling actions degrade predictions?"""
    from src.data.misato_dataset import MISATODataset

    ds = MISATODataset(hdf5_path, split_file, sub_traj_len, map_size)
    model.eval()
    rng = np.random.default_rng(42)

    correct_errors = []
    zero_errors = []
    shuffle_errors = []

    n_test = min(20, len(ds.obs_chunks))
    for i in range(n_test):
        obs_np = ds.obs_chunks[i][:sub_traj_len][None]
        act_np = ds.action_chunks[i][:sub_traj_len][None]

        obs = torch.from_numpy(obs_np).to(device)
        emb = model.encode(obs)
        target = emb[:, 1:].cpu().numpy()

        # Correct actions
        pred_correct = model.predictor(
            emb[:, :-1], torch.from_numpy(act_np[:, :-1]).to(device)
        ).cpu().numpy()
        correct_errors.append(np.mean((pred_correct - target) ** 2))

        # Zeroed actions
        act_zero = np.zeros_like(act_np)
        pred_zero = model.predictor(
            emb[:, :-1], torch.from_numpy(act_zero[:, :-1]).to(device)
        ).cpu().numpy()
        zero_errors.append(np.mean((pred_zero - target) ** 2))

        # Shuffled actions
        j = rng.integers(0, len(ds.obs_chunks))
        act_shuf = ds.action_chunks[j][:sub_traj_len][None]
        pred_shuf = model.predictor(
            emb[:, :-1], torch.from_numpy(act_shuf[:, :-1]).to(device)
        ).cpu().numpy()
        shuffle_errors.append(np.mean((pred_shuf - target) ** 2))

    correct_mse = np.mean(correct_errors)
    zero_mse = np.mean(zero_errors)
    shuffle_mse = np.mean(shuffle_errors)

    log.info(f"  Correct actions MSE:  {correct_mse:.6f}")
    log.info(f"  Zeroed actions MSE:   {zero_mse:.6f} (ratio: {zero_mse/correct_mse:.2f}x)")
    log.info(f"  Shuffled actions MSE: {shuffle_mse:.6f} (ratio: {shuffle_mse/correct_mse:.2f}x)")

    if zero_mse > correct_mse * 1.1 or shuffle_mse > correct_mse * 1.1:
        log.info("  PASS: Wrong actions degrade predictions (model uses action input)")
        return True
    else:
        log.info("  FAIL: Actions don't affect prediction quality (model ignores actions)")
        return False


@torch.no_grad()
def test_generalization(model, hdf5_path, train_split, test_split, device,
                         sub_traj_len=4, map_size=64):
    """Test 2: Does the model generalize to unseen complexes?"""
    from src.data.misato_dataset import MISATODataset

    model.eval()

    results = {}
    for name, split_file in [("train", train_split), ("test", test_split)]:
        ds = MISATODataset(hdf5_path, split_file, sub_traj_len, map_size)
        errors = []

        for obs_np, act_np in ds.get_batches(32, shuffle=False):
            obs = torch.from_numpy(obs_np).to(device)
            actions = torch.from_numpy(act_np).to(device)
            emb = model.encode(obs)
            pred = model.predictor(emb[:, :-1], actions[:, :-1])
            target = emb[:, 1:]
            mse = ((pred - target).square()).mean().item()
            errors.append(mse)

        results[name] = np.mean(errors)
        log.info(f"  {name} set MSE: {results[name]:.6f}")

    if results["train"] > 0:
        ratio = results["test"] / results["train"]
        log.info(f"  Test/train ratio: {ratio:.2f}")
        if ratio < 2.0:
            log.info("  PASS: Model generalizes to unseen complexes")
            return True
        else:
            log.info("  FAIL: Model overfit (test error >> train error)")
            return False
    return False


def main():
    import hydra
    from omegaconf import DictConfig

    @hydra.main(config_path="../../configs", config_name="config", version_base=None)
    def _main(cfg: DictConfig):
        from src.train import build_model, load_checkpoint

        checkpoint = cfg.get("checkpoint", None)
        if not checkpoint:
            log.error("No checkpoint specified. Use +checkpoint=path/to/model.pt")
            return

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        log.info(f"=== MISATO Falsifiable Tests ===")
        log.info(f"Checkpoint: {checkpoint}")

        model = build_model(cfg).to(device)
        load_checkpoint(model, checkpoint)

        dcfg = cfg.data.dataset
        hdf5 = dcfg.hdf5_path
        train_split = dcfg.train_split
        val_split = dcfg.val_split
        test_split = dcfg.test_split

        log.info("\n1. LIGAND DISCRIMINATION")
        pass1 = test_ligand_discrimination(model, hdf5, test_split, device)

        log.info("\n2. GENERALIZATION")
        pass2 = test_generalization(model, hdf5, train_split, test_split, device)

        log.info("\n3. ACTION ABLATION")
        pass3 = test_action_ablation(model, hdf5, test_split, device)

        log.info(f"\n=== RESULTS ===")
        log.info(f"  Ligand discrimination: {'PASS' if pass1 else 'FAIL'}")
        log.info(f"  Generalization:        {'PASS' if pass2 else 'FAIL'}")
        log.info(f"  Action ablation:       {'PASS' if pass3 else 'FAIL'}")
        log.info(f"  Overall: {sum([pass1, pass2, pass3])}/3 tests passed")

    _main()


if __name__ == "__main__":
    main()
