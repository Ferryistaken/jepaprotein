"""
Experiment 1: Latent Space Probing.

Tests whether linear/MLP probes on frozen LeWM embeddings can recover
physical quantities (RMSD, Rg, native contact fraction).

Pass criterion: LeWM linear probe r > 0.85 for RMSD and Rg,
AND outperforms random encoder AND PCA baselines on >= 2 of 3 quantities.

Usage:
    uv run python -m src.eval.probing checkpoint=outputs/checkpoints/lewm_villin/epoch_0049.pt
"""
import logging
from pathlib import Path

import hydra
import mlflow
import numpy as np
import torch
from omegaconf import DictConfig
from scipy.stats import pearsonr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from src.data.dataset import ProteinTrajectoryDataset
from src.model.lewm import BioLeWM
from src.train import build_model, load_checkpoint

log = logging.getLogger(__name__)

PHYSICAL_QUANTITIES = ["rmsd_to_native", "radius_of_gyration", "native_contact_fraction"]


@torch.no_grad()
def encode_dataset(model: BioLeWM, data_root: Path, protein_name: str, split: str,
                   dcfg: DictConfig, device: torch.device) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Encode all frames in a split and collect ground-truth physical quantities."""
    dataset = ProteinTrajectoryDataset(
        data_root=data_root,
        protein_name=protein_name,
        sub_trajectory_length=1,
        train_runs=dcfg.dataset.train_runs_per_temp,
        val_runs=dcfg.dataset.val_runs_per_temp,
        test_runs=dcfg.dataset.test_runs_per_temp,
        split=split,
    )

    all_emb = []
    model.eval()
    for obs_np, _ in dataset.get_batches(batch_size=64, shuffle=False):
        obs = torch.from_numpy(obs_np).to(device)
        emb = model.encode(obs)  # (B, 1, D)
        all_emb.append(emb[:, 0, :].cpu().numpy())

    embeddings = np.concatenate(all_emb, axis=0)

    # Load ground-truth physical quantities
    targets = {q: [] for q in PHYSICAL_QUANTITIES}
    data_path = data_root / "data" / protein_name

    total_runs = dcfg.dataset.train_runs_per_temp + dcfg.dataset.val_runs_per_temp + dcfg.dataset.test_runs_per_temp
    if split == "train":
        run_indices = set(range(dcfg.dataset.train_runs_per_temp))
    elif split == "val":
        run_indices = set(range(dcfg.dataset.train_runs_per_temp,
                                dcfg.dataset.train_runs_per_temp + dcfg.dataset.val_runs_per_temp))
    else:
        run_indices = set(range(dcfg.dataset.train_runs_per_temp + dcfg.dataset.val_runs_per_temp, total_runs))

    for temp_dir in sorted(data_path.iterdir()):
        if not temp_dir.is_dir() or not temp_dir.name.startswith("T"):
            continue
        for run_dir in sorted(temp_dir.iterdir()):
            if not run_dir.is_dir():
                continue
            run_idx = int(run_dir.name.replace("run", ""))
            if run_idx not in run_indices:
                continue
            phys_path = run_dir / "physical_quantities.npz"
            if not phys_path.exists():
                continue
            phys = np.load(phys_path)
            for q in PHYSICAL_QUANTITIES:
                if q in phys:
                    targets[q].append(phys[q])

    targets = {q: np.concatenate(v) for q, v in targets.items() if v}

    min_len = min(len(embeddings), *(len(v) for v in targets.values()))
    embeddings = embeddings[:min_len]
    targets = {q: v[:min_len] for q, v in targets.items()}

    return embeddings, targets


def train_linear_probe(X_train, y_train, X_test, y_test):
    """Train a Ridge regression probe and return MSE + Pearson r."""
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = Ridge(alpha=1.0)
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)

    mse = float(np.mean((y_pred - y_test) ** 2))
    r, _ = pearsonr(y_pred, y_test) if len(y_test) > 2 else (0.0, 1.0)
    return mse, float(r), y_pred


def train_mlp_probe(X_train, y_train, X_test, y_test):
    """Train a 2-layer MLP probe and return MSE + Pearson r."""
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = MLPRegressor(
        hidden_layer_sizes=(64,),
        activation="relu",
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=42,
    )
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)

    mse = float(np.mean((y_pred - y_test) ** 2))
    r, _ = pearsonr(y_pred, y_test) if len(y_test) > 2 else (0.0, 1.0)
    return mse, float(r), y_pred


def pca_baseline(train_ds: ProteinTrajectoryDataset, test_ds: ProteinTrajectoryDataset,
                 n_components: int = 32):
    """PCA baseline: compress raw distance maps then probe."""
    def collect_flat(ds):
        frames = []
        for obs_np, _ in ds.get_batches(batch_size=64, shuffle=False):
            frames.append(obs_np[:, 0, 0].reshape(obs_np.shape[0], -1))
        return np.concatenate(frames, axis=0)

    X_train = collect_flat(train_ds)
    X_test = collect_flat(test_ds)

    n_components = min(n_components, X_train.shape[0], X_train.shape[1])
    pca = PCA(n_components=n_components, random_state=42)
    Z_train = pca.fit_transform(X_train)
    Z_test = pca.transform(X_test)
    return Z_train, Z_test


@hydra.main(config_path="../../configs", config_name="config", version_base=None)
def main(cfg: DictConfig):
    checkpoint = cfg.get("checkpoint", None)
    if checkpoint is None:
        log.error("Must specify checkpoint=<path>")
        return

    dcfg = cfg.data
    data_root = Path(cfg.output_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log.info(f"Running probing experiment with checkpoint: {checkpoint}")

    # Build and load trained model
    model = build_model(cfg).to(device)
    load_checkpoint(model, checkpoint)
    log.info("Loaded trained model")

    # Build random encoder baseline (same architecture, untrained)
    random_model = build_model(cfg).to(device)
    log.info("Built random encoder baseline")

    # Encode train and test splits
    log.info("Encoding train split...")
    train_emb, train_targets = encode_dataset(model, data_root, dcfg.protein.name, "train", dcfg, device)
    log.info(f"  Train: {train_emb.shape[0]} frames, {train_emb.shape[1]}-dim embeddings")

    log.info("Encoding val split...")
    test_emb, test_targets = encode_dataset(model, data_root, dcfg.protein.name, "val", dcfg, device)
    log.info(f"  Test: {test_emb.shape[0]} frames, {test_emb.shape[1]}-dim embeddings")

    # Random encoder embeddings
    log.info("Encoding with random encoder...")
    rand_train_emb, _ = encode_dataset(random_model, data_root, dcfg.protein.name, "train", dcfg, device)
    rand_test_emb, _ = encode_dataset(random_model, data_root, dcfg.protein.name, "val", dcfg, device)

    # PCA baseline
    log.info("Computing PCA baseline...")
    train_ds_flat = ProteinTrajectoryDataset(
        data_root=data_root, protein_name=dcfg.protein.name,
        sub_trajectory_length=1,
        train_runs=dcfg.dataset.train_runs_per_temp,
        val_runs=dcfg.dataset.val_runs_per_temp,
        test_runs=dcfg.dataset.test_runs_per_temp,
        split="train",
    )
    test_ds_flat = ProteinTrajectoryDataset(
        data_root=data_root, protein_name=dcfg.protein.name,
        sub_trajectory_length=1,
        train_runs=dcfg.dataset.train_runs_per_temp,
        val_runs=dcfg.dataset.val_runs_per_temp,
        test_runs=dcfg.dataset.test_runs_per_temp,
        split="val",
    )
    pca_train, pca_test = pca_baseline(train_ds_flat, test_ds_flat, n_components=32)

    # Run probes
    mlflow.set_tracking_uri(f"file://{cfg.output_dir}/mlruns")
    mlflow.set_experiment("probing")

    results = {}

    with mlflow.start_run(run_name="probing"):
        for quantity in PHYSICAL_QUANTITIES:
            if quantity not in train_targets or quantity not in test_targets:
                log.warning(f"Skipping {quantity}: not available in targets")
                continue

            y_train = train_targets[quantity]
            y_test = test_targets[quantity]
            min_train = min(len(train_emb), len(pca_train), len(rand_train_emb), len(y_train))
            min_test = min(len(test_emb), len(pca_test), len(rand_test_emb), len(y_test))

            log.info(f"\n{'='*60}")
            log.info(f"Quantity: {quantity}")
            log.info(f"{'='*60}")

            q_results = {}

            # LeWM linear probe
            mse, r, _ = train_linear_probe(train_emb[:min_train], y_train[:min_train],
                                            test_emb[:min_test], y_test[:min_test])
            q_results["lewm_linear"] = {"mse": mse, "r": r}
            log.info(f"  LeWM linear:  MSE={mse:.6f}, r={r:.4f}")
            mlflow.log_metrics({f"{quantity}/lewm_linear_mse": mse, f"{quantity}/lewm_linear_r": r})

            # LeWM MLP probe
            mse, r, _ = train_mlp_probe(train_emb[:min_train], y_train[:min_train],
                                         test_emb[:min_test], y_test[:min_test])
            q_results["lewm_mlp"] = {"mse": mse, "r": r}
            log.info(f"  LeWM MLP:     MSE={mse:.6f}, r={r:.4f}")
            mlflow.log_metrics({f"{quantity}/lewm_mlp_mse": mse, f"{quantity}/lewm_mlp_r": r})

            # Random encoder linear probe
            mse, r, _ = train_linear_probe(rand_train_emb[:min_train], y_train[:min_train],
                                            rand_test_emb[:min_test], y_test[:min_test])
            q_results["random_linear"] = {"mse": mse, "r": r}
            log.info(f"  Random linear: MSE={mse:.6f}, r={r:.4f}")
            mlflow.log_metrics({f"{quantity}/random_linear_mse": mse, f"{quantity}/random_linear_r": r})

            # PCA linear probe
            mse, r, _ = train_linear_probe(pca_train[:min_train], y_train[:min_train],
                                            pca_test[:min_test], y_test[:min_test])
            q_results["pca_linear"] = {"mse": mse, "r": r}
            log.info(f"  PCA linear:   MSE={mse:.6f}, r={r:.4f}")
            mlflow.log_metrics({f"{quantity}/pca_linear_mse": mse, f"{quantity}/pca_linear_r": r})

            results[quantity] = q_results

        # Summary
        log.info(f"\n{'='*60}")
        log.info("SUMMARY")
        log.info(f"{'='*60}")

        pass_criteria_met = True
        lewm_wins = 0

        for quantity, q_results in results.items():
            lewm_r = q_results["lewm_linear"]["r"]
            random_r = q_results["random_linear"]["r"]
            pca_r = q_results["pca_linear"]["r"]

            beats_random = lewm_r > random_r
            beats_pca = lewm_r > pca_r

            log.info(f"  {quantity}:")
            log.info(f"    LeWM r={lewm_r:.4f}, Random r={random_r:.4f}, PCA r={pca_r:.4f}")
            log.info(f"    Beats random: {beats_random}, Beats PCA: {beats_pca}")

            if beats_random and beats_pca:
                lewm_wins += 1

            if quantity in ("rmsd_to_native", "radius_of_gyration"):
                if lewm_r < 0.85:
                    log.warning(f"    FAIL: LeWM r={lewm_r:.4f} < 0.85 threshold")
                    pass_criteria_met = False

        log.info(f"\n  LeWM wins on {lewm_wins}/3 quantities (need >= 2)")
        if lewm_wins < 2:
            pass_criteria_met = False

        if pass_criteria_met:
            log.info("  EXPERIMENT 1: PASS")
        else:
            log.info("  EXPERIMENT 1: FAIL (expected with minimal training data)")

        mlflow.log_metric("lewm_wins", lewm_wins)
        mlflow.log_metric("pass", 1.0 if pass_criteria_met else 0.0)


if __name__ == "__main__":
    main()
