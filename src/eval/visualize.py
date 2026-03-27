"""
Visualization utilities for BioLeWM evaluation.

Generates t-SNE/PCA plots of latent space, rollout divergence curves,
and surprise spike plots.

Usage:
    uv run python -m src.eval.visualize checkpoint=outputs/checkpoints/lewm_villin/epoch_0049.pt
"""
import logging
from pathlib import Path

import hydra
import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import DictConfig
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from src.data.dataset import ProteinTrajectoryDataset
from src.model.lewm import BioLeWM
from src.train import build_model, load_checkpoint

log = logging.getLogger(__name__)


def plot_latent_space(embeddings: np.ndarray, labels: np.ndarray, label_name: str,
                      output_path: Path, method: str = "tsne"):
    """Plot 2D projection of latent space colored by a physical quantity."""
    if method == "tsne":
        proj = TSNE(n_components=2, random_state=42, perplexity=min(30, len(embeddings) - 1))
        coords = proj.fit_transform(embeddings)
    else:
        proj = PCA(n_components=2, random_state=42)
        coords = proj.fit_transform(embeddings)

    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    scatter = ax.scatter(coords[:, 0], coords[:, 1], c=labels, cmap="viridis",
                         s=10, alpha=0.7)
    plt.colorbar(scatter, ax=ax, label=label_name)
    ax.set_title(f"Latent Space ({method.upper()}) colored by {label_name}")
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    log.info(f"Saved: {output_path}")


def plot_embedding_variance(embeddings: np.ndarray, output_path: Path):
    """Plot variance per embedding dimension (collapse diagnostic)."""
    var = embeddings.var(axis=0)
    fig, ax = plt.subplots(1, 1, figsize=(10, 4))
    ax.bar(range(len(var)), np.sort(var)[::-1], width=1.0)
    ax.set_xlabel("Dimension (sorted by variance)")
    ax.set_ylabel("Variance")
    ax.set_title(f"Embedding Variance (mean={var.mean():.4f}, min={var.min():.4f})")
    ax.axhline(y=1.0, color="r", linestyle="--", alpha=0.5, label="target (unit variance)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    log.info(f"Saved: {output_path}")


def plot_rollout_divergence(mse_curves: dict[str, np.ndarray], output_path: Path):
    """Plot MSE divergence over rollout horizon for multiple methods."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    for name, mse in mse_curves.items():
        ax.plot(range(1, len(mse) + 1), mse, label=name, marker="o", markersize=3)
    ax.set_xlabel("Rollout step")
    ax.set_ylabel("MSE")
    ax.set_title("Rollout Divergence")
    ax.legend()
    ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    log.info(f"Saved: {output_path}")


@hydra.main(config_path="../../configs", config_name="config", version_base=None)
def main(cfg: DictConfig):
    checkpoint = cfg.get("checkpoint", None)
    if checkpoint is None:
        log.error("Must specify checkpoint=<path>")
        return

    dcfg = cfg.data
    data_root = Path(cfg.output_dir)
    fig_dir = Path(cfg.output_dir) / "figures" / cfg.experiment.name
    fig_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(cfg).to(device)
    load_checkpoint(model, checkpoint)

    # Encode val set
    val_ds = ProteinTrajectoryDataset(
        data_root=data_root, protein_name=dcfg.protein.name,
        sub_trajectory_length=1,
        train_runs=dcfg.dataset.train_runs_per_temp,
        val_runs=dcfg.dataset.val_runs_per_temp,
        test_runs=dcfg.dataset.test_runs_per_temp,
        split="val",
    )

    all_emb = []
    model.eval()
    with torch.no_grad():
        for obs_np, _ in val_ds.get_batches(batch_size=64, shuffle=False):
            obs = torch.from_numpy(obs_np).to(device)
            emb = model.encode(obs)
            all_emb.append(emb[:, 0, :].cpu().numpy())

    embeddings = np.concatenate(all_emb, axis=0)
    log.info(f"Encoded {embeddings.shape[0]} frames -> {embeddings.shape[1]}-dim")

    # Load physical quantities for coloring
    phys_data = {}
    data_path = data_root / "data" / dcfg.protein.name
    val_start = dcfg.dataset.train_runs_per_temp
    val_end = val_start + dcfg.dataset.val_runs_per_temp

    for temp_dir in sorted(data_path.iterdir()):
        if not temp_dir.is_dir() or not temp_dir.name.startswith("T"):
            continue
        for run_dir in sorted(temp_dir.iterdir()):
            if not run_dir.is_dir():
                continue
            run_idx = int(run_dir.name.replace("run", ""))
            if run_idx < val_start or run_idx >= val_end:
                continue
            phys_path = run_dir / "physical_quantities.npz"
            if phys_path.exists():
                phys = np.load(phys_path)
                for k in phys:
                    phys_data.setdefault(k, []).append(phys[k])

    phys_data = {k: np.concatenate(v) for k, v in phys_data.items()}

    # Plot embedding variance
    plot_embedding_variance(embeddings, fig_dir / "embedding_variance.png")

    # Plot latent space
    min_len = min(len(embeddings), *(len(v) for v in phys_data.values())) if phys_data else len(embeddings)
    for quantity, values in phys_data.items():
        for method in ["pca"]:
            plot_latent_space(
                embeddings[:min_len], values[:min_len], quantity,
                fig_dir / f"latent_{method}_{quantity}.png", method=method,
            )

    log.info(f"All figures saved to {fig_dir}")


if __name__ == "__main__":
    main()
