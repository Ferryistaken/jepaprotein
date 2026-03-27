"""
Single training entrypoint for BioLeWM.

Usage:
    uv run python -m src.train experiment=lewm_villin
    uv run python -m src.train experiment=lewm_villin optimizer.lr=3e-4
    uv run python -m src.train experiment=lewm_misato
"""
import logging
import math
import os
import time
from pathlib import Path

import hydra
import mlflow
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from src.model.lewm import BioLeWM
from src.data.dataset import ProteinTrajectoryDataset

log = logging.getLogger(__name__)


def build_model(cfg: DictConfig) -> BioLeWM:
    mcfg = cfg.model
    return BioLeWM(
        input_channels=mcfg.encoder.input_channels,
        image_size=mcfg.encoder.image_size,
        patch_size=mcfg.encoder.patch_size,
        encoder_dim=mcfg.encoder.hidden_dim,
        encoder_layers=mcfg.encoder.num_layers,
        encoder_heads=mcfg.encoder.num_heads,
        mlp_ratio=mcfg.encoder.mlp_ratio,
        predictor_layers=mcfg.predictor.num_layers,
        predictor_heads=mcfg.predictor.num_heads,
        predictor_dropout=mcfg.predictor.dropout,
        history_length=mcfg.predictor.history_length,
        action_dim=mcfg.predictor.action_dim,
        projector_dim=mcfg.encoder.projector_dim,
        projector_bn=mcfg.encoder.projector_bn,
        sigreg_projections=mcfg.sigreg.num_projections,
        sigreg_knots=mcfg.sigreg.num_knots,
        sigreg_knot_range=tuple(mcfg.sigreg.knot_range),
        lambda_sigreg=mcfg.sigreg.lambda_weight,
    )


def cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float) -> float:
    """Cosine learning rate schedule with linear warmup."""
    if step < warmup_steps:
        return base_lr * step / max(warmup_steps, 1)
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(model: BioLeWM, dataset, batch_size: int, device: torch.device) -> dict[str, float]:
    """Run evaluation on a dataset split."""
    model.eval()
    total_pred = 0.0
    total_sig = 0.0
    total_loss = 0.0
    n_batches = 0

    for obs_np, act_np in dataset.get_batches(batch_size, shuffle=False):
        obs = torch.from_numpy(obs_np).to(device)
        actions = torch.from_numpy(act_np).to(device)
        losses = model(obs, actions)
        total_pred += losses["pred_loss"].item()
        total_sig += losses["sigreg_loss"].item()
        total_loss += losses["total_loss"].item()
        n_batches += 1

    if n_batches == 0:
        return {"val_pred_loss": 0.0, "val_sigreg_loss": 0.0, "val_total_loss": 0.0}

    return {
        "val_pred_loss": total_pred / n_batches,
        "val_sigreg_loss": total_sig / n_batches,
        "val_total_loss": total_loss / n_batches,
    }


def save_checkpoint(model: BioLeWM, optimizer: torch.optim.Optimizer,
                    epoch: int, global_step: int, best_val_loss: float,
                    cfg: DictConfig) -> str:
    """Save full training checkpoint (model + optimizer + state)."""
    ckpt_dir = Path(cfg.output_dir) / "checkpoints" / cfg.experiment.name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / f"epoch_{epoch:04d}.pt"
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "global_step": global_step,
        "best_val_loss": best_val_loss,
    }, path)
    log.info(f"Saved checkpoint: {path}")
    return str(path)


def load_checkpoint(model: BioLeWM, checkpoint_path: str,
                    optimizer: torch.optim.Optimizer | None = None
                    ) -> dict:
    """Load checkpoint. Returns training state dict (epoch, global_step, best_val_loss)."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    # Support both old (bare state dict) and new (full dict) format
    if "model" in ckpt:
        model.load_state_dict(ckpt["model"])
        if optimizer is not None and "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        return {
            "epoch": ckpt.get("epoch", 0),
            "global_step": ckpt.get("global_step", 0),
            "best_val_loss": ckpt.get("best_val_loss", float("inf")),
        }
    else:
        model.load_state_dict(ckpt)
        return {"epoch": 0, "global_step": 0, "best_val_loss": float("inf")}


def flatten_config(cfg: DictConfig) -> dict:
    """Flatten nested config for MLflow param logging."""
    flat = {}
    for key, value in OmegaConf.to_container(cfg, resolve=True).items():
        if isinstance(value, dict):
            for k2, v2 in value.items():
                if isinstance(v2, dict):
                    for k3, v3 in v2.items():
                        flat[f"{key}.{k2}.{k3}"] = v3
                else:
                    flat[f"{key}.{k2}"] = v2
        else:
            flat[key] = value
    return flat


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig):
    log.info(f"Experiment: {cfg.experiment.name}")
    log.info(f"Config:\n{OmegaConf.to_yaml(cfg)}")

    # Seed
    np.random.seed(cfg.experiment.seed)
    torch.manual_seed(cfg.experiment.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    # Build model and optimizer
    model = build_model(cfg).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_buffers = sum(b.numel() for b in model.buffers())
    log.info(f"Model: {n_params:,} trainable params, {n_buffers:,} buffer params")

    ocfg = cfg.optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=ocfg.lr,
        betas=(ocfg.betas[0], ocfg.betas[1]),
        weight_decay=ocfg.weight_decay,
    )

    # Build datasets
    dcfg = cfg.data

    if dcfg.protein.name == "misato":
        from src.data.misato_dataset import MISATODataset
        train_ds = MISATODataset(
            hdf5_path=dcfg.dataset.hdf5_path,
            split_file=dcfg.dataset.train_split,
            sub_trajectory_length=dcfg.dataset.sub_trajectory_length,
            map_size=dcfg.dataset.map_size,
        )
        val_ds = MISATODataset(
            hdf5_path=dcfg.dataset.hdf5_path,
            split_file=dcfg.dataset.val_split,
            sub_trajectory_length=dcfg.dataset.sub_trajectory_length,
            map_size=dcfg.dataset.map_size,
        )
    else:
        data_root = Path(cfg.output_dir) / "data"
        ds_kwargs = dict(
            data_root=data_root.parent,
            protein_name=dcfg.protein.name,
            sub_trajectory_length=dcfg.dataset.sub_trajectory_length,
            train_runs=dcfg.dataset.train_runs_per_temp,
            val_runs=dcfg.dataset.val_runs_per_temp,
            test_runs=dcfg.dataset.test_runs_per_temp,
        )
        train_ds = ProteinTrajectoryDataset(**ds_kwargs, split="train")
        val_ds = ProteinTrajectoryDataset(**ds_kwargs, split="val")

    tcfg = cfg.trainer
    batch_size = tcfg.batch_size
    steps_per_epoch = max(1, len(train_ds) // batch_size)
    total_steps = steps_per_epoch * tcfg.num_epochs
    warmup_steps = steps_per_epoch * cfg.optimizer.warmup_epochs

    log.info(f"Training: {len(train_ds)} samples, {steps_per_epoch} steps/epoch, {total_steps} total steps")
    log.info(f"Validation: {len(val_ds)} samples")

    rng = np.random.default_rng(cfg.experiment.seed)

    # MLflow tracking
    mlflow.set_tracking_uri(f"file://{cfg.output_dir}/mlruns")
    mlflow.set_experiment(cfg.experiment.name)

    # Resume from checkpoint if requested
    start_epoch = 0
    global_step = 0
    best_val_loss = float("inf")

    resume_path = cfg.get("resume", None)
    if resume_path:
        log.info(f"Resuming from: {resume_path}")
        state = load_checkpoint(model, resume_path, optimizer)
        start_epoch = state["epoch"] + 1
        global_step = state["global_step"]
        best_val_loss = state["best_val_loss"]
        log.info(f"Resuming at epoch {start_epoch}, step {global_step}, best_val={best_val_loss:.4f}")

    with mlflow.start_run(run_name=cfg.experiment.name):
        if not resume_path:
            mlflow.log_params(flatten_config(cfg))

        for epoch in range(start_epoch, tcfg.num_epochs):
            epoch_start = time.time()
            epoch_pred_loss = 0.0
            epoch_sig_loss = 0.0
            epoch_total_loss = 0.0
            epoch_steps = 0

            log.info(f"Epoch {epoch}/{tcfg.num_epochs} starting")

            model.train()
            for batch_idx, (obs_np, act_np) in enumerate(train_ds.get_batches(batch_size, shuffle=True, rng=rng)):
                step_start = time.time()

                # Learning rate schedule
                lr = cosine_lr(global_step, total_steps, warmup_steps, cfg.optimizer.lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

                obs = torch.from_numpy(obs_np).to(device)
                actions = torch.from_numpy(act_np).to(device)

                losses = model(obs, actions)
                optimizer.zero_grad()
                losses["total_loss"].backward()

                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.gradient_clip_norm).item()
                optimizer.step()

                pred_l = losses["pred_loss"].item()
                sig_l = losses["sigreg_loss"].item()
                total_l = losses["total_loss"].item()
                step_time = time.time() - step_start

                # NaN detection
                if math.isnan(total_l):
                    log.error(f"NaN loss at step {global_step}! pred={pred_l}, sig={sig_l}")
                    raise RuntimeError("NaN loss detected")

                epoch_pred_loss += pred_l
                epoch_sig_loss += sig_l
                epoch_total_loss += total_l
                epoch_steps += 1
                global_step += 1

                # Per-step logging
                remaining = (steps_per_epoch - batch_idx - 1) * step_time
                print(
                    f"  step {global_step}/{total_steps} "
                    f"[{batch_idx+1}/{steps_per_epoch}] "
                    f"loss={total_l:.4f} pred={pred_l:.4f} sig={sig_l:.4f} "
                    f"lr={lr:.1e} norm={grad_norm:.1f} "
                    f"{step_time:.1f}s/step ~{remaining/60:.0f}m left",
                    flush=True,
                )

                if global_step % tcfg.log_every_n_steps == 0:
                    mlflow.log_metrics({
                        "train/pred_loss": pred_l,
                        "train/sigreg_loss": sig_l,
                        "train/total_loss": total_l,
                        "train/grad_norm": grad_norm,
                        "train/lr": lr,
                    }, step=global_step)

            # Epoch summary
            epoch_time = time.time() - epoch_start
            avg_pred = epoch_pred_loss / max(epoch_steps, 1)
            avg_sig = epoch_sig_loss / max(epoch_steps, 1)
            avg_total = epoch_total_loss / max(epoch_steps, 1)

            mlflow.log_metrics({
                "epoch/train_pred_loss": avg_pred,
                "epoch/train_sigreg_loss": avg_sig,
                "epoch/train_total_loss": avg_total,
                "epoch/time_s": epoch_time,
            }, step=epoch)

            log.info(
                f"Epoch {epoch}/{tcfg.num_epochs} ({epoch_time:.1f}s): "
                f"pred={avg_pred:.4f} sig={avg_sig:.4f} total={avg_total:.4f}"
            )

            # Validation
            if (epoch + 1) % tcfg.val_every_n_epochs == 0:
                val_metrics = evaluate(model, val_ds, batch_size, device)

                mlflow.log_metrics({f"epoch/{k}": v for k, v in val_metrics.items()}, step=epoch)
                log.info(f"  Val: {val_metrics}")

                if val_metrics["val_total_loss"] < best_val_loss:
                    best_val_loss = val_metrics["val_total_loss"]
                    best_path = save_checkpoint(model, optimizer, epoch, global_step, best_val_loss, cfg)
                    mlflow.log_artifact(best_path)
                    log.info(f"  New best val loss: {best_val_loss:.4f}")

            # Periodic checkpoint
            if (epoch + 1) % tcfg.checkpoint_every_n_epochs == 0:
                ckpt_path = save_checkpoint(model, optimizer, epoch, global_step, best_val_loss, cfg)
                mlflow.log_artifact(ckpt_path)

        # Final checkpoint
        final_path = save_checkpoint(model, optimizer, tcfg.num_epochs - 1, global_step, best_val_loss, cfg)
        mlflow.log_artifact(final_path)
        log.info(f"Training complete. Best val loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()
