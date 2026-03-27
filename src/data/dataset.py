"""
Dataset class for protein conformational dynamics.

Loads processed feature maps and yields sub-trajectory windows
compatible with tinygrad's manual batching pattern.

Supports multi-channel features (distance + contact + dihedrals) or
legacy single-channel distance maps.
"""
import logging
from pathlib import Path
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)


class ProteinTrajectoryDataset:
    """Dataset of sub-trajectory windows from MD simulations.

    Each sample is:
        obs:     (T, C, H, W) — T consecutive feature maps (C=4 multi-channel or C=1 legacy)
        actions: (T, 1)       — T temperature scalars (normalized)

    Splits by simulation run index: train/val/test.
    """

    def __init__(
        self,
        data_root: str | Path,
        protein_name: str,
        sub_trajectory_length: int = 4,
        train_runs: int = 8,
        val_runs: int = 1,
        test_runs: int = 1,
        split: str = "train",
    ):
        self.T = sub_trajectory_length
        self.split = split
        data_root = Path(data_root) / "data" / protein_name

        # Determine run indices for this split
        total_runs = train_runs + val_runs + test_runs
        if split == "train":
            run_indices = set(range(train_runs))
        elif split == "val":
            run_indices = set(range(train_runs, train_runs + val_runs))
        elif split == "test":
            run_indices = set(range(train_runs, train_runs + val_runs + test_runs))
        else:
            raise ValueError(f"Unknown split: {split}")

        # Load all matching runs
        self.obs_chunks = []
        self.action_chunks = []
        self._load_runs(data_root, run_indices)

        if len(self.obs_chunks) == 0:
            raise RuntimeError(f"No data found for split={split} in {data_root}")

        self.n_channels = self.obs_chunks[0].shape[1]

        # Build index: (chunk_idx, start_frame) for each valid sub-trajectory
        self.index = []
        for chunk_idx, obs in enumerate(self.obs_chunks):
            n_frames = obs.shape[0]
            for start in range(n_frames - self.T + 1):
                self.index.append((chunk_idx, start))

        log.info(f"Dataset split={split}: {len(self.obs_chunks)} runs, {len(self.index)} sub-trajectories, {self.n_channels}ch")

    def _load_runs(self, data_root: Path, run_indices: set):
        """Load feature maps and compute actions for matching runs."""
        for temp_dir in sorted(data_root.iterdir()):
            if not temp_dir.is_dir() or not temp_dir.name.startswith("T"):
                continue

            temp_K = float(temp_dir.name[1:])
            action_value = (temp_K - 400.0) / 100.0  # Normalized temperature

            for run_dir in sorted(temp_dir.iterdir()):
                if not run_dir.is_dir():
                    continue
                run_idx = int(run_dir.name.replace("run", ""))
                if run_idx not in run_indices:
                    continue

                # Prefer multi-channel features, fall back to legacy distance maps
                features_path = run_dir / "features.npy"
                dmaps_path = run_dir / "distance_maps.npy"

                if features_path.exists():
                    data = np.load(features_path)  # (N, C, H, W)
                elif dmaps_path.exists():
                    data = np.load(dmaps_path)  # (N, H, W)
                    data = data[:, None, :, :]  # (N, 1, H, W)
                else:
                    log.warning(f"No feature data in {run_dir}")
                    continue

                self.obs_chunks.append(data)
                self.action_chunks.append(np.full(data.shape[0], action_value, dtype=np.float32))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        chunk_idx, start = self.index[idx]
        end = start + self.T

        obs = self.obs_chunks[chunk_idx][start:end]  # (T, C, H, W)

        actions = self.action_chunks[chunk_idx][start:end]  # (T,)
        actions = actions[:, None]  # (T, 1)

        return obs, actions

    def get_batches(self, batch_size: int, shuffle: bool = True, rng: Optional[np.random.Generator] = None):
        """Yield (obs, actions) batches as numpy arrays.

        obs:     (B, T, C, H, W)
        actions: (B, T, 1)
        """
        if rng is None:
            rng = np.random.default_rng()

        indices = np.arange(len(self.index))
        if shuffle:
            rng.shuffle(indices)

        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start : start + batch_size]
            obs_list = []
            act_list = []
            for idx in batch_indices:
                o, a = self[idx]
                obs_list.append(o)
                act_list.append(a)

            yield np.stack(obs_list), np.stack(act_list)
