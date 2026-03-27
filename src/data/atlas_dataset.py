"""
Dataset class for ATLAS MD trajectories.

ATLAS proteins have 3 replicates at 300K, with ~1000 frames each.
This dataset loads multi-protein data for training a general dynamics model.
"""
import logging
from pathlib import Path
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)


class ATLASDataset:
    """Dataset of sub-trajectory windows from ATLAS MD simulations.

    Each sample is:
        obs:     (T, C, H, W) — T consecutive feature maps
        actions: (T, A)       — T action vectors (protein identity encoded)

    Splits by replicate: R1+R2 for train, R3 for val/test.
    """

    def __init__(
        self,
        data_root: str | Path,
        sub_trajectory_length: int = 4,
        split: str = "train",
        max_proteins: Optional[int] = None,
    ):
        self.T = sub_trajectory_length
        self.split = split
        data_root = Path(data_root)

        # Replicate assignment
        if split == "train":
            reps = ["R1", "R2"]
        elif split == "val":
            reps = ["R3"]
        elif split == "test":
            reps = ["R3"]
        else:
            raise ValueError(f"Unknown split: {split}")

        # Discover proteins
        protein_dirs = sorted([d for d in data_root.iterdir() if d.is_dir()])
        if max_proteins:
            protein_dirs = protein_dirs[:max_proteins]

        self.obs_chunks = []
        self.action_chunks = []
        self.protein_names = []

        for protein_dir in protein_dirs:
            protein_name = protein_dir.name
            for rep in reps:
                features_path = protein_dir / rep / "features.npy"
                if not features_path.exists():
                    continue

                data = np.load(features_path)  # (N, C, H, W)
                self.obs_chunks.append(data)
                # Action = constant 300K normalized: (300 - 400) / 100 = -1.0
                self.action_chunks.append(np.full(data.shape[0], -1.0, dtype=np.float32))
                self.protein_names.append(protein_name)

        if len(self.obs_chunks) == 0:
            raise RuntimeError(f"No data found for split={split} in {data_root}")

        self.n_channels = self.obs_chunks[0].shape[1]

        # Build index
        self.index = []
        for chunk_idx, obs in enumerate(self.obs_chunks):
            n_frames = obs.shape[0]
            for start in range(n_frames - self.T + 1):
                self.index.append((chunk_idx, start))

        log.info(
            f"ATLASDataset split={split}: {len(self.protein_names)} runs from "
            f"{len(set(self.protein_names))} proteins, {len(self.index)} sub-trajectories, {self.n_channels}ch"
        )

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        chunk_idx, start = self.index[idx]
        end = start + self.T

        obs = self.obs_chunks[chunk_idx][start:end]  # (T, C, H, W)
        actions = self.action_chunks[chunk_idx][start:end][:, None]  # (T, 1)

        return obs, actions

    def get_batches(self, batch_size: int, shuffle: bool = True, rng: Optional[np.random.Generator] = None):
        """Yield (obs, actions) batches as numpy arrays."""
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
