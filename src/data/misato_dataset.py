"""
Dataset class for MISATO protein-ligand binding dynamics.

Loads pre-processed MISATO data: protein binding pocket distance maps
as observations, ligand coordinates as actions.

The world model learns: given the current protein pocket conformation
and a ligand, predict the next pocket conformation.
"""
import logging
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
from scipy.ndimage import zoom

log = logging.getLogger(__name__)


def extract_ca_indices(atoms_number: np.ndarray, atoms_residue: np.ndarray, n_protein: int) -> np.ndarray:
    """Find Cα-like atoms (one per residue) from the protein atoms.

    MISATO stores binding pocket atoms. We pick the first atom of each residue
    as a representative (approximation of Cα for the pocket residues).
    """
    indices = []
    seen_res = set()
    for i in range(n_protein):
        res = int(atoms_residue[i])
        if res not in seen_res:
            seen_res.add(res)
            indices.append(i)
    return np.array(indices)


def coords_to_pocket_features(
    all_coords: np.ndarray,
    rep_indices: np.ndarray,
    map_size: int = 64,
    normalize_angstrom: float = 20.0,
) -> np.ndarray:
    """Convert trajectory coordinates to multi-channel pocket feature maps.

    Args:
        all_coords: (N_frames, N_atoms, 3) in Angstroms
        rep_indices: indices of representative atoms (one per residue)
        map_size: output spatial size
        normalize_angstrom: normalize distances by this value

    Returns:
        (N_frames, 2, map_size, map_size) — distance map + contact map
    """
    coords = all_coords[:, rep_indices, :]  # (N, R, 3)
    n_frames, n_res, _ = coords.shape

    # Pairwise distances
    diff = coords[:, :, None, :] - coords[:, None, :, :]
    dist_maps = np.sqrt((diff * diff).sum(axis=-1))  # (N, R, R) in Angstroms

    # Normalize (20 Angstroms = 2nm)
    dist_norm = (dist_maps / normalize_angstrom).astype(np.float32)

    # Contact maps (8 Angstroms threshold, seq sep > 2)
    seq_sep = np.abs(np.arange(n_res)[:, None] - np.arange(n_res)[None, :])
    contacts = ((dist_maps < 8.0) & (seq_sep[None] > 2)).astype(np.float32)

    # Resize to map_size
    if n_res != map_size:
        zf = map_size / n_res
        dist_resized = np.empty((n_frames, map_size, map_size), dtype=np.float32)
        cont_resized = np.empty((n_frames, map_size, map_size), dtype=np.float32)
        for i in range(n_frames):
            dist_resized[i] = zoom(dist_norm[i], zf, order=1).astype(np.float32)
            cont_resized[i] = zoom(contacts[i], zf, order=0).astype(np.float32)
        dist_norm = dist_resized
        contacts = cont_resized

    return np.stack([dist_norm, contacts], axis=1)  # (N, 2, H, W)


def encode_ligand_geometry(
    all_coords: np.ndarray,
    ligand_start: int,
    protein_rep_indices: np.ndarray,
    action_dim: int = 32,
    pad_value: float = 2.0,
    normalize_angstrom: float = 20.0,
) -> np.ndarray:
    """Encode ligand as per-residue minimum contact distances.

    For each pocket residue, compute the minimum distance from that residue's
    representative atom to ANY ligand atom. This captures ligand shape and
    orientation — two differently-shaped ligands produce distinct contact
    profiles even when their centers-of-mass are at the same position.

    Distances are in residue order (not sorted), padded/truncated to action_dim.

    Returns:
        (N_frames, action_dim) — per-residue min contact distances, normalized
    """
    lig_coords = all_coords[:, ligand_start:, :]  # (N, L, 3)
    res_coords = all_coords[:, protein_rep_indices, :]  # (N, R, 3)

    # Distance from each residue rep atom to every ligand atom: (N, R, L)
    # res_coords[:, :, None, :] - lig_coords[:, None, :, :] → (N, R, L, 3)
    diff = res_coords[:, :, None, :] - lig_coords[:, None, :, :]
    all_dists = np.sqrt((diff * diff).sum(axis=-1))  # (N, R, L)

    # Minimum distance from each residue to any ligand atom: (N, R)
    min_dists = all_dists.min(axis=-1) / normalize_angstrom

    N, R = min_dists.shape
    if R >= action_dim:
        return min_dists[:, :action_dim].astype(np.float32)
    else:
        padded = np.full((N, action_dim), pad_value, dtype=np.float32)
        padded[:, :R] = min_dists
        return padded


class MISATODataset:
    """Dataset for MISATO protein-ligand binding dynamics.

    Each sample is:
        obs:     (T, C, H, W) — T consecutive pocket feature maps (C=2: distance + contact)
        actions: (T, A)       — T ligand action vectors

    The action encodes the ligand's geometric relationship to the pocket:
    distance from ligand center-of-mass to each pocket residue, plus
    the interaction energy as a scalar. This gives the model information
    about where the ligand is and how strongly it's interacting.
    """

    def __init__(
        self,
        hdf5_path: str | Path,
        split_file: str | Path,
        sub_trajectory_length: int = 4,
        map_size: int = 64,
    ):
        self.T = sub_trajectory_length
        self.map_size = map_size

        # Read split
        with open(split_file) as f:
            pdb_ids = [l.strip() for l in f if l.strip()]

        self.obs_chunks = []
        self.action_chunks = []
        self.pdb_ids = []

        hf = h5py.File(hdf5_path, "r")

        for pdb_id in pdb_ids:
            if pdb_id not in hf:
                log.warning(f"  {pdb_id} not in HDF5, skipping")
                continue

            grp = hf[pdb_id]
            coords = grp["trajectory_coordinates"][:]  # (100, N_atoms, 3)
            atoms_num = grp["atoms_number"][:]
            atoms_res = grp["atoms_residue"][:]
            mol_begin = grp["molecules_begin_atom_index"][:]
            energies = grp["frames_interaction_energy"][:]  # (100,)

            lig_start = int(mol_begin[-1])

            # Find representative atoms (one per residue)
            rep_indices = extract_ca_indices(atoms_num, atoms_res, lig_start)
            n_residues = len(rep_indices)

            # Pocket feature maps
            features = coords_to_pocket_features(coords, rep_indices, map_size)

            # Ligand action: sorted per-residue distances + interaction energy
            # Distances are sorted ascending (closest residues first), padded to 32 dims
            lig_dists = encode_ligand_geometry(coords, lig_start, rep_indices,
                                               action_dim=32)  # (100, 32)
            # Normalize energy (typical range -100 to 0 kcal/mol)
            energy_norm = (energies / 100.0).astype(np.float32)[:, None]  # (100, 1)

            # Action = [energy, sorted_residue_distances x32] = 33 dims
            actions = np.concatenate([
                energy_norm,
                lig_dists,
            ], axis=1).astype(np.float32)  # (100, 33)

            self.obs_chunks.append(features)
            self.action_chunks.append(actions)
            self.pdb_ids.append(pdb_id)

        hf.close()

        if not self.obs_chunks:
            raise RuntimeError(f"No data loaded from {hdf5_path}")

        self.n_channels = self.obs_chunks[0].shape[1]
        self.action_dim = self.action_chunks[0].shape[1]

        # Build index
        self.index = []
        for chunk_idx, obs in enumerate(self.obs_chunks):
            n_frames = obs.shape[0]
            for start in range(n_frames - self.T + 1):
                self.index.append((chunk_idx, start))

        log.info(
            f"MISATODataset: {len(self.pdb_ids)} complexes, "
            f"{len(self.index)} sub-trajectories, {self.n_channels}ch obs, {self.action_dim}d actions"
        )

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        chunk_idx, start = self.index[idx]
        end = start + self.T

        obs = self.obs_chunks[chunk_idx][start:end]  # (T, C, H, W)
        actions = self.action_chunks[chunk_idx][start:end]  # (T, A)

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
