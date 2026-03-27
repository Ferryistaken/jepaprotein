"""
Process raw Cα coordinates into multi-channel feature maps.

Channels:
  0: Distance map (pairwise Cα distances, normalized)
  1: Contact map (binary, threshold 0.8nm, seq separation > 3)
  2: Dihedral sin map (sin of pseudo-dihedral angles, broadcast to RxR)
  3: Dihedral cos map (cos of pseudo-dihedral angles, broadcast to RxR)

Usage:
    uv run python -m src.data.process data=villin
"""
import logging
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig
from scipy.ndimage import zoom

log = logging.getLogger(__name__)


def coords_to_distance_maps(
    ca_coords: np.ndarray,
    map_size: int = 64,
    normalize_nm: float = 2.0,
    frame_skip: int = 1,
) -> np.ndarray:
    """Convert Cα coordinates to normalized, resized distance maps.

    Args:
        ca_coords: (N_frames, N_residues, 3) in nanometers
        map_size: output spatial size (square)
        normalize_nm: divide distances by this value
        frame_skip: take every Nth frame

    Returns:
        (N_out, map_size, map_size) float32 distance maps
    """
    coords = ca_coords[::frame_skip]
    n_frames, n_res, _ = coords.shape

    # Pairwise distances: (N, R, R)
    diff = coords[:, :, None, :] - coords[:, None, :, :]  # (N, R, R, 3)
    dist_maps = np.sqrt((diff * diff).sum(axis=-1))  # (N, R, R)

    # Normalize
    dist_maps = dist_maps / normalize_nm

    # Resize to (map_size, map_size) if needed
    if n_res != map_size:
        zoom_factor = map_size / n_res
        resized = np.empty((n_frames, map_size, map_size), dtype=np.float32)
        for i in range(n_frames):
            resized[i] = zoom(dist_maps[i], zoom_factor, order=1).astype(np.float32)
        dist_maps = resized
    else:
        dist_maps = dist_maps.astype(np.float32)

    return dist_maps


def coords_to_contact_maps(
    ca_coords: np.ndarray,
    map_size: int = 64,
    contact_threshold_nm: float = 0.8,
    min_seq_sep: int = 3,
    frame_skip: int = 1,
) -> np.ndarray:
    """Binary contact maps: 1 where Cα-Cα distance < threshold and |i-j| > min_seq_sep.

    Returns:
        (N_out, map_size, map_size) float32 contact maps (0 or 1)
    """
    coords = ca_coords[::frame_skip]
    n_frames, n_res, _ = coords.shape

    diff = coords[:, :, None, :] - coords[:, None, :, :]
    dists = np.sqrt((diff * diff).sum(axis=-1))

    seq_sep = np.abs(np.arange(n_res)[:, None] - np.arange(n_res)[None, :])
    contacts = ((dists < contact_threshold_nm) & (seq_sep[None] > min_seq_sep)).astype(np.float32)

    if n_res != map_size:
        zoom_factor = map_size / n_res
        resized = np.empty((n_frames, map_size, map_size), dtype=np.float32)
        for i in range(n_frames):
            resized[i] = zoom(contacts[i], zoom_factor, order=0).astype(np.float32)
        contacts = resized

    return contacts


def coords_to_dihedral_maps(
    ca_coords: np.ndarray,
    map_size: int = 64,
    frame_skip: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Pseudo-dihedral angles from consecutive Cα quadruplets, broadcast to RxR maps.

    For residues i=0..N-4, the pseudo-dihedral is defined by Cα[i], Cα[i+1], Cα[i+2], Cα[i+3].
    This captures backbone twist without needing full-atom coordinates.

    We encode as sin(θ) and cos(θ), then create outer-product-like maps:
      sin_map[i,j] = (sin[i] + sin[j]) / 2
      cos_map[i,j] = (cos[i] + cos[j]) / 2

    This gives the ViT pairwise dihedral context at each patch.

    Returns:
        sin_maps: (N_out, map_size, map_size) float32
        cos_maps: (N_out, map_size, map_size) float32
    """
    coords = ca_coords[::frame_skip]
    n_frames, n_res, _ = coords.shape

    if n_res < 4:
        # Not enough residues for dihedrals
        sin_maps = np.zeros((n_frames, map_size, map_size), dtype=np.float32)
        cos_maps = np.zeros((n_frames, map_size, map_size), dtype=np.float32)
        return sin_maps, cos_maps

    # Compute pseudo-dihedrals for each frame
    # Vectors along consecutive Cα atoms
    b1 = coords[:, 1:-2] - coords[:, :-3]   # (N, R-3, 3)
    b2 = coords[:, 2:-1] - coords[:, 1:-2]   # (N, R-3, 3)
    b3 = coords[:, 3:]   - coords[:, 2:-1]   # (N, R-3, 3)

    # Normal vectors to planes
    n1 = np.cross(b1, b2)  # (N, R-3, 3)
    n2 = np.cross(b2, b3)  # (N, R-3, 3)

    # Normalize
    n1_norm = np.sqrt((n1 * n1).sum(axis=-1, keepdims=True)) + 1e-8
    n2_norm = np.sqrt((n2 * n2).sum(axis=-1, keepdims=True)) + 1e-8
    n1 = n1 / n1_norm
    n2 = n2 / n2_norm

    # cos(θ) = n1 · n2
    cos_theta = (n1 * n2).sum(axis=-1)  # (N, R-3)

    # sin(θ) via cross product direction
    b2_norm = np.sqrt((b2 * b2).sum(axis=-1, keepdims=True)) + 1e-8
    b2_hat = b2 / b2_norm
    sin_theta = (np.cross(n1, n2) * b2_hat).sum(axis=-1)  # (N, R-3)

    # Pad to full residue length (first and last residues get 0)
    sin_per_res = np.zeros((n_frames, n_res), dtype=np.float32)
    cos_per_res = np.zeros((n_frames, n_res), dtype=np.float32)
    # Assign dihedral to the second residue of the quadruplet
    sin_per_res[:, 1:n_res-2] = sin_theta.astype(np.float32)
    cos_per_res[:, 1:n_res-2] = cos_theta.astype(np.float32)

    # Broadcast to RxR maps: average of row and column residue values
    sin_maps_raw = (sin_per_res[:, :, None] + sin_per_res[:, None, :]) / 2.0  # (N, R, R)
    cos_maps_raw = (cos_per_res[:, :, None] + cos_per_res[:, None, :]) / 2.0

    # Resize
    if n_res != map_size:
        zoom_factor = map_size / n_res
        sin_maps = np.empty((n_frames, map_size, map_size), dtype=np.float32)
        cos_maps = np.empty((n_frames, map_size, map_size), dtype=np.float32)
        for i in range(n_frames):
            sin_maps[i] = zoom(sin_maps_raw[i], zoom_factor, order=1).astype(np.float32)
            cos_maps[i] = zoom(cos_maps_raw[i], zoom_factor, order=1).astype(np.float32)
    else:
        sin_maps = sin_maps_raw
        cos_maps = cos_maps_raw

    return sin_maps, cos_maps


def coords_to_multichannel(
    ca_coords: np.ndarray,
    map_size: int = 64,
    normalize_nm: float = 2.0,
    frame_skip: int = 1,
) -> np.ndarray:
    """Create 4-channel feature maps from Cα coordinates.

    Returns:
        (N_out, 4, map_size, map_size) float32
    """
    dist = coords_to_distance_maps(ca_coords, map_size, normalize_nm, frame_skip)
    contact = coords_to_contact_maps(ca_coords, map_size, frame_skip=frame_skip)
    sin_dih, cos_dih = coords_to_dihedral_maps(ca_coords, map_size, frame_skip)

    return np.stack([dist, contact, sin_dih, cos_dih], axis=1)


def compute_physical_quantities(ca_coords: np.ndarray, frame_skip: int = 1) -> dict:
    """Compute ground-truth physical quantities from Cα coordinates.

    Returns dict with arrays for: rmsd_to_native, radius_of_gyration, native_contact_fraction.
    These are used as probe targets in Experiment 1.
    """
    coords = ca_coords[::frame_skip]
    n_frames, n_res, _ = coords.shape

    # Use first frame as "native" reference
    native = coords[0]

    # RMSD to native
    rmsd = np.sqrt(((coords - native[None]) ** 2).sum(axis=-1).mean(axis=-1))

    # Radius of gyration
    com = coords.mean(axis=1, keepdims=True)  # (N, 1, 3)
    rg = np.sqrt(((coords - com) ** 2).sum(axis=-1).mean(axis=-1))

    # Native contact fraction (contacts < 0.8 nm in native structure)
    native_dists = np.sqrt(((native[:, None, :] - native[None, :, :]) ** 2).sum(axis=-1))
    # Exclude adjacent residues (|i-j| <= 3)
    seq_sep = np.abs(np.arange(n_res)[:, None] - np.arange(n_res)[None, :])
    contact_mask = (native_dists < 0.8) & (seq_sep > 3)
    n_native_contacts = contact_mask.sum()

    if n_native_contacts > 0:
        all_dists = np.sqrt(((coords[:, :, None, :] - coords[:, None, :, :]) ** 2).sum(axis=-1))
        formed = (all_dists[:, contact_mask] < 0.8).sum(axis=-1) / n_native_contacts
    else:
        formed = np.zeros(n_frames, dtype=np.float32)

    return {
        "rmsd_to_native": rmsd.astype(np.float32),
        "radius_of_gyration": rg.astype(np.float32),
        "native_contact_fraction": formed.astype(np.float32),
    }


@hydra.main(config_path="../../configs", config_name="config", version_base=None)
def main(cfg: DictConfig):
    dcfg = cfg.data
    data_root = Path(cfg.output_dir) / "data" / dcfg.protein.name
    proc_cfg = dcfg.processing
    frame_skip = proc_cfg.frame_skip
    map_size = proc_cfg.distance_map_size
    normalize_nm = proc_cfg.normalize_distance_nm

    log.info(f"Processing MD data for {dcfg.protein.name}")
    log.info(f"  frame_skip={frame_skip}, map_size={map_size}, normalize_nm={normalize_nm}")

    for temp_dir in sorted(data_root.iterdir()):
        if not temp_dir.is_dir() or not temp_dir.name.startswith("T"):
            continue
        for run_dir in sorted(temp_dir.iterdir()):
            coords_path = run_dir / "ca_coords.npy"
            features_path = run_dir / "features.npy"
            dmaps_path = run_dir / "distance_maps.npy"
            phys_path = run_dir / "physical_quantities.npz"

            if not coords_path.exists():
                continue
            if features_path.exists() and phys_path.exists():
                log.info(f"Skipping {run_dir} (already processed)")
                continue

            log.info(f"Processing {run_dir}")
            ca_coords = np.load(coords_path)

            # Multi-channel features (4, H, W): distance, contact, sin_dih, cos_dih
            features = coords_to_multichannel(ca_coords, map_size, normalize_nm, frame_skip)
            np.save(features_path, features)
            log.info(f"  Features: {features.shape} (dist, contact, sin_dih, cos_dih)")

            # Legacy single-channel distance maps (for backward compatibility)
            if not dmaps_path.exists():
                np.save(dmaps_path, features[:, 0])
                log.info(f"  Distance maps: {features[:, 0].shape}")

            # Physical quantities for probing
            phys = compute_physical_quantities(ca_coords, frame_skip)
            np.savez(phys_path, **phys)
            log.info(f"  Physical quantities: {list(phys.keys())}")


if __name__ == "__main__":
    main()
