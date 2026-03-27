"""Smoke tests for the data pipeline (no MD simulation needed)."""
import tempfile
from pathlib import Path

import numpy as np

from src.data.process import coords_to_distance_maps, compute_physical_quantities
from src.data.dataset import ProteinTrajectoryDataset


def test_coords_to_distance_maps():
    """Test distance map computation from synthetic Cα coordinates."""
    n_frames, n_res = 100, 35
    rng = np.random.default_rng(42)
    # Simulate random protein conformations: (N, 35, 3) in nm
    coords = rng.normal(0, 0.5, (n_frames, n_res, 3)).astype(np.float32)

    dmaps = coords_to_distance_maps(coords, map_size=64, normalize_nm=2.0, frame_skip=1)

    assert dmaps.shape == (n_frames, 64, 64), f"Expected (100, 64, 64), got {dmaps.shape}"
    assert dmaps.dtype == np.float32
    assert dmaps.min() >= 0, "Distances should be non-negative"
    print(f"  distance maps: shape={dmaps.shape}, range=[{dmaps.min():.3f}, {dmaps.max():.3f}]")

    # Frame skip
    dmaps_skip = coords_to_distance_maps(coords, map_size=64, normalize_nm=2.0, frame_skip=10)
    assert dmaps_skip.shape == (10, 64, 64)
    print(f"  with frame_skip=10: shape={dmaps_skip.shape}")


def test_physical_quantities():
    """Test physical quantity computation."""
    n_frames, n_res = 50, 35
    rng = np.random.default_rng(42)
    coords = rng.normal(0, 0.5, (n_frames, n_res, 3)).astype(np.float32)

    phys = compute_physical_quantities(coords, frame_skip=1)

    assert "rmsd_to_native" in phys
    assert "radius_of_gyration" in phys
    assert "native_contact_fraction" in phys
    assert phys["rmsd_to_native"].shape == (n_frames,)
    assert phys["rmsd_to_native"][0] == 0.0, "First frame RMSD to itself should be 0"
    assert all(v >= 0 for v in phys["radius_of_gyration"])
    print(f"  RMSD range: [{phys['rmsd_to_native'].min():.3f}, {phys['rmsd_to_native'].max():.3f}]")
    print(f"  Rg range: [{phys['radius_of_gyration'].min():.3f}, {phys['radius_of_gyration'].max():.3f}]")
    print(f"  Q range: [{phys['native_contact_fraction'].min():.3f}, {phys['native_contact_fraction'].max():.3f}]")


def test_dataset():
    """Test dataset loading from synthetic data on disk."""
    with tempfile.TemporaryDirectory() as tmpdir:
        data_root = Path(tmpdir)
        protein_dir = data_root / "data" / "test_protein"

        # Create synthetic data: 2 temperatures, 10 runs each
        n_frames, map_size = 50, 64
        rng = np.random.default_rng(42)

        for temp_K in [300, 400]:
            for run_idx in range(10):
                run_dir = protein_dir / f"T{temp_K}" / f"run{run_idx:02d}"
                run_dir.mkdir(parents=True)
                dmaps = rng.random((n_frames, map_size, map_size)).astype(np.float32)
                np.save(run_dir / "distance_maps.npy", dmaps)

        # Load train split
        ds = ProteinTrajectoryDataset(
            data_root=data_root,
            protein_name="test_protein",
            sub_trajectory_length=4,
            train_runs=8,
            val_runs=1,
            test_runs=1,
            split="train",
        )

        assert len(ds) > 0, "Dataset should have samples"
        obs, actions = ds[0]
        assert obs.shape == (4, 1, 64, 64), f"Expected (4, 1, 64, 64), got {obs.shape}"
        assert actions.shape == (4, 1), f"Expected (4, 1), got {actions.shape}"
        print(f"  train dataset: {len(ds)} sub-trajectories")
        print(f"  sample obs shape: {obs.shape}, actions shape: {actions.shape}")

        # Test batching
        for batch_obs, batch_actions in ds.get_batches(batch_size=16, rng=np.random.default_rng(0)):
            assert batch_obs.shape[1:] == (4, 1, 64, 64)
            assert batch_actions.shape[1:] == (4, 1)
            print(f"  batch: obs={batch_obs.shape}, actions={batch_actions.shape}")
            break

        # Val split
        ds_val = ProteinTrajectoryDataset(
            data_root=data_root,
            protein_name="test_protein",
            sub_trajectory_length=4,
            train_runs=8,
            val_runs=1,
            test_runs=1,
            split="val",
        )
        print(f"  val dataset: {len(ds_val)} sub-trajectories")
        assert len(ds_val) > 0


if __name__ == "__main__":
    print("test_coords_to_distance_maps:")
    test_coords_to_distance_maps()
    print("\ntest_physical_quantities:")
    test_physical_quantities()
    print("\ntest_dataset:")
    test_dataset()
    print("\nAll tests passed!")
