"""
Download and ingest ATLAS MD database proteins.

ATLAS provides 100ns MD trajectories (3 replicates) for ~1938 proteins.
We download the "analysis" tier (1000 frames/replicate) and convert to
our format: ca_coords.npy + features.npy per replicate.

Usage:
    # Download + process a single protein
    uv run python -m src.data.atlas --proteins 1fs1_C

    # Download + process from a file of PDB IDs
    uv run python -m src.data.atlas --protein-list proteins.txt

    # Download the full protein list from ATLAS
    uv run python -m src.data.atlas --fetch-list

    # Download + process N smallest proteins
    uv run python -m src.data.atlas --smallest 50
"""
import argparse
import io
import json
import logging
import time
import zipfile
from pathlib import Path

import numpy as np
import requests

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

ATLAS_API = "https://www.dsimb.inserm.fr/ATLAS/api"
ATLAS_LIST_URL = "https://www.dsimb.inserm.fr/ATLAS/data/download/distributions/2024_11_18_ATLAS_pdb.txt"
DATA_ROOT = Path("outputs/data/atlas")


def fetch_protein_list() -> list[str]:
    """Download the list of all ATLAS protein IDs."""
    resp = requests.get(ATLAS_LIST_URL, timeout=30)
    resp.raise_for_status()
    proteins = [line.strip() for line in resp.text.strip().split("\n") if line.strip()]
    return proteins


def get_metadata(pdb_chain: str) -> dict:
    """Get metadata for a protein."""
    resp = requests.get(f"{ATLAS_API}/ATLAS/metadata/{pdb_chain}", timeout=30)
    resp.raise_for_status()
    return resp.json().get(pdb_chain, {})


def download_protein(pdb_chain: str, dest_dir: Path) -> Path:
    """Download analysis archive for a protein. Returns path to extracted dir."""
    extract_dir = dest_dir / pdb_chain

    if extract_dir.exists() and any(extract_dir.glob("*.xtc")):
        log.info(f"  Already downloaded: {pdb_chain}")
        return extract_dir

    log.info(f"  Downloading {pdb_chain}...")
    resp = requests.get(f"{ATLAS_API}/ATLAS/analysis/{pdb_chain}", timeout=300, stream=True)
    resp.raise_for_status()

    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        for member in zf.namelist():
            # Flatten any nested dirs — extract just the filename
            filename = Path(member).name
            if not filename:
                continue
            target = extract_dir / filename
            target.write_bytes(zf.read(member))

    return extract_dir


def ingest_protein(pdb_chain: str, atlas_dir: Path, output_root: Path, map_size: int = 64):
    """Convert ATLAS XTC trajectories to our numpy format.

    Creates: output_root/{pdb_chain}/R{1,2,3}/ca_coords.npy, features.npy
    """
    import mdtraj as md
    from src.data.process import coords_to_multichannel, compute_physical_quantities

    pdb_path = atlas_dir / f"{pdb_chain}.pdb"
    protein_out = output_root / pdb_chain

    for rep in range(1, 4):
        xtc_path = atlas_dir / f"{pdb_chain}_R{rep}.xtc"
        run_dir = protein_out / f"R{rep}"

        if (run_dir / "features.npy").exists():
            log.info(f"  Skipping {pdb_chain} R{rep} (already processed)")
            continue

        if not xtc_path.exists():
            log.warning(f"  Missing {xtc_path}")
            continue

        log.info(f"  Processing {pdb_chain} R{rep}...")
        traj = md.load(str(xtc_path), top=str(pdb_path))

        # Extract Cα coordinates
        ca_indices = traj.topology.select("name CA")
        ca_coords = traj.xyz[:, ca_indices, :].astype(np.float32)  # (frames, n_ca, 3) in nm

        run_dir.mkdir(parents=True, exist_ok=True)
        np.save(run_dir / "ca_coords.npy", ca_coords)

        # Multi-channel features (no frame_skip — ATLAS is already subsampled)
        features = coords_to_multichannel(ca_coords, map_size=map_size, normalize_nm=2.0, frame_skip=1)
        np.save(run_dir / "features.npy", features)

        # Physical quantities
        phys = compute_physical_quantities(ca_coords, frame_skip=1)
        np.savez(run_dir / "physical_quantities.npz", **phys)

        log.info(f"    {ca_coords.shape[0]} frames, {ca_coords.shape[1]} Cα atoms → features {features.shape}")


def main():
    parser = argparse.ArgumentParser(description="Download and process ATLAS proteins")
    parser.add_argument("--proteins", nargs="+", help="PDB chain IDs to download")
    parser.add_argument("--protein-list", type=Path, help="File with one PDB chain ID per line")
    parser.add_argument("--fetch-list", action="store_true", help="Download full ATLAS protein list")
    parser.add_argument("--smallest", type=int, help="Download N smallest proteins")
    parser.add_argument("--max-residues", type=int, default=200, help="Max residues for --smallest filter")
    parser.add_argument("--output", type=Path, default=DATA_ROOT, help="Output directory")
    parser.add_argument("--map-size", type=int, default=64, help="Feature map size")
    parser.add_argument("--download-only", action="store_true", help="Download without processing")
    args = parser.parse_args()

    raw_dir = args.output / "raw"
    processed_dir = args.output / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    if args.fetch_list:
        proteins = fetch_protein_list()
        list_path = args.output / "atlas_proteins.txt"
        list_path.write_text("\n".join(proteins) + "\n")
        log.info(f"Saved {len(proteins)} protein IDs to {list_path}")
        return

    # Determine protein list
    proteins = []
    if args.proteins:
        proteins = args.proteins
    elif args.protein_list:
        proteins = [l.strip() for l in args.protein_list.read_text().strip().split("\n") if l.strip()]
    elif args.smallest:
        log.info(f"Finding {args.smallest} smallest proteins (max {args.max_residues} residues)...")
        all_proteins = fetch_protein_list()
        sized = []
        for i, pdb in enumerate(all_proteins):
            try:
                meta = get_metadata(pdb)
                length = int(meta.get("length", 9999))
                if length <= args.max_residues:
                    sized.append((length, pdb))
                    log.info(f"  [{i+1}/{len(all_proteins)}] {pdb}: {length} residues ✓")
                if len(sized) >= args.smallest * 3:
                    break  # Got enough candidates
            except Exception as e:
                log.warning(f"  [{i+1}] {pdb}: error {e}")
                continue
            time.sleep(0.2)
        sized.sort()
        proteins = [pdb for _, pdb in sized[:args.smallest]]
        log.info(f"Selected {len(proteins)} proteins: {[f'{p}({s})' for s, p in sized[:args.smallest]]}")
    else:
        parser.error("Specify --proteins, --protein-list, --fetch-list, or --smallest")

    # Download and process
    for i, pdb_chain in enumerate(proteins):
        log.info(f"[{i+1}/{len(proteins)}] {pdb_chain}")
        try:
            atlas_dir = download_protein(pdb_chain, raw_dir)
            if not args.download_only:
                ingest_protein(pdb_chain, atlas_dir, processed_dir, map_size=args.map_size)
        except Exception as e:
            log.error(f"  Failed: {e}")
            continue
        time.sleep(0.2)

    log.info(f"Done. Processed data in {processed_dir}")


if __name__ == "__main__":
    main()
