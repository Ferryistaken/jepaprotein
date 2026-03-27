"""
MD simulation runner for protein conformational dynamics.

Usage:
    uv run python -m src.data.simulate data=villin
    uv run python -m src.data.simulate data=villin simulation.implicit_solvent=true simulation.production_ns=1.0
"""
import logging
import os
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig

log = logging.getLogger(__name__)


def fetch_and_prepare_pdb(pdb_id: str):
    """Fetch PDB and fix missing atoms/residues."""
    from pdbfixer import PDBFixer

    fixer = PDBFixer(pdbid=pdb_id)
    fixer.findMissingResidues()
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.0)
    return fixer


def build_system_explicit(fixer, cfg: DictConfig):
    """Build OpenMM system with explicit solvent."""
    from openmm import app

    forcefield = app.ForceField(f"{cfg.simulation.forcefield}.xml", f"{cfg.simulation.water_model}.xml")
    fixer.addSolvent(
        forcefield,
        model=cfg.simulation.water_model,
        padding=cfg.simulation.box_padding_nm * app.unit.nanometers,
        ionicStrength=cfg.simulation.ionic_strength_M * app.unit.molar,
    )
    system = forcefield.createSystem(
        fixer.topology,
        nonbondedMethod=app.PME,
        nonbondedCutoff=1.0 * app.unit.nanometers,
        constraints=app.HBonds,
    )
    return system, fixer.topology, fixer.positions


def build_system_implicit(fixer, cfg: DictConfig):
    """Build OpenMM system with GBSA implicit solvent (fast fallback)."""
    from openmm import app

    forcefield = app.ForceField(f"{cfg.simulation.forcefield}.xml", "implicit/gbn2.xml")
    system = forcefield.createSystem(
        fixer.topology,
        nonbondedMethod=app.NoCutoff,
        constraints=app.HBonds,
        soluteDielectric=1.0,
        solventDielectric=78.5,
    )
    return system, fixer.topology, fixer.positions


def run_simulation(system, topology, positions, temperature_K: float, cfg: DictConfig, output_dir: Path):
    """Run a single MD simulation: minimize, equilibrate, produce."""
    import openmm
    from openmm import app, unit

    timestep = cfg.simulation.timestep_fs * unit.femtoseconds
    friction = cfg.simulation.friction_ps / unit.picoseconds
    temperature = temperature_K * unit.kelvin

    integrator = openmm.LangevinMiddleIntegrator(temperature, friction, timestep)
    simulation = app.Simulation(topology, system, integrator)
    simulation.context.setPositions(positions)

    # Energy minimize
    log.info("Minimizing energy...")
    simulation.minimizeEnergy(tolerance=10 * unit.kilojoules_per_mole / unit.nanometers)

    # Set velocities
    simulation.context.setVelocitiesToTemperature(temperature)

    # Equilibrate
    equil_steps = int(cfg.simulation.equilibration_ns * 1e6 / cfg.simulation.timestep_fs)
    log.info(f"Equilibrating for {equil_steps} steps ({cfg.simulation.equilibration_ns} ns)...")
    simulation.step(equil_steps)

    # Production: save coordinates
    save_interval_steps = int(cfg.simulation.save_interval_ps * 1e3 / cfg.simulation.timestep_fs)
    production_steps = int(cfg.simulation.production_ns * 1e6 / cfg.simulation.timestep_fs)
    n_frames = production_steps // save_interval_steps

    log.info(f"Production: {production_steps} steps ({cfg.simulation.production_ns} ns), saving every {save_interval_steps} steps ({n_frames} frames)")

    # Identify Cα atom indices
    ca_indices = [atom.index for atom in topology.atoms() if atom.name == "CA"]
    log.info(f"Found {len(ca_indices)} Cα atoms")

    # Pre-allocate coordinate array
    ca_coords = np.empty((n_frames, len(ca_indices), 3), dtype=np.float32)

    from tqdm import tqdm
    for i in tqdm(range(n_frames), desc="Production", unit="frame"):
        simulation.step(save_interval_steps)
        state = simulation.context.getState(getPositions=True)
        all_positions = state.getPositions(asNumpy=True).value_in_unit(unit.nanometers)
        ca_coords[i] = all_positions[ca_indices]

    # Save
    output_dir.mkdir(parents=True, exist_ok=True)
    coords_path = output_dir / "ca_coords.npy"
    np.save(coords_path, ca_coords)
    log.info(f"Saved {ca_coords.shape} to {coords_path}")

    return ca_coords


@hydra.main(config_path="../../configs", config_name="config", version_base=None)
def main(cfg: DictConfig):
    dcfg = cfg.data
    data_root = Path(cfg.output_dir) / "data" / dcfg.protein.name
    log.info(f"Generating MD data for {dcfg.protein.name} (PDB: {dcfg.protein.pdb_id})")

    fixer = fetch_and_prepare_pdb(dcfg.protein.pdb_id)

    if dcfg.simulation.implicit_solvent:
        log.info("Using implicit solvent (GBSA)")
        system, topology, positions = build_system_implicit(fixer, dcfg)
    else:
        log.info("Using explicit solvent (TIP3P)")
        system, topology, positions = build_system_explicit(fixer, dcfg)

    from tqdm import tqdm
    runs = [(temp_K, run_idx) for temp_K in dcfg.simulation.temperatures_K
            for run_idx in range(dcfg.simulation.runs_per_temperature)]

    for temp_K, run_idx in tqdm(runs, desc="Simulations", unit="run"):
        run_dir = data_root / f"T{temp_K}" / f"run{run_idx:02d}"
        if (run_dir / "ca_coords.npy").exists():
            continue

        tqdm.write(f"=== T={temp_K}K, run {run_idx} ===")
        run_simulation(system, topology, positions, temp_K, dcfg, run_dir)


if __name__ == "__main__":
    main()
