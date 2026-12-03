#!/usr/bin/env python
"""n-butane references and QBE-SQD at C2-C3 distances of 1.30, 1.54 and 2.10 Angstroms.

At each distance the script computes molecular CCSD(T) in the 12-electron,
12-orbital frontier window (W12), the W12 FCI-BE energy and the W12 BE2
QBE-SQD energy.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from pyscf import cc, lib

if __package__:
    from .be_loop import run_be, write_json
    from .qbe_sqd import make_sqd_fragment_solver
else:
    from be_loop import run_be, write_json
    from qbe_sqd import make_sqd_fragment_solver

_spec = importlib.util.spec_from_file_location(
    "n_butane_qbe_vqe", Path(__file__).with_name("n-butane_qbe_vqe.py")
)
n_butane = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = n_butane
_spec.loader.exec_module(n_butane)

WINDOW_OCCUPIED = 6
WINDOW_VIRTUAL = 6
SQD_SAMPLES_PER_BATCH = 2500
SQD_BATCHES = 5


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--distances",
        nargs="+",
        default=[f"{d:.2f}" for d in n_butane.DISTANCES_ANGSTROM],
    )
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--shots", type=int, default=100_000)
    parser.add_argument("--be-iterations", type=int, default=50)
    parser.add_argument(
        "--references-only",
        action="store_true",
        help="compute CCSD(T) and FCI-BE without QBE-SQD",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/n_butane_qbe_sqd")
    )
    return parser


def molecular_w12_ccsdt(mean_field) -> float:
    """RHF energy plus CCSD(T) correlation from the W12 canonical frontier window."""

    occupied = np.flatnonzero(mean_field.mo_occ == 2)
    virtual = np.flatnonzero(mean_field.mo_occ == 0)
    frozen = np.r_[occupied[:-WINDOW_OCCUPIED], virtual[WINDOW_VIRTUAL:]]
    coupled_cluster = cc.CCSD(mean_field, frozen=frozen.tolist())
    coupled_cluster.conv_tol = 1e-10
    coupled_cluster.conv_tol_normt = 1e-8
    coupled_cluster.max_cycle = 200
    coupled_cluster.kernel()
    if not coupled_cluster.converged:
        raise RuntimeError("Molecular W12 CCSD did not converge")
    return float(coupled_cluster.e_tot + coupled_cluster.ccsd_t())


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    lib.num_threads(4)
    modules = n_butane._load_compute_modules()
    output = args.output_dir.resolve()
    result = {
        "system": "n-butane",
        "active_window": "W12",
        "seed": args.seed,
        "shots_per_fragment_solve": args.shots,
        "sqd_samples_per_batch": SQD_SAMPLES_PER_BATCH,
        "sqd_batches": SQD_BATCHES,
        "geometries": {},
    }
    for distance in n_butane.parse_distances(args.distances):
        key = f"{distance:.2f}"
        geometry = n_butane.scan_geometry(n_butane.load_canonical_butane(), distance)
        molecule = n_butane.build_pyscf_molecule(modules, geometry)
        ccsdt = molecular_w12_ccsdt(n_butane.run_rhf(modules, molecule, 0))
        fci_be = n_butane.run_fci_be(modules, distance, output / key / "fci_be", 0)
        cell = {
            "distance_angstrom": distance,
            "ccsdt_w12_ha": ccsdt,
            "fci_be_ha": fci_be["energy_ha"],
            "fci_be_minus_ccsdt_mha": 1000 * (fci_be["energy_ha"] - ccsdt),
        }
        result["geometries"][key] = cell
        write_json(output / "result.json", result)
        print(f"n-butane {key} A: CCSD(T)/W12={ccsdt:.10f} Ha", flush=True)
        if args.references_only:
            continue

        _, _, _, embedding = n_butane.prepare_be(
            modules, distance, output / key / "sqd_scratch", 0
        )
        started = perf_counter()
        trajectory = run_be(
            embedding,
            make_sqd_fragment_solver(
                args.shots, args.seed, SQD_SAMPLES_PER_BATCH, SQD_BATCHES
            ),
            only_chem=True,
            conv_tol=1e-6,
            max_iter=args.be_iterations,
            solver_args=n_butane.build_fci_args(modules),
            ompnum=4,
        )
        energy = trajectory["energy_ha"]
        cell["qbe_sqd"] = {
            "energy_ha": energy,
            "error_mha_vs_fci_be": 1000 * (energy - fci_be["energy_ha"]),
            "error_mha_vs_ccsdt": 1000 * (energy - ccsdt),
            "wall_s": perf_counter() - started,
            **trajectory,
        }
        write_json(output / "result.json", result)
        print(f"n-butane {key} A: QBE-SQD={energy:.10f} Ha", flush=True)
    print(f"Result: {output / 'result.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
