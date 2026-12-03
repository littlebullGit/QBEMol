#!/usr/bin/env python
"""F2 references and QBE-SQD at 1.42 Angstrom: full-system FCI, FCI-BE and BE1 QBE-SQD."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

from pyscf import fci, lib, scf

from quemb.molbe import BE, fragmentate

if __package__:
    from .be_loop import run_be, write_json
    from .qbe_sqd import make_sqd_fragment_solver
    from .validate_adapt_implementations import create_f2
else:
    from be_loop import run_be, write_json
    from qbe_sqd import make_sqd_fragment_solver
    from validate_adapt_implementations import create_f2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--shots", type=int, default=100_000)
    parser.add_argument("--be-iterations", type=int, default=50)
    parser.add_argument("--output-dir", type=Path, default=Path("results/f2_qbe_sqd"))
    return parser


def f2_mean_field() -> scf.hf.RHF:
    mean_field = scf.RHF(create_f2())
    mean_field.conv_tol = 1e-12
    mean_field.kernel()
    if not mean_field.converged:
        raise RuntimeError("F2 RHF did not converge")
    return mean_field


def f2_embedding(mean_field: scf.hf.RHF) -> BE:
    fragments = fragmentate(
        mol=mean_field.mol, frag_type="autogen", n_BE=1, frozen_core=False
    )
    embedding = BE(mean_field, fragments)
    if [(f.nao, f.nsocc) for f in embedding.Fobjs] != [(6, 5), (6, 5)]:
        raise RuntimeError("Expected two 10-electron, 6-orbital F2 fragments")
    return embedding


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    lib.num_threads(4)
    output = args.output_dir / "result.json"
    mean_field = f2_mean_field()
    full_fci, _ = fci.FCI(mean_field).kernel()

    reference = f2_embedding(mean_field)
    reference.optimize(solver="FCI", only_chem=True, conv_tol=1e-8, max_iter=50)
    fci_be = float(reference.ebe_tot)

    result = {
        "system": "F2",
        "bond_distance_angstrom": 1.42,
        "full_fci_ha": float(full_fci),
        "fci_be_ha": fci_be,
        "fci_be_minus_full_fci_mha": 1000 * (fci_be - full_fci),
        "shots_per_fragment_solve": args.shots,
        "cases": [],
    }
    for seed in args.seeds:
        started = perf_counter()
        trajectory = run_be(
            f2_embedding(mean_field),
            make_sqd_fragment_solver(args.shots, seed),
            only_chem=True,
            conv_tol=1e-6,
            max_iter=args.be_iterations,
            ompnum=4,
        )
        energy = trajectory["energy_ha"]
        result["cases"].append(
            {
                "seed": seed,
                "energy_ha": energy,
                "error_mha_vs_fci_be": 1000 * (energy - fci_be),
                "error_mha_vs_full_fci": 1000 * (energy - full_fci),
                "wall_s": perf_counter() - started,
                **trajectory,
            }
        )
        write_json(output, result)
        print(f"F2 QBE-SQD seed {seed}: {energy:.10f} Ha", flush=True)
    write_json(output, result)
    print(f"Result: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
