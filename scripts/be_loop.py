"""Run QuEmb's BE optimizer with a replacement fragment solver and record it."""

from __future__ import annotations

from contextlib import ExitStack, redirect_stdout
import json
from pathlib import Path
import sys
from typing import Any, Callable
from unittest.mock import patch

import numpy as np

import quemb.molbe.solver as be_solver
from quemb.molbe.opt import BEOPT

FragmentSolver = Callable[
    [Any, Any, int], tuple[float, np.ndarray, np.ndarray, Any, dict]
]

_NATIVE_OBJECTIVE = BEOPT.objfunc
_NATIVE_OPTIMIZE = BEOPT.optimize


class _IterationLog:
    """Forward stdout and keep the native BE_ITER_DATA rows."""

    def __init__(self, stream):
        self.stream = stream
        self.rows: list[dict[str, Any]] = []
        self.stalled = False

    def write(self, data: str) -> int:
        for line in data.splitlines():
            self.stalled |= line.startswith("BE OPTIMIZATION STALLED")
            if line.startswith("BE_ITER_DATA:"):
                fields = dict(token.split("=", 1) for token in line.split()[1:])
                self.rows.append(
                    {
                        "iteration": int(fields["iter"]),
                        "energy_ha": float(fields["be_energy"]),
                        "residual": float(fields["err"]),
                    }
                )
        return self.stream.write(data)

    def flush(self) -> None:
        self.stream.flush()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, allow_nan=False, default=_to_json) + "\n"
    )
    temporary.replace(path)


def _to_json(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, tuple):
        return list(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


def run_be(
    be: Any,
    fragment_solver: FragmentSolver,
    *,
    only_chem: bool,
    conv_tol: float,
    max_iter: int,
    solver_args: Any = None,
    canonical_builder: Callable | None = None,
    ompnum: int = 1,
    on_evaluation: Callable[[list[dict[str, Any]]], None] | None = None,
) -> dict[str, Any]:
    """Optimize ``be`` with ``fragment_solver`` in place of exact FCI.

    ``fragment_solver(canonical, active_space, index)`` returns the fragment
    energy, the 1- and 2-RDMs in the fragment MO basis, the active-space
    Hamiltonian and a JSON record for that solve.
    """

    evaluations: list[dict[str, Any]] = []
    solves: list[dict[str, Any]] = []
    status: dict[str, Any] = {}

    def solve(canonical, active_space):
        energy, rdm1, rdm2, active, record = fragment_solver(
            canonical, active_space, len(solves)
        )
        solves.append(record)
        return energy, rdm1, rdm2, active

    def objective(optimizer, potentials):
        solves.clear()
        value = _NATIVE_OBJECTIVE(optimizer, potentials)
        evaluations.append(
            {
                "potentials": [float(x) for x in potentials],
                "residual": float(optimizer.err),
                "energy_ha": float(optimizer.ebe_hf + optimizer.Ebe[0]),
                "fragments": list(solves),
            }
        )
        if on_evaluation is not None:
            on_evaluation(evaluations)
        return value

    def optimize(optimizer, *args, **kwargs):
        try:
            return _NATIVE_OPTIMIZE(optimizer, *args, **kwargs)
        finally:
            status.update(
                updates=int(optimizer.iter),
                residual=float(optimizer.err),
                final_potentials=[float(x) for x in optimizer.pot],
            )

    log = _IterationLog(sys.stdout)
    with ExitStack() as stack:
        stack.enter_context(patch.object(be_solver, "solve_fci_active_space", solve))
        stack.enter_context(patch.object(BEOPT, "objfunc", objective))
        stack.enter_context(patch.object(BEOPT, "optimize", optimize))
        if canonical_builder is not None:
            stack.enter_context(
                patch.object(
                    be_solver, "build_canonical_fragment_hamiltonian", canonical_builder
                )
            )
        stack.enter_context(redirect_stdout(log))
        be.optimize(
            solver="FCI",
            solver_args=solver_args,
            only_chem=only_chem,
            conv_tol=conv_tol,
            max_iter=max_iter,
            nproc=1,
            ompnum=ompnum,
        )
    converged = status["residual"] < conv_tol
    return {
        **status,
        "energy_ha": float(be.ebe_tot),
        "converged": converged,
        "termination": (
            "converged"
            if converged
            else "stalled" if log.stalled else "iteration limit"
        ),
        "iterations": log.rows,
        "evaluations": evaluations,
    }
