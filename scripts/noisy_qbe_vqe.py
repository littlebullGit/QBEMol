#!/usr/bin/env python
"""ADAPT-VQE-BE with noisy operator selection and amplitude fitting (H6 at 1.50 Angstrom, F2).

Gradients and trial energies come from exact density-matrix expectation values
under depolarizing gate noise and independent readout flips. The depolarizing
parameters 0.001 (X, SX) and 0.004 (CX) correspond to 0.05% and 0.30% average
gate infidelity; each measured qubit flips with probability 0.01. The circuits and
angles selected under noise are then reevaluated without noise, and those
energies and RDMs are returned to the BE loop.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import functools
from pathlib import Path
from typing import Callable

import h5py
import numpy as np
from pyscf import ao2mo, fci
from pyscf.fci import cistring
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import PauliEvolutionGate, evolved_operator_ansatz
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit.synthesis import LieTrotter
from qiskit.transpiler import CouplingMap
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error
from qiskit_nature.second_q.circuit.library import UCC, HartreeFock
from qiskit_nature.second_q.mappers import JordanWignerMapper
from scipy.optimize import minimize

from quemb.molbe import BE
from quemb.molbe.ceo_manifest import load_ceo_manifest
from quemb.molbe.fast_adapt_vqe import FastAdaptVQE
from quemb.molbe.vqe_solver import (
    CanonicalFragmentHamiltonian,
    _hamiltonian_digest,
    _map_active_space_hamiltonian,
    build_active_space_hamiltonian,
)

if __package__:
    from . import h6_qbe_vqe as h6
    from .be_loop import run_be, write_json
    from .f2_qbe_sqd import f2_embedding, f2_mean_field
else:
    import h6_qbe_vqe as h6
    from be_loop import run_be, write_json
    from f2_qbe_sqd import f2_embedding, f2_mean_field

LAMBDA_1Q = 1e-3
LAMBDA_2Q = 4e-3
READOUT_FLIP = 1e-2
BASIS_GATES = ["rz", "sx", "x", "cx"]
GRADIENT_THRESHOLD = 1e-3
TIE_TOLERANCE = 1e-12
LOOKAHEAD_SHORTLIST = 5
H6_SPACING = 1.50
H6_POOL = h6.PROJECT_ROOT / "data" / "h6_manifests" / "h2_0p740_ovp_ceo.json"


class NoisyEstimator:
    """Exact expectation values of routed circuits under the synthetic noise model."""

    def __init__(self, n_qubits: int, transpiler_seed: int, device: str, threads: int):
        self.n_qubits = n_qubits
        self.transpiler_seed = transpiler_seed
        noise = NoiseModel()
        noise.add_all_qubit_quantum_error(depolarizing_error(LAMBDA_1Q, 1), ["sx", "x"])
        noise.add_all_qubit_quantum_error(depolarizing_error(LAMBDA_2Q, 2), ["cx"])
        self.backend = AerSimulator(
            method="density_matrix",
            device=device,
            noise_model=noise,
            precision="double",
            max_parallel_threads=threads,
        )
        self.basis_change_gates = {"I": 0, "Z": 0}
        for label in "XY":
            change = QuantumCircuit(1)
            if label == "Y":
                change.sdg(0)
            change.h(0)
            change = transpile(change, basis_gates=BASIS_GATES, optimization_level=1)
            self.basis_change_gates[label] = sum(
                change.count_ops().get(gate, 0) for gate in ("sx", "x")
            )
        self._routed: dict[int, tuple[QuantumCircuit, QuantumCircuit]] = {}

    def attenuate(self, observable: SparsePauliOp) -> SparsePauliOp:
        """Apply readout flips and basis-change gate noise to each Pauli word."""

        factors = [
            (1 - 2 * READOUT_FLIP) ** sum(c != "I" for c in word)
            * (1 - LAMBDA_1Q) ** sum(self.basis_change_gates[c] for c in word)
            for word in observable.paulis.to_labels()
        ]
        return SparsePauliOp(observable.paulis, observable.coeffs * np.array(factors))

    def route(self, circuit: QuantumCircuit) -> QuantumCircuit:
        if id(circuit) not in self._routed:
            routed = transpile(
                circuit,
                basis_gates=BASIS_GATES,
                coupling_map=CouplingMap.from_line(self.n_qubits),
                initial_layout=list(range(self.n_qubits)),
                routing_method="sabre",
                optimization_level=1,
                seed_transpiler=self.transpiler_seed,
            )
            self._routed[id(circuit)] = (circuit, routed)
        return self._routed[id(circuit)][1]

    def measure(self, circuit, theta, observables: dict[str, SparsePauliOp]):
        routed = self.route(circuit)
        measured = routed.copy()
        for key, observable in observables.items():
            measured.save_expectation_value(
                self.attenuate(observable).apply_layout(routed.layout),
                range(self.n_qubits),
                label=key,
            )
        bound = measured.assign_parameters(dict(zip(measured.parameters, theta)))
        result = self.backend.run(bound, shots=1).result()
        if not result.success:
            raise RuntimeError(str(result.status))
        return {key: float(value) for key, value in result.data().items()}


@dataclass(frozen=True)
class AdaptSettings:
    max_additions: int
    max_fit_evaluations: int
    energy_threshold: float | None
    skip_cyclic: bool


class _FitBudgetReached(Exception):
    pass


def fit_trial(estimator, circuit, hamiltonian, theta, max_evaluations):
    """SLSQP fit of one trial circuit; returns the lowest noisy energy seen."""

    calls = 0
    best = (np.inf, None)

    def objective(x):
        nonlocal calls, best
        if calls == max_evaluations:
            raise _FitBudgetReached
        calls += 1
        energy = estimator.measure(circuit, x, {"energy": hamiltonian})["energy"]
        if energy < best[0]:
            best = (energy, x.copy())
        return energy

    try:
        minimize(
            objective,
            [*theta, 0.0],
            method="SLSQP",
            options={"eps": 1e-4, "ftol": 1e-8, "maxiter": 40},
        )
    except _FitBudgetReached:
        pass
    return {
        "score_ha": float(best[0]),
        "theta": best[1].tolist(),
        "fit_evaluations": calls,
    }


def noisy_adapt(estimator, hamiltonian, pool, circuit_for, policy, settings):
    """Grow one fragment ansatz with noisy gradients and noisy trial fits."""

    commutators = {
        f"g{index}": (1j * (op @ hamiltonian - hamiltonian @ op)).simplify(atol=1e-11)
        for index, op in enumerate(pool)
    }
    sequence: tuple[int, ...] = ()
    theta: list[float] = []
    score = None
    steps = []
    termination = "addition limit"
    for _ in range(settings.max_additions):
        measured = estimator.measure(circuit_for(sequence), theta, commutators)
        gradients = [measured[f"g{index}"] for index in range(len(pool))]
        ranked = sorted(range(len(pool)), key=lambda i: (-abs(gradients[i]), i))
        eligible = [i for i in ranked if abs(gradients[i]) >= GRADIENT_THRESHOLD]
        if not eligible:
            termination = "gradient threshold"
            break
        if policy == "greedy":
            candidates = eligible[:1]
            if settings.skip_cyclic and FastAdaptVQE._check_cyclicity(
                [*sequence, *candidates]
            ):
                termination = "cyclicity"
                break
        else:
            candidates = [
                i
                for i in eligible
                if not (
                    settings.skip_cyclic
                    and FastAdaptVQE._check_cyclicity([*sequence, i])
                )
            ][:LOOKAHEAD_SHORTLIST]
            if not candidates:
                termination = "cyclicity"
                break
        trials = {
            i: fit_trial(
                estimator,
                circuit_for((*sequence, i)),
                hamiltonian,
                theta,
                settings.max_fit_evaluations,
            )
            for i in candidates
        }
        best_score = min(trial["score_ha"] for trial in trials.values())
        winner = next(
            i for i in candidates if trials[i]["score_ha"] <= best_score + TIE_TOLERANCE
        )
        steps.append(
            {
                "shortlist": candidates,
                "trial_scores_ha": [trials[i]["score_ha"] for i in candidates],
                "selected": winner,
            }
        )
        if (
            settings.energy_threshold is not None
            and score is not None
            and abs(trials[winner]["score_ha"] - score) < settings.energy_threshold
        ):
            termination = "energy-change threshold"
            break
        sequence = (*sequence, winner)
        theta = trials[winner]["theta"]
        score = trials[winner]["score_ha"]
        print(f"  ADAPT {policy}: {list(sequence)} noisy E={score:.10f}", flush=True)
    return sequence, theta, score, termination, steps


def noiseless_rdms(circuit, theta, canonical):
    """Energy and fragment-basis RDMs of the noiseless state at the fitted angles."""

    norb, n_alpha = canonical.norb, canonical.nelec // 2
    state = Statevector(circuit.assign_parameters(dict(zip(circuit.parameters, theta))))
    strings = cistring.make_strings(range(norb), n_alpha)
    amplitudes = np.asarray(state)[
        [int(a) | (int(b) << norb) for a in strings for b in strings]
    ]
    if abs(np.vdot(amplitudes, amplitudes).real - 1) > 1e-9:
        raise RuntimeError("State leaked out of the fragment particle sector")
    amplitudes = amplitudes * np.exp(
        -1j * np.angle(amplitudes[np.argmax(abs(amplitudes))])
    )
    if np.max(abs(amplitudes.imag)) > 1e-9:
        raise RuntimeError("Expected a real wavefunction up to a global phase")
    ci = amplitudes.real.reshape(len(strings), len(strings))
    rdm1, rdm2 = fci.direct_spin1.make_rdm12(ci, norb, (n_alpha, n_alpha))
    energy = np.einsum("pq,qp", canonical.h1, rdm1) + 0.5 * np.einsum(
        "pqrs,pqrs", canonical.h2, rdm2
    )
    rotation = canonical.rotation
    return (
        float(energy),
        rotation @ rdm1 @ rotation.T,
        np.einsum(
            "ip,jq,kr,ls,pqrs->ijkl", rotation, rotation, rotation, rotation, rdm2
        ),
    )


def make_noisy_fragment_solver(pool, circuit_for, policy, settings, estimator):
    def solve(canonical, active_space, index):
        active = build_active_space_hamiltonian(canonical, active_space)
        if active.frozen_indices or active.discarded_virtual_indices:
            raise RuntimeError("Noise runs use the full fragment space")
        hamiltonian = _map_active_space_hamiltonian(active)
        sequence, theta, score, termination, steps = noisy_adapt(
            estimator, hamiltonian, pool, circuit_for, policy, settings
        )
        energy, rdm1, rdm2 = noiseless_rdms(circuit_for(sequence), theta, canonical)
        record = {
            "fragment": index,
            "sequence": list(sequence),
            "theta": theta,
            "noisy_energy_ha": score,
            "noiseless_energy_ha": energy,
            "termination": termination,
            "steps": steps,
        }
        return energy, rdm1, rdm2, active, record

    return solve


def f2_canonical_hamiltonian(frag) -> CanonicalFragmentHamiltonian:
    """Fragment Hamiltonian in the eigenbasis of the full one-electron matrix.

    This is the orbital basis of the published F2 noiseless runs, without
    eigenvector sign fixing.
    """

    with h5py.File(frag.eri_file, "r") as handle:
        eri = ao2mo.restore(1, handle[frag.dname][()], frag.nao)
    c = np.asarray(frag.mo_coeffs)
    h1 = c.T @ frag._effective_h1e @ c
    h2 = np.einsum("ip,jq,kr,ls,ijkl->pqrs", c, c, c, c, eri, optimize=True)
    energies, rotation = np.linalg.eigh(h1)
    h2 = np.einsum(
        "ip,jq,kr,ls,ijkl->pqrs",
        rotation,
        rotation,
        rotation,
        rotation,
        h2,
        optimize=True,
    )
    h1 = np.diag(energies)
    nocc = int(frag.nsocc)
    return CanonicalFragmentHamiltonian(
        h1=h1,
        h2=h2,
        rotation=rotation,
        norb=int(frag.nao),
        nelec=2 * nocc,
        occupied_count=nocc,
        orbital_energies=tuple(map(float, energies)),
        occupied_projector_leakage=float(np.linalg.norm(rotation[nocc:, :nocc])),
        digest=_hamiltonian_digest(h1, h2, 2 * nocc),
    )


@dataclass(frozen=True)
class NoisySystem:
    mean_field: Callable
    embedding: Callable
    full_fci: Callable
    fci_be: Callable
    pool_and_circuits: Callable
    n_qubits: int
    transpiler_seed: int
    adapt: AdaptSettings
    only_chem: bool
    be_iterations: int
    canonical_builder: Callable | None


def h6_pool_and_circuits():
    generators = load_ceo_manifest(H6_POOL).generators

    @functools.lru_cache(maxsize=None)
    def circuit_for(sequence):
        angles = ParameterVector("theta", len(sequence))
        circuit = QuantumCircuit(4)
        circuit.x([0, 2])
        for index, angle in zip(sequence, angles):
            circuit.append(PauliEvolutionGate(generators[index], time=angle), range(4))
        return circuit

    return generators, circuit_for


def f2_pool_and_circuits():
    mapper = JordanWignerMapper()
    reference = HartreeFock(6, (5, 5), mapper)
    pool = tuple(
        UCC(
            6, (5, 5), "sd", mapper, generalized=False, reps=1, preserve_spin=True
        ).operators
    )

    @functools.lru_cache(maxsize=None)
    def circuit_for(sequence):
        if not sequence:
            return reference
        return reference.compose(
            evolved_operator_ansatz(
                [pool[i] for i in sequence],
                reps=1,
                evolution=LieTrotter(),
                flatten=True,
            )
        )

    return pool, circuit_for


def h6_fci_be(mean_field):
    return h6.run_fci_be(mean_field)[0]


def f2_fci_be(mean_field):
    reference = f2_embedding(mean_field)
    reference.optimize(solver="FCI", only_chem=True, conv_tol=1e-8, max_iter=50)
    return float(reference.ebe_tot)


SYSTEMS = {
    "h6": NoisySystem(
        mean_field=lambda: h6.build_mean_field(H6_SPACING),
        embedding=lambda mf: BE(mf, h6.build_fragments(mf.mol)),
        full_fci=h6.run_full_system_fci,
        fci_be=h6_fci_be,
        pool_and_circuits=h6_pool_and_circuits,
        n_qubits=4,
        transpiler_seed=281,
        adapt=AdaptSettings(
            max_additions=3,
            max_fit_evaluations=96,
            energy_threshold=None,
            skip_cyclic=False,
        ),
        only_chem=False,
        be_iterations=8,
        canonical_builder=None,
    ),
    "f2": NoisySystem(
        mean_field=f2_mean_field,
        embedding=f2_embedding,
        full_fci=lambda mf: float(fci.FCI(mf).kernel()[0]),
        fci_be=f2_fci_be,
        pool_and_circuits=f2_pool_and_circuits,
        n_qubits=12,
        transpiler_seed=42,
        adapt=AdaptSettings(
            max_additions=20,
            max_fit_evaluations=320,
            energy_threshold=1e-5,
            skip_cyclic=True,
        ),
        only_chem=True,
        be_iterations=15,
        canonical_builder=f2_canonical_hamiltonian,
    ),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("system", choices=sorted(SYSTEMS))
    parser.add_argument(
        "--selectors",
        nargs="+",
        choices=("greedy", "lookahead"),
        default=["greedy", "lookahead"],
    )
    parser.add_argument(
        "--be-iterations", type=int, help="override the BE update limit"
    )
    parser.add_argument(
        "--max-additions", type=int, help="override the ADAPT addition limit"
    )
    parser.add_argument("--device", choices=("CPU", "GPU"), default="CPU")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output-dir", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    system = SYSTEMS[args.system]
    adapt = system.adapt
    if args.max_additions is not None:
        adapt = AdaptSettings(
            args.max_additions,
            adapt.max_fit_evaluations,
            adapt.energy_threshold,
            adapt.skip_cyclic,
        )
    be_iterations = args.be_iterations or system.be_iterations
    output = (
        args.output_dir or Path(f"results/{args.system}_noisy_qbe_vqe")
    ) / "result.json"

    mean_field = system.mean_field()
    full_fci = system.full_fci(mean_field)
    fci_be = system.fci_be(mean_field)
    pool, circuit_for = system.pool_and_circuits()
    result = {
        "system": args.system,
        "noise": {
            "lambda_1q": LAMBDA_1Q,
            "lambda_2q": LAMBDA_2Q,
            "readout_flip": READOUT_FLIP,
        },
        "transpiler_seed": system.transpiler_seed,
        "max_additions": adapt.max_additions,
        "be_iterations": be_iterations,
        "full_fci_ha": full_fci,
        "fci_be_ha": fci_be,
        "selectors": {},
    }
    for policy in args.selectors:
        estimator = NoisyEstimator(
            system.n_qubits, system.transpiler_seed, args.device, args.threads
        )
        trajectory = run_be(
            system.embedding(mean_field),
            make_noisy_fragment_solver(pool, circuit_for, policy, adapt, estimator),
            only_chem=system.only_chem,
            conv_tol=1e-6,
            max_iter=be_iterations,
            canonical_builder=system.canonical_builder,
            on_evaluation=lambda evaluations, policy=policy: write_json(
                output.with_name(f"{policy}_progress.json"),
                {"evaluations": evaluations},
            ),
        )
        energy = trajectory["energy_ha"]
        result["selectors"][policy] = {
            "error_mha_vs_full_fci": 1000 * (energy - full_fci),
            "error_mha_vs_fci_be": 1000 * (energy - fci_be),
            **trajectory,
        }
        write_json(output, result)
        print(
            f"{args.system} {policy}: E={energy:.10f} Ha, residual={trajectory['residual']:.3e}, "
            f"{trajectory['termination']}",
            flush=True,
        )
    print(f"Result: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
