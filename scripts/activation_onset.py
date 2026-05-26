"""
activation_onset.py — Reproduce Fig. 1(b): Activation Onset Curve.

Scans the bath coupling strength alpha over a fixed set of values and
computes the HEOM ergotropy of the steady-state density matrix for a
4-level quantum chain coupled to 3 nearest-neighbour Drude-Lorentz baths
at a single temperature pattern [T_1, T_2, T_3] = [1.0, 3.0, 5.0].

The resulting alpha → eps_heom curve shows the activation onset:
ergotropy is negligible in the weak-coupling limit (alpha → 0) and rises
above a threshold as the system enters the strong-coupling regime where
non-Markovian / non-equilibrium corrections become significant.

Physical setup
--------------
  • System      : 4-level chain, bare energies [0.0, 0.1, 0.5, 1.0]
  • Coupling    : lambda_i = alpha * (E_{i+1} - E_i)   (gap-scaled)
  • Bath model  : DrudeLorentz, cutoff gamma = 3.0
  • Temperature : [1.0, 3.0, 5.0]  (ascending, drives non-equilibrium flux)
  • Solver      : QuTiP 5.x HEOMSolver (Pade decomposition)
                  NC = 3 (hierarchy depth), Nk = 2 (Pade poles per bath)
  • Initial     : maximally mixed rho_0 = I / d
  • Propagation : tmax = max(80, 30 / (alpha * gamma))  — adaptive so that
                  weakly coupled systems reach steady state despite slow
                  relaxation timescales ~ 1 / (alpha * gamma)
  • Ergotropy   : eps = Tr[rho H] - Tr[pi(rho) H]
                  where pi(rho) matches descending eigenvalues of rho to
                  ascending eigenvalues of H (passive rearrangement)

Alpha scan
----------
  [0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0]

Output
------
  • Formatted table printed to stdout
  • CSV saved to  <script_dir>/data/fig1b_alpha_scan.csv
    Columns: alpha, eps_heom

Usage
-----
  python activation_onset.py

Requirements
------------
  qutip >= 5.2.3
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np
import qutip
from qutip.solver.heom import DrudeLorentzPadeBath, HEOMSolver

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_CSV = DATA_DIR / "fig1b_alpha_scan.csv"

# ---------------------------------------------------------------------------
# Physical parameters
# ---------------------------------------------------------------------------
ENERGIES: list[float] = [0.0, 0.1, 0.5, 1.0]
GAMMA: float = 3.0
TEMPS: list[float] = [1.0, 3.0, 5.0]
ALPHA_SCAN: list[float] = [0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0]

NC: int = 3
NK: int = 2

# ---------------------------------------------------------------------------
# Low-level helpers (self-contained; do not import from other scripts)
# ---------------------------------------------------------------------------

def basis(d: int, i: int) -> qutip.Qobj:
    """Return the i-th standard basis vector in a d-dimensional Hilbert space."""
    return qutip.basis(d, i)


def proj(d: int, i: int, j: int) -> qutip.Qobj:
    """Return the |i><j| operator in a d-dimensional Hilbert space."""
    return basis(d, i) * basis(d, j).dag()


def ergotropy(rho: qutip.Qobj, h: qutip.Qobj) -> float:
    """
    Compute the ergotropy of state rho with respect to Hamiltonian h.

    eps(rho, H) = Tr[rho H] - Tr[pi(rho) H]

    where pi(rho) is the passive rearrangement: eigenvalues of rho sorted
    in descending order are paired with energy eigenvalues sorted in
    ascending order.  A passive state has ergotropy = 0.

    Parameters
    ----------
    rho : qutip.Qobj
        Density matrix (d x d).
    h : qutip.Qobj
        System Hamiltonian (d x d).

    Returns
    -------
    float
        Ergotropy, clamped to zero to suppress sub-numerical-noise negatives.
    """
    e_h = np.sort(np.real(h.eigenenergies()))           # ascending energies
    evals_rho = np.sort(np.real(rho.eigenenergies()))[::-1]  # descending pops

    e_rho = float(np.real((rho * h).tr()))
    e_passive = float(np.dot(evals_rho, e_h))
    return max(0.0, e_rho - e_passive)


# ---------------------------------------------------------------------------
# Core HEOM computation
# ---------------------------------------------------------------------------

def compute_ergotropy_heom(
    energies: list[float],
    temps: list[float],
    gamma: float,
    alpha: float,
    nk: int = NK,
    nc: int = NC,
) -> float:
    """
    Propagate the HEOM to steady state and return the ergotropy.

    The propagation time is set adaptively as

        tmax = max(80, 30 / (alpha * gamma))

    ensuring that weakly coupled systems — which relax on a timescale
    ~ 1 / (alpha * gamma) — are propagated long enough to reach steady state.

    Parameters
    ----------
    energies : list[float]
        Bare energy levels of the chain (length d).
    temps : list[float]
        Bath temperatures for each bond i <-> i+1 (length d-1).
    gamma : float
        Drude-Lorentz bath cutoff frequency (same for all baths).
    alpha : float
        Coupling prefactor; lambda_i = alpha * (E_{i+1} - E_i).
    nk : int
        Number of Pade poles per bath (controls Matsubara accuracy).
    nc : int
        HEOM hierarchy truncation depth (max_depth).

    Returns
    -------
    float
        Ergotropy of the HEOM steady-state density matrix.
    """
    d = len(energies)

    # Hamiltonian: diagonal in site basis
    h_s = sum(energies[k] * proj(d, k, k) for k in range(d))

    # Bath coupling operators: nearest-neighbour hopping A_i = |i><i+1| + h.c.
    a_ops = [proj(d, k, k + 1) + proj(d, k + 1, k) for k in range(d - 1)]

    # Energy gaps for gap-scaled coupling
    gaps = [energies[k + 1] - energies[k] for k in range(d - 1)]

    # Maximally mixed initial state
    rho0 = qutip.Qobj(np.eye(d, dtype=complex) / d)

    # Adaptive tmax: slow relaxation at weak coupling
    tmax = max(80.0, 30.0 / (alpha * gamma))
    tlist = np.linspace(0.0, tmax, int(tmax * 4))

    # Build DrudeLorentz Pade baths
    baths = []
    for i in range(d - 1):
        lam = alpha * gaps[i]
        bath = DrudeLorentzPadeBath(
            a_ops[i],
            lam=lam,
            gamma=gamma,
            T=temps[i],
            Nk=nk,
            tag="B{}".format(i),
        )
        baths.append(bath)

    solver = HEOMSolver(
        h_s,
        baths,
        max_depth=nc,
        options={
            "nsteps": 500000,
            "max_step": 0.05,
            "store_states": True,
            "progress_bar": False,
        },
    )
    result = solver.run(rho0, tlist)
    rho_f = result.states[-1]

    return ergotropy(rho_f, h_s)


# ---------------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Scan alpha over ALPHA_SCAN, compute HEOM ergotropy for each value,
    print a formatted table, and save results to OUTPUT_CSV.
    """
    tmax_values = [max(80.0, 30.0 / (a * GAMMA)) for a in ALPHA_SCAN]

    print("=" * 68)
    print("  Activation Onset Curve — Fig. 1(b) Reproduction")
    print(f"  Energies : {ENERGIES}")
    print(f"  Temps    : {TEMPS}")
    print(f"  gamma={GAMMA}, NC={NC}, Nk={NK}")
    print(f"  Alpha scan: {ALPHA_SCAN}")
    print("=" * 68)
    print()

    col_alpha = 8
    col_tmax  = 10
    col_eps   = 14
    col_time  = 10

    header = (
        f"  {'alpha':>{col_alpha}}"
        f"  {'tmax':>{col_tmax}}"
        f"  {'eps_heom':>{col_eps}}"
        f"  {'wall(s)':>{col_time}}"
    )
    sep = "  " + "-" * (col_alpha + col_tmax + col_eps + col_time + 8)
    print(header)
    print(sep)

    rows: list[dict] = []

    for alpha, tmax in zip(ALPHA_SCAN, tmax_values):
        t0 = time.perf_counter()
        eps = compute_ergotropy_heom(
            ENERGIES,
            TEMPS,
            gamma=GAMMA,
            alpha=alpha,
            nk=NK,
            nc=NC,
        )
        elapsed = time.perf_counter() - t0

        print(
            f"  {alpha:>{col_alpha}.2f}"
            f"  {tmax:>{col_tmax}.1f}"
            f"  {eps:>{col_eps}.8f}"
            f"  {elapsed:>{col_time}.1f}"
        )

        rows.append({"alpha": f"{alpha:.4f}", "eps_heom": f"{eps:.10f}"})

    print(sep)
    print()
    print("  Interpretation: eps_heom near zero at small alpha (passive regime);")
    print("  onset of nonzero ergotropy marks entry into strong-coupling regime.")
    print()

    # Save CSV
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["alpha", "eps_heom"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"  Results saved to: {OUTPUT_CSV}")
    print("=" * 68)


if __name__ == "__main__":
    main()
