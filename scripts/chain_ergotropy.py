"""
chain_ergotropy.py — Reproduce Table I from the hidden-heat-engines paper.

Computes the ergotropy of the steady-state density matrix for a 4-level
quantum chain coupled to 3 nearest-neighbor Drude-Lorentz baths at
8 distinct temperature patterns.  Results are compared against the
Boltzmann-machine (BM) analytical prediction, which is identically zero
for all patterns by the passivity theorem (Theorem 1 in the paper).

Physical setup
--------------
  • System:  4-level chain with bare energies  [0.0, 0.1, 0.5, 1.0]
  • Baths:   DrudeLorentz, coupling strength lambda_i = alpha * gap_i
             where gap_i = E_{i+1} - E_i
  • Solver:  QuTiP 5.x HEOMSolver (Pade decomposition, NC=3, Nk=2)
  • Initial state:  maximally mixed rho_0 = I/d
  • Ergotropy:  eps = Tr[rho H] - min_{U unitary} Tr[U rho U† H]
               = Tr[rho H] - Tr[pi(rho) H]
             where pi(rho) is the passive rearrangement (eigenvalues of rho
             sorted descending matched to eigenvalues of H sorted ascending).

BM analytical check
-------------------
  The BM prediction for the steady state is a tensor product of local
  Gibbs states.  A Gibbs state is passive by construction (its eigenvalues
  are already ordered to minimise energy), so the BM ergotropy is always 0.
  verify_bm_passivity() confirms this analytically.

Usage
-----
  python chain_ergotropy.py

Output
------
  • Formatted table printed to stdout
  • CSV saved to  <script_dir>/data/table1_results.csv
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
OUTPUT_CSV = DATA_DIR / "table1_results.csv"

# ---------------------------------------------------------------------------
# Physical parameters
# ---------------------------------------------------------------------------
ENERGIES: list[float] = [0.0, 0.1, 0.5, 1.0]
GAMMA: float = 3.0
ALPHA: float = 1.5
NK: int = 2
NC: int = 3
TMAX: float = 80.0

# 8 temperature patterns from Table I (T_1, T_2, T_3)
PATTERNS: list[list[float]] = [
    [1.0, 3.0, 5.0],
    [1.0, 4.0, 8.0],
    [5.0, 1.0, 5.0],
    [1.0, 5.0, 1.0],
    [3.0, 3.0, 3.0],
    [5.0, 3.0, 1.0],
    [8.0, 4.0, 1.0],
    [10.0, 5.0, 1.0],
]

# Pattern labels for printing / CSV
PATTERN_LABELS: list[str] = [str(p) for p in PATTERNS]

# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def proj(d: int, i: int, j: int) -> qutip.Qobj:
    """Return the |i><j| operator in a d-dimensional Hilbert space."""
    op = np.zeros((d, d), dtype=complex)
    op[i, j] = 1.0
    return qutip.Qobj(op)


def ergotropy(rho: qutip.Qobj, h: qutip.Qobj) -> float:
    """
    Compute the ergotropy of state rho with respect to Hamiltonian h.

    eps(rho, H) = Tr[rho H] - Tr[pi(rho) H]

    where pi(rho) is the passive rearrangement: eigenvalues of rho sorted
    in descending order are matched to energy eigenvalues sorted in
    ascending order.

    Parameters
    ----------
    rho : qutip.Qobj
        Density matrix (d x d).
    h : qutip.Qobj
        System Hamiltonian (d x d, diagonal in its own eigenbasis here).

    Returns
    -------
    float
        Ergotropy, clamped to zero for any negative numerical noise.
    """
    d = rho.shape[0]
    e_h = np.sort(np.real(h.eigenenergies()))          # ascending
    evals_rho = np.sort(np.real(rho.eigenenergies()))[::-1]  # descending

    e_rho = np.real((rho * h).tr())
    e_passive = float(np.dot(evals_rho, e_h))
    return max(0.0, e_rho - e_passive)


# ---------------------------------------------------------------------------
# BM (Boltzmann-machine) analytical tools
# ---------------------------------------------------------------------------

def bm_steady_state(
    energies: list[float],
    temps: list[float],
    alpha: float,
) -> qutip.Qobj:
    """
    Compute the BM (mean-field / independent-bath) approximate steady state.

    Under the BM approximation the steady-state populations of level k are
    proportional to the Gibbs factor with an effective temperature T_eff(k)
    determined by the bath(s) coupled to transitions involving level k.

    For a linear chain with coupling operator A_i = |i><i+1| + |i+1><i|,
    bath i drives transition i <-> i+1.  The effective temperature for
    level k is taken as the geometric mean of the bath temperatures on the
    two adjacent bonds (or the single bath temperature for edge levels).

    This is the standard BM prediction used in the paper.

    Parameters
    ----------
    energies : list[float]
        Bare energy levels.
    temps : list[float]
        Bath temperatures, len = len(energies) - 1.
    alpha : float
        Coupling strength prefactor (not needed for population ratios but
        included for completeness / future spectral-density extensions).

    Returns
    -------
    qutip.Qobj
        Diagonal density matrix (populations only — coherences vanish in BM).
    """
    d = len(energies)
    n_bonds = d - 1

    # Effective temperature per level: average of adjacent bond temperatures
    t_eff = np.zeros(d)
    for k in range(d):
        adjacent = []
        if k > 0:
            adjacent.append(temps[k - 1])      # bond k-1 <-> k
        if k < n_bonds:
            adjacent.append(temps[k])           # bond k <-> k+1
        t_eff[k] = float(np.mean(adjacent))

    # Gibbs populations
    beta_eff = 1.0 / np.array(t_eff)
    log_pop = -beta_eff * np.array(energies)
    log_pop -= log_pop.max()        # numerical stability
    pop = np.exp(log_pop)
    pop /= pop.sum()

    return qutip.Qobj(np.diag(pop))


def verify_bm_passivity(
    energies: list[float],
    patterns: list[list[float]],
    alpha: float,
) -> None:
    """
    Analytically verify that the BM steady state is passive for every pattern.

    A state is passive iff its eigenvalues are non-increasing as the
    corresponding energy eigenvalues increase (i.e., higher energy levels
    have lower or equal population).  Equivalently, the ergotropy is zero.

    Prints a per-pattern passivity report to stdout.
    """
    d = len(energies)
    h_s = sum(energies[k] * proj(d, k, k) for k in range(d))

    print("\nBM passivity verification (analytical)")
    print("-" * 52)
    print(f"  {'Pattern':<22}  {'eps_bm_analytic':>16}  {'Passive?':>8}")
    print("-" * 52)

    all_passive = True
    for temps in patterns:
        rho_bm = bm_steady_state(energies, temps, alpha)
        eps = ergotropy(rho_bm, h_s)
        passive = eps < 1e-12
        all_passive = all_passive and passive
        status = "YES" if passive else "NO  <-- VIOLATION"
        label = str([float(t) for t in temps])
        print(f"  {label:<22}  {eps:>16.6e}  {status:>8}")

    print("-" * 52)
    conclusion = "All BM states are passive." if all_passive else "WARNING: passivity violation detected!"
    print(f"  {conclusion}")
    print()


# ---------------------------------------------------------------------------
# Core HEOM computation
# ---------------------------------------------------------------------------

def compute_chain_ergotropy(
    energies: list[float],
    temps: list[float],
    gamma: float,
    alpha: float,
    nk: int = NK,
    nc: int = NC,
    tmax: float = TMAX,
) -> float:
    """
    Run HEOM to steady state and return the ergotropy of the final state.

    Parameters
    ----------
    energies : list[float]
        Bare energy levels of the chain (length d).
    temps : list[float]
        Bath temperatures for each bond (length d-1).
    gamma : float
        Drude-Lorentz bath cutoff frequency.
    alpha : float
        Coupling prefactor; lambda_i = alpha * (E_{i+1} - E_i).
    nk : int
        Number of Pade poles per bath.
    nc : int
        HEOM hierarchy truncation depth (max_depth).
    tmax : float
        Propagation time (assumed long enough for steady state).

    Returns
    -------
    float
        Ergotropy of the HEOM steady-state density matrix.
    """
    d = len(energies)
    h_s = sum(energies[k] * proj(d, k, k) for k in range(d))
    a_ops = [proj(d, k, k + 1) + proj(d, k + 1, k) for k in range(d - 1)]
    gaps = [energies[k + 1] - energies[k] for k in range(d - 1)]
    e_h = np.sort(energies)
    rho0 = qutip.Qobj(np.eye(d) / d)

    baths = []
    for i in range(d - 1):
        lam = alpha * gaps[i]
        bath = DrudeLorentzPadeBath(
            a_ops[i], lam=lam, gamma=gamma,
            T=temps[i], Nk=nk, tag="B{}".format(i))
        baths.append(bath)

    tlist = np.linspace(0, tmax, int(tmax * 4))
    solver = HEOMSolver(
        h_s, baths, max_depth=nc,
        options={
            "nsteps": 500000,
            "max_step": 0.05,
            "store_states": True,
            "progress_bar": False,
        },
    )
    result = solver.run(rho0, tlist)
    rho_f = result.states[-1]

    evals_rho = np.sort(np.real(rho_f.eigenenergies()))[::-1]
    e_rho = np.real((rho_f * h_s).tr())
    e_passive = float(np.sum(evals_rho * e_h))
    return max(0.0, e_rho - e_passive)


# ---------------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------------

def main() -> None:
    """Run all 8 patterns and write Table I results to stdout and CSV."""

    print("=" * 65)
    print("  Chain Ergotropy — Table I Reproduction")
    print(f"  Energies : {ENERGIES}")
    print(f"  gamma={GAMMA}, alpha={ALPHA}, NC={NC}, Nk={NK}, tmax={TMAX}")
    print("=" * 65)

    # BM passivity check (analytical, fast)
    verify_bm_passivity(ENERGIES, PATTERNS, ALPHA)

    # HEOM runs
    print("Running HEOM for 8 temperature patterns …")
    print(f"  (this may take several minutes)")
    print()

    col_w = [24, 12, 12, 12]
    header = (
        f"  {'Pattern':<{col_w[0]}}"
        f"{'Type':<{col_w[1]}}"
        f"{'eps_heom':>{col_w[2]}}"
        f"{'eps_bm':>{col_w[3]}}"
    )
    sep = "  " + "-" * (sum(col_w) + 2)
    print(header)
    print(sep)

    rows: list[dict] = []

    for idx, temps in enumerate(PATTERNS):
        label = str([float(t) for t in temps])
        # Classify temperature pattern
        if temps[0] < temps[-1]:
            ptype = "ascending"
        elif temps[0] > temps[-1]:
            ptype = "descending"
        elif len(set(temps)) == 1:
            ptype = "uniform"
        else:
            ptype = "non-monotone"

        t0 = time.perf_counter()
        eps_heom = compute_chain_ergotropy(
            ENERGIES, temps, GAMMA, ALPHA, nk=NK, nc=NC, tmax=TMAX
        )
        elapsed = time.perf_counter() - t0

        eps_bm = 0.0  # passivity theorem: BM ergotropy is always zero

        print(
            f"  {label:<{col_w[0]}}"
            f"{ptype:<{col_w[1]}}"
            f"{eps_heom:>{col_w[2]}.6f}"
            f"{eps_bm:>{col_w[3]}.6f}"
            f"   ({elapsed:.1f}s)"
        )

        rows.append({
            "pattern": label,
            "type": ptype,
            "eps_heom": f"{eps_heom:.8f}",
            "eps_bm": f"{eps_bm:.8f}",
        })

    print(sep)
    print()
    print(f"  eps_bm = 0 for all patterns (passivity theorem).")
    print(f"  Positive eps_heom indicates ergotropy extraction beyond BM.")
    print()

    # Save CSV
    fieldnames = ["pattern", "type", "eps_heom", "eps_bm"]
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"  Results saved to: {OUTPUT_CSV}")
    print("=" * 65)


if __name__ == "__main__":
    main()
