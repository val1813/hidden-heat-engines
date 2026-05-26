"""
SM3 – Star-topology parameter scan: 68 % BM design loss
========================================================
Supplementary material for "Hidden Heat Engines" v1.

We study a three-level SSD (single-supply-driven) maser whose system
Hamiltonian is

    H_S = w12 |1><1| + w13 |2><2|,   w13 = 1.0  (fixed)

with two independent Drude–Lorentz baths solved via the HEOM
(Hierarchical Equations of Motion) at Padé order Nk=3 and
auxiliary-density-operator (ADO) truncation depth NC=4.

Bath coupling operators
-----------------------
  Hot  (H):  Q_H = |0><2| + |2><0|   (couples ground ↔ top level)
  Cold (C):  Q_C = |0><1| + |1><0|   (couples ground ↔ mid level)

Parameters shared across all runs
----------------------------------
  gamma  = 3.0   (bath spectral width)
  alpha  = 2.0   (dimensionless coupling; lambda_X = alpha * omega_X)
  T_C    = 1.0   (cold-bath temperature, sets energy scale)

Scan configurations
-------------------
  Five (w12, T_H/T_C) pairs chosen to straddle the BM-optimal design.

BM ergotropy (Boltzmann–Mayer benchmark)
-----------------------------------------
  Thermal populations for an ideal two-temperature bath:

      Z   = 1 + exp(-w12/T_C) + exp(-w13/T_H)
      p1  = 1/Z               (ground, energy 0)
      p2  = exp(-w12/T_C)/Z   (level |1>, energy w12)
      p3  = exp(-w13/T_H)/Z   (level |2>, energy w13)

  The BM ergotropy is the maximum unitary work extractable from this
  thermal reference state:

      eps_BM = max(0,  (p3 - p2) * (w13 - w12))

HEOM ergotropy
--------------
  Extracted from the HEOM steady-state density matrix rho_ss.
  Because H_S is diagonal in the computational basis, the energy
  eigenstates coincide with the basis states.  Ergotropy is then:

      eps_HEOM = E[rho_ss] - E[passive(rho_ss)]

  where E[passive] is obtained by pairing the *descending* eigenvalues
  of rho_ss with the *ascending* energy levels.

Output
------
  - Printed table  : w12, T_H/T_C, eps_BM, eps_HEOM, F = eps_HEOM/eps_BM
  - CSV file       : ROOT/data/star_scan.csv

Reference: "Hidden Heat Engines", Supplementary Material § SM3.
"""

from pathlib import Path
import csv
import numpy as np
import qutip as qt
from qutip.solver.heom import HEOMSolver, DrudeLorentzPadeBath

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_CSV = DATA_DIR / "star_scan.csv"

# ---------------------------------------------------------------------------
# Fixed physical parameters
# ---------------------------------------------------------------------------
W13   = 1.0   # top-level energy (hot-bath transition frequency)
GAMMA = 3.0   # Drude–Lorentz bath spectral width
ALPHA = 2.0   # coupling strength: lambda = alpha * omega
T_C   = 1.0   # cold-bath temperature (natural units, k_B = hbar = 1)
NK    = 3     # Padé decomposition order  (star topology needs >= 3)
NC    = 4     # HEOM ADO truncation depth

# ---------------------------------------------------------------------------
# Parameter scan configurations: (w12, T_H / T_C)
# ---------------------------------------------------------------------------
CONFIGS = [
    (0.34, 5),
    (0.50, 5),
    (0.60, 5),
    (0.60, 10),
    (0.70, 5),
]


# ---------------------------------------------------------------------------
# Helper: BM ergotropy (analytical)
# ---------------------------------------------------------------------------
def bm_ergotropy(w12: float, T_H: float) -> float:
    """Return the Boltzmann–Mayer benchmark ergotropy for the SSD maser.

    Parameters
    ----------
    w12 : float
        Energy gap of the cold (|0>–|1>) transition.
    T_H : float
        Hot-bath temperature (T_C = 1.0 implicitly).

    Returns
    -------
    float
        eps_BM >= 0.
    """
    Z  = 1.0 + np.exp(-w12 / T_C) + np.exp(-W13 / T_H)
    p2 = np.exp(-w12 / T_C) / Z   # population of |1>, energy w12
    p3 = np.exp(-W13  / T_H) / Z  # population of |2>, energy W13
    return max(0.0, (p3 - p2) * (W13 - w12))


# ---------------------------------------------------------------------------
# Helper: HEOM steady-state ergotropy
# ---------------------------------------------------------------------------
def heom_ergotropy(w12: float, T_H: float) -> float:
    """Compute ergotropy from the HEOM steady-state for the SSD maser.

    Parameters
    ----------
    w12 : float
        Cold-transition frequency (also sets lambda_C = alpha * w12).
    T_H : float
        Hot-bath temperature.

    Returns
    -------
    float
        eps_HEOM >= 0.
    """
    # --- System Hamiltonian (basis: |0>, |1>, |2>) ---
    ket = [qt.basis(3, i) for i in range(3)]
    H_S = w12 * ket[1] * ket[1].dag() + W13 * ket[2] * ket[2].dag()

    # --- Bath coupling operators ---
    Q_C = ket[0] * ket[1].dag() + ket[1] * ket[0].dag()  # cold: |0><1| + h.c.
    Q_H = ket[0] * ket[2].dag() + ket[2] * ket[0].dag()  # hot:  |0><2| + h.c.

    # --- Bath objects ---
    lam_C = ALPHA * w12
    lam_H = ALPHA * W13
    bath_C = DrudeLorentzPadeBath(Q_C, lam=lam_C, gamma=GAMMA, T=T_C,  Nk=NK)
    bath_H = DrudeLorentzPadeBath(Q_H, lam=lam_H, gamma=GAMMA, T=T_H,  Nk=NK)

    # --- HEOM solver ---
    solver = HEOMSolver(H_S, [bath_C, bath_H], max_depth=NC)
    rho_ss, _ = solver.steady_state()

    # --- Ergotropy extraction ---
    # Diagonal elements = populations in energy eigenbasis (H_S is diagonal)
    pops    = [rho_ss[i, i].real for i in range(3)]
    energies = [0.0, w12, W13]

    E_state   = sum(p * e for p, e in zip(pops, energies))
    # Passive state: pair descending populations with ascending energies
    r_desc    = sorted(pops, reverse=True)
    e_asc     = sorted(energies)
    E_passive = sum(r * e for r, e in zip(r_desc, e_asc))

    return max(0.0, E_state - E_passive)


# ---------------------------------------------------------------------------
# Main scan
# ---------------------------------------------------------------------------
def run_scan() -> list[dict]:
    """Run the star-topology parameter scan and return results as a list of dicts."""
    results = []
    print(f"\n{'w12':>6}  {'T_H/T_C':>7}  {'eps_BM':>10}  {'eps_HEOM':>10}  {'F':>8}")
    print("-" * 52)

    for w12, t_ratio in CONFIGS:
        T_H = t_ratio * T_C
        eps_bm   = bm_ergotropy(w12, T_H)
        eps_heom = heom_ergotropy(w12, T_H)
        F        = eps_heom / eps_bm if eps_bm > 1e-12 else float("nan")

        row = dict(w12=w12, t_ratio=t_ratio, eps_bm=eps_bm, eps_heom=eps_heom, F=F)
        results.append(row)
        print(f"{w12:6.2f}  {t_ratio:7.1f}  {eps_bm:10.6f}  {eps_heom:10.6f}  {F:8.4f}")

    return results


def save_csv(results: list[dict]) -> None:
    """Write results to OUT_CSV."""
    fieldnames = ["w12", "t_ratio", "eps_bm", "eps_heom", "F"]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"\nCSV saved -> {OUT_CSV}")


def print_summary(results: list[dict]) -> None:
    """Print BM-optimal vs HEOM-optimal comparison and quantify the 68 % gap."""
    bm_best   = max(results, key=lambda r: r["eps_bm"])
    heom_best = max(results, key=lambda r: r["eps_heom"])

    print("\n--- Summary ---")
    print(
        f"BM-optimal design  :  w12={bm_best['w12']:.2f}, "
        f"T_H/T_C={bm_best['t_ratio']:.1f}  →  eps_BM={bm_best['eps_bm']:.6f}"
    )
    print(
        f"HEOM-optimal design:  w12={heom_best['w12']:.2f}, "
        f"T_H/T_C={heom_best['t_ratio']:.1f}  →  eps_HEOM={heom_best['eps_heom']:.6f}"
    )

    # Performance of the BM-optimal design when evaluated by HEOM
    bm_design_heom = bm_best["eps_heom"]
    heom_peak      = heom_best["eps_heom"]
    if heom_peak > 1e-12:
        gap_pct = (1.0 - bm_design_heom / heom_peak) * 100.0
        print(
            f"\nBM-optimal design achieves {bm_design_heom:.6f} under HEOM "
            f"vs HEOM-peak {heom_peak:.6f}"
        )
        print(
            f"Design loss (BM -> HEOM gap): {gap_pct:.1f}%  "
            f"(paper reports ~68 % for star topology)"
        )
    else:
        print("HEOM peak ergotropy too small to compute gap.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("SM3: Star-topology parameter scan")
    print(f"  gamma={GAMMA}, alpha={ALPHA}, T_C={T_C}, w13={W13}, Nk={NK}, NC={NC}")

    results = run_scan()
    save_csv(results)
    print_summary(results)
