"""
convergence_check.py
Verifies HEOM convergence by scanning hierarchy depth NC=2,3,4
for two representative configurations.

Outputs:
  data/convergence.csv  — columns: topology, NC, eps_heom, relative_change
"""

from pathlib import Path
import csv
import numpy as np
import qutip
from qutip.solver.heom import HEOMSolver, DrudeLorentzPadeBath

ROOT = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def proj(d, i, j):
    """Rank-1 projector / transition operator in d-dimensional Hilbert space."""
    data = np.zeros((d, d), dtype=complex)
    data[i, j] = 1.0
    return qutip.Qobj(data)


def proj3(i, j):
    """Shorthand for 3-dimensional space."""
    return proj(3, i, j)


# ---------------------------------------------------------------------------
# Config 1: N=4 chain
# ---------------------------------------------------------------------------

def compute_chain_ergotropy(energies, temps, gamma, alpha, nk=2, nc=3, tmax=80):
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
            a_ops[i], lam=lam, gamma=gamma, T=temps[i],
            Nk=nk, tag="B{}".format(i)
        )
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
    e_passive = np.sum(evals_rho * e_h)
    return max(0.0, e_rho - e_passive)


# ---------------------------------------------------------------------------
# Config 2: N=3 star (SSD)
# ---------------------------------------------------------------------------

def compute_star_eps(w13, w12, t_h, t_c, gamma, alpha, nk=3, nc=4):
    h_s = w12 * proj3(1, 1) + w13 * proj3(2, 2)
    a_h = proj3(0, 2) + proj3(2, 0)
    a_c = proj3(0, 1) + proj3(1, 0)
    e_h = np.sort(np.real(h_s.eigenenergies()))
    rho0 = qutip.Qobj(np.eye(3) / 3.0)
    lam_h = alpha * w13
    lam_c = alpha * w12
    bath_h = DrudeLorentzPadeBath(
        a_h, lam=lam_h, gamma=gamma, T=t_h, Nk=nk, tag="H"
    )
    bath_c = DrudeLorentzPadeBath(
        a_c, lam=lam_c, gamma=gamma, T=t_c, Nk=nk, tag="C"
    )
    tmax = max(80, 30 / (alpha * gamma))
    tlist = np.linspace(0, tmax, int(tmax * 5))
    solver = HEOMSolver(
        h_s, [bath_h, bath_c], max_depth=nc,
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
    e_passive = np.sum(evals_rho * e_h)
    return max(0.0, e_rho - e_passive)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_convergence_scan():
    nc_values = [2, 3, 4]
    rows = []   # (topology, NC, eps, rel_change)

    # --- Config 1: N=4 chain ---
    print("=" * 60)
    print("Config 1: N=4 chain")
    print("  energies=[0, 0.1, 0.5, 1.0], T=[1,3,5]")
    print("  alpha=1.5, gamma=3.0, Nk=2")
    print("=" * 60)

    chain_energies = [0.0, 0.1, 0.5, 1.0]
    chain_temps    = [1.0, 3.0, 5.0]
    chain_alpha    = 1.5
    chain_gamma    = 3.0
    chain_nk       = 2

    chain_eps = {}
    for nc in nc_values:
        print(f"  Running NC={nc} ...", flush=True)
        eps = compute_chain_ergotropy(
            chain_energies, chain_temps,
            chain_gamma, chain_alpha,
            nk=chain_nk, nc=nc,
        )
        chain_eps[nc] = eps
        print(f"    eps(NC={nc}) = {eps:.6f}")

    for nc in nc_values:
        eps   = chain_eps[nc]
        if nc == nc_values[0]:
            rel = float("nan")
        else:
            prev = chain_eps[nc - 1]
            rel  = abs(eps - prev) / eps if eps > 0 else float("nan")
        rows.append(("chain", nc, eps, rel))

    # --- Config 2: N=3 star ---
    print()
    print("=" * 60)
    print("Config 2: N=3 star (SSD)")
    print("  w12=0.5, w13=1.0, T_H=5, T_C=1")
    print("  alpha=2.0, gamma=3.0, Nk=3")
    print("=" * 60)

    star_w12   = 0.5
    star_w13   = 1.0
    star_t_h   = 5.0
    star_t_c   = 1.0
    star_alpha = 2.0
    star_gamma = 3.0
    star_nk    = 3

    star_eps = {}
    for nc in nc_values:
        print(f"  Running NC={nc} ...", flush=True)
        eps = compute_star_eps(
            star_w13, star_w12,
            star_t_h, star_t_c,
            star_gamma, star_alpha,
            nk=star_nk, nc=nc,
        )
        star_eps[nc] = eps
        print(f"    eps(NC={nc}) = {eps:.6f}")

    for nc in nc_values:
        eps = star_eps[nc]
        if nc == nc_values[0]:
            rel = float("nan")
        else:
            prev = star_eps[nc - 1]
            rel  = abs(eps - prev) / eps if eps > 0 else float("nan")
        rows.append(("star", nc, eps, rel))

    # --- Write CSV ---
    data_dir = ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / "convergence.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["topology", "NC", "eps_heom", "relative_change"])
        for topology, nc, eps, rel in rows:
            rel_str = f"{rel:.6f}" if not np.isnan(rel) else "NaN"
            writer.writerow([topology, nc, f"{eps:.8f}", rel_str])

    print(f"\nCSV saved to: {csv_path}")

    # --- Summary table ---
    print()
    print("=" * 60)
    print("CONVERGENCE SUMMARY")
    print("=" * 60)
    fmt_hdr = f"{'Topology':<10} {'NC':>4}  {'eps_heom':>14}  {'rel_change':>12}  {'Status'}"
    print(fmt_hdr)
    print("-" * 60)

    for topology, nc, eps, rel in rows:
        if np.isnan(rel):
            rel_str    = "    —"
            status_str = ""
        else:
            rel_str = f"{rel * 100:10.4f}%"
            if nc == 4:
                status_str = "CONVERGED" if rel < 0.01 else "NOT CONVERGED"
            else:
                status_str = ""
        print(f"{topology:<10} {nc:>4}  {eps:>14.8f}  {rel_str:>12}  {status_str}")

    print("-" * 60)

    # Per-topology verdict
    for topology, grp_rows in [
        ("chain", [r for r in rows if r[0] == "chain"]),
        ("star",  [r for r in rows if r[0] == "star"]),
    ]:
        nc4_row = next(r for r in grp_rows if r[1] == 4)
        rel34   = nc4_row[3]
        if np.isnan(rel34):
            verdict = "INSUFFICIENT DATA"
        elif rel34 < 0.01:
            verdict = "CONVERGED  (NC3->NC4 change < 1%)"
        else:
            verdict = f"NOT CONVERGED  (NC3->NC4 change = {rel34 * 100:.4f}%)"
        print(f"  {topology}: {verdict}")

    print("=" * 60)

    return rows


if __name__ == "__main__":
    run_convergence_scan()
