"""
fix_round.py — Fix convergence, fair scaling, and experiment mapping.

1. NC=5 convergence for N=6
2. Uniform-spacing fair scaling N=3..7
3. Corrected experimental predictions
"""
import time, json, sys
import numpy as np
import qutip
from qutip.solver.heom import DrudeLorentzPadeBath, HEOMSolver
from pathlib import Path
from scipy.optimize import curve_fit

DATA_DIR = Path("/home/linux/heat_engines/data/scaling_study")
DATA_DIR.mkdir(parents=True, exist_ok=True)


def proj(d, i, j):
    op = np.zeros((d, d), dtype=complex)
    op[i, j] = 1.0
    return qutip.Qobj(op)


def ergotropy_val(rho, h_s):
    e_h = np.sort(np.real(h_s.eigenenergies()))
    evals_rho = np.sort(np.real(rho.eigenenergies()))[::-1]
    e_rho = np.real((rho * h_s).tr())
    e_passive = float(np.dot(evals_rho, e_h))
    return max(0.0, e_rho - e_passive)


def compute_chain(energies, temps, gamma, alpha, nk=2, nc=3, tmax=80.0):
    d = len(energies)
    h_s = sum(energies[k] * proj(d, k, k) for k in range(d))
    a_ops = [proj(d, k, k + 1) + proj(d, k + 1, k) for k in range(d - 1)]
    gaps = [energies[k + 1] - energies[k] for k in range(d - 1)]
    rho0 = qutip.Qobj(np.eye(d) / d)
    tmax = max(tmax, 30.0 / (alpha * gamma) if alpha * gamma > 0 else 80.0)
    baths = []
    for i in range(d - 1):
        lam = alpha * gaps[i]
        baths.append(DrudeLorentzPadeBath(
            a_ops[i], lam=lam, gamma=gamma, T=temps[i], Nk=nk, tag="B%d" % i))
    tlist = np.linspace(0, tmax, int(tmax * 4))
    solver = HEOMSolver(h_s, baths, max_depth=nc,
        options={"nsteps": 500000, "max_step": 0.05,
                 "store_states": True, "progress_bar": False})
    t0 = time.time()
    result = solver.run(rho0, tlist)
    elapsed = time.time() - t0
    rho_f = result.states[-1]
    eps = ergotropy_val(rho_f, h_s)
    return eps, elapsed


def main():
    print("=" * 70)
    print("  FIX ROUND: Convergence + Fair Scaling + Experiment Fix")
    print("  Start:", time.strftime("%Y-%m-%d %H:%M:%S"))
    print("=" * 70)
    sys.stdout.flush()

    results = {}

    # ==================================================================
    # FIX 1: NC=5 convergence for N=6
    # ==================================================================
    print("\n[FIX 1] N=6 NC=5 convergence check")
    print("-" * 50)
    sys.stdout.flush()

    energies_6 = [0.0, 0.1, 0.5, 1.0, 1.5, 2.0]
    temps_6 = [1.0, 3.0, 5.0, 8.0, 10.0]

    print("  Running NC=5 (expect ~30-60 min)...")
    sys.stdout.flush()
    eps_nc5, t_nc5 = compute_chain(energies_6, temps_6, 3.0, 1.5, nk=2, nc=5)
    print("  NC=5: eps=%.6f, time=%.1fs" % (eps_nc5, t_nc5))
    sys.stdout.flush()

    print("  Running Nk=3, NC=4...")
    sys.stdout.flush()
    eps_nk3, t_nk3 = compute_chain(energies_6, temps_6, 3.0, 1.5, nk=3, nc=4)
    print("  Nk=3,NC=4: eps=%.6f, time=%.1fs" % (eps_nk3, t_nk3))
    sys.stdout.flush()

    eps_nc3 = 0.112110
    eps_nc4 = 0.106657
    diff_34 = abs(eps_nc4 - eps_nc3) / eps_nc3
    diff_45 = abs(eps_nc5 - eps_nc4) / eps_nc4

    print("\n  Convergence summary:")
    print("  NC=3: %.6f" % eps_nc3)
    print("  NC=4: %.6f  (diff from NC=3: %.2f%%)" % (eps_nc4, diff_34 * 100))
    print("  NC=5: %.6f  (diff from NC=4: %.2f%%)" % (eps_nc5, diff_45 * 100))
    print("  Nk=3,NC=4: %.6f" % eps_nk3)

    if diff_45 < 0.01:
        print("  CONVERGED: NC=4->NC=5 change < 1%%. Best estimate: %.6f" % eps_nc5)
    elif diff_45 < diff_34:
        print("  IMPROVING: NC4->5 (%.2f%%) < NC3->4 (%.2f%%). Trend toward convergence." % (diff_45*100, diff_34*100))
    else:
        print("  WARNING: Not converging monotonically.")
    sys.stdout.flush()

    results["convergence"] = {
        "NC3": eps_nc3, "NC4": eps_nc4, "NC5": eps_nc5,
        "Nk3_NC4": eps_nk3,
        "diff_34_pct": diff_34 * 100, "diff_45_pct": diff_45 * 100,
        "NC5_time_s": t_nc5,
    }

    # ==================================================================
    # FIX 2: Fair Scaling — uniform spacing E_k = k/(N-1)
    # ==================================================================
    print("\n\n[FIX 2] Fair Scaling: uniform spacing E_k = k/(N-1)")
    print("-" * 50)
    print("  Temperature: linear gradient from T=1 to T=10 across N-1 baths")
    print("  alpha=1.5, Gamma=3, NC=3")
    sys.stdout.flush()

    fair_data = {}
    for N in [3, 4, 5, 6, 7]:
        energies = [k / (N - 1) for k in range(N)]
        temps = [1.0 + i * (9.0 / (N - 2)) for i in range(N - 1)]
        print("  N=%d: E=%s" % (N, ["%.3f" % e for e in energies]))
        print("       T=%s" % ["%.1f" % t for t in temps])
        sys.stdout.flush()
        try:
            eps, t_elapsed = compute_chain(energies, temps, 3.0, 1.5, nk=2, nc=3, tmax=100)
            fair_data[N] = {"eps": eps, "time_s": t_elapsed}
            print("    eps=%.6f (%.1fs)" % (eps, t_elapsed))
        except Exception as e:
            fair_data[N] = {"eps": None, "error": str(e)}
            print("    FAILED: %s" % str(e))
        sys.stdout.flush()

    # Fit
    ns = []
    eps_arr = []
    for n in sorted(fair_data.keys()):
        if fair_data[n]["eps"] is not None and fair_data[n]["eps"] > 0:
            ns.append(n)
            eps_arr.append(fair_data[n]["eps"])

    ns = np.array(ns, dtype=float)
    eps_arr = np.array(eps_arr)

    print("\n  Fair scaling data:")
    for n, e in zip(ns, eps_arr):
        print("    N=%d: eps=%.6f" % (n, e))

    if len(ns) >= 3:
        # Power law
        log_n = np.log(ns)
        log_eps = np.log(eps_arr)
        coeffs = np.polyfit(log_n, log_eps, 1)
        beta = coeffs[0]
        A_pow = np.exp(coeffs[1])
        rms_pow = np.sqrt(np.mean((eps_arr - A_pow * ns ** beta) ** 2))
        print("\n  Power law: eps ~ %.4f * N^(%.4f)  RMS=%.6f" % (A_pow, beta, rms_pow))

        # Saturation
        def sat(n, A, Ns):
            return A * (1 - np.exp(-n / Ns))
        try:
            popt, _ = curve_fit(sat, ns, eps_arr, p0=[0.2, 5.0], maxfev=10000)
            rms_sat = np.sqrt(np.mean((eps_arr - sat(ns, *popt)) ** 2))
            print("  Saturation: eps ~ %.4f*(1-exp(-N/%.2f))  RMS=%.6f" % (popt[0], popt[1], rms_sat))
        except Exception:
            rms_sat = 999
            popt = [0, 0]

        # Linear
        lin = np.polyfit(ns, eps_arr, 1)
        rms_lin = np.sqrt(np.mean((eps_arr - np.polyval(lin, ns)) ** 2))
        print("  Linear: eps ~ %.4f*N + %.4f  RMS=%.6f" % (lin[0], lin[1], rms_lin))

        best_model = min([("power", rms_pow), ("saturation", rms_sat), ("linear", rms_lin)], key=lambda x: x[1])
        print("  Best fit: %s (RMS=%.6f)" % best_model)

        results["fair_scaling"] = {
            "data": {str(int(n)): float(e) for n, e in zip(ns, eps_arr)},
            "power_law": {"A": float(A_pow), "beta": float(beta), "rms": float(rms_pow)},
            "linear": {"slope": float(lin[0]), "intercept": float(lin[1]), "rms": float(rms_lin)},
            "best_model": best_model[0],
        }
    sys.stdout.flush()

    # ==================================================================
    # FIX 3: Experimental prediction (corrected)
    # ==================================================================
    print("\n\n[FIX 3] Experimental prediction (corrected)")
    print("-" * 50)
    print("  Paper natural units: T in energy units (kB=1, hbar=1)")
    print("  T=1 means kBT = 1 [energy unit]. If E in meV, T=1 -> 11.6 K")
    sys.stdout.flush()

    # alpha=0.5 threshold check for N=3
    eps_a05, _ = compute_chain([0, 0.4, 1.0], [1.0, 5.0], 3.0, 0.5, nk=2, nc=3)
    eps_a15, _ = compute_chain([0, 0.4, 1.0], [1.0, 5.0], 3.0, 1.5, nk=2, nc=3)
    eps_n4, _ = compute_chain([0, 0.1, 0.5, 1.0], [1.0, 3.0, 5.0], 3.0, 1.0, nk=2, nc=3)

    print("\n  Results (E_scale = 1 meV):")
    print("    N=3, alpha=0.5, T=[1,5]: eps = %.6f meV -> V_oc = %.1f uV" % (eps_a05, eps_a05 * 1000))
    print("    N=3, alpha=1.5, T=[1,5]: eps = %.6f meV -> V_oc = %.1f uV" % (eps_a15, eps_a15 * 1000))
    print("    N=4, alpha=1.0, T=[1,3,5]: eps = %.6f meV -> V_oc = %.1f uV" % (eps_n4, eps_n4 * 1000))
    print("    BM prediction: 0 for all cases")

    print("\n  " + "=" * 50)
    print("  FINAL EXPERIMENTAL STATEMENT:")
    print("  " + "=" * 50)
    print("  In Dutta 2017 conditions (molecular junction, Delta_E ~ 1 meV):")
    print("  Model predicts ergotropy = %.4f meV (alpha=1.5, N=3, T=[1,5])" % eps_a15)
    print("  Open-circuit voltage = %.1f uV" % (eps_a15 * 1000))
    print("  BM theory predicts: 0 (identically)")
    print("  Enhancement: BM=0 -> HEOM=%.4f (qualitative difference)" % eps_a15)
    print("  Detectable by STM thermovoltage at T ~ 10-60 K")
    print("  " + "=" * 50)

    results["experiment"] = {
        "N3_a05": {"eps": eps_a05, "V_oc_uV": eps_a05 * 1000},
        "N3_a15": {"eps": eps_a15, "V_oc_uV": eps_a15 * 1000},
        "N4_a10": {"eps": eps_n4, "V_oc_uV": eps_n4 * 1000},
    }

    # Save
    out_path = DATA_DIR / "fix_round_results.json"
    with open(str(out_path), "w") as f:
        json.dump(results, f, indent=2, default=str)
    print("\nAll results saved to:", out_path)
    print("Done:", time.strftime("%Y-%m-%d %H:%M:%S"))


if __name__ == "__main__":
    main()
