"""
deep_analysis.py — Hidden Heat Engines: 4 Independent Experiments

Experiment 1: Gap/Bath contribution decomposition
  A) Fixed gap=0.2, vary N=3..8 (total bandwidth grows with N)
  B) Fixed N=4, vary gap=0.05..0.5 (uniform spacing, bandwidth=gap*3)
  → Disentangle "gap shrinking" from "more baths" in N^-3.84

Experiment 2: Optimal spacing scan
  N=4, total bandwidth=1, sweep first gap from 0.01 to 0.5
  Remaining gaps distributed equally among E2,E3
  → Find optimal first gap and check for extremum

Experiment 3: ADO spatial structure
  Extract ADO magnitudes from HEOM hierarchy at steady state
  Analyze how correlation decays along chain
  → Correlation length vs alpha

Experiment 4: Optimal gradient non-dimensionalization
  Sweep DeltaT for multiple (N, alpha, Gamma) combinations
  → Check if optimal DeltaT/(alpha*Gamma) = const

All experiments use NC=3, Nk=2 (validated sufficient for alpha<=1.5, Gamma<=5)
"""

import time, json, sys
import numpy as np
import qutip
from qutip.solver.heom import DrudeLorentzPadeBath, HEOMSolver
from pathlib import Path

DATA_DIR = Path("/home/linux/heat_engines/data/deep_analysis")
DATA_DIR.mkdir(parents=True, exist_ok=True)


def proj(d, i, j):
    op = np.zeros((d, d), dtype=complex)
    op[i, j] = 1.0
    return qutip.Qobj(op)


def compute_chain(energies, temps, gamma, alpha, nk=2, nc=3, tmax=80.0,
                  return_ado=False):
    """Core HEOM solver. If return_ado=True, returns (eps, ado_data)."""
    d = len(energies)
    h_s = sum(energies[k] * proj(d, k, k) for k in range(d))
    a_ops = [proj(d, k, k+1) + proj(d, k+1, k) for k in range(d-1)]
    gaps = [energies[k+1] - energies[k] for k in range(d-1)]
    e_h = np.sort(energies)
    rho0 = qutip.Qobj(np.eye(d) / d)
    tmax = max(tmax, 30.0/(alpha*gamma) if alpha*gamma > 0 else 80.0)

    baths = []
    for i in range(d-1):
        lam = alpha * gaps[i]
        baths.append(DrudeLorentzPadeBath(
            a_ops[i], lam=lam, gamma=gamma, T=temps[i], Nk=nk, tag="B%d" % i))

    tlist = np.linspace(0, tmax, int(tmax*4))
    solver = HEOMSolver(h_s, baths, max_depth=nc,
        options={"nsteps": 500000, "max_step": 0.05,
                 "store_states": True, "progress_bar": False})

    t0 = time.time()
    result = solver.run(rho0, tlist)
    elapsed = time.time() - t0

    rho_f = result.states[-1]
    evals_rho = np.sort(np.real(rho_f.eigenenergies()))[::-1]
    e_rho = np.real((rho_f * h_s).tr())
    e_passive = float(np.dot(evals_rho, e_h))
    eps = max(0.0, e_rho - e_passive)

    if return_ado:
        # Extract ADO norms from the solver's hierarchy
        # The full state vector contains all ADOs
        ado_data = None
        try:
            # Access the full hierarchy state
            ado_state = result.ado_states[-1] if hasattr(result, 'ado_states') else None
            if ado_state is not None:
                ado_data = {}
                for label, ado in ado_state.items():
                    ado_data[str(label)] = float(np.linalg.norm(ado.full()))
        except Exception as e:
            ado_data = {"error": str(e)}
        return eps, elapsed, ado_data
    return eps, elapsed


# ==================================================================
# EXPERIMENT 1: Gap/Bath Contribution Decomposition
# ==================================================================

def experiment1():
    print("=" * 70)
    print("  EXPERIMENT 1: Gap/Bath Contribution Decomposition")
    print("=" * 70)
    sys.stdout.flush()

    alpha = 1.5
    gamma = 3.0
    results = {}

    # --- 1A: Fixed gap, vary N ---
    # gap = 0.2 fixed, so E_k = k*0.2 for k=0..N-1
    # Total bandwidth = (N-1)*0.2, grows with N
    # Temperature: linear T=1 to T=10 across N-1 baths
    print("\n  [1A] Fixed gap=0.2, vary N (bandwidth grows)")
    print("  " + "-" * 50)
    sys.stdout.flush()

    gap_fixed = 0.2
    data_1a = {}
    for N in [3, 4, 5, 6, 7, 8]:
        energies = [k * gap_fixed for k in range(N)]
        temps = [1.0 + i * (9.0 / (N-2)) for i in range(N-1)]
        print("    N=%d: E=[0..%.1f], T=[1..10], %d baths" % (N, energies[-1], N-1), flush=True)
        try:
            eps, elapsed = compute_chain(energies, temps, gamma, alpha, nk=2, nc=3)
            data_1a[N] = {"eps": eps, "bandwidth": energies[-1], "time_s": elapsed}
            print("      eps=%.6f (%.1fs)" % (eps, elapsed))
        except Exception as e:
            data_1a[N] = {"eps": None, "error": str(e)}
            print("      FAILED: %s" % str(e))
        sys.stdout.flush()

    # --- 1B: Fixed N=4, vary gap (uniform spacing) ---
    # E_k = k*gap, bandwidth = 3*gap
    # Temperature: fixed [1, 5, 10]
    print("\n  [1B] Fixed N=4, vary gap (bandwidth changes)")
    print("  " + "-" * 50)
    sys.stdout.flush()

    gaps_scan = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.0]
    temps_fixed = [1.0, 5.0, 10.0]
    data_1b = {}
    for gap in gaps_scan:
        energies = [k * gap for k in range(4)]
        print("    gap=%.2f: E=%s" % (gap, ["%.2f" % e for e in energies]), flush=True)
        eps, elapsed = compute_chain(energies, temps_fixed, gamma, alpha, nk=2, nc=3)
        data_1b[gap] = {"eps": eps, "bandwidth": 3*gap, "time_s": elapsed}
        print("      eps=%.6f (%.1fs)" % (eps, elapsed))
        sys.stdout.flush()

    # --- 1C: Fixed bandwidth=1, fixed N=4, vary number-of-uniform-gaps ---
    # This isolates the "more baths" effect at constant bandwidth
    # Actually we need different N. Fixed bandwidth=1, vary N.
    # E_k = k/(N-1), same as fair scaling but now we KNOW it's bandwidth=1 always.
    # Compare with 1A where bandwidth grows.
    print("\n  [1C] Fixed bandwidth=1, vary N (from fair scaling, for comparison)")
    print("  " + "-" * 50)
    data_1c = {}  # This is the fair scaling data, repeated for completeness
    for N in [3, 4, 5, 6, 7]:
        energies = [k / (N-1) for k in range(N)]
        temps = [1.0 + i * (9.0 / (N-2)) for i in range(N-1)]
        print("    N=%d: gap=%.4f, E=[0..1]" % (N, 1.0/(N-1)), flush=True)
        eps, elapsed = compute_chain(energies, temps, gamma, alpha, nk=2, nc=3)
        data_1c[N] = {"eps": eps, "gap": 1.0/(N-1), "time_s": elapsed}
        print("      eps=%.6f (%.1fs)" % (eps, elapsed))
        sys.stdout.flush()

    # Analysis
    print("\n  ANALYSIS:")
    print("  " + "-" * 50)

    # 1A: fixed gap, growing bandwidth
    if all(data_1a[n].get("eps") is not None for n in [3,4,5,6,7]):
        ns_a = np.array([3,4,5,6,7], dtype=float)
        eps_a = np.array([data_1a[n]["eps"] for n in [3,4,5,6,7]])
        # Fit power law
        log_fit = np.polyfit(np.log(ns_a), np.log(eps_a + 1e-15), 1)
        print("  1A (fixed gap, growing BW): eps ~ N^%.3f" % log_fit[0])
        # If this is ~0 or positive, "more baths help"
        # If negative but less than -3.84, gap shrinking contributes more

    # 1C: fixed bandwidth, shrinking gap
    ns_c = np.array([3,4,5,6,7], dtype=float)
    eps_c = np.array([data_1c[n]["eps"] for n in [3,4,5,6,7]])
    log_fit_c = np.polyfit(np.log(ns_c), np.log(eps_c + 1e-15), 1)
    print("  1C (fixed BW=1, shrinking gap): eps ~ N^%.3f" % log_fit_c[0])

    # The decomposition:
    # Fair scaling = fixed BW (1C): eps ~ N^beta_c
    # beta_c contains BOTH gap-shrinking AND bath-number effects
    # 1A (fixed gap): eps ~ N^beta_a, contains ONLY bath-number effect
    # Therefore: gap contribution exponent ~ beta_c - beta_a
    if all(data_1a[n].get("eps") is not None for n in [3,4,5,6,7]):
        print("\n  DECOMPOSITION:")
        print("    Total scaling (fixed BW): N^%.3f" % log_fit_c[0])
        print("    Bath-number-only (fixed gap): N^%.3f" % log_fit[0])
        print("    Gap-shrinking contribution: N^%.3f" % (log_fit_c[0] - log_fit[0]))

    results["exp1"] = {
        "fixed_gap": {str(k): v for k, v in data_1a.items()},
        "fixed_N_vary_gap": {str(k): v for k, v in data_1b.items()},
        "fixed_bandwidth": {str(k): v for k, v in data_1c.items()},
    }
    sys.stdout.flush()
    return results


# ==================================================================
# EXPERIMENT 2: Optimal Spacing Scan
# ==================================================================

def experiment2():
    print("\n\n" + "=" * 70)
    print("  EXPERIMENT 2: Optimal Spacing (N=4, bandwidth=1)")
    print("=" * 70)
    print("  E = [0, g1, g1+g2, 1.0], sweep g1 from 0.01 to 0.5")
    print("  Remaining gap split: g2 = g3 = (1-g1)/2")
    print("  T=[1,3,5], alpha=1.5, Gamma=3")
    sys.stdout.flush()

    alpha = 1.5
    gamma = 3.0
    temps = [1.0, 3.0, 5.0]

    # Sweep first gap
    g1_values = np.concatenate([
        np.arange(0.01, 0.05, 0.01),   # fine near zero
        np.arange(0.05, 0.15, 0.02),   # medium
        np.arange(0.15, 0.52, 0.05),   # coarser
    ])

    results = {}
    print("\n  %6s  %30s  %10s" % ("g1", "E levels", "eps"))
    print("  " + "-" * 55)
    sys.stdout.flush()

    for g1 in g1_values:
        g_rest = (1.0 - g1) / 2.0
        energies = [0.0, g1, g1 + g_rest, 1.0]
        eps, elapsed = compute_chain(energies, temps, gamma, alpha, nk=2, nc=3)
        results[float(g1)] = {"eps": eps, "energies": energies, "time_s": elapsed}
        print("  %6.3f  %30s  %10.6f" % (g1, ["%.3f" % e for e in energies], eps))
        sys.stdout.flush()

    # Find optimum
    g1_arr = np.array(sorted(results.keys()))
    eps_arr = np.array([results[g]["eps"] for g in g1_arr])
    idx_max = np.argmax(eps_arr)
    g1_opt = g1_arr[idx_max]
    eps_max = eps_arr[idx_max]

    print("\n  OPTIMAL: g1=%.3f, eps=%.6f" % (g1_opt, eps_max))
    print("  Monotone decreasing?" if idx_max == 0 else
          "  Has interior maximum at g1=%.3f" % g1_opt)
    sys.stdout.flush()

    return {"exp2": {"g1_scan": {str(k): v for k, v in results.items()},
                     "optimal_g1": g1_opt, "optimal_eps": eps_max}}


# ==================================================================
# EXPERIMENT 3: ADO Spatial Structure
# ==================================================================

def experiment3():
    print("\n\n" + "=" * 70)
    print("  EXPERIMENT 3: ADO Spatial Structure / Correlation Length")
    print("=" * 70)
    print("  Use HEOM hierarchy to extract bath-system correlation strength")
    print("  Method: For each bath i, sum ADO norms with excitation on bath i")
    sys.stdout.flush()

    # We'll run N=6 with store_ados and analyze the hierarchy
    # QuTiP 5.x: access via result.ado_states or solver internals
    alpha_values = [0.5, 1.0, 1.5]
    gamma = 3.0
    energies = [0.0, 0.1, 0.5, 1.0, 1.5, 2.0]
    temps = [1.0, 3.0, 5.0, 8.0, 10.0]

    results = {}

    for alpha in alpha_values:
        print("\n  alpha=%.1f:" % alpha, flush=True)
        d = len(energies)
        h_s = sum(energies[k] * proj(d, k, k) for k in range(d))
        a_ops = [proj(d, k, k+1) + proj(d, k+1, k) for k in range(d-1)]
        gaps = [energies[k+1] - energies[k] for k in range(d-1)]
        rho0 = qutip.Qobj(np.eye(d) / d)
        tmax = max(80.0, 30.0/(alpha*gamma))

        baths = []
        for i in range(d-1):
            lam = alpha * gaps[i]
            baths.append(DrudeLorentzPadeBath(
                a_ops[i], lam=lam, gamma=gamma, T=temps[i], Nk=2, tag="B%d" % i))

        tlist = np.linspace(0, tmax, int(tmax*4))

        # Use store_ados option if available
        try:
            solver = HEOMSolver(h_s, baths, max_depth=3,
                options={"nsteps": 500000, "max_step": 0.05,
                         "store_states": True, "progress_bar": False,
                         "store_ados": True})
            result = solver.run(rho0, tlist)

            # Try to access ADO states
            if hasattr(result, 'ado_states') and result.ado_states is not None:
                ado_final = result.ado_states[-1]
                # Analyze: group ADOs by which bath has excitation
                bath_correlation = {}
                for label in ado_final.labels:
                    ado_rho = ado_final.extract(label)
                    norm = np.linalg.norm(ado_rho.full())
                    # label is a tuple: (n_bath0_pole0, n_bath0_pole1, n_bath1_pole0, ...)
                    # Each bath has Nk=2 poles
                    # Sum norms by dominant bath
                    total_exc = sum(label)
                    if total_exc == 0:
                        continue  # skip rho_0
                    # Find which bath(s) are excited
                    nk = 2
                    for b in range(d-1):
                        bath_exc = sum(label[b*nk:(b+1)*nk])
                        if bath_exc > 0:
                            if b not in bath_correlation:
                                bath_correlation[b] = 0.0
                            bath_correlation[b] += norm

                print("    Bath correlation strengths:", flush=True)
                for b in sorted(bath_correlation.keys()):
                    print("      Bath %d (sites %d-%d): %.6f" % (b, b, b+1, bath_correlation[b]))
                results[alpha] = {"bath_correlations": bath_correlation}
            else:
                # Fallback: use reduced density matrices between sites
                print("    ADO access not available, using site-resolved coherences")
                rho_f = result.states[-1]
                rho_full = rho_f.full()
                coherences = {}
                for i in range(d):
                    for j in range(i+1, d):
                        coherences["%d-%d" % (i,j)] = float(abs(rho_full[i,j]))
                print("    Off-diagonal coherences |rho_ij|:")
                for key, val in sorted(coherences.items()):
                    print("      %s: %.6f" % (key, val))
                results[alpha] = {"coherences": coherences}

        except Exception as e:
            print("    Error: %s" % str(e))
            # Fallback: just compute rho and look at coherences
            solver = HEOMSolver(h_s, baths, max_depth=3,
                options={"nsteps": 500000, "max_step": 0.05,
                         "store_states": True, "progress_bar": False})
            result = solver.run(rho0, tlist)
            rho_f = result.states[-1]
            rho_full = rho_f.full()
            coherences = {}
            for i in range(d):
                for j in range(i+1, d):
                    coherences["%d-%d" % (i,j)] = float(abs(rho_full[i,j]))
            print("    Fallback: Off-diagonal coherences |rho_ij|:")
            for key, val in sorted(coherences.items()):
                if val > 1e-6:
                    print("      %s: %.6f" % (key, val))
            results[alpha] = {"coherences": coherences, "fallback": True}
        sys.stdout.flush()

    return {"exp3": {str(k): v for k, v in results.items()}}


# ==================================================================
# EXPERIMENT 4: Optimal Gradient Non-dimensionalization
# ==================================================================

def experiment4():
    print("\n\n" + "=" * 70)
    print("  EXPERIMENT 4: Optimal Temperature Gradient")
    print("=" * 70)
    print("  For each (N, alpha, Gamma), sweep DeltaT and find optimum")
    print("  Check if optimal DeltaT / (alpha * Gamma) = const")
    sys.stdout.flush()

    configs = [
        # (N, energies, alpha, gamma)
        (4, [0.0, 0.1, 0.5, 1.0], 1.5, 3.0),
        (4, [0.0, 0.1, 0.5, 1.0], 1.0, 3.0),
        (4, [0.0, 0.1, 0.5, 1.0], 1.5, 5.0),
        (4, [0.0, 0.1, 0.5, 1.0], 0.5, 3.0),
        (5, [0.0, 0.15, 0.4, 0.7, 1.0], 1.5, 3.0),
        (5, [0.0, 0.15, 0.4, 0.7, 1.0], 1.0, 3.0),
        (6, [0.0, 0.1, 0.5, 1.0, 1.5, 2.0], 1.5, 3.0),
        (6, [0.0, 0.1, 0.5, 1.0, 1.5, 2.0], 1.0, 3.0),
    ]

    # DeltaT values to scan: T goes from 1 to 1+DeltaT linearly
    delta_T_values = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 18.0, 25.0]

    results = {}

    for N, energies, alpha, gamma in configs:
        key = "N%d_a%.1f_g%.1f" % (N, alpha, gamma)
        print("\n  %s:" % key, flush=True)
        scan_data = {}

        for dT in delta_T_values:
            # Linear temperature gradient: T_i = 1 + i*dT/(N-2) for i=0..N-2
            temps = [1.0 + i * dT / (N - 2) for i in range(N - 1)]
            eps, elapsed = compute_chain(energies, temps, gamma, alpha, nk=2, nc=3)
            scan_data[dT] = eps
            print("    DeltaT=%5.1f: T=[%.1f..%.1f], eps=%.6f" % (dT, temps[0], temps[-1], eps))
            sys.stdout.flush()

        # Find optimum
        dT_arr = np.array(sorted(scan_data.keys()))
        eps_arr = np.array([scan_data[dt] for dt in dT_arr])
        idx_max = np.argmax(eps_arr)
        dT_opt = dT_arr[idx_max]
        eps_max = eps_arr[idx_max]

        ratio = dT_opt / (alpha * gamma)
        results[key] = {
            "scan": {str(k): v for k, v in scan_data.items()},
            "optimal_DeltaT": float(dT_opt),
            "optimal_eps": float(eps_max),
            "alpha_gamma": alpha * gamma,
            "ratio_DeltaT_over_alphaGamma": float(ratio),
        }
        print("    OPTIMAL: DeltaT=%.1f, eps=%.6f, DeltaT/(alpha*Gamma)=%.3f" % (dT_opt, eps_max, ratio))
        sys.stdout.flush()

    # Summary: check if ratio is constant
    print("\n  " + "=" * 50)
    print("  RATIO SUMMARY: DeltaT_opt / (alpha * Gamma)")
    print("  " + "=" * 50)
    ratios = []
    for key, data in results.items():
        r = data["ratio_DeltaT_over_alphaGamma"]
        ratios.append(r)
        print("    %s: DeltaT*=%.1f, alpha*Gamma=%.1f, ratio=%.3f" %
              (key, data["optimal_DeltaT"], data["alpha_gamma"], r))

    ratios = np.array(ratios)
    print("\n    Mean ratio: %.3f +/- %.3f" % (np.mean(ratios), np.std(ratios)))
    print("    CV (std/mean): %.1f%%" % (np.std(ratios)/np.mean(ratios)*100 if np.mean(ratios) > 0 else 0))
    if np.std(ratios) / np.mean(ratios) < 0.3:
        print("    CONCLUSION: Ratio is approximately constant! Universal scaling.")
    else:
        print("    CONCLUSION: Ratio varies significantly. No simple universal scaling.")
    sys.stdout.flush()

    return {"exp4": results}


# ==================================================================
# MAIN
# ==================================================================

if __name__ == "__main__":
    print("Hidden Heat Engines: Deep Analysis (4 Experiments)")
    print("QuTiP version:", qutip.__version__)
    print("Start:", time.strftime("%Y-%m-%d %H:%M:%S"))
    print()
    sys.stdout.flush()

    t_total = time.time()

    all_results = {}

    # Run experiments in order of priority
    r1 = experiment1()
    all_results.update(r1)

    r2 = experiment2()
    all_results.update(r2)

    r3 = experiment3()
    all_results.update(r3)

    r4 = experiment4()
    all_results.update(r4)

    # Save everything
    out_path = DATA_DIR / "all_results.json"
    with open(str(out_path), "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    total = time.time() - t_total
    print("\n" + "=" * 70)
    print("  ALL EXPERIMENTS COMPLETE")
    print("  Total time: %.1f minutes" % (total / 60))
    print("  Results: %s" % out_path)
    print("=" * 70)
