# Hidden Heat Engines — Reproducibility Package

Computation scripts and raw data for "Chain-Topology Quantum Heat Engines Activated by Strong Coupling."

## Requirements

```
pip install qutip>=5.2.0 numpy scipy matplotlib
```

Tested on: QuTiP 5.2.3, Python 3.11, 20-core Xeon Platinum 8368Q (64 GB RAM).

## Directory Structure

```
repo/
├── scripts/
│   ├── chain_scaling_study.py   # Phase 1-3: N=6 baseline, scaling, experiment
│   ├── fix_round.py             # Convergence (NC=5) + fair scaling law
│   └── deep_analysis.py         # 4 deep-dive experiments (decomposition, optimal gap, ADO, gradient)
├── data/
│   ├── phase1/
│   │   └── phase1_n6_results.json     # N=6 at NC=3,4; alpha & Gamma scans
│   ├── phase2/
│   │   └── phase2_scaling.json        # eps vs N, alpha threshold, gradient dep.
│   ├── phase3/
│   │   └── phase3_experiment.json     # Dutta 2017 mapping
│   ├── deep_analysis/
│   │   └── all_results.json           # Exp 1-4 results
│   └── fix_round_results.json         # NC=5 convergence + uniform scaling N^-3.84
├── logs/
│   ├── output.log                     # Phase 1-3 console output
│   ├── fix_output.log                 # Fix round console output
│   └── deep_output.log                # Deep analysis console output
└── README.md
```

## Reproducing Results

All scripts are standalone and self-contained:

```bash
# Phase 1-3: N=6 baseline + scaling + experiment (~50 min)
python scripts/chain_scaling_study.py

# Convergence verification NC=5 + fair scaling (~2.5 hours, NC=5 is O(N^5) in hierarchy size)
python scripts/fix_round.py

# Deep analysis: 4 experiments (~2 hours)
python scripts/deep_analysis.py
```

## Key Results

### 1. N=6 Converged Ergotropy

| NC | ε_HEOM | NC→NC+1 change |
|----|--------|----------------|
| 3  | 0.1121 | —              |
| 4  | 0.1067 | 4.86%          |
| 5  | 0.1065 | 0.19% ✓        |

Best estimate: **ε(N=6) = 0.1065 ± 0.0002**

### 2. Scaling Law (Uniform Spacing)

For E_k = k/(N-1), T linear from 1 to 10:

| N | ε_HEOM |
|---|--------|
| 3 | 0.100  |
| 4 | 0.038  |
| 5 | 0.018  |
| 6 | 0.008  |
| 7 | 0.004  |

**Fit: ε ≈ 7.44 × N^(-3.84), RMS = 0.0045**

### 3. Scaling Decomposition

| Effect | Exponent | Fraction |
|--------|----------|----------|
| Bath-number dilution (fixed gap=0.2) | N^(-1.46) | 38% |
| Gap shrinking (fixed BW=1) | N^(-2.38) | 62% |
| **Total** | **N^(-3.84)** | **100%** |

### 4. Optimal First Gap

Interior maximum at g₁ ≈ 0.02 (ε = 0.105), 27% above g₁ = 0.10 (ε = 0.083).

### 5. Temperature Gradient Optimum

| α | Γ | Optimal ΔT | ΔT*/(αΓ) |
|---|---|-----------|-----------|
| 1.5 | 3 | 2.0 | 0.44 |
| 1.5 | 5 | 3.0 | 0.40 |
| 1.0 | 3 | 5.0 | 1.67 |

Strong coupling (αΓ ≥ 4.5): ratio ≈ 0.4 is approximately universal.

## Physical Parameters

| Parameter | Value | Note |
|-----------|-------|------|
| Spectral density | Drude-Lorentz | J(ω) = 2λΓω/(ω²+Γ²) |
| Coupling | λᵢ = α · ΔEᵢ | Reorganization energy |
| HEOM hierarchy | Nk=2, NC=3 | NC=4,5 for verification |
| Initial state | I/d | Maximally mixed |
| Propagation | tmax > 30/(α·Γ) | Adaptive |
| Convergence | SS variation < 0.5% | Over final 20% of propagation |
| Units | ħ = kB = 1 | Energies dimensionless |
