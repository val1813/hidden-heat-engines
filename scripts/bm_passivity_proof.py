"""
bm_passivity_proof.py
=====================
Analytical verification of the Chain Passivity Theorem.

Theorem: For a quantum chain with N levels coupled to N-1 thermal baths
(one bath between consecutive levels i and i+1, at temperature T_i),
the Born-Markov (BM) steady-state density matrix rho_BM is passive,
i.e., its ergotropy vanishes exactly: eps_BM = 0.

Key formula
-----------
The BM steady-state populations are:

    p_i = (1/Z) * prod_{j=1}^{i-1} exp(-DeltaE_j / T_j)

where DeltaE_j = E_{j+1} - E_j  (gap between level j and j+1),
T_j is the temperature of the bath coupling those two levels,
and Z is the normalization sum.

In natural units: hbar = k_B = 1.

Ergotropy
---------
For a diagonal Hamiltonian H = diag(E_1, ..., E_N) and a diagonal
state rho = diag(p_1, ..., p_N), the ergotropy is:

    eps = Tr[rho H] - min over unitaries U of Tr[U rho U^dag H]

The minimum is achieved by sorting eigenvalues of rho in descending order
and pairing them with energy eigenvalues in ascending order:

    eps = sum_i p_i E_i  -  sum_i p_sigma(i) E_i

where sigma is the permutation that sorts p descending.
A state is passive iff eps = 0, which requires that p is already
sorted descending when energies are sorted ascending.

Author: generated for independent reviewer verification
"""

from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Core computation helpers
# ---------------------------------------------------------------------------

def bm_populations(energies: np.ndarray, temperatures: np.ndarray) -> np.ndarray:
    """
    Compute BM steady-state populations for an N-level chain.

    Parameters
    ----------
    energies     : shape (N,), energy levels E_0 < E_1 < ... < E_{N-1}
    temperatures : shape (N-1,), bath temperature T_i between level i and i+1

    Returns
    -------
    p : shape (N,), normalized population vector
    """
    N = len(energies)
    assert len(temperatures) == N - 1, "Need exactly N-1 temperatures for N levels."

    log_p = np.zeros(N)
    for i in range(1, N):
        delta_E = energies[i] - energies[i - 1]   # gap to previous level
        # log p_i = log p_0 + sum_{j=0}^{i-1} (-DeltaE_j / T_j)
        log_p[i] = log_p[i - 1] - delta_E / temperatures[i - 1]

    # Subtract maximum for numerical stability before exponentiation
    log_p -= log_p[0]          # p_0 reference = 1 (unnormalized)
    p = np.exp(log_p)
    p /= p.sum()               # normalize
    return p


def ergotropy(populations: np.ndarray, energies: np.ndarray) -> float:
    """
    Compute ergotropy of a diagonal state rho = diag(populations)
    with diagonal Hamiltonian H = diag(energies).

    eps = Tr[rho H] - (minimum energy achievable by unitary operations)

    The minimum is obtained by sorting rho eigenvalues descending and
    pairing with energy eigenvalues ascending.

    Parameters
    ----------
    populations : shape (N,), p_i >= 0, sum = 1 (eigenvalues of rho)
    energies    : shape (N,), E_i in ascending order (eigenvalues of H)

    Returns
    -------
    eps : ergotropy (float, >= 0)
    """
    # Current energy expectation
    E_now = np.dot(populations, energies)

    # Minimum energy: pair largest p with smallest E
    p_sorted_desc = np.sort(populations)[::-1]   # descending
    E_sorted_asc  = np.sort(energies)             # ascending (already, but be safe)
    E_min = np.dot(p_sorted_desc, E_sorted_asc)

    eps = E_now - E_min
    return float(eps)


def population_ratios(populations: np.ndarray) -> np.ndarray:
    """Compute consecutive ratios p_{i+1} / p_i for i = 0, ..., N-2."""
    return populations[1:] / populations[:-1]


def is_monotone_decreasing(populations: np.ndarray, tol: float = 1e-12) -> bool:
    """Return True iff p_0 >= p_1 >= ... >= p_{N-1} (up to tolerance)."""
    return bool(np.all(np.diff(populations) <= tol))


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------

TEST_CASES = [
    {
        "label" : "N=3, equal gaps, T=[1,5] (cold-hot)",
        "E"     : np.array([0.0, 0.4, 1.0]),
        "T"     : np.array([1.0, 5.0]),
    },
    {
        "label" : "N=3, equal gaps, T=[5,1] (hot-cold)",
        "E"     : np.array([0.0, 0.4, 1.0]),
        "T"     : np.array([5.0, 1.0]),
    },
    {
        "label" : "N=4, unequal gaps, T=[1,3,5] (ascending)",
        "E"     : np.array([0.0, 0.1, 0.5, 1.0]),
        "T"     : np.array([1.0, 3.0, 5.0]),
    },
    {
        "label" : "N=4, unequal gaps, T=[5,1,5] (non-monotone)",
        "E"     : np.array([0.0, 0.1, 0.5, 1.0]),
        "T"     : np.array([5.0, 1.0, 5.0]),
    },
    {
        "label" : "N=4, unequal gaps, T=[3,3,3] (uniform bath)",
        "E"     : np.array([0.0, 0.1, 0.5, 1.0]),
        "T"     : np.array([3.0, 3.0, 3.0]),
    },
    {
        "label" : "N=5, dense spectrum, T=[1,3,5,8] (cold-to-hot)",
        "E"     : np.array([0.0, 0.15, 0.4, 0.7, 1.0]),
        "T"     : np.array([1.0, 3.0, 5.0, 8.0]),
    },
    {
        "label" : "N=5, dense spectrum, T=[8,5,3,1] (hot-to-cold)",
        "E"     : np.array([0.0, 0.15, 0.4, 0.7, 1.0]),
        "T"     : np.array([8.0, 5.0, 3.0, 1.0]),
    },
]

# ---------------------------------------------------------------------------
# Main verification
# ---------------------------------------------------------------------------

def run_verification() -> None:
    sep = "=" * 70

    print(sep)
    print("  Chain Passivity Theorem — Analytical Verification")
    print("  BM steady state is passive (ergotropy = 0) for all test cases")
    print(sep)
    print()
    print("  Units: hbar = k_B = 1")
    print("  Formula: p_i = (1/Z) * prod_{j<i} exp(-DeltaE_j / T_j)")
    print("  Ergotropy eps = Tr[rho H] - min_U Tr[U rho U^dag H]")
    print()

    all_passed = True

    for idx, tc in enumerate(TEST_CASES):
        E     = tc["E"]
        T     = tc["T"]
        label = tc["label"]
        N     = len(E)

        p      = bm_populations(E, T)
        ratios = population_ratios(p)
        mono   = is_monotone_decreasing(p)
        eps    = ergotropy(p, E)

        case_pass = (
            np.all(ratios < 1.0)          # all ratios strictly < 1
            and mono                       # monotone decreasing
            and abs(eps) < 1e-14           # ergotropy numerically zero
        )

        if not case_pass:
            all_passed = False

        status = "PASS" if case_pass else "FAIL"

        print(f"Case {idx + 1}: {label}")
        print(f"  Energies      : {E}")
        print(f"  Temperatures  : {T}")
        print(f"  Populations   : {np.array2string(p, precision=8, suppress_small=True)}")
        print(f"  Ratios p_{{i+1}}/p_i :", end="")
        for r in ratios:
            print(f"  {r:.6f}", end="")
        print()
        print(f"  All ratios < 1 : {bool(np.all(ratios < 1.0))}")
        print(f"  Monotone dec.  : {mono}")
        print(f"  Ergotropy eps  : {eps:.2e}  (machine zero = {np.finfo(float).eps:.2e})")
        print(f"  Result         : [{status}]")
        print()

    print(sep)
    n = len(TEST_CASES)
    if all_passed:
        print(f"  All {n} test cases verified: BM steady state is passive. QED.")
    else:
        print(f"  WARNING: some test cases FAILED — review output above.")
    print(sep)


if __name__ == "__main__":
    run_verification()
