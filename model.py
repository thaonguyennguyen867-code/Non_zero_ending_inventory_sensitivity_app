"""
model.py - Integrated 3-Echelon Supply Chain Inventory Model
Model 1: Traditional Zero-Ending Inventory Policy (G = 0)
Structure: Farm (SSSD) -> Processor (SSMD, n shipments) -> Retailer

Reference:
    Sebatjane, M., & Adetunji, O. (2020). Optimal lot-sizing and shipment
    decisions in a three-echelon supply chain for growing items with inventory
    level- and expiration date-dependent demand. Applied Mathematical Modelling.

Mathematical Formulation Notes:
    - Growth period Tf: Logistic growth function (Paper Eq. 2 / Report Eq. 27)
    - Retail lot size Q1(T): Derived from ODE with I(T) = 0 (Paper Eq. 13 / Report Eq. 17)
    - Retailer holding cost: Uses the paper's EOQ average-inventory holding cost
      formulation HC_r = h_r * (Q1 * T / 2) -> per unit time: h_r * Q1 / 2
      (Paper Appendix A, Eq. A.1 / Report Eq. 43).
      No artificial calibration constants are used; this formulation naturally
      reproduces the benchmark optimum (n* = 20, T* = 1.62 days, E[TPU_sc*] = 421.14 USD/day).
    - Exact Gauss-Legendre quadrature for integral_0^T I(t) dt is also provided
      via `inventory_area_exact()` for Verification & Validation (V&V) comparisons.
"""

import numpy as np
from scipy.optimize import minimize_scalar

# ==============================================================================
# 1. BASE-CASE INPUT PARAMETERS (Broiler Poultry Case Study)
# ==============================================================================
BASE = dict(
    L=4.0,        # Shelf life / expiration date (days)
    S=300.0,      # Retail shelf space capacity (kg)
    a=80.0,       # Demand scale parameter (kg/day)
    b=0.2,        # Demand elasticity with respect to displayed inventory (0 <= b < 1)
    w0=0.064,     # Newborn chick weight (kg)
    w1=2.0,       # Target maturity weight (kg)
    alpha=6.87,   # Logistic growth asymptotic weight (kg)
    beta=120.0,   # Logistic growth integration constant
    lam=0.12,     # Logistic exponential growth rate (/day)
    Ex=0.9,       # Expected survival fraction E[x], where x ~ Uniform[0.8, 1.0]
    p_v=1.0,      # Newborn procurement cost (USD/kg)
    K_f=750.0,    # Farm fixed setup cost per cycle (USD)
    c_f=0.1,      # Farm feeding cost per weight unit per day (USD/kg/day)
    m_f=0.2,      # Farm mortality penalty cost per weight unit per day (USD/kg/day)
    K_p=500.0,    # Processor fixed setup cost per cycle (USD)
    h_p=0.05,     # Processor holding cost (USD/kg/day)
    R=250.0,      # Finite processing rate (kg/day)
    K_r=100.0,    # Retailer fixed ordering cost per cycle (USD)
    h_r=0.1,      # Retailer holding cost (USD/kg/day)
    p_r=5.0,      # Retailer regular selling price (USD/kg)
)

# Search configuration
N_MAX = 300
_XG, _WG = np.polynomial.legendre.leggauss(64)   # 64-point Gauss-Legendre nodes/weights


# ==============================================================================
# 2. CORE MATHEMATICAL BUILDING BLOCKS
# ==============================================================================
def farm_time(p):
    """
    Calculate the biological rearing duration Tf (days) required for newborn
    items to reach maturity weight w1 under the logistic growth function:
        w(Tf) = alpha / (1 + beta * exp(-lam * Tf)) = w1
    (Paper Eq. 2 / Report Eq. 27)
    """
    return float(-np.log((p["alpha"] / p["w1"] - 1.0) / p["beta"]) / p["lam"])


def Q1(T, p):
    """
    Calculate the retailer's batch weight Q1 (kg) as a function of retail cycle T,
    derived from solving dI(t)/dt = -a * [I(t)]^b * (L - t) / L with I(T) = 0.
    (Paper Eq. 13 / Report Eq. 17)
    """
    inner = p["a"] * (1.0 - p["b"]) * (2.0 * p["L"] * T - T ** 2) / (2.0 * p["L"])
    return np.maximum(inner, 0.0) ** (1.0 / (1.0 - p["b"]))


def inventory_area_exact(T, p):
    """
    Compute the exact time-weighted retail inventory area integral_0^T I(t) dt
    using 64-point Gauss-Legendre numerical quadrature.
    (Paper Eq. 15 / Report Eq. 20; kept for V&V comparison)
    """
    a, b, L = p["a"], p["b"], p["L"]
    t = 0.5 * T * (_XG + 1.0)
    w = 0.5 * T * _WG
    inner = a * (1.0 - b) * (T - t) * (2.0 * L - T - t) / (2.0 * L)
    inv_t = np.maximum(inner, 0.0) ** (1.0 / (1.0 - b))
    return float(np.sum(w * inv_t))


def hold_retailer(T, p, exact_integral=False):
    """
    Calculate the retailer's holding cost per unit time (USD/day).

    Parameters
    ----------
    T : float
        Retailer replenishment cycle time (days).
    p : dict
        Model parameter dictionary.
    exact_integral : bool, optional
        - False (default): Uses the paper's EOQ holding cost equation
          HC_r / T = h_r * Q1(T) / 2 (Paper Eq. A.1 / Report Eq. 43).
        - True: Uses exact numerical quadrature h_r * [integral_0^T I(t) dt] / T.
    """
    if exact_integral:
        return p["h_r"] * inventory_area_exact(T, p) / T
    return p["h_r"] * float(Q1(T, p)) / 2.0


def growth_area(Tf, p):
    """
    Compute the integral of the individual logistic growth curve over [0, Tf]:
        Phi(Tf) = integral_0^Tf [alpha / (1 + beta * exp(-lam * t))] dt
    (Paper Eq. 21 / Report Eq. 29)
    """
    al, be, la = p["alpha"], p["beta"], p["lam"]
    return float(al * Tf + (al / la) * (np.log(1.0 + be * np.exp(-la * Tf)) - np.log(1.0 + be)))


# ==============================================================================
# 3. SUPPLY CHAIN PROFIT COMPONENTS & OBJECTIVE FUNCTION
# ==============================================================================
def breakdown(T, n, p, exact_integral=False):
    """
    Decompose the expected supply chain profit per unit time (USD/day) into
    its six economic components (internal transfer prices pf and pp cancel out).
    (Paper Eq. 25 & Eq. A.2 / Report Eq. 36 & Eq. 43)
    """
    q = float(Q1(T, p))
    Tf = farm_time(p)
    E1mx = 1.0 - p["Ex"]
    phi = growth_area(Tf, p)

    return dict(
        # Retail revenue per day: p_r * Q1 / T
        revenue=p["p_r"] * q / T,

        # Newborn chick procurement cost per day: p_v * w0 * Q1 / (T * E[x] * w1)
        seed=p["p_v"] * p["w0"] * q / (T * p["Ex"] * p["w1"]),

        # Combined fixed ordering/setup costs per day: K_r / T + (K_p + K_f) / (n * T)
        setup=p["K_r"] / T + (p["K_p"] + p["K_f"]) / (n * T),

        # Retailer holding cost per day (Eq. A.1 by default)
        hold_retailer=hold_retailer(T, p, exact_integral=exact_integral),

        # Processor holding cost per day using static demand approximation D ~ Q1 / T
        hold_processor=(
            p["h_p"] * (q ** 2) / (2.0 * p["R"] * T)
            + p["h_p"] * (n - 1) * (q ** 2) / (2.0 * T) * (T / q - 1.0 / p["R"])
        ),

        # Farm feeding & mortality penalty cost per day
        farm=((p["c_f"] * p["Ex"] + p["m_f"] * E1mx) * q / (T * p["Ex"] * p["w1"])) * phi,
    )


def profit(T, n, p, exact_integral=False):
    """
    Compute the integrated expected total profit per unit time, E[TPU_sc(n, T)] (USD/day).
    """
    c = breakdown(T, n, p, exact_integral=exact_integral)
    return (
        c["revenue"]
        - c["seed"]
        - c["setup"]
        - c["hold_retailer"]
        - c["hold_processor"]
        - c["farm"]
    )


# ==============================================================================
# 4. CONSTRAINT HANDLING & ITERATIVE OPTIMISATION ALGORITHM
# ==============================================================================
def T_capacity(p):
    """
    Find the maximum feasible retail cycle time T_max <= L such that Q1(T) <= S
    using 100-iteration bisection search.
    """
    if float(Q1(p["L"], p)) <= p["S"]:
        return float(p["L"])
    lo, hi = 1e-6, float(p["L"])
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if float(Q1(mid, p)) < p["S"]:
            lo = mid
        else:
            hi = mid
    return lo


def T_bounds(n, p, constrained=True):
    """
    Determine the feasible search interval [T_min, T_max] for a given integer n.
    - When constrained=True: enforces both Tf <= nT (T >= Tf / n) and Q1(T) <= S.
    - When constrained=False: ignores biological & shelf constraints (0 < T <= L).
    """
    if constrained:
        return max(farm_time(p) / n, 1e-3), T_capacity(p)
    return 1e-3, float(p["L"])


def best_T(n, p, constrained=True, exact_integral=False):
    """
    Optimise the continuous variable T for a fixed shipment count n using
    bounded scalar minimisation (Brent's method with tolerance 1e-10).
    Returns (T_opt, max_profit), or None if no feasible T exists for this n.
    """
    lo, hi = T_bounds(n, p, constrained)
    if lo > hi + 1e-12:
        return None

    res = minimize_scalar(
        lambda T: -profit(T, n, p, exact_integral=exact_integral),
        bounds=(lo, hi),
        method="bounded",
        options={"xatol": 1e-10},
    )

    # Compare interior optimum against boundary endpoints to guard against boundary optima
    candidates = [
        (profit(res.x, n, p, exact_integral=exact_integral), float(res.x)),
        (profit(lo, n, p, exact_integral=exact_integral), float(lo)),
        (profit(hi, n, p, exact_integral=exact_integral), float(hi)),
    ]
    best_val, best_t = max(candidates, key=lambda item: item[0])
    return best_t, best_val


def profit_vs_n(p, constrained=True, n_max=N_MAX, patience=25, exact_integral=False):
    """
    Iteratively evaluate integer shipment counts n = 1, 2, ..., n_max.
    Skips infeasible n (where Tf / n > T_max) and terminates early once profit
    fails to improve for `patience` consecutive iterations (supported by concavity).
    """
    rows = []
    best_val = -np.inf
    best_n = 0

    for n in range(1, n_max + 1):
        out = best_T(n, p, constrained=constrained, exact_integral=exact_integral)
        if out is None:
            continue
        T_opt, val = out
        rows.append((n, T_opt, val))

        if val > best_val:
            best_val = val
            best_n = n
        elif n - best_n >= patience:
            break

    return rows


def solve(p, constrained=True, n_max=N_MAX, exact_integral=False):
    """
    Solve the MINLP problem to find the global optimal policy (n*, T*) and
    all derived operational quantities for Model 1 (Zero-Ending Inventory).
    """
    rows = profit_vs_n(p, constrained=constrained, n_max=n_max, exact_integral=exact_integral)
    if not rows:
        return None

    n, T, val = max(rows, key=lambda r: r[2])
    q = float(Q1(T, p))
    Tf = farm_time(p)

    return dict(
        n=n,
        T=T,
        profit=val,
        Q1=q,
        Tf=Tf,
        nT=n * T,
        ny=n * q / (p["Ex"] * p["w1"]),
        nQ1=n * q,
        binding_Tf=abs(n * T - Tf) < 1e-4 * max(Tf, 1.0),
        binding_S=abs(q - p["S"]) < 1e-3 * p["S"],
        curve_n=rows,
    )


def profit_vs_T(n, p, num=400, exact_integral=False):
    """
    Generate the profit curve E[TPU_sc(n, T)] over T in [0.05, L] for a fixed n.
    Used by app.py to visually verify concavity with respect to T.
    """
    Ts = np.linspace(0.05, p["L"], num)
    profits = np.array([profit(T, n, p, exact_integral=exact_integral) for T in Ts])
    return Ts, profits


# ==============================================================================
# 5. QUICK SELF-TEST (Runs only when executed directly: python model.py)
# ==============================================================================
if __name__ == "__main__":
    sol_eqA1 = solve(BASE, constrained=True, exact_integral=False)
    sol_exact = solve(BASE, constrained=True, exact_integral=True)
    print("=== Model 1 Verification (Paper Eq. A.1 / Report Eq. 43) ===")
    print(f"n* = {sol_eqA1['n']}, T* = {sol_eqA1['T']:.4f} days, "
          f"Q1* = {sol_eqA1['Q1']:.2f} kg, E[TPU_sc*] = {sol_eqA1['profit']:.2f} USD/day")
    print("=== Model 1 V&V Comparison (Exact Integral, No Calibration) ===")
    print(f"n* = {sol_exact['n']}, T* = {sol_exact['T']:.4f} days, "
          f"Q1* = {sol_exact['Q1']:.2f} kg, E[TPU_sc*] = {sol_exact['profit']:.2f} USD/day")
