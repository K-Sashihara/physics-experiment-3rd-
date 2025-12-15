import numpy as np
from scipy import odr

def mc_odr_linefit_xy_errors(
    x,
    y,
    sx,                 # array-like: sigma_x for each point (normal)
    dy_uniform,         # float: half-width Δy of uniform error in y (same for all points)
    n_mc: int = 20000,
    seed: int | None = 0,
    ci: tuple[float, float] = (0.16, 0.84),
    beta0: tuple[float, float] | None = None,
    maxit: int = 200,
    return_samples: bool = False,
) -> dict:
    """
    Monte Carlo uncertainty estimation for line fit y = a x + b with:
      - x-errors: normal, point-dependent sigma_x[i]
      - y-errors: uniform, same half-width dy_uniform for all points

    Fit method:
      - Orthogonal Distance Regression (ODR) using scipy.odr
      - For ODR weighting, uniform y error is converted to an equivalent sigma:
          sigma_y_equiv = dy_uniform / sqrt(3)

    Parameters
    ----------
    x, y : array-like
        Observed data points.
    sx : array-like
        Standard deviations for x errors at each point (same length as x).
    dy_uniform : float
        Half-width Δy of uniform error in y (assumed identical for all points).
        Sampling uses U(y-Δy, y+Δy).
    n_mc : int
        Number of Monte Carlo draws.
    seed : int or None
        Random seed.
    ci : (low, high)
        Quantiles for interval, e.g. (0.16,0.84) or (0.025,0.975).
    beta0 : (a0, b0) or None
        Initial guess for ODR. If None, uses OLS-based guess.
    maxit : int
        Max iterations for each ODR run.
    return_samples : bool
        If True, include arrays of sampled a,b.

    Returns
    -------
    dict with keys:
      - "fit": point estimate from ODR on original data
      - "mc": summary stats from Monte Carlo samples
      - "samples": raw arrays (optional)

    Notes
    -----
    - ODR uses sx, sy as (approx.) standard deviations. Even though y-noise is uniform,
      the Monte Carlo sampling respects that; the sigma_y_equiv is only for weighting in ODR.
    - With only 3 points, distributions of a,b can be non-Gaussian; intervals are recommended.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    sx = np.asarray(sx, dtype=float)

    if x.ndim != 1 or y.ndim != 1 or sx.ndim != 1:
        raise ValueError("x, y, sx must be 1D arrays.")
    if not (x.size == y.size == sx.size):
        raise ValueError("x, y, sx must have the same length.")
    if x.size < 2:
        raise ValueError("Need at least 2 points.")
    if np.any(sx <= 0):
        raise ValueError("All sx values must be positive.")
    if dy_uniform <= 0:
        raise ValueError("dy_uniform must be positive.")
    if n_mc < 200:
        raise ValueError("n_mc should be >= 200 for a meaningful estimate.")

    rng = np.random.default_rng(seed)

    # Equivalent sigma for uniform half-width Δ: std = Δ / sqrt(3)
    sy_equiv = float(dy_uniform / np.sqrt(3.0))

    # Define linear model for ODR: y = a x + b
    def f(B, x_):
        a, b = B
        return a * x_ + b

    model = odr.Model(f)

    # Initial guess: OLS on observed points (good enough for seeding)
    if beta0 is None:
        # Guard against degenerate x spread
        if np.isclose(np.var(x), 0.0):
            a0 = 0.0
            b0 = float(np.mean(y))
        else:
            a0 = float(np.cov(x, y, bias=True)[0, 1] / np.var(x))
            b0 = float(np.mean(y) - a0 * np.mean(x))
        beta0 = (a0, b0)

    def odr_fit(xd, yd) -> tuple[float, float]:
        data = odr.RealData(xd, yd, sx=sx, sy=sy_equiv)
        inst = odr.ODR(data, model, beta0=list(beta0), maxit=maxit)
        out = inst.run()
        a_hat, b_hat = out.beta
        return float(a_hat), float(b_hat)

    # Point estimate on original data
    a_hat, b_hat = odr_fit(x, y)

    # Monte Carlo sampling
    a_s = np.empty(n_mc, dtype=float)
    b_s = np.empty(n_mc, dtype=float)
    used = 0

    for _ in range(n_mc):
        xk = x + rng.normal(0.0, sx, size=x.size)                      # normal, pointwise
        yk = y + rng.uniform(-dy_uniform, dy_uniform, size=y.size)     # uniform, same width

        try:
            ak, bk = odr_fit(xk, yk)
        except Exception:
            # Very rare numerical failures; skip
            continue

        a_s[used] = ak
        b_s[used] = bk
        used += 1

    if used < max(100, int(0.7 * n_mc)):
        raise RuntimeError(
            f"Too many ODR runs failed or were skipped: used {used}/{n_mc}. "
            "This can happen if points are nearly degenerate (e.g., almost same x)."
        )

    a_s = a_s[:used]
    b_s = b_s[:used]

    lo, hi = ci
    result = {
        "fit": {
            "a": a_hat,
            "b": b_hat,
            "beta0": tuple(beta0),
            "sy_equiv_used_in_odr": sy_equiv,
            "dy_uniform_used_in_sampling": float(dy_uniform),
        },
        "mc": {
            "n_used": int(used),
            "a_mean": float(np.mean(a_s)),
            "a_std": float(np.std(a_s, ddof=1)),
            "a_ci": (float(np.quantile(a_s, lo)), float(np.quantile(a_s, hi))),
            "b_mean": float(np.mean(b_s)),
            "b_std": float(np.std(b_s, ddof=1)),
            "b_ci": (float(np.quantile(b_s, lo)), float(np.quantile(b_s, hi))),
            "corr_ab": float(np.corrcoef(a_s, b_s)[0, 1]),
        },
    }
    if return_samples:
        result["samples"] = {"a": a_s, "b": b_s}

    return result
