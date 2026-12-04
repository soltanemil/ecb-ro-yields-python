"""OLS with heteroskedasticity- and cluster-robust standard errors, and Wald
tests of linear restrictions. Used by notebooks 02-09.

The sandwich estimators are written out explicitly. HC0 has no degrees of
freedom correction. p-values use the normal distribution and Wald statistics
the chi-squared distribution, also for clustered standard errors.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class OLSRobust:
    b: pd.Series          # coefficients, indexed by term name
    se: pd.Series
    t: pd.Series
    p: pd.Series
    V: pd.DataFrame       # covariance matrix
    n: int
    k: int
    r2: float
    u: np.ndarray         # residuals
    h: np.ndarray         # leverage (hat values)
    X: np.ndarray
    rows: np.ndarray      # index labels of the rows used in estimation
    vcov: str
    y: str
    n_clusters: int | None = field(default=None)


VCOV_TYPES = ("HC0", "HC1", "HC3")


def _hc_weights(u, h, n, k, vcov):
    """Squared-residual weights of the HC sandwich meat."""
    if vcov == "HC0":
        return u**2
    if vcov == "HC1":
        return u**2 * n / (n - k)
    if vcov == "HC3":
        return u**2 / (1 - h) ** 2
    raise ValueError(f"unknown vcov {vcov!r}")


def _ols(X, Y):
    """Coefficients, residuals, leverage and (X'X)^-1."""
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ Y
    u = Y - X @ b
    h = np.einsum("ij,jk,ik->i", X, XtXi, X)
    return b, u, h, XtXi


def fit_ols_robust(data, y, x, vcov="HC0", cluster=None, intercept=True):
    """OLS of `y` on the columns `x`, with a robust or cluster-robust covariance.

        HC0   (X'X)^-1 sum_i u_i^2 x_i x_i' (X'X)^-1
        HC1   as HC0, scaled by n / (n - k)
        HC3   u_i^2 / (1 - h_i)^2, leverage-adjusted

    `cluster` names a column in `data`; when supplied it overrides `vcov` and
    the meat is summed over clusters with the G/(G-1) * (n-1)/(n-k) factor.
    Rows with a missing value in `y` or `x` are dropped, as lm() does.
    """
    if vcov not in VCOV_TYPES:
        raise ValueError(f"unknown vcov {vcov!r}")
    x = [x] if isinstance(x, str) else list(x)

    cols = [y] + x + ([cluster] if cluster else [])
    d = data[cols].dropna(subset=[y] + x)
    names = (["(Intercept)"] if intercept else []) + x

    X = d[x].to_numpy(dtype=float)
    if intercept:
        X = np.column_stack([np.ones(len(d)), X])
    Y = d[y].to_numpy(dtype=float)
    n, k = X.shape

    b, u, h, XtXi = _ols(X, Y)

    if cluster is None:
        w = _hc_weights(u, h, n, k, vcov)
        meat = (X * w[:, None]).T @ X
        G = None
    else:
        scores = pd.DataFrame(X * u[:, None]).groupby(d[cluster].to_numpy()).sum().to_numpy()
        G = scores.shape[0]
        meat = scores.T @ scores * (G / (G - 1)) * ((n - 1) / (n - k))

    V = XtXi @ meat @ XtXi
    se = np.sqrt(np.diag(V))
    t = b / se
    r2 = 1 - (u @ u) / np.sum((Y - Y.mean()) ** 2)

    s = lambda v: pd.Series(v, index=names)
    return OLSRobust(
        b=s(b), se=s(se), t=s(t), p=s(2 * stats.norm.sf(np.abs(t))),
        V=pd.DataFrame(V, index=names, columns=names),
        n=n, k=k, r2=r2, u=u, h=h, X=X, rows=d.index.to_numpy(),
        vcov="cluster" if cluster else vcov, y=y, n_clusters=G,
    )


def permutation_test(data, y, x, term, n_perm=10000, seed=0, vcov="HC0"):
    """Permutation test of `term` in the regression of `y` on `x` (with intercept).

    The rows of the regressors are permuted jointly across observations, which
    keeps the joint distribution of the shocks and breaks their link with `y`.
    Returns the observed coefficient and t-statistic, the permutation
    distributions, and two-sided p-values for both (share of permutations with
    an absolute value at least as large as the observed one).
    """
    x = [x] if isinstance(x, str) else list(x)
    d = data[[y] + x].dropna().reset_index(drop=True)
    obs = fit_ols_robust(d, y, x, vcov=vcov)
    j = list(obs.b.index).index(term)

    rng = np.random.default_rng(seed)
    Y = d[y].to_numpy(dtype=float)
    Z = d[x].to_numpy(dtype=float)
    n = len(d)
    b_perm = np.empty(n_perm)
    t_perm = np.empty(n_perm)
    for r in range(n_perm):
        X = np.column_stack([np.ones(n), Z[rng.permutation(n)]])
        b, u, h, XtXi = _ols(X, Y)
        w = _hc_weights(u, h, n, X.shape[1], vcov)
        V = XtXi @ ((X * w[:, None]).T @ X) @ XtXi
        b_perm[r] = b[j]
        t_perm[r] = b[j] / np.sqrt(V[j, j])

    b_obs, t_obs = obs.b[term], obs.t[term]
    return {
        "b_obs": b_obs, "t_obs": t_obs, "b_perm": b_perm, "t_perm": t_perm,
        "p_b": np.mean(np.abs(b_perm) >= abs(b_obs)),
        "p_t": np.mean(np.abs(t_perm) >= abs(t_obs)),
        "p_normal": obs.p[term], "n_perm": n_perm,
    }


def jk_summary(data, y, shocks=("jk_mp", "jk_cbi"), **labels):
    """One row for the regression of `y` on the MP and CBI shocks: HC3
    coefficients and standard errors, HC0 and HC3 t-statistics. `shocks` names
    the MP and CBI columns, in that order; the output keys are always mp/cbi."""
    shocks = list(shocks)
    h0 = fit_ols_robust(data, y, shocks, vcov="HC0")
    h3 = fit_ols_robust(data, y, shocks, vcov="HC3")
    row = {**labels, "n": h3.n}
    for key, term in [("cbi", shocks[1]), ("mp", shocks[0])]:
        row |= {key: h3.b[term], f"se_{key}_hc3": h3.se[term],
                f"t_{key}_hc0": h0.t[term], f"t_{key}_hc3": h3.t[term]}
    row["r2"] = h3.r2
    return row


def tidy_ols(fit, terms=None):
    """Coefficient table; `terms` selects and orders a subset."""
    out = pd.DataFrame({
        "term": fit.b.index, "estimate": fit.b.values, "se": fit.se.values,
        "t": fit.t.values, "p": fit.p.values, "n": fit.n, "r2": fit.r2,
    })
    if terms is not None:
        out = out.set_index("term").loc[list(terms)].reset_index()
    return out


def restrictions(term_names, *rows):
    """Restriction matrix from weight dicts, e.g.
    restrictions(fit.b.index, {"jk_mp": 1, "jk_cbi": -1}) for jk_mp = jk_cbi."""
    R = pd.DataFrame(0.0, index=range(len(rows)), columns=list(term_names))
    for i, row in enumerate(rows):
        missing = set(row) - set(R.columns)
        if missing:
            raise KeyError(f"unknown terms: {missing}")
        for term, wgt in row.items():
            R.loc[i, term] = wgt
    return R


def wald_test(fit, R, r=None):
    """Wald test of R b = r using the covariance matrix of `fit`."""
    if isinstance(R, pd.DataFrame):
        R = R[fit.b.index]
    R = np.atleast_2d(np.asarray(R, dtype=float))
    r = np.zeros(R.shape[0]) if r is None else np.asarray(r, dtype=float)
    d = R @ fit.b.to_numpy() - r
    W = float(d @ np.linalg.solve(R @ fit.V.to_numpy() @ R.T, d))
    df = R.shape[0]
    return {"chi2": W, "df": df, "p": stats.chi2.sf(W, df)}
