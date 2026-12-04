"""EA-MPD loading and the two shock decompositions.

  Altavilla et al. (2019)   Target, Timing, Forward Guidance, QE
  Jarocinski-Karadi (2020)  monetary policy and central bank information shocks

Both rotations are estimated on the full EA-MPD history and then restricted to
the Romanian sample. The published JK series is the primary measure; the
reconstruction is used for validation.

The Altavilla-style rotation defines QE as the direction with the largest 10Y
loading. Altavilla et al. instead use a pre-2008 minimum-variance restriction,
which requires long-end OIS data before 2011 that are not available here.
"""
import datetime as dt

import numpy as np
import pandas as pd

from .config import EAMPD_XLSX, JK_CSV

SHORT_TENORS = ["OIS_1M", "OIS_3M", "OIS_6M", "OIS_1Y"]
TERM_TENORS = ["OIS_1M", "OIS_3M", "OIS_6M", "OIS_1Y", "OIS_2Y", "OIS_5Y", "OIS_10Y"]

EVENT_COLS = [
    "date",
    "OIS_1M", "OIS_3M", "OIS_6M", "OIS_1Y", "OIS_2Y", "OIS_3Y", "OIS_5Y", "OIS_10Y",
    "DE2Y", "DE5Y", "DE10Y", "IT10Y", "ES10Y", "STOXX50", "EURUSD",
]


# ------------------------------------------------------------------------------
# EA-MPD
# ------------------------------------------------------------------------------

def _parse_one_date(v):
    """Mixed-format date column: datetime cells, Excel serials, or text."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return pd.NaT
    if isinstance(v, (dt.datetime, dt.date, pd.Timestamp)):
        return pd.Timestamp(v).normalize()
    if isinstance(v, (int, float, np.number)):
        return pd.Timestamp("1899-12-30") + pd.Timedelta(days=int(v))
    s = str(v).strip()
    if s.replace(".", "", 1).isdigit() and float(s) == int(float(s)):
        return pd.Timestamp("1899-12-30") + pd.Timedelta(days=int(float(s)))
    for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%Y-%m-%d %H:%M:%S"):
        try:
            return pd.Timestamp(dt.datetime.strptime(s, fmt)).normalize()
        except ValueError:
            pass
    return pd.NaT


def parse_eampd_date(x):
    return pd.to_datetime(pd.Series([_parse_one_date(v) for v in x], index=x.index))


def load_eampd_raw(path=EAMPD_XLSX):
    """Only the first 46 columns (A:AT) of each sheet hold data."""
    def read_window(sheet):
        d = pd.read_excel(path, sheet_name=sheet, usecols=range(46))
        d["date"] = parse_eampd_date(d["date"])
        num = [c for c in d.columns if c != "date"]
        d[num] = d[num].apply(pd.to_numeric, errors="coerce")
        d = d[d["date"].notna()]
        return d.sort_values("date", kind="mergesort").reset_index(drop=True)

    return {
        "prw": read_window("Press Release Window"),
        "pcw": read_window("Press Conference Window"),
        "mew": read_window("Monetary Event Window"),
    }


def event_surprises(mew, start_date):
    """Event surprises from start_date onwards. OIS_5Y and OIS_10Y are missing
    before August 2011 and are left as NaN."""
    out = mew.loc[mew["date"] >= start_date, EVENT_COLS].copy()
    out.columns = [c.lower() for c in out.columns]
    return out.reset_index(drop=True)


# ------------------------------------------------------------------------------
# Factor machinery
# ------------------------------------------------------------------------------

def pca_cov(X, k):
    """Principal components of the covariance matrix. Scores are scaled to unit
    variance and the scale is moved into the loadings, so that orthogonal
    rotations of the scores remain uncorrelated."""
    X = np.asarray(X, dtype=float)
    Xc = X - X.mean(axis=0)
    vals, vecs = np.linalg.eigh(np.cov(Xc, rowvar=False))
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    sd_j = np.sqrt(vals[:k])
    return {
        "scores": Xc @ vecs[:, :k] / sd_j,
        "loadings": vecs[:, :k] * sd_j,
        "var_share": vals[:k] / vals.sum(),
    }


def loading_on(f, ref):
    """OLS slope of ref on f (with intercept), i.e. cov(f, ref) / var(f)."""
    f = np.asarray(f, dtype=float)
    ref = np.asarray(ref, dtype=float)
    return np.cov(f, ref)[0, 1] / np.var(f, ddof=1)


def to_bp(f, ref):
    """Rescale f so that its loading on `ref` equals 1."""
    return f * loading_on(f, ref)


# ------------------------------------------------------------------------------
# Altavilla-style dimensions
# ------------------------------------------------------------------------------

def construct_altavilla_factors(prw, pcw):
    """Target from the Press Release window (PC1 of the short end). Timing,
    Forward Guidance and QE from the Press Conference window, rotated so that
    FG and QE have zero 1M loading and QE maximises the 10Y loading."""
    prw_cc = prw.dropna(subset=SHORT_TENORS).reset_index(drop=True)
    pt = pca_cov(prw_cc[SHORT_TENORS], 1)

    target_std = pt["scores"][:, 0]
    target = target_std.copy()
    if np.corrcoef(target, prw_cc["OIS_1M"])[0, 1] < 0:
        target = -target
    target = to_bp(target, prw_cc["OIS_1M"])   # 1 unit = 1 bp on the 1M OIS

    pcw_cc = pcw.dropna(subset=TERM_TENORS).reset_index(drop=True)
    pp = pca_cov(pcw_cc[TERM_TENORS], 3)
    L, Fm = pp["loadings"], pp["scores"]

    i1m, i2y, i10y = (TERM_TENORS.index(t) for t in ("OIS_1M", "OIS_2Y", "OIS_10Y"))

    u1 = L[i1m] / np.linalg.norm(L[i1m])                    # Timing direction
    Qf, _ = np.linalg.qr(np.column_stack([u1, np.eye(3)]))
    Qf = Qf[:, :3]
    if Qf[:, 0] @ u1 < 0:
        Qf = -Qf
    comp = Qf[:, 1:3]                                       # plane orthogonal to u1

    w = comp.T @ L[i10y]
    w = w / np.linalg.norm(w)
    u3 = comp @ w                                           # QE, max 10Y loading
    u2 = comp @ np.array([-w[1], w[0]])                     # forward guidance

    U = np.column_stack([u1, u2, u3])
    assert np.max(np.abs(U.T @ U - np.eye(3))) < 1e-10

    Fr = Fm @ U
    Lr = L @ U

    # a positive factor raises its own reference rate
    for j, ref in enumerate((i1m, i2y, i10y)):
        if Lr[ref, j] < 0:
            Fr[:, j] = -Fr[:, j]
            Lr[:, j] = -Lr[:, j]

    # normalisation maturities: Target 1M, Timing 6M, FG 2Y, QE 10Y
    refs = [pcw_cc["OIS_6M"], pcw_cc["OIS_2Y"], pcw_cc["OIS_10Y"]]
    scale_bp = np.array([loading_on(Fr[:, j], refs[j]) for j in range(3)])

    factors = pd.merge(
        pd.DataFrame({"date": prw_cc["date"], "target": target}),
        pd.DataFrame({
            "date": pcw_cc["date"],
            "timing": Fr[:, 0] * scale_bp[0],
            "forward_guidance": Fr[:, 1] * scale_bp[1],
            "qe": Fr[:, 2] * scale_bp[2],
        }),
        on="date", how="outer",
    ).sort_values("date").reset_index(drop=True)

    loadings = pd.DataFrame(Lr / scale_bp, index=TERM_TENORS,
                            columns=["timing", "forward_guidance", "qe"])

    return {
        "factors": factors,
        "unscaled": pd.DataFrame({
            "date": pcw_cc["date"], "timing_std": Fr[:, 0],
            "forward_guidance_std": Fr[:, 1], "qe_std": Fr[:, 2],
        }),
        "target_std": pd.DataFrame({"date": prw_cc["date"], "target_std": target_std}),
        "loadings": loadings,
        "var_share": {"target": pt["var_share"], "conference": pp["var_share"]},
        "n": {"target": len(prw_cc), "conference": len(pcw_cc)},
    }


# ------------------------------------------------------------------------------
# Jarocinski-Karadi
# ------------------------------------------------------------------------------

def reconstruct_jk(mew):
    """PC1 of the short-end Monetary Event window surprises, scaled to the
    volatility of the 1Y OIS, combined with the equity surprise under sign
    restrictions: an MP shock raises rates and lowers equities, an information
    shock raises both. The median admissible rotation is used; the poor man's
    rule, which assigns each event to one shock, is returned as well.
    Output columns carry the suffix _own.
    """
    rs = jk_rotation_set(mew)
    assert len(rs["angles"]) > 0
    pc1, stoxx = rs["pc1"], rs["stoxx"]

    th_med = np.median(rs["angles"])
    split = jk_split_at(rs, th_med)

    shocks = pd.DataFrame({
        "date": rs["date"],
        "jk_pc1_own": pc1,
        "jk_mp_own": split["mp"].to_numpy(),
        "jk_cbi_own": split["cbi"].to_numpy(),
        "jk_mp_pm_own": np.where(pc1 * stoxx < 0, pc1, 0.0),
        "jk_cbi_pm_own": np.where(pc1 * stoxx >= 0, pc1, 0.0),
    })
    return {
        "shocks": shocks,
        "diagnostics": {
            "n": len(rs["date"]),
            "pc1_var_share": rs["pc1_var_share"],
            "arc_degrees": np.degrees([rs["angles"].min(), rs["angles"].max()]),
            "median_degrees": np.degrees(th_med),
            "adds_up": np.max(np.abs(split["mp"] + split["cbi"] - rs["p1"])),
        },
    }


def jk_rotation_set(mew, grid=200001):
    """Inputs of the JK sign-restricted decomposition and the set of admissible
    rotation angles (radians), used by reconstruct_jk() and jk_split_at()."""
    cc = mew.dropna(subset=SHORT_TENORS + ["STOXX50"]).reset_index(drop=True)
    pj = pca_cov(cc[SHORT_TENORS], 1)
    pc1 = pj["scores"][:, 0].copy()
    if np.corrcoef(pc1, cc["OIS_1Y"])[0, 1] < 0:
        pc1 = -pc1
    pc1 = pc1 / np.std(pc1, ddof=1) * np.std(cc["OIS_1Y"], ddof=1)

    stoxx = cc["STOXX50"].to_numpy()
    p1, sx = pc1 - pc1.mean(), stoxx - stoxx.mean()
    P = np.linalg.cholesky(np.cov(np.column_stack([p1, sx]), rowvar=False))

    th = np.linspace(0, 2 * np.pi, grid)
    ct, st = np.cos(th), np.sin(th)
    adm = ((P[0, 0] * ct > 0)
           & (P[1, 0] * ct + P[1, 1] * st < 0)
           & (-P[0, 0] * st > 0)
           & (-P[1, 0] * st + P[1, 1] * ct > 0))
    return {"date": cc["date"], "pc1": pc1, "p1": p1, "sx": sx, "stoxx": stoxx, "P": P,
            "angles": th[adm], "pc1_var_share": pj["var_share"][0]}


def jk_split_at(rs, theta):
    """MP and CBI components of the rate surprise for rotation angle `theta`
    (radians), given the output of jk_rotation_set()."""
    Q = np.array([[np.cos(theta), -np.sin(theta)],
                  [np.sin(theta), np.cos(theta)]])
    B = rs["P"] @ Q
    e = np.linalg.solve(B, np.vstack([rs["p1"], rs["sx"]]))
    return pd.DataFrame({"date": rs["date"], "mp": B[0, 0] * e[0], "cbi": B[0, 1] * e[1]})


def load_jk_official(mew, path=JK_CSV, since="2011-01-01"):
    """Published JK shocks, converted from percentage points to basis points
    (x100)."""
    off = pd.read_csv(path)
    off.columns = [c.lower() for c in off.columns]
    off["date"] = pd.to_datetime(off["date"])
    off = off[off["date"] >= pd.Timestamp(since)].reset_index(drop=True)

    cc = mew.dropna(subset=SHORT_TENORS + ["STOXX50"])
    m = off.merge(cc[["date", "OIS_1Y", "STOXX50"]], on="date")
    k = 100  # percentage points per annum -> basis points

    return {
        "shocks": pd.DataFrame({
            "date": off["date"],
            "jk_pc1": off["pc1"] * k,
            "jk_mp": off["mp_median"] * k,
            "jk_cbi": off["cbi_median"] * k,
            "jk_mp_pm": off["mp_pm"] * k,
            "jk_cbi_pm": off["cbi_pm"] * k,
        }),
        "scale": k,
        "n_official": len(off),
        "n_overlap": len(m),
        "equity_max_abs_dev": np.max(np.abs(m["stoxx50"] - m["STOXX50"])),
    }
