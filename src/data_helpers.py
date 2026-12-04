"""BNR fixing: loading, cleaning, event matching, curve factors.

Also defines the maturities and curve weights used in the project.
"""
import numpy as np
import pandas as pd

from .config import BNR_XLSX, ROBOR_XLSX, FX_XLSX

# The order is used to build the Wald restrictions in 05.
MATURITIES = {"dy_12m": "12M", "dy_3y": "3Y", "dy_5y": "5Y", "dy_10y": "10Y"}

# Level, slope and curvature as fixed contrasts of the four maturities.
CURVE_WEIGHTS = pd.DataFrame(
    [[0.25, 0.25, 0.25, 0.25],
     [-1.00, 0.00, 0.00, 1.00],
     [-1.00, 0.00, 2.00, -1.00]],
    index=["dy_level", "dy_slope", "dy_curvature"],
    columns=list(MATURITIES),
)


# ------------------------------------------------------------------------------
# BNR fixing
# ------------------------------------------------------------------------------

def load_bnr_raw(path=BNR_XLSX):
    """Read the BNR workbook. The first six rows are headers and notes."""
    raw = pd.read_excel(path, sheet_name="Sheet1", header=None, skiprows=6)
    raw.columns = [
        "date",
        "bid_6m", "bid_12m", "bid_3y", "bid_5y", "bid_10y",
        "ask_6m", "ask_12m", "ask_3y", "ask_5y", "ask_10y",
    ]
    return raw


def clean_bnr(raw):
    """Compute mid yields, (bid + ask) / 2, and the 10Y bid-ask spread in bp.
    Rows are sorted by date, as required by first_available_fixing()."""
    df = raw.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    value_cols = [c for c in df.columns if c != "date"]
    df[value_cols] = df[value_cols].apply(pd.to_numeric, errors="coerce")
    df = df[~df[value_cols].isna().all(axis=1)]
    df = df.sort_values("date", kind="mergesort").reset_index(drop=True)
    for m in ["6m", "12m", "3y", "5y", "10y"]:
        df[f"mid_{m}"] = (df[f"bid_{m}"] + df[f"ask_{m}"]) / 2
    df["spread_10y_bps"] = 100 * (df["bid_10y"] - df["ask_10y"])
    return df


# ------------------------------------------------------------------------------
# Other BNR series: ROBOR and the EUR/RON reference rate
# ------------------------------------------------------------------------------

def _load_bnr_database(path, codes):
    """Export of the BNR interactive database: six note rows, then the series
    names, units and codes, then data in reverse date order with '-' for
    missing. Columns are selected by series code and renamed to `codes` values.
    Rows are sorted by date, as required by first_available_fixing()."""
    raw = pd.read_excel(path, header=None)
    header = raw.iloc[8].tolist()
    missing = set(codes) - set(header)
    if missing:
        raise KeyError(f"series not found in {path.name}: {missing}")
    cols = [0] + [header.index(c) for c in codes]
    df = raw.iloc[9:, cols].copy()
    df.columns = ["date"] + list(codes.values())
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    df = df.dropna(subset=["date"])
    df[list(codes.values())] = df[list(codes.values())].apply(pd.to_numeric, errors="coerce")
    df = df.sort_values("date", kind="mergesort").reset_index(drop=True)
    assert df["date"].is_unique
    return df


ROBOR_CODES = {"BBZ_BOR1M": "robor_1m", "BBZ_BOR3M": "robor_3m",
               "BBZ_BOR6M": "robor_6m", "BBZ_BOR12M": "robor_12m"}


def load_robor(path=ROBOR_XLSX):
    """ROBOR fixing, % p.a., struck at 11:00 Bucharest."""
    return _load_bnr_database(path, ROBOR_CODES)


def load_eurron(path=FX_XLSX):
    """BNR EUR/RON reference rate (RON per EUR), set around 13:00 Bucharest.
    A rise is a depreciation of the leu."""
    return _load_bnr_database(path, {"CURSZ_EUR": "eurron"})


# ------------------------------------------------------------------------------
# Event matching
# ------------------------------------------------------------------------------

def first_available_fixing(event_dates, fixing_dates):
    """0-based index of the first BNR fixing struck strictly after each event.

    The fixing is struck at 12:00 Bucharest (11:00 Frankfurt), before the ECB
    announcement, so the response is measured at the next fixing. Using the
    fixing calendar handles weekends and Romanian public holidays. The index
    may exceed the last fixing; build_event_panel() drops those events.
    """
    return np.searchsorted(np.asarray(fixing_dates), np.asarray(event_dates), side="right")


def window_change(y, f, start, end, scale=1.0):
    """Change of the series `y` from observation f+start to f+end, times `scale`,
    for the response indices f from first_available_fixing(). With start=-1:
    end=0 is the response, end=h the cumulative change h observations later."""
    return scale * (y[f + end] - y[f + start])


def build_event_panel(bnr, events):
    """Response and placebo windows, in basis points:

        dy   = y[F]   - y[F-1]   response
        pre  = y[F-1] - y[F-2]   before the announcement
        post = y[F+1] - y[F]     after the response
    """
    fix_dates = bnr["date"].to_numpy()
    n_fix = len(fix_dates)
    short = [k.removeprefix("dy_") for k in MATURITIES]

    f = first_available_fixing(events["date"].to_numpy(), fix_dates)
    usable = (f - 2 >= 0) & (f + 1 <= n_fix - 1)

    panel = events.loc[usable].copy().reset_index(drop=True)
    f = f[usable]

    panel["fixing_date"] = fix_dates[f]
    panel["days_to_fixing"] = (panel["fixing_date"] - panel["date"]).dt.days.astype(int)
    panel["on_fixing_day"] = panel["date"].isin(bnr["date"])

    # Rounded to 1e-6 bp: differences of mid yields carry floating-point noise
    # (e.g. -8.9e-14), and an unchanged fixing must give exactly zero.
    for m in short:
        y = bnr[f"mid_{m}"].to_numpy()
        panel[f"dy_{m}"] = np.round(window_change(y, f, -1, 0, scale=100), 6)
        panel[f"pre_{m}"] = np.round(window_change(y, f, -2, -1, scale=100), 6)
        panel[f"post_{m}"] = np.round(window_change(y, f, 0, 1, scale=100), 6)

    return panel


def add_curve_factors(panel):
    """CURVE_WEIGHTS applied to the event-aligned changes."""
    X = panel[CURVE_WEIGHTS.columns].to_numpy()
    factors = X @ CURVE_WEIGHTS.to_numpy().T
    panel = panel.copy()
    for j, name in enumerate(CURVE_WEIGHTS.index):
        panel[name] = factors[:, j]
    return panel
