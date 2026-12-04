"""Downloads of public data used in notebook 07, and loaders for the saved files.

Bundesbank time series database, REST interface:
    https://api.statistiken.bundesbank.de/rest/data/<flow>/<key>?format=csv&lang=en

German government bond yields: term structure of interest rates on listed
Federal securities (Svensson method), residual maturity 10 years, daily, in
percent. The time of day of the underlying prices is not used: notebook 07
infers from the data that the value for day t is observed before the ECB
announcement.

FRED (Federal Reserve Bank of St. Louis), release calendar:
    https://api.stlouisfed.org/fred/release/dates
Requires a free API key, read from the environment variable FRED_API_KEY or
from the file ~/.fred_api_key. The key is not stored in the project.
"""
import json
import os
import re
import ssl
import urllib.parse
import urllib.request
from pathlib import Path

import certifi

import pandas as pd

from .config import EXTERNAL_DIR


def _get(url, timeout):
    """GET over TLS with the certifi CA bundle; returns the response body."""
    req = urllib.request.Request(url, headers={"User-Agent": "research-client"})
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(req, timeout=timeout, context=context) as resp:
        return resp.read()


BUNDESBANK_URL = "https://api.statistiken.bundesbank.de/rest/data/{flow}/{key}?format=csv&lang=en"

BUND_10Y = ("BBSIS", "D.I.ZST.ZI.EUR.S1311.B.A604.R10XX.R.A.A._Z._Z.A")
BUND_10Y_FILE = EXTERNAL_DIR / "bundesbank_bund_10y_daily.csv"


def download_bundesbank(flow, key, path, timeout=60):
    """Download one Bundesbank series as CSV and save it unchanged to `path`."""
    url = BUNDESBANK_URL.format(flow=flow, key=key)
    path.write_bytes(_get(url, timeout))
    return path


def load_bundesbank(path):
    """Read a saved Bundesbank CSV: metadata rows are skipped, '.' is missing."""
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        parts = line.split(",")
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", parts[0]):
            rows.append((parts[0], parts[1]))
    df = pd.DataFrame(rows, columns=["date", "value"])
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.dropna().reset_index(drop=True)


def bund_10y(refresh=False):
    """Daily 10Y Bund yield in percent; downloads the file if it is not saved yet."""
    if refresh or not BUND_10Y_FILE.exists():
        download_bundesbank(*BUND_10Y, BUND_10Y_FILE)
    return load_bundesbank(BUND_10Y_FILE).rename(columns={"value": "bund_10y"})


FRED_URL = "https://api.stlouisfed.org/fred/{path}"
FRED_KEY_FILE = Path.home() / ".fred_api_key"

# US releases published at 8:30 Eastern time. FRED release identifiers.
US_RELEASES = {
    10: "cpi",            # Consumer Price Index
    46: "ppi",            # Producer Price Index
    53: "gdp",            # Gross Domestic Product
    9: "retail_sales",    # Advance Monthly Sales for Retail and Food Services
    50: "payrolls",       # Employment Situation
    180: "jobless_claims",  # Unemployment Insurance Weekly Claims Report
}
US_RELEASES_FILE = EXTERNAL_DIR / "fred_us_release_dates.csv"


def fred_key():
    key = os.environ.get("FRED_API_KEY")
    if not key and FRED_KEY_FILE.exists():
        key = FRED_KEY_FILE.read_text().strip()
    if not key:
        raise RuntimeError("FRED API key not found: set FRED_API_KEY or create ~/.fred_api_key")
    return key


def fred_get(path, timeout=60, **params):
    """One FRED API request, returned as parsed JSON."""
    query = urllib.parse.urlencode({**params, "api_key": fred_key(), "file_type": "json"})
    return json.loads(_get(f"{FRED_URL.format(path=path)}?{query}", timeout))


def download_us_releases(path=US_RELEASES_FILE, start="2010-01-01", end="2025-12-31"):
    """Publication dates of the releases in US_RELEASES, saved as date, release."""
    rows = []
    for rid, name in US_RELEASES.items():
        out = fred_get("release/dates", release_id=rid, realtime_start=start, realtime_end=end,
                       include_release_dates_with_no_data="true", sort_order="asc", limit=10000)
        rows += [(r["date"], name) for r in out["release_dates"]]
    df = pd.DataFrame(rows, columns=["date", "release"]).drop_duplicates()
    df.sort_values(["date", "release"]).to_csv(path, index=False)
    return path


def us_releases(refresh=False):
    """US release calendar with columns date, release; downloads it if not saved yet."""
    if refresh or not US_RELEASES_FILE.exists():
        download_us_releases()
    return pd.read_csv(US_RELEASES_FILE, parse_dates=["date"])
