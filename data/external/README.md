# data/external

Public series used by notebook 07. They are not included in the repository: `src/downloads.py`
downloads them into this folder the first time notebook 07 runs (`bund_10y()`, `us_releases()`),
and later runs read the saved files.

| File | Series | Source |
|---|---|---|
| `bundesbank_bund_10y_daily.csv` | German government bond yield, residual maturity 10 years, daily, % (Svensson term structure of listed Federal securities); series `BBSIS/D.I.ZST.ZI.EUR.S1311.B.A604.R10XX.R.A.A._Z._Z.A` | Deutsche Bundesbank, time series database (REST API) |
| `fred_us_release_dates.csv` | Publication dates, 2010–2025, of six US releases: CPI (release 10), PPI (46), GDP (53), retail sales (9), Employment Situation (50), weekly jobless claims (180) | Federal Reserve Bank of St. Louis, FRED release calendar (`fred/release/dates`) |

The FRED download requires a free API key, read from the environment variable `FRED_API_KEY` or
from `~/.fred_api_key`. The Bundesbank download needs no key. Both series remain subject to their
providers' terms.
