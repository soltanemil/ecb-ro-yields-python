# ECB monetary policy and information shocks and Romanian sovereign yields

Event study of the response of Romanian government bond yields to ECB policy announcements,
2011–2025. ECB surprises are decomposed into monetary policy and central bank information shocks
(Jarociński and Karadi, 2020), and the response is measured at the first BNR fixing after each
announcement.

- Project page: https://soltanemil.github.io/ecb-ro-yields-python/
- R version of the same analysis: https://github.com/soltanemil/ecb-ro-yields

**Before running:** notebook 07 downloads US release dates from FRED, which requires a free API key
(https://fred.stlouisfed.org/docs/api/api_key.html). Set the environment variable `FRED_API_KEY` or
save the key in `~/.fred_api_key`. No data are included in this repository; see [Data](#data).

## Question

Do ECB announcements move Romanian sovereign yields, and does the response depend on whether the
surprise is monetary policy news or information about the economy? Romania is outside the euro area
but linked to it through euro funding, non-resident bond holdings and regional risk premia.

## Identification

The BNR government securities fixing is struck at 12:00 Bucharest (11:00 Frankfurt), before the ECB
announcement at 13:45 Frankfurt (14:15 from July 2022). The fixing on the announcement day therefore
cannot reflect the surprise, and the response is measured at the next fixing. Notebook 02 tests this
with placebo windows before and after the response.

## Data

The raw data are not included and must be obtained from the providers and placed in `data/raw/`:

| File | Content | Source |
|---|---|---|
| `titluri_de_stat_ro.xlsx` | Daily BNR fixing, bid and ask, 6M–10Y | National Bank of Romania |
| `ECB_surprise_shocks.xlsx` | Intraday surprises around ECB announcements | Euro Area Monetary Policy Event-Study Database (Altavilla et al., 2019), published by the ECB |
| `jk_shocks_official.csv` | Monetary policy and information shocks | Jarociński and Karadi, ECB shock series update (`shocks_ecb_mpd_me_d.csv`) |
| `robid_robor_daily.xlsx` | Daily ROBID and ROBOR fixing, 11:00 Bucharest | BNR interactive database: Piețe financiare → Piața monetară interbancară → ROBID - ROBOR |
| `bnr_fx_daily.xlsx` | Daily BNR reference exchange rates, including EUR/RON, about 13:00 Bucharest | BNR interactive database: Piața valutară interbancară → Cursul de schimb al pieței valutare → serii zilnice |

Notebook 07 also uses two public series, which `src/downloads.py` downloads into `data/external/`
on first use: the daily 10Y German government bond yield from the Bundesbank time series database,
and US release dates from the FRED release calendar (API key required, see above). They are not
included either; `data/external/README.md` lists the series and sources.

## Structure

```
src/
  config.py          paths
  data_helpers.py    BNR fixing, event matching, curve factors
  shock_helpers.py   EA-MPD loading, Altavilla-style factors, Jarocinski-Karadi shocks
  econometrics.py    OLS with HC0/HC1/HC3 and clustered standard errors, Wald tests
  figures.py         figures for the paper
  downloads.py       Bundesbank and FRED downloads
notebooks/
  01_build_analysis_data.ipynb   data construction and checks
  02_timing_validation.ipynb     response and placebo windows
  03_baseline_results.ipynb      baseline regressions
  04_yield_curve_results.ipynb   level, slope and curvature
  05_robustness.ipynb            leave-one-out, exclusions, regimes, joint tests
  06_mechanism.ipynb             euro area yields and the Romanian-German differential
  07_extensions.ipynb            JK rotation set, permutation inference, common window,
                                 US releases
  08_dynamics.ipynb              placebo windows for MP and CBI, local projections,
                                 influence of 12 March 2020, stale quotes
  09_money_market_fx.ipynb       ROBOR and EUR/RON as outcomes
data/processed/   tables/   figures/   outputs
```

## Running

Tested with Python 3.15. The pinned versions in `requirements.txt` need Python 3.15.

```
python3.15 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Run the notebooks in order, 01 to 09. Notebook 01 writes the analysis panel used by the others. Each
notebook checks its estimates against the reported values and stops with an error if they differ.

## Main results

Coefficients in basis points per basis point of shock, 135 events. t-statistics in parentheses:
HC0 / HC3. HC3 adjusts for high-leverage events and is the more conservative of the two.

| | 12M | 3Y | 5Y | 10Y |
|---|---|---|---|---|
| Information shock | −0.413 (−2.56 / −2.23) | −0.566 (−2.71 / −2.37) | −0.625 (−2.74 / −2.42) | −0.817 (−3.51 / −3.06) |
| Monetary policy shock | 0.565 (1.57 / 1.27) | 0.705 (1.58 / 1.28) | 0.691 (1.55 / 1.26) | 0.714 (1.81 / 1.47) |

- Positive information shocks lower Romanian yields at all maturities. A one standard deviation shock
  (3.11 bp) lowers the 10Y yield by 2.54 bp.
- Equality of the two coefficients is rejected at 5% at every maturity under HC0 (10Y: p = 0.004),
  but only at 10Y under HC3 (p = 0.018; 12M–5Y: p = 0.066–0.098).
- The 10Y information-shock coefficient is negative and significant in all 135 leave-one-out
  regressions (range −0.876 to −0.677), under HC0 and HC3 (HC3 t from −3.34 to −2.62).
- The coefficient differs across policy regimes (Wald test, HC3: p = 0.0007). It is −0.19 in
  2011–2014 and −1.73 in 2022–2025 (10Y).
- The response continues after the first fixing. The post window is a valid placebo for the raw
  OIS surprise but not for the information shock (10Y: −0.43, HC3 t = −2.14). In local projections
  the cumulative 10Y response peaks around four fixings after the response (−2.18, HC3 t = −2.48)
  and partly reverses afterwards.
- The result depends on the choice of rotation within the JK sign-restricted set. The 10Y
  coefficient is negative over the whole admissible arc and significant over about three quarters
  of it, but not near its lower end. The poor man's split, which does not depend on the rotation,
  gives −0.738 (HC0 t = −3.53).
- The size of the monetary policy coefficient is largely driven by 12 March 2020. Without that
  event the 10Y MP coefficient falls from 0.714 to 0.261 and R² from 0.28 to 0.17, while the
  information-shock coefficient remains significant (−0.677, HC3 t = −3.34).
- Italian and Spanish 10Y yields also fall after positive information shocks, while the German 10Y
  estimate is close to zero. This is consistent with a sovereign risk-premium channel, which the data
  used here do not identify.
- ROBOR (1M–12M) and EUR/RON do not respond significantly to the information shock (EUR/RON:
  −1.40, HC3 t = −1.57). Only in 2011–2014, when the leu was most flexible, is a positive information
  shock associated with an appreciation of the leu (−2.68, HC3 t = −2.00). The bond-yield response is
  therefore not mirrored by the money market and only weakly by the exchange rate. ROBOR 3M also
  moves in the pre-announcement window, so ROBOR changes around ECB meetings contain other news.

## Licence

The code is released under the MIT Licence; see `LICENSE`. The licence covers the code only. The
raw data in `data/raw/` are not redistributed and are not covered by it: the BNR series, the EA-MPD
workbook and the published Jarociński–Karadi shocks remain subject to their providers' terms. The
public series downloaded into `data/external/` (Bundesbank yields, FRED release dates) are not
redistributed either and remain subject to the Bundesbank and FRED terms.

## References

Altavilla, C., Brugnolini, L., Gürkaynak, R. S., Motto, R. and Ragusa, G. (2019). Measuring euro area
monetary policy. Journal of Monetary Economics, 108, 162–179.

Jarociński, M. and Karadi, P. (2020). Deconstructing monetary policy surprises: the role of
information shocks. American Economic Journal: Macroeconomics, 12(2), 1–43.
