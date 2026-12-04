"""Publication figures for the paper and slides.

Each figure is saved as PNG and PDF.
"""
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import FIGURES_DIR

INK = "#222222"
MUTED = "#8a8a8a"
MP_COLOUR = "#1f4e79"     # monetary policy shock
CBI_COLOUR = "#c0762f"    # information shock
RO_COLOUR = "#3d3d3d"     # Romanian yield response
HIGHLIGHT = "#b22222"

# Policy regimes, same breakpoints as the regime analysis.
REGIMES = [
    ("2011-01-01", "2015-01-01", "2011–14\nsovereign debt crisis"),
    ("2015-01-01", "2020-01-01", "2015–19\nAPP, negative rates"),
    ("2020-01-01", "2022-01-01", "2020–21\npandemic, PEPP"),
    ("2022-01-01", "2026-01-01", "2022–25\ntightening cycle"),
]

# ECB announcement time, Frankfurt: 13:45 until 20 July 2022, 14:15 after.
_TIME_SWITCH = pd.Timestamp("2022-07-21")


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=9)


def _save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES_DIR / f"{name}.{ext}", dpi=300, bbox_inches="tight")


# ------------------------------------------------------------------------------
# Figure A: identification on one ECB day
# ------------------------------------------------------------------------------

def plot_identification_day(bnr, panel, event_date, maturity="10y", note=None,
                            name="identification_timeline"):
    """Romanian yield at the four fixings around one ECB announcement, with the
    pre, response and post changes."""
    event_date = pd.Timestamp(event_date)
    row = panel.loc[panel["date"] == event_date].iloc[0]
    fixes = bnr["date"].to_numpy()
    f = int(np.searchsorted(fixes, np.datetime64(event_date), side="right"))
    idx = [f - 2, f - 1, f, f + 1]
    dates = [pd.Timestamp(fixes[i]) for i in idx]
    y = bnr[f"mid_{maturity}"].to_numpy()[idx]

    # evenly spaced fixings; the announcement sits between F-1 and F
    x = np.arange(4.0)
    ann_hour = 14.25 if event_date >= _TIME_SWITCH else 13.75
    gap_days = (dates[2] - dates[1]).days
    x_ann = 1 + (ann_hour - 11) / (24 * gap_days)
    ann_label = "14:15" if ann_hour == 14.25 else "13:45"

    fig, ax = plt.subplots(figsize=(9, 5.2))
    _style(ax)

    lo, hi = y.min() - 0.12, y.max() + 0.10
    ax.axvspan(-0.4, x_ann, color="#f2f2f2", zorder=0)
    ax.text(-0.35, hi - 0.01, "Fixings predetermined\nwith respect to the surprise",
            fontsize=8.5, color=MUTED, va="top")
    ax.axvline(x_ann, color=HIGHLIGHT, linewidth=1.4, zorder=1)

    labels = ["pre  (placebo)", "dy  (response)", "post  (persistence)"]
    colours = [MUTED, HIGHLIGHT, MUTED]
    for k in range(3):
        ax.plot(x[k:k + 2], y[k:k + 2], color=colours[k] if k == 1 else RO_COLOUR,
                linewidth=2.4 if k == 1 else 1.6, zorder=2)
    ax.scatter(x, y, s=55, color="white", edgecolor=RO_COLOUR, linewidth=1.6, zorder=3)

    for k in range(3):
        bps = 100 * (y[k + 1] - y[k])
        xm = (x[k] + x[k + 1]) / 2
        ym = (y[k] + y[k + 1]) / 2
        ax.text(xm + (0.12 if k == 1 else 0), ym + 0.02, f"{labels[k]}\n{bps:+.1f} bp".replace("-", "−"),
                ha="left" if k == 1 else "center", va="bottom",
                fontsize=9.5, color=colours[k],
                fontweight="bold" if k == 1 else "normal")

    ticks = [f"F−2\n{d:%a %d %b}\n11:00" for d in dates[:1]] + \
            [f"F−1\n{dates[1]:%a %d %b}\n11:00", f"F\n{dates[2]:%a %d %b}\n11:00",
             f"F+1\n{dates[3]:%a %d %b}\n11:00"]
    ax.set_xticks(x, ticks)
    ax.set_xlim(-0.4, 3.4)
    ax.set_ylim(lo, hi)
    ax.set_ylabel(f"Romanian {maturity.upper()} yield, BNR mid fixing (%)", color=INK)

    box = (f"ECB announcement, {event_date:%d %b %Y}, {ann_label} Frankfurt\n"
           f"1Y OIS {row['ois_1y']:+.1f} bp, Euro Stoxx 50 {row['stoxx50']:+.2f}%\n"
           f"Information shock {row['jk_cbi']:+.1f} bp, monetary policy shock {row['jk_mp']:+.1f} bp")
    if note:
        box = note + "\n" + box
    ax.text(x_ann + 0.06, lo + 0.015, box, fontsize=8.5, color=INK, va="bottom",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor=HIGHLIGHT, linewidth=1))

    ax.set_title("Reading the response off the first fixing after the announcement",
                 loc="left", fontsize=12, color=INK, pad=12)
    fig.text(0.01, -0.02,
             "Fixings are struck at 11:00 Frankfurt; the ECB announces at 13:45 (14:15 from 21 July 2022). "
             "F is the first fixing able to reflect the surprise.\n"
             "Sources: National Bank of Romania; EA-MPD (Altavilla et al., 2019); "
             "Jarociński and Karadi (2020) decomposition.",
             fontsize=7.5, color=MUTED, va="top")
    fig.tight_layout()
    _save(fig, name)
    return fig


# ------------------------------------------------------------------------------
# Figure B: every event in the sample
# ------------------------------------------------------------------------------

def plot_event_map(panel, highlight=None, maturity="10y", name="event_map"):
    """Monetary policy shock, information shock and Romanian yield response for
    each ECB meeting, with policy regimes shaded. One event can be highlighted."""
    rows = [
        ("jk_mp", "Monetary policy\nshock (bp)", MP_COLOUR),
        ("jk_cbi", "Information\nshock (bp)", CBI_COLOUR),
        (f"dy_{maturity}", f"Romanian {maturity.upper()}\nresponse (bp)", RO_COLOUR),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True,
                             gridspec_kw=dict(hspace=0.12))
    d = panel["date"]

    for i, (ax, (col, label, colour)) in enumerate(zip(axes, rows)):
        _style(ax)
        for j, (a, b, _) in enumerate(REGIMES):
            if j % 2 == 0:
                ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color="#f4f4f4", zorder=0)
        ax.axhline(0, color=MUTED, linewidth=0.6, zorder=1)
        v = panel[col]
        ax.vlines(d, 0, v, color=colour, linewidth=1.3, zorder=2)
        ax.scatter(d, v, s=9, color=colour, zorder=3)
        if highlight is not None:
            h = panel.loc[panel["date"] == pd.Timestamp(highlight), col].iloc[0]
            ax.scatter([pd.Timestamp(highlight)], [h], s=60, facecolor="none",
                       edgecolor=HIGHLIGHT, linewidth=1.5, zorder=4)
        ax.set_ylabel(label, fontsize=9, color=INK)
        lim = np.nanmax(np.abs(v)) * 1.15
        ax.set_ylim(-lim, lim)

    for a, b, text in REGIMES:
        mid = pd.Timestamp(a) + (pd.Timestamp(b) - pd.Timestamp(a)) / 2
        axes[0].text(mid, 1.04, text, transform=axes[0].get_xaxis_transform(),
                     ha="center", va="bottom", fontsize=8.5, color=MUTED)

    if highlight is not None:
        hd = pd.Timestamp(highlight)
        hv = panel.loc[panel["date"] == hd, f"dy_{maturity}"].iloc[0]
        axes[2].annotate(f"{hd:%d %b %Y}", xy=(hd, hv), xytext=(-60, -4),
                         textcoords="offset points", fontsize=8, color=HIGHLIGHT,
                         ha="right", va="center",
                         arrowprops=dict(arrowstyle="-", color=HIGHLIGHT, lw=0.8))

    axes[-1].xaxis.set_major_locator(mdates.YearLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].set_xlim(pd.Timestamp("2010-11-01"), pd.Timestamp("2026-01-31"))

    fig.suptitle(f"{len(panel)} ECB meetings: shocks and the Romanian yield response",
                 x=0.125, ha="left", y=0.97, fontsize=12, color=INK)
    fig.text(0.125, 0.03,
             "Shocks: Jarociński–Karadi decomposition of the euro area surprise (published series). "
             "Response: change between the last fixing before\nand the first fixing after the announcement. "
             "Sources: National Bank of Romania; EA-MPD (Altavilla et al., 2019).",
             fontsize=7.5, color=MUTED, va="top")
    _save(fig, name)
    return fig
