"""DfT's severity adjustment, compared with the raw serious share.

Police forces record injury severity in two ways: officer judgement, and
injury-based systems (CRASH and similar) that classify more casualties as
serious. DfT publishes an adjusted severity for every collision: the
probability it would have been slight or serious had it been recorded on the
injury-based basis. The collision file carries these as
collision_adjusted_severity_serious and collision_adjusted_severity_slight.
Guide: https://www.gov.uk/government/publications/guide-to-severity-adjustments-for-reported-road-casualty-statistics/guide-to-severity-adjustments-for-reported-road-casualties-great-britain

Fatal collisions have both probabilities at zero; every other collision has
the two summing to one. So the adjusted fatal-or-serious (KSI) probability of
a collision is 1 - adjusted_slight. This view compares that with the raw KSI
share, per year and by recording system, to see how much of the rise in the
raw serious share the adjustment removes.

Honest caveats, also on the image: the adjusted figure is DfT's modelled
estimate, not an observation, and it rescales officer-judgement collisions
to the injury-based basis, so the adjusted level is higher than raw. Only the
change over time is comparable. No interval is drawn on the adjusted series:
it is a probability-weighted average and DfT does not publish its
uncertainty.

Descriptive only: never fed to the model (the project already excludes these
columns from the features to avoid leakage).
"""
from pathlib import Path

import numpy as np
import pandas as pd

import roadrisk as rr
import whorisk as wh

DATA_DIR = Path(__file__).parent / "data"
YEARS = rr.YEARS
COLS = ["collision_severity", "collision_adjusted_severity_slight",
        "collision_injury_based"]


def load_collisions(years: tuple = YEARS, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Collisions with year, raw KSI flag, adjusted KSI probability, system."""
    frames = []
    for y in years:
        p = data_dir / f"collision_{y}.csv"
        if not p.exists():
            wh.download("collision", years=years)
        d = pd.read_csv(p, usecols=COLS)
        d["year"] = y
        frames.append(d)
    col = pd.concat(frames, ignore_index=True)
    col = col[col["collision_adjusted_severity_slight"].between(0, 1)]
    col = col[col["collision_injury_based"].isin([0, 1])]
    col["raw_ksi"] = col["collision_severity"].isin([1, 2]).astype(float)
    # fatal collisions carry slight = 0, so they stay at probability 1
    col["adj_ksi"] = 1.0 - col["collision_adjusted_severity_slight"]
    col["system"] = col["collision_injury_based"].map({0: "Officer judgement", 1: "Injury-based"})
    return col


def _wilson(k: float, n: float):
    p = k / n
    z = 1.96
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, centre - half, centre + half


def year_table(col: pd.DataFrame) -> pd.DataFrame:
    """Per year: collisions, raw KSI share (Wilson interval), adjusted share."""
    rows = []
    for y, g in col.groupby("year"):
        p, low, high = _wilson(g["raw_ksi"].sum(), len(g))
        rows.append({"year": y, "collisions": len(g), "raw": p, "raw_low": low,
                     "raw_high": high, "adjusted": g["adj_ksi"].mean()})
    return pd.DataFrame(rows)


def system_table(col: pd.DataFrame) -> pd.DataFrame:
    """Per (year, recording system): raw and adjusted KSI share."""
    g = col.groupby(["year", "system"]).agg(
        collisions=("raw_ksi", "size"), raw=("raw_ksi", "mean"),
        adjusted=("adj_ksi", "mean")).reset_index()
    return g


def rise(table: pd.DataFrame, column: str) -> float:
    """Change in a share between the first and last year, in points."""
    t = table.sort_values("year")
    return float(t[column].iloc[-1] - t[column].iloc[0]) * 100


def chart_adjusted(yt: pd.DataFrame, st: pd.DataFrame, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    years = [str(y) for y in yt["year"]]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 3.9))
    a1.errorbar(years, yt["raw"] * 100, yerr=[(yt["raw"] - yt["raw_low"]) * 100,
                (yt["raw_high"] - yt["raw"]) * 100], marker="o", capsize=4,
                color="#4c72b0", label="Raw (as recorded)")
    a1.plot(years, yt["adjusted"] * 100, marker="s", color="#c44e52",
            label="DfT adjusted (injury-based basis)")
    a1.set_title("Fatal/serious share of collisions")
    a1.set_ylabel("% of collisions")
    a1.set_ylim(0, 30)
    a1.legend(loc="lower right", fontsize=8)

    w = 0.26
    x = np.arange(len(years))
    series = [("Officer judgement", "raw", "#9ab3d5", "Officer, raw"),
              ("Officer judgement", "adjusted", "#c44e52", "Officer, adjusted"),
              ("Injury-based", "raw", "#55a868", "Injury-based (adjusted = raw)")]
    for i, (system, col, color, label) in enumerate(series):
        s = st[st["system"] == system].sort_values("year")
        a2.bar(x + (i - 1) * w, s[col] * 100, w, color=color, label=label)
    a2.set_xticks(x, years)
    a2.set_title("By recording system")
    a2.set_ylim(0, 38)
    a2.legend(loc="upper left", fontsize=7, ncol=1)
    for a in (a1, a2):
        a.grid(axis="y", alpha=0.3)
    fig.suptitle("DfT's adjustment lifts the level but removes little of the rise, 2021-2023")
    fig.text(0.01, 0.005,
             "The adjusted series is DfT's modelled estimate, not an observation; only its change over time is comparable with raw.\n"
             "No interval is drawn on it: it is a probability-weighted average and DfT publishes no uncertainty. Raw intervals: 95% Wilson.\n"
             "Source: DfT STATS19 collision data 2021-2023, adjusted-severity columns (OGL v3.0).",
             fontsize=7.5, color="0.35")
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    out = Path(__file__).parent / "outputs"
    out.mkdir(exist_ok=True)
    col = load_collisions()
    yt, st = year_table(col), system_table(col)
    for _, r in yt.iterrows():
        print(f"{int(r['year'])}: raw {r['raw'] * 100:.2f}%  adjusted {r['adjusted'] * 100:.2f}%")
    print(f"rise 2021-2023: raw {rise(yt, 'raw'):+.2f} pts, adjusted {rise(yt, 'adjusted'):+.2f} pts")
    print(st.round(4).to_string(index=False))
    chart_adjusted(yt, st, out / "adjusted_severity.png")


if __name__ == "__main__":
    main()
