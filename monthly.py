"""Calendar months: when collisions happen, and how severe they are.

The day-of-week view (weekday.py) showed weekends are more often severe.
This view asks the same pair of questions for the calendar month: which
months carry the most reported collisions, and in which months a reported
collision is most likely to be fatal or serious.

The two answers differ. Volume is lowest in winter (February carries about
two thirds of a peak month's collisions) and broadly high May to November.
Severity moves the other way round: the KSI share is lowest in January and
February and peaks in August. The pattern repeats in each of 2021, 2022
and 2023 separately, so it is not one odd year.

Honest caveats, also on the image: counts are reported collisions and are
not adjusted for monthly traffic, so a busy month is not necessarily a more
dangerous one to drive in. The severity share is a share of reported
collisions, not risk per mile. A plausible driver of the summer severity
peak is the traffic mix (more motorcycles, cycles and pedestrians, whose
casualties are more often serious per the who-gets-hurt view); that is not
tested here. Severity recording changed over these years (recording.py),
which raises all months rather than moving one.

Descriptive only: never fed to the model.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import roadrisk as rr

DATA_DIR = Path(__file__).parent / "data"
YEARS = rr.YEARS
MIN_N = 1000
MONTH_NAMES = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
               7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"}


def load_collisions(years: tuple = YEARS, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Collisions with year, calendar month and a KSI flag."""
    frames = []
    for y in years:
        p = data_dir / f"collision_{y}.csv"
        if not p.exists():
            rr.download(years=years, data_dir=data_dir)
        d = pd.read_csv(p, usecols=["date", "collision_severity"], low_memory=False)
        d["year"] = y
        frames.append(d)
    col = pd.concat(frames, ignore_index=True)
    col["month"] = pd.to_datetime(col["date"], format="%d/%m/%Y", errors="coerce").dt.month
    col = col.dropna(subset=["month"])
    col["month"] = col["month"].astype(int)
    col = col[col["collision_severity"].isin([1, 2, 3])]
    col["ksi"] = col["collision_severity"].isin([1, 2])
    return col


def _wilson(k: float, n: float):
    p = k / n
    z = 1.96
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5 / denom
    return p, centre - half, centre + half


def month_table(col: pd.DataFrame, min_n: int = MIN_N) -> pd.DataFrame:
    """Per calendar month: collisions, KSI share and 95% Wilson interval."""
    rows = []
    for m in range(1, 13):
        g = col[col["month"] == m]
        n = len(g)
        if n < min_n:
            continue
        p, lo, hi = _wilson(float(g["ksi"].sum()), n)
        rows.append({"month": m, "name": MONTH_NAMES[m], "collisions": n,
                     "ksi_share": p, "low": lo, "high": hi})
    return pd.DataFrame(rows)


def year_check(col: pd.DataFrame) -> pd.DataFrame:
    """KSI share by (year, month), to confirm the season repeats every year."""
    rows = []
    for (y, m), g in col.groupby(["year", "month"]):
        rows.append({"year": int(y), "month": int(m), "name": MONTH_NAMES[int(m)],
                     "collisions": len(g), "ksi_share": float(g["ksi"].mean())})
    return pd.DataFrame(rows).sort_values(["year", "month"]).reset_index(drop=True)


def chart_months(t: pd.DataFrame, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.arange(len(t))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    a1.bar(x, t["collisions"], color="#4c72b0")
    a1.set_title("Reported collisions per month")
    a1.set_ylabel("collisions, 2021-2023 pooled")
    a2.bar(x, t["ksi_share"] * 100, color="#c44e52",
           yerr=[np.maximum((t["ksi_share"] - t["low"]) * 100, 0),
                 np.maximum((t["high"] - t["ksi_share"]) * 100, 0)], capsize=3)
    pooled = (t["collisions"] * t["ksi_share"]).sum() / t["collisions"].sum()
    a2.axhline(pooled * 100, color="0.35", ls="--", lw=1)
    a2.text(len(t) - 0.4, pooled * 100 + 0.3, f"pooled {pooled * 100:.1f}%",
            fontsize=7.5, color="0.35", ha="right")
    a2.set_title("Share fatal or serious")
    a2.set_ylabel("% of reported collisions (95% Wilson)")
    top = max((t["high"] * 100).max(), pooled * 100) * 1.35
    a2.set_ylim(0, top)
    for a in (a1, a2):
        a.set_xticks(x)
        a.set_xticklabels(t["name"], fontsize=8)
        a.set_xlim(-0.6, len(t) - 0.4)
        a.grid(axis="y", alpha=0.3)
    a1.set_ylim(0, t["collisions"].max() * 1.15)
    fig.suptitle("Collisions are fewest in winter, most severe in summer, 2021-2023")
    fig.text(0.01, 0.005,
             "Counts are reported collisions, not adjusted for monthly traffic: a busy month is not necessarily more dangerous per mile. Severity\n"
             "share is of reported collisions. The summer severity peak repeats in each of 2021, 2022 and 2023. Severity recording changed over these\n"
             "years, which raises all months together. Source: DfT STATS19 2021-2023 (OGL v3.0).",
             fontsize=7.5, color="0.35")
    fig.tight_layout(rect=(0, 0.11, 1, 0.94))
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    out = Path(__file__).parent / "outputs"
    out.mkdir(exist_ok=True)
    col = load_collisions()
    t = month_table(col)
    for _, r in t.iterrows():
        print(f"{r['name']}: {r['collisions']:>6,} collisions, KSI {r['ksi_share'] * 100:.1f}%")
    y = year_check(col)
    for yr, g in y.groupby("year"):
        lo = g.loc[g["ksi_share"].idxmin()]
        hi = g.loc[g["ksi_share"].idxmax()]
        print(f"{yr}: lowest {lo['name']} {lo['ksi_share'] * 100:.1f}%, "
              f"highest {hi['name']} {hi['ksi_share'] * 100:.1f}%")
    chart_months(t, out / "monthly_severity.png")


if __name__ == "__main__":
    main()
