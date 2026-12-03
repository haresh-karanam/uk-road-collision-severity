"""Day of the week: when are collisions most frequent, and most severe?

Collisions are grouped by the DfT day_of_week code (1 Sunday ... 7 Saturday),
shown Monday first. Two panels: how many collisions were reported on each
day (2021-2023 pooled), and the fatal/serious (KSI) share of those
collisions with Wilson intervals.

The two panels tell different stories: collisions peak on Friday and are
fewest on Sunday, but weekend collisions are more often fatal or serious. The year-by-year shares
are also computed (year_table) so the pattern can be checked in each year,
not just pooled.

Honest caveats, also on the image: severity per collision, not risk per
mile. Weekends differ in the time of day, the mix of road users and how
much traffic there is, none of which is controlled here, so this does not
show the day itself is the cause. Counts are reported collisions only.

Descriptive only: never fed to the model.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import roadrisk as rr
import whorisk as wh

DATA_DIR = Path(__file__).parent / "data"
YEARS = rr.YEARS
DAY_NAMES = {2: "Mon", 3: "Tue", 4: "Wed", 5: "Thu", 6: "Fri", 7: "Sat", 1: "Sun"}
ORDER = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def load_collisions(years: tuple = YEARS, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Collisions with year, day name and the KSI flag."""
    frames = []
    for y in years:
        p = data_dir / f"collision_{y}.csv"
        if not p.exists():
            wh.download("collision", years=years)
        d = pd.read_csv(p, usecols=["collision_severity", "day_of_week"])
        d["year"] = y
        frames.append(d)
    col = pd.concat(frames, ignore_index=True)
    col["day"] = col["day_of_week"].map(DAY_NAMES)
    col = col.dropna(subset=["day"])
    col["ksi"] = col["collision_severity"].isin([1, 2])
    return col


def _wilson(k: float, n: float):
    p = k / n
    z = 1.96
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, centre - half, centre + half


def day_table(col: pd.DataFrame) -> pd.DataFrame:
    """Per day: collisions and KSI share with Wilson intervals, Monday first."""
    rows = []
    for day, g in col.groupby("day"):
        p, low, high = _wilson(int(g["ksi"].sum()), len(g))
        rows.append({"day": day, "collisions": len(g), "ksi_share": p, "low": low, "high": high})
    out = pd.DataFrame(rows)
    out["day"] = pd.Categorical(out["day"], categories=ORDER, ordered=True)
    return out.sort_values("day").reset_index(drop=True)


def year_table(col: pd.DataFrame) -> pd.DataFrame:
    """Per (year, day) KSI share, to check the pattern holds in each year."""
    g = col.groupby(["year", "day"])["ksi"].agg(["sum", "size"]).reset_index()
    g["ksi_share"] = g["sum"] / g["size"]
    g["day"] = pd.Categorical(g["day"], categories=ORDER, ordered=True)
    return g.sort_values(["year", "day"]).reset_index(drop=True)[["year", "day", "size", "ksi_share"]]


def chart_weekday(g: pd.DataFrame, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = [str(d) for d in g["day"]]
    weekend = ["#c44e52" if d in ("Sat", "Sun") else "#4c72b0" for d in x]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 3.8))
    a1.bar(x, g["collisions"] / 1000, color=weekend)
    a1.set_title("Reported collisions")
    a1.set_ylabel("thousands, 2021-2023")
    a2.bar(x, g["ksi_share"] * 100, color=weekend, capsize=3,
           yerr=[(g["ksi_share"] - g["low"]) * 100, (g["high"] - g["ksi_share"]) * 100])
    a2.set_title("Fatal/serious share of collisions")
    a2.set_ylabel("% of collisions fatal/serious")
    for a in (a1, a2):
        a.set_ylim(bottom=0)
        a.grid(axis="y", alpha=0.3)
    fig.suptitle("Weekend collisions are more often fatal or serious, 2021-2023")
    fig.text(0.01, 0.005,
             "Severity per collision, not risk per mile: weekends differ in time of day, road users and traffic, none controlled\n"
             "here, so this does not show the day itself is the cause. Intervals: 95% Wilson.\n"
             "Source: DfT STATS19 collision data 2021-2023 (OGL v3.0).",
             fontsize=7.5, color="0.35")
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    out = Path(__file__).parent / "outputs"
    out.mkdir(exist_ok=True)
    col = load_collisions()
    g = day_table(col)
    for _, r in g.iterrows():
        print(f"{r['day']}: {r['collisions']:>7,} collisions, KSI share {r['ksi_share'] * 100:.1f}%")
    y = year_table(col)
    for yr, d in y.groupby("year"):
        print(yr, " ".join(f"{r['day']} {r['ksi_share'] * 100:.1f}" for _, r in d.iterrows()))
    chart_weekday(g, out / "weekday_severity.png")


if __name__ == "__main__":
    main()
