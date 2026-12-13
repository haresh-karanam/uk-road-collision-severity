"""Collision severity by number of vehicles involved, crossed with urban/rural.

number_of_vehicles is one of the model features (roadrisk.NUMERIC): this
view is the descriptive read behind it. It groups reported collisions into
single-vehicle, two-vehicle and three-or-more collisions, then shows the
fatal-or-serious (KSI) share of each group separately on urban and rural
roads.

The pattern: single-vehicle collisions are the most severe group on both
urban and rural roads, and rural roads are more severe at every vehicle
count. The single-vehicle premium over two-vehicle collisions is around
thirteen points on urban roads and nine on rural ones. Two-vehicle
collisions are the least severe group in both areas; adding a third
vehicle raises severity a little on each.

Honest caveats, also on the image: this is the severity of reported
collisions, not risk per mile. Single-vehicle collisions are a selected
set - more often rural, on faster roads and more often involving a
vulnerable road user - so the premium cannot be read as the effect of
vehicle count itself. number_of_vehicles counts every vehicle recorded as
involved, including parked ones, and a collision with many vehicles can
still injure only one person. Severity recording changed over 2021-2023
(recording.py).
"""
from pathlib import Path

import numpy as np
import pandas as pd

import roadrisk as rr

DATA_DIR = Path(__file__).parent / "data"
YEARS = rr.YEARS
MIN_N = 500

GROUPS = {1: "1 vehicle", 2: "2 vehicles"}
ORDER = ["1 vehicle", "2 vehicles", "3 or more"]
AREAS = {1: "Urban", 2: "Rural"}
AREA_ORDER = ["Urban", "Rural"]


def load_collisions(years: tuple = YEARS, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Collisions with a vehicle-count group, area label and a KSI flag."""
    frames = []
    for y in years:
        p = data_dir / f"collision_{y}.csv"
        if not p.exists():
            rr.download(years=years, data_dir=data_dir)
        frames.append(pd.read_csv(
            p, usecols=["collision_severity", "number_of_vehicles", "urban_or_rural_area"],
            low_memory=False))
    col = pd.concat(frames, ignore_index=True)
    n = pd.to_numeric(col["number_of_vehicles"], errors="coerce")
    col["group"] = n.map(GROUPS).fillna("3 or more")
    col.loc[~(n >= 1), "group"] = np.nan  # 0, negative and missing counts: no group
    col["area"] = col["urban_or_rural_area"].map(AREAS)
    col = col.dropna(subset=["group", "area"])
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


def count_table(col: pd.DataFrame, min_n: int = MIN_N) -> pd.DataFrame:
    """Per (area, vehicle-count group): collisions, KSI share and Wilson interval."""
    rows = []
    for (area, group), g in col.groupby(["area", "group"]):
        n = len(g)
        if n < min_n:
            continue
        p, lo, hi = _wilson(float(g["ksi"].sum()), n)
        rows.append({"area": str(area), "group": str(group), "collisions": n,
                     "ksi_share": p, "low": lo, "high": hi})
    return pd.DataFrame(rows)


def gap_table(t: pd.DataFrame) -> pd.DataFrame:
    """Per area: the single-vehicle minus two-vehicle KSI-share gap, in points."""
    p = t.pivot(index="area", columns="group", values="ksi_share").reindex(AREA_ORDER)
    out = pd.DataFrame({
        "area": p.index,
        "single_gap_pts": (p["1 vehicle"] - p["2 vehicles"]) * 100,
        "multi_gap_pts": (p["3 or more"] - p["2 vehicles"]) * 100,
    })
    return out.reset_index(drop=True)


def chart_vehcount(t: pd.DataFrame, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    areas = [a for a in AREA_ORDER if a in set(t["area"])]
    colors = {"1 vehicle": "#c44e52", "2 vehicles": "#4c72b0", "3 or more": "#8172b3"}
    x = np.arange(len(areas))
    width = 0.26
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for i, group in enumerate(ORDER):
        sub = t[t["group"] == group].set_index("area").reindex(areas)
        off = (i - 1) * width
        ax.bar(x + off, sub["ksi_share"] * 100, width, color=colors[group], label=group,
               yerr=[np.maximum((sub["ksi_share"] - sub["low"]) * 100, 0),
                     np.maximum((sub["high"] - sub["ksi_share"]) * 100, 0)], capsize=3)
        for xi, n in zip(x + off, sub["collisions"]):
            ax.text(xi, 0.8, f"{n / 1000:.0f}k" if n >= 1000 else str(int(n)),
                    ha="center", fontsize=7, color="white")
    ax.set_xticks(x)
    ax.set_xticklabels(areas)
    ax.set_ylabel("% of reported collisions fatal or serious")
    ax.set_ylim(0, (t["high"] * 100).max() * 1.18)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("Single-vehicle collisions are the most severe, urban and rural, 2021-2023")
    fig.text(0.01, 0.005,
             "Severity of reported collisions, not risk per mile. Single-vehicle collisions are a selected set (more often rural, on faster\n"
             "roads, more often involving a vulnerable road user), so the premium is not the measured effect of vehicle count. Vehicle count\n"
             "includes parked vehicles. White labels: collisions in the cell. Intervals: 95% Wilson. Source: DfT STATS19 2021-2023 (OGL v3.0).",
             fontsize=7.5, color="0.35")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    out = Path(__file__).parent / "outputs"
    out.mkdir(exist_ok=True)
    col = load_collisions()
    t = count_table(col)
    for area in AREA_ORDER:
        sub = t[t["area"] == area].set_index("group")
        print(f"{area:>6}: " + ", ".join(
            f"{g} {sub.loc[g, 'ksi_share'] * 100:.1f}% (n={int(sub.loc[g, 'collisions']):,})"
            for g in ORDER if g in sub.index))
    gap = gap_table(t)
    for _, r in gap.iterrows():
        print(f"{r['area']:>6}: single-vehicle premium {r['single_gap_pts']:+.1f} pts, "
              f"3+ vs 2 {r['multi_gap_pts']:+.1f} pts")
    chart_vehcount(t, out / "vehicle_count_severity.png")


if __name__ == "__main__":
    main()
