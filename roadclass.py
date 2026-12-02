"""Road class: how severe are collisions on motorways, A, B, C and minor roads?

Collisions are grouped by the DfT first_road_class code: motorway (1),
A road (3), B road (4), C road (5) and unclassified (6). The few A(M)
collisions (code 2, under 1,000 in three years) and missing codes are dropped.

Two panels: the fatal/serious (KSI) share of collisions per road class, and
the same split for urban and rural roads separately, because the road
classes differ a lot in how rural they are and rural roads are more severe
at any class (see urbanrural.py).

Honest caveats, also on the image: severity per collision, not risk per
mile; the traffic data used elsewhere in this project is not split by road
class here, so nothing says which class is more dangerous per mile driven.
Motorway collisions are a different mix of vehicles and speeds.

Groups under MIN_N collisions are dropped. Descriptive only: never fed to
the model.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import roadrisk as rr
import whorisk as wh

DATA_DIR = Path(__file__).parent / "data"
YEARS = rr.YEARS
CLASSES = {1: "Motorway", 3: "A road", 4: "B road", 5: "C road", 6: "Unclassified"}
ORDER = list(CLASSES.values())
AREA_NAMES = {1: "Urban", 2: "Rural"}
MIN_N = 500


def load_collisions(years: tuple = YEARS, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Collisions with severity, urban/rural area and road-class group."""
    frames = []
    for y in years:
        p = data_dir / f"collision_{y}.csv"
        if not p.exists():
            wh.download("collision", years=years)
        frames.append(pd.read_csv(p, usecols=["collision_severity", "urban_or_rural_area",
                                              "first_road_class"]))
    col = pd.concat(frames, ignore_index=True)
    col["road_class"] = col["first_road_class"].map(CLASSES)
    col = col.dropna(subset=["road_class"])
    col["area"] = col["urban_or_rural_area"].map(AREA_NAMES)
    col["ksi"] = col["collision_severity"].isin([1, 2])
    return col


def _wilson(k: float, n: float):
    p = k / n
    z = 1.96
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, centre - half, centre + half


def class_table(col: pd.DataFrame, by_area: bool = False, min_n: int = MIN_N) -> pd.DataFrame:
    """KSI share per road class (optionally per area) with Wilson intervals;
    groups under min_n collisions are dropped."""
    if by_area:
        col = col.dropna(subset=["area"])
    keys = ["road_class", "area"] if by_area else ["road_class"]
    rows = []
    for key, g in col.groupby(keys):
        if len(g) < min_n:
            continue
        p, low, high = _wilson(int(g["ksi"].sum()), len(g))
        k = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(keys, k)), "collisions": len(g),
                     "ksi_share": p, "low": low, "high": high})
    out = pd.DataFrame(rows)
    out["road_class"] = pd.Categorical(out["road_class"], categories=ORDER, ordered=True)
    return out.sort_values(keys).reset_index(drop=True)


def chart_roadclass(overall: pd.DataFrame, by_area: pd.DataFrame, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"Urban": "#4c72b0", "Rural": "#c44e52"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 3.9))
    o = overall.set_index("road_class").reindex(ORDER)
    a1.bar(ORDER, o["ksi_share"] * 100, color="#8172b3", capsize=3,
           yerr=[(o["ksi_share"] - o["low"]) * 100, (o["high"] - o["ksi_share"]) * 100])
    for i, n in enumerate(o["collisions"]):
        a1.text(i, 0.8, f"n={int(n):,}", ha="center", va="bottom", fontsize=7, color="white")
    a1.set_title("All roads")
    a1.set_ylabel("% of collisions fatal/serious")
    w = 0.36
    x = np.arange(len(ORDER))
    for i, area in enumerate(("Urban", "Rural")):
        s = by_area[by_area["area"] == area].set_index("road_class").reindex(ORDER)
        a2.bar(x + (i - 0.5) * w, s["ksi_share"] * 100, w, color=colors[area], label=area,
               capsize=3, yerr=[(s["ksi_share"] - s["low"]) * 100, (s["high"] - s["ksi_share"]) * 100])
    a2.set_xticks(x, ORDER)
    a2.set_title("Urban and rural separately")
    a2.legend()
    for a in (a1, a2):
        a.set_ylim(bottom=0)
        a.grid(axis="y", alpha=0.3)
        a.tick_params(axis="x", labelsize=8)
    fig.suptitle("Fatal/serious share of collisions by road class, 2021-2023")
    fig.text(0.01, 0.005,
             "Severity per collision, not risk per mile: no traffic split by road class is used here. Road classes differ in speed,\n"
             "vehicle mix and how rural they are. A(M) roads and groups under 500 collisions are dropped.\n"
             "Intervals: 95% Wilson. Source: DfT STATS19 collision data 2021-2023 (OGL v3.0).",
             fontsize=7.5, color="0.35")
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    out = Path(__file__).parent / "outputs"
    out.mkdir(exist_ok=True)
    col = load_collisions()
    o, a = class_table(col), class_table(col, by_area=True)
    for _, r in o.iterrows():
        print(f"{r['road_class']:>13}: {r['ksi_share'] * 100:.1f}% KSI (n={r['collisions']:,})")
    for _, r in a.iterrows():
        print(f"{r['road_class']:>13} {r['area']:>5}: {r['ksi_share'] * 100:.1f}% (n={r['collisions']:,})")
    chart_roadclass(o, a, out / "road_class_severity.png")


if __name__ == "__main__":
    main()
