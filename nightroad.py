"""Road class crossed with light: where does darkness raise severity?

The light-conditions view (lightcond.py) showed reported collisions in
darkness are more often fatal or serious, and the road-class view
(roadclass.py) showed severity by class. This view crosses the two: for
each road class, the KSI share in daylight, in darkness with street lights
lit, and in darkness where lights are unlit or there is no lighting.

The pattern is consistent: lit darkness is barely worse than daylight on
every class, while unlit darkness is much worse on every class - the jump
is around ten points or more from motorways to unclassified roads. So the
"dark" premium is really an "unlit road" premium.

Honest caveats, also on the image: this is the severity of reported
collisions, not risk per mile; night-time traffic differs in volume and
mix, and unlit roads are a selected set (more rural, often faster), so the
gap cannot be read as the effect of street lighting itself. Night cells
are much smaller than daylight cells, so their intervals are wider.
Severity recording changed over 2021-2023 (recording.py). A(M) roads
(first_road_class 2) are not in the DfT class grouping used by
roadclass.py and are left out here, as are unknown light codes.

Descriptive only: never fed to the model.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import roadrisk as rr
import roadclass as rcl
import lightcond as lc

DATA_DIR = Path(__file__).parent / "data"
YEARS = rr.YEARS
MIN_N = 500


def load_collisions(years: tuple = YEARS, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Collisions with road-class group, light group and a KSI flag."""
    frames = []
    for y in years:
        p = data_dir / f"collision_{y}.csv"
        if not p.exists():
            rr.download(years=years, data_dir=data_dir)
        frames.append(pd.read_csv(
            p, usecols=["collision_severity", "first_road_class", "light_conditions"],
            low_memory=False))
    col = pd.concat(frames, ignore_index=True)
    col["road_class"] = col["first_road_class"].map(rcl.CLASSES)
    col["light"] = col["light_conditions"].map(lc.GROUPS)
    col = col.dropna(subset=["road_class", "light"])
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


def night_table(col: pd.DataFrame, min_n: int = MIN_N) -> pd.DataFrame:
    """Per (road class, light group): collisions, KSI share and Wilson interval."""
    rows = []
    for (rc, light), g in col.groupby(["road_class", "light"]):
        n = len(g)
        if n < min_n:
            continue
        p, lo, hi = _wilson(float(g["ksi"].sum()), n)
        rows.append({"road_class": str(rc), "light": str(light), "collisions": n,
                     "ksi_share": p, "low": lo, "high": hi})
    return pd.DataFrame(rows)


def premium_table(t: pd.DataFrame) -> pd.DataFrame:
    """Per road class: the dark-minus-daylight KSI-share gap, in points."""
    p = t.pivot(index="road_class", columns="light", values="ksi_share").reindex(rcl.ORDER)
    out = pd.DataFrame({
        "road_class": p.index,
        "lit_gap_pts": (p["Dark, street lights lit"] - p["Daylight"]) * 100,
        "unlit_gap_pts": (p["Dark, lights unlit or none"] - p["Daylight"]) * 100,
    })
    return out.reset_index(drop=True)


def chart_nightroad(t: pd.DataFrame, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    classes = [c for c in rcl.ORDER if c in set(t["road_class"])]
    colors = {"Daylight": "#dd9f1c", "Dark, street lights lit": "#4c72b0",
              "Dark, lights unlit or none": "#c44e52"}
    labels = {"Daylight": "Daylight", "Dark, street lights lit": "Dark, lights lit",
              "Dark, lights unlit or none": "Dark, unlit or no lighting"}
    x = np.arange(len(classes))
    width = 0.26
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for i, light in enumerate(lc.ORDER):
        sub = t[t["light"] == light].set_index("road_class").reindex(classes)
        off = (i - 1) * width
        ax.bar(x + off, sub["ksi_share"] * 100, width, color=colors[light],
               label=labels[light],
               yerr=[np.maximum((sub["ksi_share"] - sub["low"]) * 100, 0),
                     np.maximum((sub["high"] - sub["ksi_share"]) * 100, 0)], capsize=3)
        for xi, n in zip(x + off, sub["collisions"]):
            ax.text(xi, 0.8, f"{n / 1000:.0f}k" if n >= 1000 else str(int(n)),
                    ha="center", fontsize=6.5, color="white")
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.set_ylabel("% of reported collisions fatal or serious")
    ax.set_ylim(0, (t["high"] * 100).max() * 1.18)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("The night-time severity jump is an unlit-road jump, on every road class, 2021-2023")
    fig.text(0.01, 0.005,
             "Severity of reported collisions, not risk per mile: night traffic differs in volume and mix, and unlit roads are a selected set (more\n"
             "rural, often faster), so the gap is not the measured effect of street lighting. White labels: collisions in the cell; night cells are much\n"
             "smaller, hence wider intervals. Intervals: 95% Wilson. Source: DfT STATS19 2021-2023 (OGL v3.0).",
             fontsize=7.5, color="0.35")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    out = Path(__file__).parent / "outputs"
    out.mkdir(exist_ok=True)
    t = night_table(load_collisions())
    for rc in rcl.ORDER:
        sub = t[t["road_class"] == rc].set_index("light")
        if len(sub) < 3:
            continue
        print(f"{rc:>13}: daylight {sub.loc['Daylight', 'ksi_share'] * 100:.1f}%, "
              f"lit dark {sub.loc['Dark, street lights lit', 'ksi_share'] * 100:.1f}%, "
              f"unlit dark {sub.loc['Dark, lights unlit or none', 'ksi_share'] * 100:.1f}%")
    prem = premium_table(t)
    for _, r in prem.iterrows():
        print(f"{r['road_class']:>13}: lit gap {r['lit_gap_pts']:+.1f} pts, "
              f"unlit gap {r['unlit_gap_pts']:+.1f} pts")
    chart_nightroad(t, out / "night_road_class.png")


if __name__ == "__main__":
    main()
