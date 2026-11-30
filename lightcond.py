"""Daylight and darkness: how severity per collision changes with the light.

Collisions are grouped by the DfT light_conditions code:
daylight (1), darkness with street lights lit (4), and darkness with no
working lighting (5 lights unlit, 6 no street lighting). Code 7 (darkness,
lighting unknown) and -1 (missing) are dropped: together about 2% of
collisions.

Two panels: the fatal/serious (KSI) share of collisions per light group,
2021-2023 pooled, and the same split for urban and rural roads separately,
because dark unlit roads are mostly rural and rural roads are more severe
at any hour (see urbanrural.py).

Honest caveats, also on the image: severity per collision, not risk per
mile; there is no traffic-by-hour exposure here, so nothing says driving in
the dark is riskier per mile. Few cars are on unlit roads at night, so the
raw share cannot separate lighting from speed, road type and who is driving.

Descriptive only: never fed to the model.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import roadrisk as rr
import whorisk as wh

DATA_DIR = Path(__file__).parent / "data"
YEARS = rr.YEARS
GROUPS = {1: "Daylight", 4: "Dark, street lights lit",
          5: "Dark, lights unlit or none", 6: "Dark, lights unlit or none"}
ORDER = ["Daylight", "Dark, street lights lit", "Dark, lights unlit or none"]
AREA_NAMES = {1: "Urban", 2: "Rural"}
MIN_N = 500


def load_collisions(years: tuple = YEARS, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Collisions with severity, urban/rural area and light group."""
    frames = []
    for y in years:
        p = data_dir / f"collision_{y}.csv"
        if not p.exists():
            wh.download("collision", years=years)
        frames.append(pd.read_csv(p, usecols=["collision_severity", "urban_or_rural_area",
                                              "light_conditions"]))
    col = pd.concat(frames, ignore_index=True)
    col["light"] = col["light_conditions"].map(GROUPS)
    col = col.dropna(subset=["light"])
    col["area"] = col["urban_or_rural_area"].map(AREA_NAMES)
    col["ksi"] = col["collision_severity"].isin([1, 2])
    return col


def _wilson(k: float, n: float):
    p = k / n
    z = 1.96
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, centre - half, centre + half


def light_table(col: pd.DataFrame, by_area: bool = False, min_n: int = MIN_N) -> pd.DataFrame:
    """KSI share per light group (optionally per area) with Wilson intervals.
    Groups with fewer than min_n collisions are dropped."""
    if by_area:
        col = col.dropna(subset=["area"])
    keys = ["light", "area"] if by_area else ["light"]
    rows = []
    for key, g in col.groupby(keys):
        if len(g) < min_n:
            continue
        p, low, high = _wilson(int(g["ksi"].sum()), len(g))
        k = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(keys, k)), "collisions": len(g),
                     "ksi_share": p, "low": low, "high": high})
    out = pd.DataFrame(rows)
    out["light"] = pd.Categorical(out["light"], categories=ORDER, ordered=True)
    return out.sort_values(keys).reset_index(drop=True)


def chart_light(overall: pd.DataFrame, by_area: pd.DataFrame, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"Urban": "#4c72b0", "Rural": "#c44e52"}
    short = ["Daylight", "Dark, lit", "Dark, unlit/none"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 3.9))
    o = overall.set_index("light").reindex(ORDER)
    a1.bar(short, o["ksi_share"] * 100, color="#8172b3",
           yerr=[(o["ksi_share"] - o["low"]) * 100, (o["high"] - o["ksi_share"]) * 100], capsize=3)
    a1.set_title("All roads")
    a1.set_ylabel("% of collisions fatal/serious")
    w = 0.36
    x = np.arange(len(ORDER))
    for i, area in enumerate(("Urban", "Rural")):
        s = by_area[by_area["area"] == area].set_index("light").reindex(ORDER)
        a2.bar(x + (i - 0.5) * w, s["ksi_share"] * 100, w, color=colors[area], label=area, capsize=3,
               yerr=[(s["ksi_share"] - s["low"]) * 100, (s["high"] - s["ksi_share"]) * 100])
    a2.set_xticks(x, short)
    a2.set_title("Urban and rural separately")
    a2.legend()
    for a in (a1, a2):
        a.set_ylim(bottom=0)
        a.grid(axis="y", alpha=0.3)
        a.tick_params(axis="x", labelsize=8)
    fig.suptitle("Collisions on unlit roads in the dark are the most severe, 2021-2023")
    fig.text(0.01, 0.005,
             "Severity per collision, not risk per mile: no traffic-by-hour exposure exists here. Lighting is tangled\n"
             "with speed and road type, so this does not show lighting causes the gap. Unlit/none excludes 'lighting unknown'.\n"
             "Intervals: 95% Wilson. Source: DfT STATS19 collision data 2021-2023 (OGL v3.0).",
             fontsize=7.5, color="0.35")
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    out = Path(__file__).parent / "outputs"
    out.mkdir(exist_ok=True)
    col = load_collisions()
    o, a = light_table(col), light_table(col, by_area=True)
    for _, r in o.iterrows():
        print(f"{r['light']:>28}: {r['ksi_share'] * 100:.1f}% KSI (n={r['collisions']:,})")
    for _, r in a.iterrows():
        print(f"{r['light']:>28} {r['area']:>5}: {r['ksi_share'] * 100:.1f}% (n={r['collisions']:,})")
    chart_light(o, a, out / "light_conditions.png")


if __name__ == "__main__":
    main()
