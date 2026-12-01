"""Weather and road surface: does bad weather make collisions more severe?

Collisions are grouped by the DfT weather_conditions and
road_surface_conditions codes.

Weather: fine (1), raining (2), snowing (3, 6), high winds (4, 5), fog or
mist (7). "Other" (8), "unknown" (9) and missing (-1) are dropped.
Road surface: dry (1), wet or damp (2), snow (3), frost or ice (4). Flood
(5) and unknown/missing (9, -1) are dropped.

Honest caveats, also on the image: this is severity per collision given
that a collision was reported, not the chance of a collision. Bad weather
changes how much people drive and how fast, and it changes how many
collisions happen, none of which is measured here. A group with a similar
share to dry weather does not mean the weather is harmless.

Groups with fewer than MIN_N collisions are dropped. Descriptive only:
never fed to the model.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import roadrisk as rr
import whorisk as wh

DATA_DIR = Path(__file__).parent / "data"
YEARS = rr.YEARS
WEATHER = {1: "Fine", 2: "Raining", 3: "Snowing", 6: "Snowing",
           4: "High winds", 5: "High winds", 7: "Fog or mist"}
SURFACE = {1: "Dry", 2: "Wet or damp", 3: "Snow", 4: "Frost or ice"}
WEATHER_ORDER = ["Fine", "Raining", "High winds", "Snowing", "Fog or mist"]
SURFACE_ORDER = ["Dry", "Wet or damp", "Frost or ice", "Snow"]
MIN_N = 500


def load_collisions(years: tuple = YEARS, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Collisions with severity, weather group and road-surface group."""
    frames = []
    for y in years:
        p = data_dir / f"collision_{y}.csv"
        if not p.exists():
            wh.download("collision", years=years)
        frames.append(pd.read_csv(p, usecols=["collision_severity", "weather_conditions",
                                              "road_surface_conditions"]))
    col = pd.concat(frames, ignore_index=True)
    col["weather"] = col["weather_conditions"].map(WEATHER)
    col["surface"] = col["road_surface_conditions"].map(SURFACE)
    col["ksi"] = col["collision_severity"].isin([1, 2])
    return col


def _wilson(k: float, n: float):
    p = k / n
    z = 1.96
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, centre - half, centre + half


def share_table(col: pd.DataFrame, by: str, order: list, min_n: int = MIN_N) -> pd.DataFrame:
    """KSI share per group of column `by` with Wilson intervals; rows with a
    missing group are ignored and groups under min_n collisions are dropped."""
    rows = []
    for key, g in col.dropna(subset=[by]).groupby(by):
        if len(g) < min_n:
            continue
        p, low, high = _wilson(int(g["ksi"].sum()), len(g))
        rows.append({by: key, "collisions": len(g), "ksi_share": p, "low": low, "high": high})
    out = pd.DataFrame(rows)
    out[by] = pd.Categorical(out[by], categories=order, ordered=True)
    return out.sort_values(by).reset_index(drop=True)


def chart_weather(w: pd.DataFrame, s: pd.DataFrame, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 3.9))
    for ax, g, col, title, color in ((a1, w, "weather", "By weather", "#55a868"),
                                     (a2, s, "surface", "By road surface", "#4c72b0")):
        x = [str(v) for v in g[col]]
        ax.bar(x, g["ksi_share"] * 100, color=color,
               yerr=[(g["ksi_share"] - g["low"]) * 100, (g["high"] - g["ksi_share"]) * 100],
               capsize=3)
        for i, n in enumerate(g["collisions"]):
            ax.text(i, 1, f"n={n:,}", ha="center", va="bottom", fontsize=7, color="white")
        ax.set_title(title)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(axis="x", labelsize=8)
    a1.set_ylabel("% of collisions fatal/serious")
    fig.suptitle("Weather shifts the fatal/serious share of collisions by only a few points, 2021-2023")
    fig.text(0.01, 0.005,
             "Severity per collision, not chance of a collision: weather also changes how many collisions happen and how people\n"
             "drive, none of which is measured here. Groups under 500 collisions dropped; 'other' and 'unknown' dropped.\n"
             "Intervals: 95% Wilson. Source: DfT STATS19 collision data 2021-2023 (OGL v3.0).",
             fontsize=7.5, color="0.35")
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    out = Path(__file__).parent / "outputs"
    out.mkdir(exist_ok=True)
    col = load_collisions()
    w = share_table(col, "weather", WEATHER_ORDER)
    s = share_table(col, "surface", SURFACE_ORDER)
    for g, c in ((w, "weather"), (s, "surface")):
        for _, r in g.iterrows():
            print(f"{r[c]:>12}: {r['ksi_share'] * 100:.1f}% KSI (n={r['collisions']:,})")
    chart_weather(w, s, out / "weather_severity.png")


if __name__ == "__main__":
    main()
