"""Urban vs rural: how much more severe is a collision on a rural road?

Most collisions happen in urban areas, but the serious ones lean rural.
This view measures both sides of that: the fatal/serious (KSI) share of
collisions on urban vs rural roads per year, and the same split by speed
limit band, which is where most of the gap comes from.

urban_or_rural_area codes: 1 urban, 2 rural (3 unallocated and -1 missing
are dropped - together well under 0.1% of collisions).

Honest caveats, also on the image: this is severity per collision, not risk
per mile driven - there is no urban/rural traffic exposure split in the
traffic data, so nothing here says rural driving is more dangerous per mile.
And the recording change (see recording.py) can move these shares a little
between years.

Descriptive only: never fed to the model.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import roadrisk as rr
import whorisk as wh

DATA_DIR = Path(__file__).parent / "data"
YEARS = rr.YEARS

AREA_NAMES = {1: "Urban", 2: "Rural"}
SPEED_BANDS = [("30 mph or less", lambda s: s <= 30),
               ("40-50 mph", lambda s: (s >= 40) & (s <= 50)),
               ("60 mph or more", lambda s: s >= 60)]
MIN_N = 500


def load_collisions(years: tuple = YEARS, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Collisions with year, severity, urban/rural code and speed limit."""
    frames = []
    for y in years:
        p = data_dir / f"collision_{y}.csv"
        if not p.exists():
            wh.download("collision", years=years)
        d = pd.read_csv(p, usecols=["collision_severity", "urban_or_rural_area",
                                    "speed_limit"])
        d["year"] = y
        frames.append(d)
    col = pd.concat(frames, ignore_index=True)
    col = col[col["urban_or_rural_area"].isin([1, 2])]
    col = col[col["speed_limit"] > 0]
    col["area"] = col["urban_or_rural_area"].map(AREA_NAMES)
    col["ksi"] = col["collision_severity"].isin([1, 2])
    return col


def _wilson(k: float, n: float):
    p = k / n
    z = 1.96
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, centre - half, centre + half


def _share_row(n: int, k: int, **extra) -> dict:
    p, low, high = _wilson(k, n)
    return {"collisions": n, "ksi": k, "ksi_share": p,
            "low": low, "high": high, **extra}


def area_table(col: pd.DataFrame) -> pd.DataFrame:
    """Per (year, area): collisions and KSI share with Wilson intervals."""
    rows = []
    for (y, area), g in col.groupby(["year", "area"]):
        rows.append(_share_row(len(g), int(g["ksi"].sum()), year=y, area=area))
    return pd.DataFrame(rows)


def speed_table(col: pd.DataFrame, min_n: int = MIN_N) -> pd.DataFrame:
    """Per (speed band, area), all years pooled: KSI share with Wilson
    intervals. Bands with fewer than min_n collisions are dropped."""
    rows = []
    for band, mask_fn in SPEED_BANDS:
        in_band = col[mask_fn(col["speed_limit"])]
        for area, g in in_band.groupby("area"):
            if len(g) < min_n:
                continue
            rows.append(_share_row(len(g), int(g["ksi"].sum()),
                                   band=band, area=area))
    out = pd.DataFrame(rows)
    order = [b for b, _ in SPEED_BANDS]
    out["band"] = pd.Categorical(out["band"], categories=order, ordered=True)
    return out.sort_values(["band", "area"]).reset_index(drop=True)


def chart_urbanrural(area_g: pd.DataFrame, speed_g: pd.DataFrame,
                     out_path: Path) -> None:
    """Two panels: KSI share urban vs rural by year; by speed-limit band."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    years = sorted(area_g["year"].unique())
    colors = {"Urban": "#4c72b0", "Rural": "#c44e52"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 3.8))

    w = 0.36
    xpos = np.arange(len(years))
    for i, area in enumerate(("Urban", "Rural")):
        sub = area_g[area_g["area"] == area].set_index("year").reindex(years)
        a1.bar(xpos + (i - 0.5) * w, sub["ksi_share"] * 100, w,
               yerr=[(sub["ksi_share"] - sub["low"]) * 100,
                     (sub["high"] - sub["ksi_share"]) * 100],
               capsize=3, color=colors[area], label=area)
    a1.set_xticks(xpos, [str(y) for y in years])
    a1.set_title("Fatal/serious share of collisions, by year")
    a1.set_ylabel("% of collisions fatal/serious")
    a1.set_ylim(bottom=0)
    a1.legend()

    bands = [b for b, _ in SPEED_BANDS]
    xpos2 = np.arange(len(bands))
    for i, area in enumerate(("Urban", "Rural")):
        sub = speed_g[speed_g["area"] == area].set_index("band").reindex(bands)
        a2.bar(xpos2 + (i - 0.5) * w, sub["ksi_share"] * 100, w,
               yerr=[(sub["ksi_share"] - sub["low"]) * 100,
                     (sub["high"] - sub["ksi_share"]) * 100],
               capsize=3, color=colors[area], label=area)
    a2.set_xticks(xpos2, bands, fontsize=8)
    a2.set_title("...and by speed limit, 2021-2023 pooled")
    a2.set_ylim(bottom=0)
    a2.legend()

    for a in (a1, a2):
        a.grid(axis="y", alpha=0.3)
    fig.suptitle("A rural collision is far more likely to kill or seriously injure, "
                 "and speed is most of why")
    fig.text(0.01, 0.005,
             "Severity per collision, not risk per mile: no urban/rural traffic-exposure split exists in the traffic data.\n"
             "Intervals: 95% Wilson. Source: DfT STATS19 collision data 2021-2023 (OGL v3.0).",
             fontsize=7.5, color="0.35")
    fig.tight_layout(rect=(0, 0.09, 1, 0.95))
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    out_dir = Path(__file__).parent / "outputs"
    out_dir.mkdir(exist_ok=True)
    col = load_collisions()
    area_g = area_table(col)
    speed_g = speed_table(col)
    for _, r in area_g.iterrows():
        print(f"{int(r['year'])} {r['area']:>5}: {r['collisions']:>7,} collisions, "
              f"KSI share {r['ksi_share'] * 100:.1f}%")
    for _, r in speed_g.iterrows():
        print(f"{r['band']:>15} {r['area']:>5}: KSI share {r['ksi_share'] * 100:.1f}% "
              f"(n={r['collisions']:,})")
    chart_urbanrural(area_g, speed_g, out_dir / "urban_rural_severity.png")
    print("wrote", out_dir / "urban_rural_severity.png")


if __name__ == "__main__":
    main()
