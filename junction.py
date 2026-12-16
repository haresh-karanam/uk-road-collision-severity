"""Reported collision severity by historical STATS19 junction layout.

Use junction_detail_historic, which preserves roundabout, mini-roundabout and
slip-road codes that the converted junction_detail field merges into code 0.
Results describe severity among reported collisions, not risk or causal effects.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import roadrisk as rr

DATA_DIR = Path(__file__).parent / "data"
YEARS = rr.YEARS
MIN_N = 500

JUNCTIONS = {0: "Away from junction", 1: "Roundabout", 2: "Mini-roundabout",
             3: "T or staggered", 5: "Slip road", 6: "Crossroads",
             7: "More than 4 arms", 8: "Private drive", 9: "Other junction"}
ORDER = [JUNCTIONS[c] for c in (1, 2, 3, 5, 6, 7, 8, 9, 0)]


def prepare(col: pd.DataFrame) -> pd.DataFrame:
    """Map historic codes and retain collisions with known severity and layout."""
    col = col.assign(junction=col["junction_detail_historic"].map(JUNCTIONS))
    col = col[col["junction"].notna() & col["collision_severity"].isin([1, 2, 3])]
    return col.assign(ksi=col["collision_severity"].isin([1, 2]))


def load_collisions(years: tuple = YEARS, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load reported collisions with a junction group and a KSI flag."""
    frames = [pd.read_csv(p, usecols=["collision_severity", "junction_detail_historic"])
              for p in rr.download(years=years, data_dir=data_dir)]
    return prepare(pd.concat(frames, ignore_index=True))


def _wilson(k: float, n: float):
    p = k / n
    z = 1.96
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5 / denom
    return p, centre - half, centre + half


def junction_table(col: pd.DataFrame, min_n: int = MIN_N) -> pd.DataFrame:
    """Per junction group: collisions, KSI share and Wilson interval, in ORDER."""
    rows = []
    for name in ORDER:
        g = col[col["junction"] == name]
        n = len(g)
        if n < min_n:
            continue
        p, lo, hi = _wilson(float(g["ksi"].sum()), n)
        rows.append({"junction": name, "collisions": n,
                     "ksi_share": p, "low": lo, "high": hi})
    return pd.DataFrame(rows)


def gap_table(t: pd.DataFrame) -> pd.DataFrame:
    """Each group against 'Away from junction': the KSI-share gap in points."""
    base = t.set_index("junction")["ksi_share"]
    ref = base.get("Away from junction", np.nan)
    out = pd.DataFrame({"junction": base.index,
                        "gap_vs_not_at_junction_pts": (base - ref) * 100})
    return out.reset_index(drop=True)


def chart_junction(t: pd.DataFrame, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = t.iloc[::-1]  # barh draws bottom-up, so reverse to keep ORDER on top
    fig, ax = plt.subplots(figsize=(9, 5.7))
    colors = ["#8172b3" if j != "Away from junction" else "#c44e52" for j in t["junction"]]
    ax.barh(t["junction"], t["ksi_share"] * 100, color=colors, height=0.62,
            xerr=[np.maximum((t["ksi_share"] - t["low"]) * 100, 0),
                  np.maximum((t["high"] - t["ksi_share"]) * 100, 0)], capsize=3)
    for y, (share, hi, n) in enumerate(zip(t["ksi_share"], t["high"], t["collisions"])):
        ax.text(hi * 100 + 0.6, y, f"{share * 100:.1f}%  (n={n:,})", va="center", fontsize=8)
    ax.set_xlabel("% of reported collisions fatal or serious")
    ax.set_xlim(0, (t["high"] * 100).max() * 1.35)
    ax.grid(axis="x", alpha=0.3)
    ax.set_title("Reported collision severity by junction layout, 2021-2023")
    fig.text(0.01, 0.005,
             "Severity of reported collisions, not risk per junction: layouts differ in traffic volume, speed and user mix, so the gaps are not the measured\n"
             "effect of a layout. Historic junction codes distinguish roundabouts, mini-roundabouts and slip roads. Away means beyond 20 m of a junction.\n"
             "Unknown layout codes are excluded. Intervals: 95% Wilson. Source: DfT STATS19 2021-2023 (OGL v3.0).",
             fontsize=7.5, color="0.35")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    if out_path.suffix == ".svg":
        with matplotlib.rc_context({"svg.hashsalt": "junction-layout"}):
            fig.savefig(out_path, metadata={"Date": None})
        svg = out_path.read_text(encoding="utf-8")
        out_path.write_text("\n".join(line.rstrip() for line in svg.splitlines()) + "\n",
                            encoding="utf-8")
    else:
        fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    out = Path(__file__).parent / "outputs"
    out.mkdir(exist_ok=True)
    t = junction_table(load_collisions())
    for _, r in t.iterrows():
        print(f"{r['junction']:>16}: {r['ksi_share'] * 100:.1f}% KSI (n={int(r['collisions']):,})")
    for _, r in gap_table(t).iterrows():
        print(f"{r['junction']:>16}: {r['gap_vs_not_at_junction_pts']:+.1f} pts vs not at junction")
    chart_junction(t, out / "junction_severity.svg")


if __name__ == "__main__":
    main()
