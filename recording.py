"""Recording change, measured directly: injury-based severity classification.

The year-trend view (yeartrend) shows the serious share of collisions rising
2021-2023 while per-mile KSI stayed flat, and attributes the rise partly to
police forces adopting injury-based reporting systems (CRASH and similar),
which classify more casualties as serious than officer judgement did. This
view measures that mechanism in the data itself: the casualty file carries a
casualty_injury_based flag saying whether the casualty was recorded through
an injury-based system.

Two panels: the adoption share per year, and the fatal/serious share of
casualties split by recording system. If injury-based systems classify more
borderline cases as serious, casualties recorded through them should show a
higher serious share.

Honest caveat, also on the image: the flag is not assigned at random. Forces
adopt at different times, and forces differ in road mix and traffic, so the
gap between the two series mixes the recording effect with which forces
adopted. It is consistent with a recording effect, not proof of one.

Descriptive only: never fed to the model.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import roadrisk as rr
import whorisk as wh

DATA_DIR = Path(__file__).parent / "data"
YEARS = rr.YEARS


def load_flagged(years: tuple = YEARS, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Casualties with year, severity and the injury-based recording flag."""
    frames = []
    for y in years:
        p = data_dir / f"casualty_{y}.csv"
        if not p.exists():
            wh.download("casualty", years=years)
        d = pd.read_csv(p, usecols=["casualty_severity", "casualty_injury_based"])
        d["year"] = y
        frames.append(d)
    cas = pd.concat(frames, ignore_index=True)
    cas["ksi"] = cas["casualty_severity"].isin([1, 2])
    return cas


def _wilson(k: float, n: float):
    p = k / n
    z = 1.96
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, centre - half, centre + half


def recording_table(cas: pd.DataFrame) -> pd.DataFrame:
    """Per (year, injury_based flag): casualties, adoption share, KSI share
    with Wilson intervals."""
    rows = []
    for y, yf in cas.groupby("year"):
        adoption = float(yf["casualty_injury_based"].mean())
        for flag, g in yf.groupby("casualty_injury_based"):
            n = len(g)
            k = int(g["ksi"].sum())
            p, low, high = _wilson(k, n)
            rows.append({"year": y, "injury_based": int(flag), "casualties": n,
                         "adoption": adoption, "ksi_share": p,
                         "low": low, "high": high})
    return pd.DataFrame(rows)


def chart_recording(g: pd.DataFrame, out_path: Path) -> None:
    """Two panels: injury-based adoption by year; KSI share by system."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    years = sorted(g["year"].unique())
    x = [str(y) for y in years]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.8))
    adopt = g[g["injury_based"] == 1].set_index("year").reindex(years)
    a1.bar(x, adopt["adoption"] * 100, color="#8172b3")
    a1.set_title("Casualties recorded via injury-based systems")
    a1.set_ylabel("% of casualties")
    a1.set_ylim(0, 100)
    colors = {0: "#4c72b0", 1: "#c44e52"}
    labels = {0: "officer judgement", 1: "injury-based system"}
    for flag in (0, 1):
        sub = g[g["injury_based"] == flag].set_index("year").reindex(years)
        a2.errorbar(x, sub["ksi_share"] * 100,
                    yerr=[(sub["ksi_share"] - sub["low"]) * 100,
                          (sub["high"] - sub["ksi_share"]) * 100],
                    marker="o", capsize=4, color=colors[flag], label=labels[flag])
    a2.set_title("Fatal/serious share of casualties, by system")
    a2.set_ylabel("% of casualties fatal/serious")
    a2.set_ylim(bottom=0)
    a2.legend()
    for a in (a1, a2):
        a.set_xlabel("year")
        a.grid(axis="y", alpha=0.3)
    fig.suptitle("Severity recording is changing underneath the statistics, 2021-2023")
    fig.text(0.01, 0.005,
             "Adoption is not random: forces adopt at different times, so the gap between the two series mixes the\n"
             "recording effect with which forces adopted - consistent with a recording effect, not proof of one.\n"
             "Intervals: 95% Wilson. Source: DfT STATS19 casualty data 2021-2023 (OGL v3.0).",
             fontsize=7.5, color="0.35")
    fig.tight_layout(rect=(0, 0.09, 1, 0.96))
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
