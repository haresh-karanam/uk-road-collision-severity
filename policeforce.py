"""Police forces side by side: recorded severity and recording practice.

The recording-change view (recording.py) measured nationally that casualties
recorded through injury-based systems (CRASH and similar) are classified
fatal or serious more often than officer-judgement records. This view takes
the same question to the police-force level: each force's reported KSI share
of collisions next to the share of its casualties recorded through an
injury-based system, in alphabetical order.

If recording practice drives the visible differences, the two panels should
track each other: forces with high injury-based adoption should show higher
recorded severity. The rank correlation between the two is printed by
main() as a summary, not a test.

Honest caveats, also on the image: this is not a league table of dangerous
forces. Scotland records everything through an injury-based system and
appears under a single code, and forces differ in traffic mix, road types
and reporting rates as well as in recording practice. The flag is measured
at casualty level and joined to the collision's force, so a multi-force
collision is attributed to the recording force.

Descriptive only: never fed to the model.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import roadrisk as rr
import whorisk as wh

DATA_DIR = Path(__file__).parent / "data"
YEARS = rr.YEARS
MIN_N = 200

# STATS19 police-force codes present in the 2021-2023 files. Code 99 carries
# every Scottish collision: verified in the data, its local-authority codes
# are all Scottish (S...).
FORCE_NAMES = {
    1: "Metropolitan", 3: "Cumbria", 4: "Lancashire", 5: "Merseyside",
    6: "Greater Manchester", 7: "Cheshire", 10: "Northumbria", 11: "Durham",
    12: "North Yorkshire", 13: "West Yorkshire", 14: "South Yorkshire",
    16: "Humberside", 17: "Cleveland", 20: "West Midlands", 21: "Staffordshire",
    22: "West Mercia", 23: "Warwickshire", 30: "Derbyshire", 31: "Nottinghamshire",
    32: "Lincolnshire", 33: "Leicestershire", 34: "Northamptonshire",
    35: "Cambridgeshire", 36: "Norfolk", 37: "Suffolk", 40: "Bedfordshire",
    41: "Hertfordshire", 42: "Essex", 43: "Thames Valley", 44: "Hampshire",
    45: "Surrey", 46: "Kent", 47: "Sussex", 48: "City of London",
    50: "Devon and Cornwall", 52: "Avon and Somerset", 53: "Gloucestershire",
    54: "Wiltshire", 55: "Dorset", 60: "North Wales", 61: "Gwent",
    62: "South Wales", 63: "Dyfed-Powys", 99: "Scotland",
}


def load_collisions(years: tuple = YEARS, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Collisions with force and a KSI flag."""
    frames = []
    for y in years:
        p = data_dir / f"collision_{y}.csv"
        if not p.exists():
            rr.download(years=years, data_dir=data_dir)
        frames.append(pd.read_csv(
            p, usecols=["collision_index", "police_force", "collision_severity"], low_memory=False))
    col = pd.concat(frames, ignore_index=True)
    col = col[col["collision_severity"].isin([1, 2, 3])]
    col = col.dropna(subset=["police_force"])
    col["police_force"] = col["police_force"].astype(int)
    col["ksi"] = col["collision_severity"].isin([1, 2])
    return col


def load_flagged(years: tuple = YEARS, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Casualties with the injury-based recording flag, joined to the force."""
    cols = load_collisions(years, data_dir)[["collision_index", "police_force"]]
    frames = []
    for y in years:
        p = data_dir / f"casualty_{y}.csv"
        if not p.exists():
            wh.download("casualty", years=years)
        frames.append(pd.read_csv(p, usecols=["collision_index", "casualty_injury_based"]))
    cas = pd.concat(frames, ignore_index=True)
    cas = cas.dropna(subset=["casualty_injury_based"])
    return cas.merge(cols, on="collision_index", how="left").dropna(subset=["police_force"])


def _wilson(k: float, n: float):
    p = k / n
    z = 1.96
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5 / denom
    return p, centre - half, centre + half


def force_ksi_table(col: pd.DataFrame, min_n: int = MIN_N) -> pd.DataFrame:
    """Per force: collisions, KSI share and 95% Wilson interval, alphabetical."""
    rows = []
    for code, g in col.groupby("police_force"):
        n = len(g)
        if n < min_n:
            continue
        p, lo, hi = _wilson(float(g["ksi"].sum()), n)
        rows.append({"code": int(code), "force": FORCE_NAMES.get(int(code), f"Force {int(code)}"),
                     "collisions": n, "ksi_share": p, "low": lo, "high": hi})
    return pd.DataFrame(rows).sort_values("force").reset_index(drop=True)


def force_recording_table(cas: pd.DataFrame, min_n: int = MIN_N) -> pd.DataFrame:
    """Per force: casualties, injury-based adoption share and Wilson interval."""
    rows = []
    for code, g in cas.groupby("police_force"):
        n = len(g)
        if n < min_n:
            continue
        p, lo, hi = _wilson(float(g["casualty_injury_based"].sum()), n)
        rows.append({"code": int(code), "force": FORCE_NAMES.get(int(code), f"Force {int(code)}"),
                     "casualties": n, "adoption": p, "low": lo, "high": hi})
    return pd.DataFrame(rows).sort_values("force").reset_index(drop=True)


def rank_correlation(ksi_t: pd.DataFrame, rec_t: pd.DataFrame) -> float:
    """Spearman rank correlation between KSI share and injury-based adoption."""
    m = ksi_t.merge(rec_t, on="force")
    if len(m) < 3:
        return float("nan")
    return float(m["ksi_share"].corr(m["adoption"], method="spearman"))


def chart_forces(ksi_t: pd.DataFrame, rec_t: pd.DataFrame, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rec = rec_t.set_index("force").reindex(ksi_t["force"]).reset_index()
    names = [str(f) for f in ksi_t["force"]]
    n = len(ksi_t)
    y = np.arange(n)
    # Wilson bounds can sit a hair outside the share (float dust at 0%/100%); clip.
    ksi_err = [np.maximum((ksi_t["ksi_share"] - ksi_t["low"]) * 100, 0),
               np.maximum((ksi_t["high"] - ksi_t["ksi_share"]) * 100, 0)]
    rec_err = [np.maximum((rec["adoption"] - rec["low"]) * 100, 0),
               np.maximum((rec["high"] - rec["adoption"]) * 100, 0)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, max(6.5, 0.23 * n + 1.9)))
    a1.barh(y, ksi_t["ksi_share"] * 100, color="#c44e52", xerr=ksi_err, capsize=2)
    a1.set_yticks(y)
    a1.set_yticklabels(names, fontsize=7)
    a1.set_title("Reported collisions fatal or serious")
    a1.set_xlabel("% of reported collisions")
    a2.barh(y, rec["adoption"] * 100, color="#4c72b0", xerr=rec_err, capsize=2)
    a2.set_title("Casualties recorded via an injury-based system")
    a2.set_xlabel("% of casualties")
    a2.set_yticks(y)
    a2.set_yticklabels([f"{c:,} / {s:,}" for c, s in zip(ksi_t["collisions"], rec["casualties"])],
                       fontsize=6.5)
    a2.yaxis.tick_right()
    for a in (a1, a2):
        a.invert_yaxis()
        a.set_xlim(left=0)
        a.grid(axis="x", alpha=0.3)
    fig.suptitle("Recorded severity and recording practice differ by police force, 2021-2023")
    fig.text(0.01, 0.005,
             "Alphabetical order: this is not a road-danger ranking. Reported severity depends on recording practice as well as on roads and\n"
             "traffic: injury-based systems (CRASH and similar) classify more casualties as serious, and Scotland records everything this way. Forces\n"
             "also differ in traffic mix and reporting rates. Forces under 200 records dropped. Right labels: collisions / casualties. Intervals: 95%\n"
             "Wilson. Source: DfT STATS19 2021-2023 (OGL v3.0).",
             fontsize=7.5, color="0.35")
    fig.tight_layout(rect=(0, 0.09, 1, 0.96))
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    out = Path(__file__).parent / "outputs"
    out.mkdir(exist_ok=True)
    ksi_t = force_ksi_table(load_collisions())
    rec_t = force_recording_table(load_flagged())
    rho = rank_correlation(ksi_t, rec_t)
    print(f"forces: {len(ksi_t)} with {MIN_N}+ records; "
          f"Spearman rho between KSI share and injury-based adoption {rho:+.2f}")
    merged = ksi_t.merge(rec_t, on="force")
    for _, r in merged.iterrows():
        print(f"{r['force']:>20}: {r['collisions']:>6,} collisions, KSI {r['ksi_share'] * 100:5.1f}%; "
              f"{r['casualties']:>7,} casualties, injury-based {r['adoption'] * 100:5.1f}%")
    chart_forces(ksi_t, rec_t, out / "police_force_recording.png")


if __name__ == "__main__":
    main()
