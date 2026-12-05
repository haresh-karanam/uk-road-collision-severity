"""How likely is a casualty to be badly hurt, by road-user type?

The who-gets-hurt view (whhurt) asks which road users make up the fatal and
serious (KSI) casualties. This view asks the other question: of everyone
hurt in each road-user group, what share was killed or seriously injured?
A group can be a large part of the KSI total simply because it is a large
part of all casualties, so the two views answer different things.

Groups reuse whhurt.CASUALTY_GROUPS (pedestrian, pedal cyclist, motorcyclist,
car or taxi occupant, bus or coach occupant, goods vehicle occupant); other
and unknown types are dropped. Two panels: the KSI share of casualties per
group with Wilson intervals, and among the KSI casualties the share that
were fatal rather than serious.

Honest caveats, also on the image: casualties only means people reported
as injured, so groups whose minor injuries are less often reported (cyclists,
for example) look more severe than they would if every injury was counted.
This is severity given a casualty, not risk per mile or per journey, and
severity recording changed over 2021-2023 (see recording.py).

Descriptive only: never fed to the model.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import roadrisk as rr
import whhurt as hh
import whorisk as wh

DATA_DIR = Path(__file__).parent / "data"
YEARS = rr.YEARS
MIN_N = 500
ORDER = ["Pedestrian", "Pedal cyclist", "Motorcyclist", "Car or taxi occupant",
         "Bus or coach occupant", "Goods vehicle occupant"]


def load_casualties(years: tuple = YEARS, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Casualties with year, road-user group, KSI flag and fatal flag."""
    frames = []
    for y in years:
        p = data_dir / f"casualty_{y}.csv"
        if not p.exists():
            wh.download("casualty", years=years)
        d = pd.read_csv(p, usecols=["casualty_severity", "casualty_type"])
        d["year"] = y
        frames.append(d)
    cas = pd.concat(frames, ignore_index=True)
    cas["group"] = cas["casualty_type"].map(hh.TYPE_TO_GROUP)
    cas = cas.dropna(subset=["group"])
    cas = cas[cas["casualty_severity"].isin([1, 2, 3])]
    cas["ksi"] = cas["casualty_severity"].isin([1, 2])
    cas["fatal"] = cas["casualty_severity"] == 1
    return cas


def _wilson(k: float, n: float):
    p = k / n
    z = 1.96
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, centre - half, centre + half


def mode_table(cas: pd.DataFrame, min_n: int = MIN_N) -> pd.DataFrame:
    """Per group: casualties, KSI share, and the fatal share among KSI, each
    with a Wilson interval. Groups under min_n casualties are dropped."""
    rows = []
    for group, g in cas.groupby("group"):
        if len(g) < min_n:
            continue
        k = int(g["ksi"].sum())
        p, low, high = _wilson(k, len(g))
        f = int(g["fatal"].sum())
        fp, flow, fhigh = _wilson(f, k) if k else (np.nan, np.nan, np.nan)
        rows.append({"group": group, "casualties": len(g), "ksi": k, "ksi_share": p,
                     "low": low, "high": high, "fatal_of_ksi": fp,
                     "fatal_low": flow, "fatal_high": fhigh})
    out = pd.DataFrame(rows)
    out["group"] = pd.Categorical(out["group"], categories=ORDER, ordered=True)
    return out.sort_values("group").reset_index(drop=True)


def year_check(cas: pd.DataFrame, min_n: int = MIN_N) -> pd.DataFrame:
    """Per (year, group) KSI share, to check the ranking holds in each year."""
    g = cas.groupby(["year", "group"])["ksi"].agg(["sum", "size"]).reset_index()
    g = g[g["size"] >= min_n]
    g["ksi_share"] = g["sum"] / g["size"]
    return g[["year", "group", "size", "ksi_share"]].reset_index(drop=True)


def chart_modes(t: pd.DataFrame, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [str(x) for x in t["group"]]
    short = [n.replace(" occupant", "").replace("Car or taxi", "Car/taxi")
             .replace("Bus or coach", "Bus/coach").replace("Goods vehicle", "Goods veh.")
             for n in names]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.0))
    a1.barh(short, t["ksi_share"] * 100, color="#c44e52",
            xerr=[(t["ksi_share"] - t["low"]) * 100, (t["high"] - t["ksi_share"]) * 100], capsize=3)
    a1.set_title("Casualties killed or seriously injured")
    a1.set_xlabel("% of casualties in the group")
    a2.barh(short, t["fatal_of_ksi"] * 100, color="#8172b3",
            xerr=[(t["fatal_of_ksi"] - t["fatal_low"]) * 100, (t["fatal_high"] - t["fatal_of_ksi"]) * 100],
            capsize=3)
    a2.set_title("Of those, the share who died")
    a2.set_xlabel("% of fatal/serious casualties")
    for a, col in ((a1, "casualties"), (a2, "casualties")):
        a.invert_yaxis()
        a.set_xlim(left=0)
        a.grid(axis="x", alpha=0.3)
    a2.set_yticks(range(len(t)))
    a2.set_yticklabels([f"n={int(n):,}" for n in t["casualties"]], fontsize=7)
    a2.yaxis.tick_right()
    fig.suptitle("Pedestrians, cyclists and motorcyclists are far more often badly hurt, 2021-2023")
    fig.text(0.01, 0.005,
             "Casualties are people reported as injured; less severe injuries may be under-reported for some groups, which can inflate their\n"
             "share. Severity given a casualty, not risk per mile or journey. Severity recording changed over 2021-2023. Groups under 500 dropped.\n"
             "Intervals: 95% Wilson. Source: DfT STATS19 casualty data 2021-2023 (OGL v3.0).",
             fontsize=7.5, color="0.35")
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    out = Path(__file__).parent / "outputs"
    out.mkdir(exist_ok=True)
    cas = load_casualties()
    t = mode_table(cas)
    for _, r in t.iterrows():
        print(f"{r['group']:>24}: n={r['casualties']:>7,} KSI {r['ksi_share'] * 100:.1f}% "
              f"fatal-of-KSI {r['fatal_of_ksi'] * 100:.1f}%")
    y = year_check(cas)
    for yr, d in y.groupby("year"):
        print(yr, "; ".join(f"{r['group']} {r['ksi_share'] * 100:.1f}" for _, r in d.iterrows()))
    chart_modes(t, out / "casualty_mode_severity.png")


if __name__ == "__main__":
    main()
