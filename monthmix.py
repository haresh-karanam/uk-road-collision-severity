"""Why are summer casualties more often serious? Mix and within-group severity.

The calendar-month view (monthly.py) found the KSI share of collisions peaks
in August and troughs in winter, and flagged a hypothesis it did not test:
the summer traffic mix (more motorcycles, cycles and pedestrians). This view
tests it, in two parts, at casualty level:

1. Mix: the share of casualties who are pedestrians, cyclists or
   motorcyclists ("vulnerable road users") by month.
2. Within-group severity: for each road-user group, the KSI share of its
   casualties by month.

Both move. Vulnerable groups are about 35% of casualties in December and
about 41% in June and September. And within groups, motorcyclist casualties
are far more often serious in summer (about 26% in January, about 37% in
August) while pedestrians show no season. main() prints a shift-share
decomposition of the January-to-August rise into the mix part and the
within-group part; it is arithmetic on two months, not a causal estimate.

Honest caveats, also on the image: casualties are people reported as
injured. Within-group monthly severity can shift with the kind of trips
made (longer leisure rides in summer), not only with conditions on the
road. Severity recording changed over 2021-2023 (recording.py), which
raises all months together. Groups reuse whhurt.CASUALTY_GROUPS.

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
GROUPS = hh.CASUALTY_GROUPS
VRU = ["Pedestrian", "Pedal cyclist", "Motorcyclist"]
LINE_GROUPS = ["Motorcyclist", "Pedal cyclist", "Pedestrian", "Car or taxi occupant"]
MONTH_NAMES = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
               7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"}


def load_casualties(years: tuple = YEARS, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Casualties with month (via the collision date), group and KSI flag."""
    frames = []
    for y in years:
        p = data_dir / f"collision_{y}.csv"
        if not p.exists():
            rr.download(years=years, data_dir=data_dir)
        frames.append(pd.read_csv(p, usecols=["collision_index", "date"], low_memory=False))
    coll = pd.concat(frames, ignore_index=True)
    coll["month"] = pd.to_datetime(coll["date"], format="%d/%m/%Y", errors="coerce").dt.month

    cframes = []
    for y in years:
        p = data_dir / f"casualty_{y}.csv"
        if not p.exists():
            wh.download("casualty", years=years)
        cframes.append(pd.read_csv(p, usecols=["collision_index", "casualty_severity", "casualty_type"]))
    cas = pd.concat(cframes, ignore_index=True)
    cas["group"] = cas["casualty_type"].map(hh.TYPE_TO_GROUP)
    cas = cas.dropna(subset=["group"])
    cas = cas[cas["casualty_severity"].isin([1, 2, 3])]
    cas["ksi"] = cas["casualty_severity"].isin([1, 2])
    cas = cas.merge(coll[["collision_index", "month"]], on="collision_index", how="left")
    cas = cas.dropna(subset=["month"])
    cas["month"] = cas["month"].astype(int)
    return cas


def _wilson(k: float, n: float):
    p = k / n
    z = 1.96
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5 / denom
    return p, centre - half, centre + half


def vru_table(cas: pd.DataFrame) -> pd.DataFrame:
    """Per month: casualties, vulnerable-road-user share and 95% Wilson interval."""
    rows = []
    for m in range(1, 13):
        g = cas[cas["month"] == m]
        n = len(g)
        if n == 0:
            continue
        p, lo, hi = _wilson(float(g["group"].isin(VRU).sum()), n)
        rows.append({"month": m, "name": MONTH_NAMES[m], "casualties": n,
                     "vru_share": p, "low": lo, "high": hi})
    return pd.DataFrame(rows)


def month_group_table(cas: pd.DataFrame, min_n: int = MIN_N) -> pd.DataFrame:
    """Per (month, group): casualties, KSI share and 95% Wilson interval."""
    rows = []
    for (m, gname), g in cas.groupby(["month", "group"]):
        n = len(g)
        if n < min_n:
            continue
        p, lo, hi = _wilson(float(g["ksi"].sum()), n)
        rows.append({"month": int(m), "group": str(gname), "casualties": n,
                     "ksi_share": p, "low": lo, "high": hi})
    return pd.DataFrame(rows).sort_values(["month", "group"]).reset_index(drop=True)


def decompose(cas: pd.DataFrame, month_a: int = 1, month_b: int = 8) -> dict:
    """Shift-share split of the KSI-share rise between two months.

    rise = mix + within exactly (midpoint form): mix moves the group shares
    while holding each group's severity at its two-month average, within
    moves the severities while holding the shares at their average. With
    ds = share change and dk = severity change, ds*k_avg + dk*s_avg equals
    sb*kb - sa*ka term for term, so no interaction term is needed.
    """
    a = cas[cas["month"] == month_a]
    b = cas[cas["month"] == month_b]
    mix = within = 0.0
    for g in GROUPS:
        ga, gb = a[a["group"] == g], b[b["group"] == g]
        if len(ga) == 0 or len(gb) == 0:
            continue
        sa, sb = len(ga) / len(a), len(gb) / len(b)
        ka, kb = float(ga["ksi"].mean()), float(gb["ksi"].mean())
        mix += (sb - sa) * (ka + kb) / 2
        within += (sa + sb) / 2 * (kb - ka)
    return {"month_a": month_a, "month_b": month_b,
            "rise": float(b["ksi"].mean() - a["ksi"].mean()),
            "mix": mix, "within": within}


def chart_mix(vru_t: pd.DataFrame, mg_t: pd.DataFrame, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(vru_t))
    a1.bar(x, vru_t["vru_share"] * 100, color="#4c72b0",
           yerr=[np.maximum((vru_t["vru_share"] - vru_t["low"]) * 100, 0),
                 np.maximum((vru_t["high"] - vru_t["vru_share"]) * 100, 0)], capsize=3)
    a1.set_title("Pedestrian, cyclist or motorcyclist share of casualties")
    a1.set_ylabel("% of casualties (95% Wilson)")
    a1.set_ylim(0, (vru_t["high"] * 100).max() * 1.25)
    colors = {"Motorcyclist": "#c44e52", "Pedal cyclist": "#55a868",
              "Pedestrian": "#8172b3", "Car or taxi occupant": "#937860"}
    for gname in LINE_GROUPS:
        g = mg_t[mg_t["group"] == gname].sort_values("month")
        a2.plot(g["month"], g["ksi_share"] * 100, marker="o", ms=3,
                color=colors[gname], label=gname.replace(" occupant", ""))
    a2.set_title("KSI share within each group, by month")
    a2.set_ylabel("% of the group's casualties fatal/serious")
    a2.set_ylim(bottom=0)
    a2.legend(fontsize=7.5, frameon=False)
    for a in (a1, a2):
        a.set_xticks(range(1, 13) if a is a2 else x)
        a.set_xticklabels([MONTH_NAMES[m] for m in range(1, 13)], fontsize=8)
        a.grid(axis="y", alpha=0.3)
    fig.suptitle("The summer severity peak: more riders and walkers, and worse outcomes for riders, 2021-2023")
    fig.text(0.01, 0.005,
             "Casualties are people reported as injured. Within-group severity by month can shift with the kind of trips made (for example longer\n"
             "leisure rides in summer), not only with road conditions. Severity recording changed over these years, which raises all months together.\n"
             "Groups with under 500 casualties in a month are dropped. Source: DfT STATS19 casualty data 2021-2023 (OGL v3.0).",
             fontsize=7.5, color="0.35")
    fig.tight_layout(rect=(0, 0.11, 1, 0.94))
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    out = Path(__file__).parent / "outputs"
    out.mkdir(exist_ok=True)
    cas = load_casualties()
    vru_t = vru_table(cas)
    for _, r in vru_t.iterrows():
        print(f"{r['name']}: {r['casualties']:>6,} casualties, VRU {r['vru_share'] * 100:.1f}%")
    mg_t = month_group_table(cas)
    moto = mg_t[mg_t["group"] == "Motorcyclist"].sort_values("month")
    print("motorcyclist KSI share: " + ", ".join(
        f"{MONTH_NAMES[int(m)]} {s * 100:.0f}%" for m, s in zip(moto["month"], moto["ksi_share"])))
    d = decompose(cas)
    print(f"Jan-to-Aug KSI rise {d['rise'] * 100:+.1f} pts = mix {d['mix'] * 100:+.1f} "
          f"+ within-group {d['within'] * 100:+.1f}")
    chart_mix(vru_t, mg_t, out / "monthly_casualty_mix.png")


if __name__ == "__main__":
    main()
