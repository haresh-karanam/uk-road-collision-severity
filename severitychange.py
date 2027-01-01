"""Did the recorded severity share change between years, or is it noise?

Every other view in this project pools the three years or plots them side by
side with intervals. This one asks the question behind those plots: the
fatal-or-serious share of reported collisions moved from one year to the next,
but with tens of thousands of collisions a change of a few tenths of a
percentage point can still be sampling noise, and a large-looking change in a
small group can be noise too.

The test is a two-proportion comparison on independent years: each year's
share gets a 95% Wilson interval, and the difference gets Newcombe's hybrid
score interval, which is the recommended interval for a difference of
independent proportions and behaves sensibly when counts are small or shares
sit near 0 or 1. A change is called distinguishable only when that interval
excludes zero. No p-value is quoted: the interval is the useful statement.

Honest caveats, also on the image:
- This compares what police recorded. Recording practice changed over the
  period as forces moved to injury-based systems, which classifies more
  casualties as serious; part of any rise is recording, not roads.
- 2021 traffic was still COVID-depressed, so a 2021-to-2022 change mixes
  exposure and behaviour with recording.
- Slicing many groups invites false positives; read a single flagged group as
  a prompt to look, not as a finding.

Descriptive only: never fed to the model.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
YEARS = (2021, 2022, 2023)
Z = 1.96
GROUPS = {"urban_or_rural_area": {1: "Urban", 2: "Rural"}}


def wilson(k: int, n: int, z: float = Z) -> tuple[float, float]:
    """95% Wilson score interval for one share."""
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= k <= n:
        raise ValueError("k must be between 0 and n")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def newcombe(k1: int, n1: int, k2: int, n2: int, z: float = Z) -> dict:
    """Difference p2 - p1 with Newcombe's hybrid score interval."""
    low1, high1 = wilson(k1, n1, z)
    low2, high2 = wilson(k2, n2, z)
    p1, p2 = k1 / n1, k2 / n2
    diff = p2 - p1
    lower = diff - np.sqrt((p1 - low1) ** 2 + (high2 - p2) ** 2)
    upper = diff + np.sqrt((high1 - p1) ** 2 + (p2 - low2) ** 2)
    return {"share_before": float(p1), "share_after": float(p2), "change": float(diff),
            "low": float(lower), "high": float(upper),
            "distinguishable": bool(lower > 0 or upper < 0)}


def counts(path: Path, group_col: str | None = None, group=None) -> tuple[int, int]:
    """(collisions, fatal-or-serious) in one year's collision file."""
    usecols = ["collision_severity"] + ([group_col] if group_col else [])
    d = pd.read_csv(path, usecols=usecols)
    if group_col:
        d = d[d[group_col] == group]
    n = int(len(d))
    k = int(d["collision_severity"].isin([1, 2]).sum())
    return n, k


def yearly_pairs(data_dir: Path = DATA_DIR, years: tuple = YEARS) -> pd.DataFrame:
    """Consecutive-year comparisons for every reported collision."""
    rows = []
    for before, after in zip(years, years[1:]):
        n1, k1 = counts(data_dir / f"collision_{before}.csv")
        n2, k2 = counts(data_dir / f"collision_{after}.csv")
        rows.append({"group": "All reported collisions", "before": before, "after": after,
                     "collisions_before": n1, "collisions_after": n2,
                     **newcombe(k1, n1, k2, n2)})
    return pd.DataFrame(rows)


def group_pairs(data_dir: Path = DATA_DIR, years: tuple = YEARS,
                column: str = "urban_or_rural_area") -> pd.DataFrame:
    """The same comparison for each category of a grouping column."""
    labels = GROUPS[column]
    rows = []
    for code, name in labels.items():
        for before, after in zip(years, years[1:]):
            n1, k1 = counts(data_dir / f"collision_{before}.csv", column, code)
            n2, k2 = counts(data_dir / f"collision_{after}.csv", column, code)
            rows.append({"group": name, "before": before, "after": after,
                         "collisions_before": n1, "collisions_after": n2,
                         **newcombe(k1, n1, k2, n2)})
    return pd.DataFrame(rows)


def summary(table: pd.DataFrame) -> dict:
    """Plain counts for the printout and the README."""
    return {
        "comparisons": len(table),
        "distinguishable": int(table["distinguishable"].sum()),
        "largest": table.loc[table["change"].abs().idxmax(), ["group", "before", "after", "change"]].to_dict(),
    }


def chart(table: pd.DataFrame, out_path: Path) -> None:
    """Dot-and-interval plot: change in percentage points, with a zero line."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 0.6 * len(table) + 1.9))
    labels, y = [], 0
    for _, row in table.iterrows():
        colour = "#c44e52" if row["distinguishable"] else "#4c72b0"
        ax.errorbar(row["change"] * 100, y,
                    xerr=[[(row["change"] - row["low"]) * 100], [(row["high"] - row["change"]) * 100]],
                    fmt="o", capsize=4, color=colour)
        labels.append(f'{row["group"]}: {row["before"]}→{row["after"]}')
        y += 1
    ax.axvline(0, color="0.4", linewidth=1, linestyle="--")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Change in fatal/serious share (percentage points)")
    ax.set_title("Did the recorded severity share change? 95% intervals")
    ax.grid(axis="x", alpha=0.3)
    fig.text(0.01, 0.01,
             "Red = interval excludes zero. Recorded severity only: injury-based recording classifies more casualties as serious, and 2021\ntraffic was COVID-depressed. Source: DfT STATS19 collisions 2021-2023 (OGL v3.0).",
             fontsize=7, color="0.35")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main(data_dir: Path = DATA_DIR) -> None:
    table = pd.concat([yearly_pairs(data_dir), group_pairs(data_dir)], ignore_index=True)
    print(table[["group", "before", "after", "collisions_before", "collisions_after",
                 "change", "low", "high", "distinguishable"]].to_string(index=False,
                                                                        float_format=lambda v: f"{v:.4f}"))
    s = summary(table)
    print(f"{s['distinguishable']} of {s['comparisons']} comparisons exclude zero")
