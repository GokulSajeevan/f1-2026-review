"""Build a clean race-pace laps table: data/laps_clean.parquet.

Starts from the Race and Sprint laps in data/laps.parquet and removes, in order:
    1. no_time        laps with no lap time
    2. lap_1          the opening lap (standing start)
    3. in_out         in-laps and out-laps (a pit-in or pit-out time on the lap)
    4. neutralised    laps with a safety car (4), red flag (5) or virtual safety car (6/7)
                      at any point in the lap's track status
    5. slow_107       laps slower than 107% of the driver's median lap in that session
                      on the same kind of tyre: wet (INTERMEDIATE/WET) or dry
                      (SOFT/MEDIUM/HARD). Medians are taken over the laps left after
                      steps 1-4. Laps with no known compound are compared with the
                      driver's median over all their laps.

Qualifying is left out: its laps are mostly out/cool-down laps, and the
107%-of-median rule doesn't describe them.

Adds columns: TyreClass (wet/dry/unknown), LapTimeSeconds,
DriverMedianSeconds (the median the lap was compared with), PctOfMedian.
A per-session summary of what was removed is written to data/laps_clean_summary.csv.

Usage (from the project root):
    python -m src.clean_laps
"""
from __future__ import annotations

import pandas as pd

try:
    from src.f1_setup import DATA_DIR
except ImportError:
    from f1_setup import DATA_DIR

SESSIONS = ["Race", "Sprint"]
NEUTRALISED = "[4567]"  # track status digits: 4 SC, 5 red flag, 6 VSC deployed, 7 VSC ending
THRESHOLD = 1.07
KEYS = ["RoundNumber", "Session", "Driver"]
WET = {"INTERMEDIATE", "WET"}
DRY = {"SOFT", "MEDIUM", "HARD"}
REASONS = ["no_time", "lap_1", "in_out", "neutralised", "slow_107"]


def tyre_class(compound: pd.Series) -> pd.Series:
    c = compound.fillna("")
    return pd.Series("unknown", index=c.index, dtype="string").mask(c.isin(WET), "wet").mask(c.isin(DRY), "dry")


def build(laps: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = laps[laps.Session.isin(SESSIONS)].copy()
    df["TyreClass"] = tyre_class(df.Compound)
    df["LapTimeSeconds"] = df.LapTime.dt.total_seconds()

    reason = pd.Series(pd.NA, index=df.index, dtype="string")
    rules = [
        ("no_time", df.LapTime.isna()),
        ("lap_1", df.LapNumber.eq(1)),
        ("in_out", df.PitInTime.notna() | df.PitOutTime.notna()),
        ("neutralised", df.TrackStatus.fillna("").str.contains(NEUTRALISED)),
    ]
    for name, mask in rules:
        reason = reason.mask(reason.isna() & mask, name)

    candidates = df[reason.isna()]
    by_class = candidates.groupby(KEYS + ["TyreClass"]).LapTimeSeconds.median().rename("_class_med")
    overall = candidates.groupby(KEYS).LapTimeSeconds.median().rename("_all_med")
    df = df.join(by_class, on=KEYS + ["TyreClass"]).join(overall, on=KEYS)
    # wet/dry laps use their own median; laps with no known compound use the driver's overall median
    df["DriverMedianSeconds"] = df._class_med.where(df.TyreClass != "unknown", df._all_med)
    df = df.drop(columns=["_class_med", "_all_med"])
    df["PctOfMedian"] = df.LapTimeSeconds / df.DriverMedianSeconds
    reason = reason.mask(reason.isna() & (df.PctOfMedian > THRESHOLD), "slow_107")
    df["RemovedReason"] = reason

    clean = df[reason.isna()].drop(columns="RemovedReason").reset_index(drop=True)

    summary = (df.groupby(["RoundNumber", "EventName", "Session"])
               .RemovedReason.value_counts(dropna=False).unstack(fill_value=0)
               .rename(columns={pd.NA: "kept"}))
    summary.columns = [("kept" if pd.isna(c) else c) for c in summary.columns]
    order = ["kept"] + REASONS
    summary = summary.reindex(columns=order, fill_value=0)
    summary.insert(0, "total", summary.sum(axis=1))
    summary["kept_pct"] = (summary.kept / summary.total).round(3)
    return clean, summary.reset_index()


def main() -> None:
    laps = pd.read_parquet(DATA_DIR / "laps.parquet")
    clean, summary = build(laps)
    clean.to_parquet(DATA_DIR / "laps_clean.parquet", index=False)
    summary.to_csv(DATA_DIR / "laps_clean_summary.csv", index=False)

    pd.set_option("display.width", 200)
    totals = summary.groupby("Session")[["total", "kept"] + REASONS].sum()
    totals["kept_pct"] = (totals.kept / totals.total).map("{:.1%}".format)
    print(f"Wrote laps_clean.parquet: {len(clean)} laps "
          f"({clean.groupby(KEYS).ngroups} driver-sessions, {clean.RoundNumber.nunique()} rounds)\n")
    print(totals.to_string())
    print("\nLowest share kept:")
    print(summary.sort_values("kept_pct").head(5).to_string(index=False))
    print("\nKept laps by tyre class: " + ", ".join(f"{k} {v}" for k, v in clean.TyreClass.value_counts().items()))


if __name__ == "__main__":
    main()
