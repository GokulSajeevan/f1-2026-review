"""Season analysis from the parquet files in data/. Writes tidy CSVs to data/outputs/.

    1. team_pace.csv, team_pace_trend.csv    team median clean-lap gap to the fastest team, per GP
    2. teammate_h2h.csv                       qualifying/race head-to-heads and average quali gap
    3. positions_gained.csv                   grid vs finish per driver
    4. tyre_degradation.csv, tyre_stints.csv  fuel-corrected lap-time slope per stint, by team/compound
    5. surprise_results.csv                   biggest finish-vs-grid gains
    6. lap1_by_driver.csv, lap1_by_grid_group.csv   places gained/lost on lap 1

Only the data in data/ is used. Prints one plain-English takeaway per analysis
and flags small samples.

Usage (from the project root):
    python -m src.analysis
"""
from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from src.f1_setup import DATA_DIR
except ImportError:
    from f1_setup import DATA_DIR

OUT = DATA_DIR / "outputs"
DNS = "Did not start"

# Fuel correction (a rough, stated assumption, not from the data): the car starts with
# START_FUEL_KG and burns it evenly over the race distance; each kg costs SEC_PER_KG.
START_FUEL_KG = 100.0
SEC_PER_KG = 0.03

PIT_LANE_START_WINDOW = pd.Timedelta(seconds=30)  # pit exit this soon after lap 1 starts

MIN = {"team_round_laps": 20, "teammate_rounds": 5, "gap_sessions": 3, "driver_races": 5,
       "team_stints": 5, "group_starts": 20}

warnings: list[str] = []


def warn(msg: str) -> None:
    warnings.append(msg)


def load():
    r = pd.read_parquet(DATA_DIR / "race_results.parquet")
    q = pd.read_parquet(DATA_DIR / "quali_results.parquet")
    laps = pd.read_parquet(DATA_DIR / "laps.parquet")
    clean = pd.read_parquet(DATA_DIR / "laps_clean.parquet")
    return r, q, laps, clean


def save(df: pd.DataFrame, name: str) -> None:
    df.to_csv(OUT / f"{name}.csv", index=False)


def race_starts(r: pd.DataFrame, laps: pd.DataFrame) -> pd.DataFrame:
    """Grand Prix results with start info: pit-lane start, lap-1 position, lap-1 retirement."""
    lap1 = laps[(laps.Session == "Race") & (laps.LapNumber == 1)]
    lap1 = lap1[["RoundNumber", "Driver", "Position", "PitOutTime", "LapStartTime"]].rename(
        columns={"Driver": "Abbreviation", "Position": "Lap1Position"})
    df = r.merge(lap1, on=["RoundNumber", "Abbreviation"], how="left")
    df["PitLaneStart"] = (df.PitOutTime - df.LapStartTime).le(PIT_LANE_START_WINDOW).fillna(False)
    df["Started"] = df.Status.ne(DNS)
    df["Lap1Retirement"] = df.Started & (df.Laps.fillna(0).lt(1) | df.Lap1Position.isna())
    df["Classified"] = pd.to_numeric(df.ClassifiedPosition, errors="coerce").notna()
    return df.drop(columns=["PitOutTime", "LapStartTime"])


# --------------------------------------------------------------------------- 1. team pace

def team_pace(r, clean):
    gp = clean[(clean.Session == "Race") & (clean.TyreClass == "dry")]
    gp = gp.merge(r[["RoundNumber", "Abbreviation", "TeamName"]],
                  left_on=["RoundNumber", "Driver"], right_on=["RoundNumber", "Abbreviation"])
    per = (gp.groupby(["RoundNumber", "EventName", "TeamName"])
           .agg(median_lap_s=("LapTimeSeconds", "median"), laps=("LapTimeSeconds", "size"),
                drivers=("Driver", "nunique"))
           .reset_index())
    per["gap_pct"] = per.groupby("RoundNumber").median_lap_s.transform(lambda s: (s / s.min() - 1) * 100)
    per["rank"] = per.groupby("RoundNumber").gap_pct.rank(method="min").astype(int)
    wet_rounds = set(clean[(clean.Session == "Race") & (clean.TyreClass == "wet")].RoundNumber)
    per["partly_wet_race"] = per.RoundNumber.isin(wet_rounds)
    per["small_sample"] = per.laps < MIN["team_round_laps"]
    per = per.round({"median_lap_s": 3, "gap_pct": 3})
    for x in per[per.small_sample].itertuples():
        warn(f"Team pace R{x.RoundNumber:02d} {x.TeamName}: only {x.laps} clean dry laps")

    half = per.RoundNumber.max() // 2
    rows = []
    for team, g in per[~per.small_sample].groupby("TeamName"):  # trend ignores tiny samples
        slope = np.polyfit(g.RoundNumber, g.gap_pct, 1)[0]
        rows.append({"TeamName": team, "races": len(g),
                     "avg_gap_pct": g.gap_pct.mean(),
                     f"avg_gap_R1_{half}": g[g.RoundNumber <= half].gap_pct.mean(),
                     f"avg_gap_R{half + 1}_{per.RoundNumber.max()}": g[g.RoundNumber > half].gap_pct.mean(),
                     "trend_pct_per_race": slope,
                     "fastest_team_count": int((g["rank"] == 1).sum())})
    trend = pd.DataFrame(rows)
    early, late = trend.columns[3], trend.columns[4]
    trend["change_pct"] = trend[late] - trend[early]
    trend = trend.sort_values("avg_gap_pct").round(3)
    save(per, "team_pace")
    save(trend, "team_pace_trend")

    best = trend.iloc[0]
    imp = trend.sort_values("change_pct").iloc[0]
    faders = trend[(trend.change_pct > 0.1) & (trend.TeamName != best.TeamName)].sort_values("change_pct")
    if len(faders):
        f = faders.iloc[-1]
        fade_txt = f"{f.TeamName} faded most ({f[early]:.2f}% -> {f[late]:.2f}%)"
    else:
        closers = int((trend.change_pct < -0.1).sum())
        fade_txt = (f"no team faded by more than 0.1 points; {closers} of {len(trend) - 1} rivals closed on "
                    f"{best.TeamName}, whose own gap moved {best[early]:.2f}% -> {best[late]:.2f}%")
    return (f"{best.TeamName} had the best race pace (avg {best.avg_gap_pct:.2f}% off the fastest team, fastest "
            f"in {best.fastest_team_count}/{best.races} GPs); from the first to the second half {imp.TeamName} "
            f"improved most ({imp[early]:.2f}% -> {imp[late]:.2f}%) and {fade_txt}.")


# --------------------------------------------------------------------------- 2. teammates

def quali_gap(a: pd.Series, b: pd.Series) -> tuple[float, str] | None:
    """Gap of a to b (%), in the last segment both set a time in. Positive = a slower."""
    for seg in ["Q3", "Q2", "Q1"]:
        if pd.notna(a.get(seg)) and pd.notna(b.get(seg)):
            ta, tb = a[seg].total_seconds(), b[seg].total_seconds()
            return (ta / tb - 1) * 100, seg
    return None


def teammates(r, q, starts):
    qi = q.set_index(["RoundNumber", "Abbreviation"])
    st = starts.set_index(["RoundNumber", "Abbreviation"])
    rows = []
    for (rnd, team), g in r.groupby(["RoundNumber", "TeamName"]):
        a, b = sorted(g.Abbreviation)
        row = {"RoundNumber": rnd, "TeamName": team, "DriverA": a, "DriverB": b}
        qa, qb = qi.loc[(rnd, a)] if (rnd, a) in qi.index else None, qi.loc[(rnd, b)] if (rnd, b) in qi.index else None
        if qa is not None and qb is not None:
            row["quali_winner"] = a if qa.Position < qb.Position else b
            gap = quali_gap(qa, qb)
            if gap:
                row["quali_gap_pct_A_vs_B"], row["gap_segment"] = gap
        elif qa is not None or qb is not None:  # only one set a valid time
            row["quali_winner"] = a if qa is not None else b
        ra, rb = st.loc[(rnd, a)], st.loc[(rnd, b)]
        if ra.Started and rb.Started:
            row["race_winner"] = a if ra.Position < rb.Position else b
            row["both_classified"] = bool(ra.Classified and rb.Classified)
        rows.append(row)
    per_round = pd.DataFrame(rows)

    out = []
    for (team, a, b), g in per_round.groupby(["TeamName", "DriverA", "DriverB"]):
        gaps = g.quali_gap_pct_A_vs_B.dropna()
        out.append({
            "TeamName": team, "DriverA": a, "DriverB": b, "rounds_together": len(g),
            "rounds": ",".join(str(x) for x in g.RoundNumber),
            "quali_A": int((g.quali_winner == a).sum()), "quali_B": int((g.quali_winner == b).sum()),
            "race_A": int((g.race_winner == a).sum()), "race_B": int((g.race_winner == b).sum()),
            "race_both_classified": int(g.both_classified.fillna(False).sum()),
            "avg_quali_gap_pct_A_vs_B": round(gaps.mean(), 3) if len(gaps) else None,
            "median_quali_gap_pct_A_vs_B": round(gaps.median(), 3) if len(gaps) else None,
            "gap_sessions": len(gaps),
            "small_sample": len(g) < MIN["teammate_rounds"] or len(gaps) < MIN["gap_sessions"],
        })
    h2h = pd.DataFrame(out).sort_values(["TeamName", "rounds_together"], ascending=[True, False])
    save(h2h, "teammate_h2h")
    for x in h2h[h2h.small_sample].itertuples():
        warn(f"Teammates {x.TeamName} {x.DriverA}/{x.DriverB}: {x.rounds_together} rounds together, "
             f"{x.gap_sessions} quali sessions with a comparable time")

    # headline on the median gap: a few mixed-condition sessions skew the mean
    main = h2h[~h2h.small_sample].copy()
    main["quali_share"] = main[["quali_A", "quali_B"]].max(axis=1) / (main.quali_A + main.quali_B)
    dom = main.sort_values(["quali_share", "median_quali_gap_pct_A_vs_B"], key=lambda s: s.abs(), ascending=False).iloc[0]
    lead, trail = (dom.DriverA, dom.DriverB) if dom.quali_A > dom.quali_B else (dom.DriverB, dom.DriverA)
    close = main.reindex(main.median_quali_gap_pct_A_vs_B.abs().sort_values().index).iloc[0]
    return (f"Most one-sided pairing: {lead} out-qualified {trail} {max(dom.quali_A, dom.quali_B)}-"
            f"{min(dom.quali_A, dom.quali_B)} at {dom.TeamName} (median gap {abs(dom.median_quali_gap_pct_A_vs_B):.2f}%); "
            f"closest: {close.DriverA} vs {close.DriverB} at {close.TeamName} "
            f"(median gap {abs(close.median_quali_gap_pct_A_vs_B):.2f}%, quali {close.quali_A}-{close.quali_B}).")


# --------------------------------------------------------------------------- 3. positions gained

def positions_gained(starts):
    df = starts[starts.Started & starts.Classified & ~starts.PitLaneStart].copy()
    df["gained"] = df.GridPosition - df.Position
    out = (df.groupby("Abbreviation")
           .agg(team=("TeamName", lambda t: "/".join(dict.fromkeys(t))), races=("gained", "size"),
                avg_grid=("GridPosition", "mean"), avg_finish=("Position", "mean"),
                avg_gained=("gained", "mean"), total_gained=("gained", "sum"))
           .reset_index().sort_values("avg_gained", ascending=False))
    out["small_sample"] = out.races < MIN["driver_races"]
    out = out.round(2)
    save(out, "positions_gained")
    for x in out[out.small_sample].itertuples():
        warn(f"Positions gained {x.Abbreviation}: only {x.races} classified finishes")
    m = out[~out.small_sample]
    top, bot = m.iloc[0], m.iloc[-1]
    return (f"{top.Abbreviation} gained the most from grid to flag (+{top.avg_gained:.1f} places per classified "
            f"finish over {top.races} races); {bot.Abbreviation} lost the most ({bot.avg_gained:+.1f}).")


# --------------------------------------------------------------------------- 4. tyre degradation

def tyre_deg(r, clean):
    gp = clean[(clean.Session == "Race")].drop(columns="Team")
    # use the results' team names, consistent with the other tables
    gp = gp.merge(r[["RoundNumber", "Abbreviation", "TeamName"]].rename(columns={"TeamName": "Team"}),
                  left_on=["RoundNumber", "Driver"], right_on=["RoundNumber", "Abbreviation"])
    wet_rounds = set(gp[gp.TyreClass == "wet"].RoundNumber)
    dry = gp[~gp.RoundNumber.isin(wet_rounds) & gp.Compound.isin(["SOFT", "MEDIUM", "HARD"])
             & gp.TyreLife.notna()].copy()
    # race distance per round from the raw lap numbers of the clean table's source
    race_laps = clean[clean.Session == "Race"].groupby("RoundNumber").LapNumber.max()
    dry["fuel_s_per_lap"] = dry.RoundNumber.map(SEC_PER_KG * START_FUEL_KG / race_laps)
    dry["corrected_s"] = dry.LapTimeSeconds + dry.fuel_s_per_lap * (dry.LapNumber - 1)

    stints = []
    for (rnd, drv, stint), g in dry.groupby(["RoundNumber", "Driver", "Stint"]):
        if g.Compound.nunique() != 1 or len(g) < 8:
            continue
        slope = np.polyfit(g.TyreLife, g.corrected_s, 1)[0]
        raw = np.polyfit(g.TyreLife, g.LapTimeSeconds, 1)[0]
        stints.append({"RoundNumber": rnd, "Driver": drv, "Team": g.Team.iat[0], "Stint": int(stint),
                       "Compound": g.Compound.iat[0], "laps": len(g),
                       "tyre_life_start": g.TyreLife.min(), "tyre_life_end": g.TyreLife.max(),
                       "raw_slope_s_per_lap": raw, "deg_s_per_lap": slope,
                       "fuel_correction_s_per_lap": g.fuel_s_per_lap.iat[0]})
    st = pd.DataFrame(stints).round(4)
    save(st, "tyre_stints")

    deg = (st.groupby(["Team", "Compound"])
           .agg(stints=("deg_s_per_lap", "size"), median_deg_s_per_lap=("deg_s_per_lap", "median"),
                mean_deg_s_per_lap=("deg_s_per_lap", "mean"), median_stint_laps=("laps", "median"))
           .reset_index())
    deg["small_sample"] = deg.stints < MIN["team_stints"]
    deg = deg.round(4).sort_values(["Compound", "median_deg_s_per_lap"])
    save(deg, "tyre_degradation")
    for x in deg[deg.small_sample].itertuples():
        warn(f"Tyre deg {x.Team} {x.Compound}: only {x.stints} stint(s)")

    m = deg[~deg.small_sample]
    by_comp = st.groupby("Compound").deg_s_per_lap.median()
    soft = m[m.Compound == "SOFT"].sort_values("median_deg_s_per_lap")
    hard = m[m.Compound == "HARD"].sort_values("median_deg_s_per_lap")
    raw = st.groupby("Compound").raw_slope_s_per_lap.median()
    fuel = (SEC_PER_KG * START_FUEL_KG / race_laps).agg(["min", "max"])
    warn(f"Tyre deg: the fuel correction ({fuel['min']:.3f}-{fuel['max']:.3f} s/lap) is several times the raw "
         f"slopes ({raw.min():.3f}-{raw.max():.3f} s/lap), so absolute deg values mostly reflect the fuel "
         f"assumption; compare compounds/teams, not absolute numbers")
    txt = (f"Fuel-corrected median deg: soft {by_comp.get('SOFT', np.nan):.3f}, medium {by_comp.get('MEDIUM', np.nan):.3f}, "
           f"hard {by_comp.get('HARD', np.nan):.3f} s/lap (raw, uncorrected: {raw.get('SOFT', np.nan):.3f} / "
           f"{raw.get('MEDIUM', np.nan):.3f} / {raw.get('HARD', np.nan):.3f}); correction {SEC_PER_KG} s/kg x "
           f"{START_FUEL_KG:.0f} kg over the race distance = {fuel['min']:.3f}-{fuel['max']:.3f} s/lap; "
           f"wet-affected rounds {sorted(int(x) for x in wet_rounds)} excluded")
    if len(soft):
        txt += f"; gentlest on softs: {soft.iloc[0].Team}, harshest: {soft.iloc[-1].Team}"
    if len(hard):
        txt += f"; on hards: {hard.iloc[0].Team} best, {hard.iloc[-1].Team} worst"
    return txt + "."


# --------------------------------------------------------------------------- 5. surprise

def surprise(starts):
    df = starts[starts.Started & starts.Classified].copy()
    df["gained"] = df.GridPosition - df.Position
    top = (df.sort_values(["gained", "Position"], ascending=[False, True])
           [["RoundNumber", "EventName", "Abbreviation", "TeamName", "GridPosition", "Position",
             "gained", "Points", "PitLaneStart"]].head(10))
    save(top, "surprise_results")
    best, second = top.iloc[0], top.iloc[1]
    return (f"{best.Abbreviation} ({best.TeamName}) went P{best.GridPosition:.0f} -> P{best.Position:.0f} at the "
            f"{best.EventName} (+{best.gained:.0f}); runner-up: {second.Abbreviation} "
            f"P{second.GridPosition:.0f} -> P{second.Position:.0f} at the {second.EventName}.")


# --------------------------------------------------------------------------- 6. lap 1

def lap1(starts):
    df = starts[starts.Started & ~starts.PitLaneStart & ~starts.Lap1Retirement].copy()
    df["lap1_gained"] = df.GridPosition - df.Lap1Position
    df["grid_group"] = pd.cut(df.GridPosition, [0, 5, 10, 15, 99], labels=["P1-5", "P6-10", "P11-15", "P16+"])
    by_driver = (df.groupby("Abbreviation")
                 .agg(team=("TeamName", lambda t: "/".join(dict.fromkeys(t))), starts=("lap1_gained", "size"),
                      avg_grid=("GridPosition", "mean"), avg_lap1_gained=("lap1_gained", "mean"),
                      total_lap1_gained=("lap1_gained", "sum"),
                      gained_pct=("lap1_gained", lambda s: (s > 0).mean() * 100),
                      lost_pct=("lap1_gained", lambda s: (s < 0).mean() * 100))
                 .reset_index().sort_values("avg_lap1_gained", ascending=False))
    by_driver["small_sample"] = by_driver.starts < MIN["driver_races"]
    by_driver = by_driver.round(2)
    by_group = (df.groupby("grid_group", observed=True)
                .agg(starts=("lap1_gained", "size"), avg_lap1_gained=("lap1_gained", "mean"),
                     median_lap1_gained=("lap1_gained", "median"),
                     gained_pct=("lap1_gained", lambda s: (s > 0).mean() * 100),
                     lost_pct=("lap1_gained", lambda s: (s < 0).mean() * 100))
                .reset_index())
    by_group["small_sample"] = by_group.starts < MIN["group_starts"]
    by_group = by_group.round(2)

    # driver x grid group, for the split by driver
    split = (df.groupby(["Abbreviation", "grid_group"], observed=True).lap1_gained.agg(["size", "mean"])
             .unstack("grid_group").round(2))
    split.columns = [f"{g}_{s}".replace("size", "starts").replace("mean", "avg") for s, g in split.columns]
    by_driver = by_driver.merge(split.reset_index(), on="Abbreviation", how="left")

    save(by_driver, "lap1_by_driver")
    save(by_group, "lap1_by_grid_group")
    excl = starts[starts.Started]
    print(f"   (lap 1: excluded {int(excl.PitLaneStart.sum())} pit-lane starts, "
          f"{int(excl.Lap1Retirement.sum())} lap-1 retirements, {int((~starts.Started).sum())} DNS)")
    for x in by_driver[by_driver.small_sample].itertuples():
        warn(f"Lap 1 {x.Abbreviation}: only {x.starts} usable starts")
    m = by_driver[~by_driver.small_sample]
    top, bot = m.iloc[0], m.iloc[-1]
    grp = "; ".join(f"{g.grid_group} {g.avg_lap1_gained:+.2f}" for g in by_group.itertuples())
    return (f"Best starter: {top.Abbreviation} ({top.avg_lap1_gained:+.2f} places on lap 1 over {top.starts} starts); "
            f"worst: {bot.Abbreviation} ({bot.avg_lap1_gained:+.2f}). By grid group: {grp}.")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    r, q, laps, clean = load()
    starts = race_starts(r, laps)

    steps = [("1. Team pace", lambda: team_pace(r, clean)),
             ("2. Teammate head-to-heads", lambda: teammates(r, q, starts)),
             ("3. Qualifying vs race", lambda: positions_gained(starts)),
             ("4. Tyre degradation", lambda: tyre_deg(r, clean)),
             ("5. Biggest surprise", lambda: surprise(starts)),
             ("6. Best starters", lambda: lap1(starts))]
    for title, fn in steps:
        print(f"{title}: {fn()}")

    print(f"\nSmall-sample flags ({len(warnings)}):")
    for w in warnings:
        print(f"  - {w}")
    print(f"\nTables written to {OUT}")


if __name__ == "__main__":
    main()
