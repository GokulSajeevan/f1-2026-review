"""Sanity checks on the parquet files written by src.pull_data.

Prints a report and flags anything odd. Checks:
    1. Races: rounds, and that every round has its qualifying/sprint/race results and laps
    2. Drivers per session: entries, starters, and starters with no laps
    3. Missing laps: laps completed (results) vs laps in laps.parquet, gaps, missing times/tyres
    4. Points: the points scale, and the championship recomputed from race + sprint results
       (compared with the official Jolpica standings when online; --offline skips that)

Usage (from the project root):
    python -m src.checks
    python -m src.checks --offline
"""
from __future__ import annotations

import argparse

import pandas as pd

try:
    from src.f1_setup import DATA_DIR
except ImportError:
    from f1_setup import DATA_DIR

RACE_POINTS = {1: 25, 2: 18, 3: 15, 4: 12, 5: 10, 6: 8, 7: 6, 8: 4, 9: 2, 10: 1}
SPRINT_POINTS = {1: 8, 2: 7, 3: 6, 4: 5, 5: 4, 6: 3, 7: 2, 8: 1}
DNS = "Did not start"

flags: list[str] = []


def flag(msg: str) -> None:
    flags.append(msg)
    print(f"  !! {msg}")


def section(title: str) -> None:
    print(f"\n== {title} " + "=" * max(0, 70 - len(title)))


def load() -> dict[str, pd.DataFrame]:
    names = ["race_results", "sprint_results", "quali_results", "laps", "drivers"]
    return {n: pd.read_parquet(DATA_DIR / f"{n}.parquet") for n in names}


# --------------------------------------------------------------------------- 1. races

def check_races(d: dict[str, pd.DataFrame]) -> None:
    section("1. Races")
    race, sprint, quali, laps = d["race_results"], d["sprint_results"], d["quali_results"], d["laps"]
    rounds = sorted(int(r) for r in race.RoundNumber.unique())
    print(f"  {len(rounds)} Grands Prix, rounds {rounds[0]}-{rounds[-1]}; "
          f"{sprint.RoundNumber.nunique()} sprints (rounds {sorted(int(r) for r in sprint.RoundNumber.unique())}); "
          f"{quali.RoundNumber.nunique()} qualifying sessions")
    if rounds != list(range(1, len(rounds) + 1)):
        flag(f"round numbers are not contiguous: {rounds}")
    if set(quali.RoundNumber) != set(rounds):
        flag(f"qualifying missing for rounds {sorted(set(rounds) - set(quali.RoundNumber))}")

    have = {(r, s) for r, s in laps[["RoundNumber", "Session"]].drop_duplicates().itertuples(index=False)}
    for name, df in [("Race", race), ("Sprint", sprint), ("Qualifying", quali)]:
        for rnd in sorted(df.RoundNumber.unique()):
            if (rnd, name) not in have:
                flag(f"R{rnd:02d} {name}: results but no laps")
    for rnd, s in sorted(have):
        df = {"Race": race, "Sprint": sprint, "Qualifying": quali}[s]
        if rnd not in set(df.RoundNumber):
            flag(f"R{rnd:02d} {s}: laps but no results")


# --------------------------------------------------------------------------- 2. drivers

def check_drivers(d: dict[str, pd.DataFrame]) -> None:
    section("2. Drivers per session")
    laps = d["laps"]
    for name, df in [("Race", d["race_results"]), ("Sprint", d["sprint_results"]), ("Qualifying", d["quali_results"])]:
        per = df.groupby("RoundNumber").size()
        usual = int(per.mode()[0])
        print(f"  {name}: {usual} entries per session usually "
              f"(min {per.min()}, max {per.max()})")
        session_laps = laps[laps.Session == name]
        for rnd, n in per[per != usual].items():
            ev = df.loc[df.RoundNumber == rnd, "EventName"].iat[0]
            gp = d["race_results"][d["race_results"].RoundNumber == rnd]
            absent = sorted(set(gp.Abbreviation) - set(df.loc[df.RoundNumber == rnd, "Abbreviation"]))
            detail = []
            for drv in absent:
                dl = session_laps[(session_laps.RoundNumber == rnd) & (session_laps.Driver == drv)]
                detail.append(f"{drv} ({dl.LapTime.notna().sum()} timed laps)")
            flag(f"R{rnd:02d} {ev} {name}: {n} entries (usually {usual}); "
                 f"missing {', '.join(detail)}. Source omits drivers with no valid time")

        if name == "Qualifying":
            continue
        starters = df[df.Status != DNS]
        in_laps = session_laps.groupby("RoundNumber").Driver.apply(lambda s: set(s))
        for rnd, grp in starters.groupby("RoundNumber"):
            missing = set(grp.Abbreviation) - in_laps.get(rnd, set())
            if missing:
                flag(f"R{rnd:02d} {name}: started but no laps: {sorted(missing)}")
        dns = df[df.Status == DNS]
        if len(dns):
            print(f"  {name}: {len(dns)} non-starters: "
                  + ", ".join(f"R{r:02d} {a}" for r, a in zip(dns.RoundNumber, dns.Abbreviation)))
        for r in dns.itertuples():
            dl = session_laps[(session_laps.RoundNumber == r.RoundNumber) & (session_laps.Driver == r.Abbreviation)]
            if len(dl):
                flag(f"R{r.RoundNumber:02d} {name} {r.Abbreviation}: classified 'Did not start' but has "
                     f"{len(dl)} lap(s) in the file ({dl.LapTime.notna().sum()} timed)")

    # drivers in the laps file who are not in that session's results
    res = pd.concat([d["race_results"], d["sprint_results"], d["quali_results"]])
    known = set(zip(res.RoundNumber, res.Session, res.Abbreviation))
    extra = {k for k in zip(laps.RoundNumber, laps.Session, laps.Driver) if k not in known}
    if extra:
        print("  Laps but no result (see the entry counts above): "
              + ", ".join(f"R{r:02d} {s} {drv}" for r, s, drv in sorted(extra)))

    # mid-season seat changes (informational)
    seats = d["drivers"].groupby("Abbreviation").TeamName.unique()
    moved = seats[seats.map(len) > 1]
    for drv, teams in moved.items():
        print(f"  info: {drv} drove for {', '.join(teams)}")


# --------------------------------------------------------------------------- 3. laps

def check_laps(d: dict[str, pd.DataFrame]) -> None:
    section("3. Missing laps")
    laps = d["laps"]
    for name, res in [("Race", d["race_results"]), ("Sprint", d["sprint_results"])]:
        lp = laps[laps.Session == name]
        m = lp.merge(res[["RoundNumber", "Abbreviation", "Laps"]],
                     left_on=["RoundNumber", "Driver"], right_on=["RoundNumber", "Abbreviation"], how="left")
        beyond = m.LapNumber > m.Laps  # laps after the last one the classification counts
        got = (m.assign(upto=~beyond, beyond_timed=beyond & m.LapTime.notna(), beyond_untimed=beyond & m.LapTime.isna())
               .groupby(["RoundNumber", "Driver"], as_index=False)
               .agg(upto=("upto", "sum"), beyond_timed=("beyond_timed", "sum"), beyond_untimed=("beyond_untimed", "sum"))
               .rename(columns={"Driver": "Abbreviation"}))
        cmp = (res[["RoundNumber", "Abbreviation", "Laps", "Status"]]
               .merge(got, on=["RoundNumber", "Abbreviation"], how="left", validate="one_to_one")
               .set_index(["RoundNumber", "Abbreviation"]))
        cmp = cmp[cmp.Status != DNS].fillna({"upto": 0, "beyond_timed": 0, "beyond_untimed": 0})
        short = cmp[cmp.upto < cmp.Laps]
        print(f"  {name}: {len(cmp)} starters; every completed lap present for {len(cmp) - len(short)}; "
              f"{int(cmp.beyond_untimed.sum())} untimed laps after a driver's last completed lap "
              f"(the lap a retiree didn't finish: expected)")
        for (rnd, drv), row in short.iterrows():
            flag(f"R{rnd:02d} {name} {drv}: only {int(row.upto)} of {int(row.Laps)} completed laps in file ({row.Status})")
        for (rnd, drv), row in cmp[cmp.beyond_timed > 0].iterrows():
            flag(f"R{rnd:02d} {name} {drv}: {int(row.beyond_timed)} timed lap(s) beyond the {int(row.Laps)} "
                 f"laps the classification gives ({row.Status})")

        # gaps in lap numbering
        for (rnd, drv), g in lp.groupby(["RoundNumber", "Driver"]):
            n = g.LapNumber.dropna().astype(int)
            gaps = sorted(set(range(1, n.max() + 1)) - set(n))
            if gaps:
                flag(f"R{rnd:02d} {name} {drv}: lap numbers missing {gaps}")

    print("  Missing values (share of laps):")
    for name, lp in laps.groupby("Session"):
        no_time = lp.LapTime.isna()
        no_tyre = lp.Compound.isna() | lp.Compound.eq("UNKNOWN")
        print(f"    {name:<11} {len(lp):>6} laps | no LapTime {no_time.sum():>5} ({no_time.mean():.1%})"
              f" | no compound {no_tyre.sum():>3} | no TyreLife {lp.TyreLife.isna().sum():>3}"
              f" | no Stint {lp.Stint.isna().sum():>3}")
        if name != "Qualifying":  # in qualifying, out/cool-down laps have no time by design
            # Untimed laps are expected on lap 1, under SC/VSC/red flag, and on a retiree's last lap.
            neutral = lp.TrackStatus.fillna("").str.contains("[4567]") | lp.LapNumber.eq(1)
            last = lp.LapNumber.eq(lp.groupby(["RoundNumber", "Driver"]).LapNumber.transform("max"))
            unexplained = no_time & ~neutral & ~last
            print(f"      of the untimed laps: {(no_time & lp.LapNumber.eq(1)).sum()} lap 1, "
                  f"{(no_time & neutral & ~lp.LapNumber.eq(1)).sum()} under SC/VSC/red flag, "
                  f"{(no_time & last & ~neutral).sum()} a driver's last lap, {unexplained.sum()} other")
            per = lp.assign(u=unexplained).groupby("RoundNumber").u.sum()
            for rnd, n in per[per > 0].items():
                sub = lp[unexplained & lp.RoundNumber.eq(rnd)]
                flag(f"R{rnd:02d} {name}: {n} untimed green-flag lap(s), laps "
                     f"{sorted(sub.LapNumber.astype(int).unique().tolist())} (status {sorted(sub.TrackStatus.unique().tolist())})")
        bad = lp[no_tyre].groupby(["RoundNumber", "Driver", "Stint"]).size()
        for (rnd, drv, stint), n in bad[bad >= 5].items():
            flag(f"R{rnd:02d} {name} {drv}: stint {stint:.0f} has no compound/tyre life ({n} laps)")


# --------------------------------------------------------------------------- 4. points

def countback_order(res: pd.DataFrame, key: str) -> pd.DataFrame:
    """Total points, ties broken by most wins, then most 2nds, ... (Grand Prix results only)."""
    total = res.groupby(key).Points.sum().rename("Points")
    gp = res[res.Session == "Race"]
    finishes = (gp.dropna(subset=["Position"])
                .pivot_table(index=key, columns="Position", values="Points", aggfunc="size", fill_value=0))
    table = pd.concat([total, finishes], axis=1).fillna(0)
    cols = ["Points"] + sorted(c for c in table.columns if c != "Points")
    table = table.sort_values(cols, ascending=False)
    out = table[["Points"]].copy()
    out.insert(0, "Pos", range(1, len(out) + 1))
    out["Wins"] = table.get(1.0, 0).astype(int)
    return out


def check_points(d: dict[str, pd.DataFrame], offline: bool) -> None:
    section("4. Points and championship")
    race, sprint = d["race_results"], d["sprint_results"]

    for name, df, scale in [("Race", race, RACE_POINTS), ("Sprint", sprint, SPRINT_POINTS)]:
        expected = df.Position.map(lambda p: scale.get(int(p), 0) if pd.notna(p) else 0)
        odd = df[df.Points != expected]
        print(f"  {name}: {len(df) - len(odd)}/{len(df)} rows score the standard points for their position")
        for _, r in odd.iterrows():
            flag(f"R{r.RoundNumber:02d} {name} {r.Abbreviation}: P{r.Position:.0f} scored {r.Points:g} "
                 f"(standard {scale.get(int(r.Position), 0) if pd.notna(r.Position) else 0}), status {r.Status}")

    res = pd.concat([race, sprint], ignore_index=True)
    # the team a driver ended the season with, for display
    last_team = d["drivers"].sort_values("RoundNumber").groupby("Abbreviation").TeamName.last()

    drivers = countback_order(res, "Abbreviation")
    drivers.insert(1, "Team", last_team.reindex(drivers.index))
    teams = countback_order(res, "TeamName")

    official_d = official_t = None
    if not offline:
        try:
            import fastf1
            from fastf1.ergast import Ergast
            fastf1.set_log_level("ERROR")
            year = int(race.Year.iat[0])
            e = Ergast()
            od = e.get_driver_standings(year).content[0].set_index("driverCode")
            ot = e.get_constructor_standings(year).content[0].set_index("constructorName")
            official_d, official_t = od[["position", "points"]], ot[["position", "points"]]
        except Exception as exc:
            print(f"  (official standings not fetched: {type(exc).__name__}: {exc})")

    for label, table, off in [("Drivers", drivers, official_d), ("Constructors", teams, official_t)]:
        if off is not None:
            table["Official"] = off.points.reindex(table.index)
            table["OffPos"] = off.position.reindex(table.index)
            bad = table[(table.Points != table.Official) | (table.Pos != table.OffPos)]
            for idx, r in bad.iterrows():
                flag(f"{label}: {idx} recomputed P{r.Pos} {r.Points:g} pts, official P{r.OffPos} {r.Official:g} pts")
            print(f"\n  {label} championship (recomputed; {'matches' if bad.empty else 'DIFFERS FROM'} official):")
        else:
            print(f"\n  {label} championship (recomputed):")
        shown = table.drop(columns=[c for c in ["OffPos"] if c in table]).copy()
        print("    " + shown.to_string(float_format=lambda x: f"{x:g}").replace("\n", "\n    "))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offline", action="store_true", help="don't fetch official standings")
    args = parser.parse_args()
    pd.set_option("display.width", 200)

    d = load()
    print("Loaded: " + ", ".join(f"{k} {len(v)} rows" for k, v in d.items()))
    check_races(d)
    check_drivers(d)
    check_laps(d)
    check_points(d, args.offline)

    section(f"Summary: {len(flags)} flag(s)")
    for f in flags:
        print(f"  - {f}")


if __name__ == "__main__":
    main()
