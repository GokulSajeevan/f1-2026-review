"""Pull every qualifying, sprint and race session of a season and save to data/ as parquet.

Outputs (in data/):
    race_results.parquet    one row per driver per Grand Prix
    sprint_results.parquet  one row per driver per sprint (same columns as race results)
    quali_results.parquet   one row per driver per qualifying session (Q1/Q2/Q3 times)
    laps.parquet            every lap of every qualifying, sprint and race session
                            (lap/sector times, compound, stint, tyre life, pit in/out)
    drivers.parquet         driver + team info per round, with team colours
    pull_data.log           log of the run, including every session that failed

Sources
-------
* Schedule, results, qualifying times, driver info: FastF1 (which falls back to
  the Jolpica/Ergast API when the F1 live-timing API needs a sign-in).
* Lap times: TracingInsights, https://github.com/TracingInsights/2026
  (Apache-2.0). Their per-session ``session_laptimes.json`` files are generated
  from the official F1 live timing with FastF1; downloads are cached under
  cache/tracinginsights/.

The race list comes from FastF1's event schedule. Sessions that have not
happened yet are skipped; sessions that fail are logged and skipped.

Usage (from the project root):
    python -m src.pull_data                 # full 2026 season
    python -m src.pull_data --rounds 1 2    # only some rounds
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from importlib import resources
from urllib.parse import quote

import fastf1
import pandas as pd
import requests

try:
    from src.f1_setup import CACHE_DIR, DATA_DIR, enable_cache
except ImportError:  # run as `python src/pull_data.py`
    from f1_setup import CACHE_DIR, DATA_DIR, enable_cache

log = logging.getLogger("pull_data")

# FastF1 session name -> FastF1 session code. Names are also TracingInsights' folder names.
SESSIONS = {"Qualifying": "Q", "Sprint": "S", "Race": "R"}

LAPS_URL = "https://raw.githubusercontent.com/TracingInsights/{year}/main/{event}/{session}/session_laptimes.json"
LAPS_CACHE = CACHE_DIR / "tracinginsights"

_ID_COLS = ["DriverNumber", "Abbreviation", "FullName", "TeamName", "TeamId", "Position"]
_RACE_COLS = _ID_COLS + ["ClassifiedPosition", "GridPosition", "Time", "Status", "Points", "Laps"]
RESULT_COLS = {"Race": _RACE_COLS, "Sprint": _RACE_COLS, "Qualifying": _ID_COLS + ["Q1", "Q2", "Q3"]}

DRIVER_COLS = [
    "DriverNumber", "Abbreviation", "DriverId", "FirstName", "LastName", "FullName",
    "BroadcastName", "CountryCode", "HeadshotUrl", "TeamName", "TeamId", "TeamColor",
]

# TracingInsights laptimes.json key -> FastF1 Laps column (same names/order as FastF1).
LAP_FIELDS = {
    "drv": "Driver", "dNum": "DriverNumber", "team": "Team", "lap": "LapNumber",
    "time": "LapTime", "s1": "Sector1Time", "s2": "Sector2Time", "s3": "Sector3Time",
    "stint": "Stint", "compound": "Compound", "life": "TyreLife", "fresh": "FreshTyre",
    "pin": "PitInTime", "pout": "PitOutTime",
    "sesT": "Time", "lST": "LapStartTime", "lSD": "LapStartDate",
    "pos": "Position", "status": "TrackStatus", "pb": "IsPersonalBest",
    "del": "Deleted", "delR": "DeletedReason", "iacc": "IsAccurate",
}
LAP_SECONDS = ["LapTime", "Sector1Time", "Sector2Time", "Sector3Time",
               "PitInTime", "PitOutTime", "Time", "LapStartTime"]
LAP_FLOATS = ["LapNumber", "Stint", "TyreLife", "Position"]
LAP_BOOLS = ["FreshTyre", "IsPersonalBest", "Deleted", "IsAccurate"]


# --------------------------------------------------------------------------- setup

def setup_logging() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%H:%M:%S")
    file_handler = logging.FileHandler(DATA_DIR / "pull_data.log", mode="w", encoding="utf-8")
    console = logging.StreamHandler(sys.stdout)
    for h in (file_handler, console):
        h.setFormatter(fmt)
        log.addHandler(h)
    log.setLevel(logging.INFO)
    fastf1.set_log_level("ERROR")  # FastF1 is very chatty; our own log covers failures


def disable_f1tv_signin() -> None:
    """Stop FastF1 (>= 3.10) from trying to sign in to F1TV on every request.

    Without a stored token it would prompt for credentials repeatedly in a
    terminal. Results still load through the Jolpica fallback. Uses FastF1
    internals, so it is guarded.
    """
    try:
        from fastf1.internals.f1account import token_manager
    except ImportError:  # FastF1 without F1 account support
        return
    token = token_manager.get_stored()
    if token is None or not token.is_valid():
        token_manager.get = lambda *a, **k: None


def load_team_colours(year: int) -> dict[str, tuple[str, str]]:
    """FastF1's bundled team colour table for a season: {key: (short_name, official hex)}."""
    try:
        raw = json.loads(resources.files("fastf1.plotting").joinpath("constants.json").read_text("utf-8"))
        teams = raw[str(year)]["teams"]
    except Exception as exc:
        log.warning("No bundled team colours for %d (%s)", year, exc)
        return {}
    return {k: (t["short_name"], t["colors"]["official"]) for k, t in teams.items()}


def match_colour(team_name: str, table: dict[str, tuple[str, str]]) -> str | None:
    """Match an F1/Ergast team name ('RB F1 Team', 'Haas F1 Team') to the colour table."""
    name = str(team_name).lower()
    for key, (short, colour) in sorted(table.items(), key=lambda kv: -len(kv[0])):
        s = short.lower()
        if key in name or name == s or name.startswith(s + " "):
            return colour
    return None


# --------------------------------------------------------------------------- loading

def pick(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Select the columns that exist (FastF1 columns vary slightly between versions)."""
    return pd.DataFrame(df[[c for c in cols if c in df.columns]])


def add_meta(df: pd.DataFrame, event, session_name: str, session_date) -> pd.DataFrame:
    meta = {
        "Year": event["EventDate"].year,
        "RoundNumber": int(event["RoundNumber"]),
        "EventName": event["EventName"],
        "Country": event["Country"],
        "Location": event["Location"],
        "Session": session_name,
        "SessionDateUtc": session_date,
    }
    return pd.concat([pd.DataFrame(meta, index=df.index), df], axis=1)


def event_sessions(event) -> list[str]:
    """Names of this event's sessions, from the schedule (Session1..Session5)."""
    return [event[f"Session{i}"] for i in range(1, 6) if isinstance(event.get(f"Session{i}"), str)]


def session_date_utc(event, session_name: str) -> pd.Timestamp:
    ts = pd.Timestamp(event.get_session_date(session_name, utc=True))
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def load_results(year: int, rnd: int, session_name: str) -> pd.DataFrame:
    session = fastf1.get_session(year, rnd, SESSIONS[session_name])
    session.load(laps=False, telemetry=False, weather=False, messages=False)
    results = session.results
    if results is None or results.empty:
        raise RuntimeError("no results returned")
    return results


def fetch_laptimes(year: int, event_name: str, session_name: str) -> dict:
    """Download (or read from cache) TracingInsights' session_laptimes.json."""
    cached = LAPS_CACHE / str(year) / event_name / session_name / "session_laptimes.json"
    if cached.exists():
        return json.loads(cached.read_text("utf-8"))
    url = LAPS_URL.format(year=year, event=quote(event_name), session=quote(session_name))
    resp = requests.get(url, timeout=60)
    if resp.status_code == 404:
        raise FileNotFoundError(f"not published: {url}")
    resp.raise_for_status()
    data = resp.json()
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_text(resp.text, "utf-8")
    return data


def laptimes_to_frame(data: dict) -> pd.DataFrame:
    """Turn a TracingInsights column-oriented laptimes dict into FastF1-style lap columns."""
    df = pd.DataFrame({col: data.get(key) for key, col in LAP_FIELDS.items()})
    df = df.replace({"None": None})
    for c in LAP_SECONDS:
        df[c] = pd.to_timedelta(pd.to_numeric(df[c], errors="coerce"), unit="s")
    for c in LAP_FLOATS:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    for c in LAP_BOOLS:
        df[c] = df[c].astype("boolean")
    df["LapStartDate"] = pd.to_datetime(df["LapStartDate"], errors="coerce")
    for c in ["Driver", "DriverNumber", "Team", "Compound", "TrackStatus", "DeletedReason"]:
        df[c] = df[c].astype("string")
    return df.sort_values(["Driver", "LapNumber"]).reset_index(drop=True)


def pull_season(year: int, rounds: list[int] | None = None) -> None:
    enable_cache()
    disable_f1tv_signin()
    colours = load_team_colours(year)
    now = pd.Timestamp(datetime.now(timezone.utc))

    schedule = fastf1.get_event_schedule(year, include_testing=False)
    if rounds:
        schedule = schedule[schedule["RoundNumber"].isin(rounds)]
    log.info("Schedule: %d events for %d", len(schedule), year)

    results_by_session: dict[str, list[pd.DataFrame]] = {s: [] for s in SESSIONS}
    all_laps, drivers = [], []
    failures: list[str] = []
    not_run: list[str] = []

    for _, event in schedule.iterrows():
        rnd, name = int(event["RoundNumber"]), event["EventName"]
        available = event_sessions(event)
        for session_name in SESSIONS:
            if session_name not in available:
                continue  # e.g. no Sprint on a conventional weekend
            label = f"R{rnd:02d} {name} - {session_name}"
            when = session_date_utc(event, session_name)
            if when > now:
                not_run.append(label)
                log.info("%s: not run yet (%s), skipping", label, when)
                continue

            # results (FastF1 / Jolpica)
            try:
                results = load_results(year, rnd, session_name)
            except Exception as exc:  # keep going whatever FastF1 throws
                failures.append(f"{label} results: {type(exc).__name__}: {exc}")
                log.error("%s: results FAILED - %s: %s", label, type(exc).__name__, exc)
                results = None
            if results is not None:
                results_by_session[session_name].append(
                    add_meta(pick(results, RESULT_COLS[session_name]), event, session_name, when))
                drivers.append(add_meta(pick(results, DRIVER_COLS), event, session_name, when))

            # laps (TracingInsights), independent of the results
            try:
                laps = laptimes_to_frame(fetch_laptimes(year, name, session_name))
                if laps.empty:
                    raise RuntimeError("no laps in file")
                all_laps.append(add_meta(laps, event, session_name, when))
            except Exception as exc:
                failures.append(f"{label} laps: {type(exc).__name__}: {exc}")
                log.error("%s: laps FAILED - %s: %s", label, type(exc).__name__, exc)
                laps = None

            log.info("%s: results %s, laps %s", label,
                     f"{len(results)} drivers" if results is not None else "FAILED",
                     f"{len(laps)} ({laps['Driver'].nunique()} drivers)" if laps is not None else "FAILED")

    save(results_by_session["Race"], "race_results")
    save(results_by_session["Sprint"], "sprint_results")
    save(results_by_session["Qualifying"], "quali_results")
    save(all_laps, "laps")
    save_drivers(drivers, colours)

    log.info("Done. %d failed, %d not run yet.", len(failures), len(not_run))
    for f in failures:
        log.warning("FAILED: %s", f)


# --------------------------------------------------------------------------- saving

def save(frames: list[pd.DataFrame], name: str) -> None:
    if not frames:
        log.warning("No data for %s, nothing written", name)
        return
    df = pd.concat(frames, ignore_index=True)
    path = DATA_DIR / f"{name}.parquet"
    df.to_parquet(path, index=False)
    log.info("Wrote %s (%d rows)", path.name, len(df))


def save_drivers(frames: list[pd.DataFrame], colours: dict[str, tuple[str, str]]) -> None:
    """One row per driver per round (drivers can change seat mid-season)."""
    if not frames:
        log.warning("No data for drivers, nothing written")
        return
    df = pd.concat(frames, ignore_index=True)
    # Prefer the Grand Prix entry for a round, then sprint, then qualifying.
    rank = {"Qualifying": 0, "Sprint": 1, "Race": 2}
    df["_rank"] = df["Session"].map(rank)
    df = (
        df.sort_values(["RoundNumber", "_rank"])
        .drop_duplicates(["RoundNumber", "DriverNumber"], keep="last")
        .drop(columns=["_rank", "Session", "SessionDateUtc"])
    )

    # Team colour: live-timing value when present, else FastF1's bundled table.
    live = df.get("TeamColor", pd.Series(index=df.index, dtype=object)).fillna("").astype(str).str.lstrip("#")
    live = ("#" + live).where(live != "")
    bundled = df["TeamName"].map(lambda t: match_colour(t, colours))
    df["TeamColor"] = live.fillna(bundled).str.lower()
    for team in df.loc[df["TeamColor"].isna(), "TeamName"].unique():
        log.warning("No team colour found for %r", team)

    df = df.sort_values(["RoundNumber", "TeamName", "DriverNumber"]).reset_index(drop=True)
    path = DATA_DIR / "drivers.parquet"
    df.to_parquet(path, index=False)
    log.info("Wrote %s (%d rows)", path.name, len(df))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--year", type=int, default=2026)
    parser.add_argument("--rounds", type=int, nargs="+", help="only these round numbers")
    args = parser.parse_args()
    setup_logging()
    pull_season(args.year, args.rounds)


if __name__ == "__main__":
    main()
