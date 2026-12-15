# F1 2026 Review

**What did the 2026 Formula 1 season look like in the timing data?** Which team had the
fastest race pace, and did anyone close the gap? Who beat their teammate? Who gained
places on race day and on lap 1? Which teams were kindest to their tyres?

This project pulls every qualifying, sprint and Grand Prix session of 2026 (23 rounds,
6 sprints, 37,043 laps), checks the data, builds a table of clean laps, and answers those
questions with six analyses and a set of charts.

LinkedIn version of these charts: [carousel PDF](charts/carousel/f1_2026_carousel.pdf) · [slides](charts/carousel/).

## Data sources and licences

| Source | What it provides | Licence / terms |
|---|---|---|
| [FastF1](https://github.com/theOehrly/Fast-F1) 3.10 | Python access to the schedule, results, qualifying times and driver info | MIT |
| [Jolpica F1 API](https://github.com/jolpica/jolpica-f1) (Ergast successor), read through FastF1 | The results, grid, points, qualifying times and driver data FastF1 returns without an F1TV sign-in | Data: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), non-commercial ([terms](https://github.com/jolpica/jolpica-f1/blob/main/TERMS.md)) |
| [TracingInsights/2026](https://github.com/TracingInsights/2026) | Lap times, sectors, compound, stint, tyre life, pit in/out, track status (`session_laptimes.json`), generated from F1 live timing with FastF1 | Apache-2.0 |

Team colours come from the table bundled with FastF1 (`fastf1.plotting`).

FastF1 3.10 needs an F1TV subscription to read F1's live-timing data. This project doesn't
use it: results come from Jolpica and laps from TracingInsights.

Because the Jolpica data is CC BY-NC-SA 4.0, anything built from it, including this
repository's derived tables and charts, is for **non-commercial use**, must **credit the
source**, and must be **shared under the same licence**. The raw and derived data
(`data/`) are not committed; run the pipeline to rebuild them.

TracingInsights and this project are unofficial and not associated with the Formula 1
companies. F1, FORMULA ONE, FORMULA 1, FIA FORMULA ONE WORLD CHAMPIONSHIP, GRAND PRIX and
related marks are trade marks of Formula One Licensing B.V.

## Method

1. **Pull** ([src/pull_data.py](src/pull_data.py)). The race list comes from FastF1's event
   schedule, not a hard-coded list. For every qualifying, sprint and Grand Prix session it
   saves results and laps to parquet. A session that fails is logged and skipped.
2. **Check** ([src/checks.py](src/checks.py)). Counts races and drivers per session,
   compares the laps file with laps completed, looks for missing times and tyre data, and
   recomputes the championship from race + sprint results. The recomputed driver and
   constructor standings match the official table exactly, on points and position.
3. **Clean** ([src/clean_laps.py](src/clean_laps.py)). Starts from Grand Prix and sprint laps
   (qualifying is left out) and removes, in order:
   - laps with no lap time
   - **lap 1** (standing start)
   - in-laps and out-laps (a pit-in or pit-out time on the lap)
   - **safety car, virtual safety car and red-flag laps** (track status 4, 5, 6 or 7 at any
     point in the lap)
   - laps slower than **107% of the driver's median in that session, on the same kind of
     tyre**: wet (intermediate, wet) and dry (soft, medium, hard) laps have separate
     medians, so a wet-to-dry race keeps its wet laps. Laps with no known compound are
     compared with the driver's overall median.

   This keeps 24,630 of 29,371 race and sprint laps (84%).
4. **Analyse** ([src/analysis.py](src/analysis.py)), writing tables to `data/outputs/`:
   - **Team pace:** each team's median clean lap in dry Grand Prix running, as a % gap
     to the fastest team that race; first half (rounds 1–11) vs second half (12–23).
   - **Teammates:** qualifying and race head-to-heads per pairing. A stand-in pairing is
     its own row, so mid-season seat swaps are handled. The qualifying gap is taken in the
     last session both drivers reached (Q3, else Q2, else Q1).
   - **Grid vs finish:** average places gained, classified finishes only, no DNS or
     pit-lane starts.
   - **Tyre degradation:** lap-time slope against tyre age per stint (dry races, stints
     of 8+ clean laps), with a fuel correction: 0.03 s per kg × 100 kg spread evenly over
     the race distance, which comes to 0.038–0.068 s per lap.
   - **Biggest comebacks:** finish vs grid.
   - **Lap 1:** grid position vs position at the end of lap 1, from the raw laps (not the
     clean table), without DNS, pit-lane starts or lap-1 retirements.
5. **Chart** ([src/charts.py](src/charts.py)): the same six charts in two styles from the same
   data: plain analytical charts for this README (`charts/report/`) and an 8-slide LinkedIn
   carousel with a PDF (`charts/carousel/`).

## Key findings

**1. Mercedes had the fastest race pace, but 9 of its 10 rivals closed the gap.** Mercedes was
0.12% off the fastest team on average and fastest in 12 of 23 Grands Prix. Aston Martin
improved most (4.61% → 3.09% off the pace), and Red Bull went from 0.79% to 0.31%.

![Team pace](charts/report/01_team_pace.png)

**2. Alonso out-qualified Stroll 21–2, the most one-sided teammate battle.** The
closest was Lawson vs Lindblad at RB: 10–10 in qualifying, with a median gap of 0.02%.

![Teammate head-to-heads](charts/report/02_teammates.png)

**3. Stroll gained the most places from grid to flag (+3.2 per classified finish); Russell
lost the most (−1.1).** Drivers who start near the back have more places to gain, and
front-runners have more to lose.

![Positions gained](charts/report/03_positions_gained.png)

**4. Audi was the kindest to its tyres on all three compounds.** Before the fuel correction,
the median slope ranks the compounds as expected: soft 0.013, medium 0.008 and hard
0.006 s per lap.

![Tyre degradation](charts/report/04_tyres.png)

**5. Verstappen's P21 to P2 in São Paulo was the biggest comeback**, ahead of Antonelli
winning the Italian Grand Prix from P19.

![Comebacks](charts/report/05_comebacks.png)

**6. Sainz was the best starter, gaining 1.87 places on lap 1 per race; Hadjar lost the most
(−1.61).** On average, drivers starting P1–10 lose places on lap 1, and drivers starting
P11 or lower gain them.

![Lap 1](charts/report/06_lap1.png)

## Limitations

- **Unofficial sources.** Results come from Jolpica and laps from TracingInsights, both
  built from F1 timing by volunteers. The standings check matches the official table, but
  individual laps can be wrong.
- **Qualifying gaps.** Jolpica leaves out drivers who set no valid qualifying time, so
  rounds 1 and 14 list 19 and 20 drivers. A driver with a time wins that head-to-head
  by default.
- **Missing tyre data.** Six stints have no compound or tyre life in the source (one in
  Hungary, four in Bahrain, one in Canada qualifying).
- **Pit-lane starts are inferred.** The results give every pit-lane starter a normal grid
  slot, so a pit-lane start is taken as a pit exit within 30 s of the start of lap 1
  (15 cases).
- **The fuel correction is an assumption, not data.** It is several times larger than the
  raw tyre slopes, so the corrected degradation numbers mostly reflect it. Compare teams
  and compounds, not absolute values. Wet-affected rounds (Canada, Bahrain, São Paulo)
  are left out of the tyre analysis.
- **Median lap pace mixes several effects**: strategy, tyre choice, traffic and car
  performance all feed into it. It is a pace indicator, not a car ranking.
- **Small samples.** Stand-in pairings (Bearman/Cameron, Bearman/Hirakawa,
  Lindblad/Tsunoda, Lawson/Verstappen) and drivers with under 5 races are flagged in the
  outputs and left out of the headline claims.
- **Race head-to-heads use the classification order,** so a retirement counts as
  finishing behind.

## How to run

Tested with Python 3.13. From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Then run the pipeline in order:

```powershell
python -m src.pull_data      # data/*.parquet (a few minutes the first time, then cached)
python -m src.checks         # sanity checks; recomputed standings vs official
python -m src.clean_laps     # data/laps_clean.parquet
python -m src.analysis       # data/outputs/*.csv, with one takeaway per analysis
python -m src.charts         # charts/report/ and charts/carousel/ (--style report|carousel for one)
```

`python -m src.pull_data --rounds 1 2` pulls just some rounds.

| Path | Contents |
|---|---|
| `src/` | The pipeline above, plus `f1_setup.py` (paths and FastF1 cache) |
| `data/` | Parquet files, `outputs/` tables and logs (git-ignored, rebuilt by the pipeline) |
| `cache/` | FastF1 and TracingInsights download cache (git-ignored) |
| `charts/report/` | Analytical charts (1600×1000) used in this README |
| `charts/carousel/` | LinkedIn carousel: 8 slides (1080×1350) and `f1_2026_carousel.pdf` |
| `fonts/` | Titillium Web for the carousel (SIL Open Font License, `fonts/OFL.txt`) |
| `post/` | LinkedIn post draft |
| `notebooks/` | Space for exploration |

## Licence

- **Code** (`src/` and the other scripts and config): [MIT](LICENSE), © 2026 Gokul Sajeevan.
- **Data and charts**: the tables in `data/` and the images in `charts/` are built from
  Jolpica data, so they are under
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): credit the
  sources (FastF1, Jolpica, TracingInsights), non-commercial use only, and share
  adaptations under the same licence. The MIT licence does not cover them.
