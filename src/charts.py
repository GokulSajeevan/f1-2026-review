"""The six analysis charts (data/outputs/), exported in two styles from the same data.

carousel  charts/carousel/  LinkedIn carousel: 1080x1350 slides in an F1-broadcast style
          (carbon background, red edge stripe, LAP n/8 counter, uppercase finding
          headlines, timing-tower rows), plus a cover and a closing slide, combined
          into charts/carousel/f1_2026_carousel.pdf. One style function, `slide()`.
report    charts/report/    GitHub/README: 1600x1000 analytical charts on white, default
          font, descriptive titles, labelled axes with units. One frame, `report_fig()`.

Both styles read the same `prep_*()` functions, so the numbers always agree.

Font (carousel): Titillium Web (SIL Open Font License, fonts/OFL.txt), loaded from fonts/.

Team colours come from data/drivers.parquet. They are the real team colours, so
several are close (the blues) or low-contrast on the background (Cadillac's #444444
on dark, light cyan/grey on white): every mark is labelled with its team or driver,
and marks under 3:1 contrast get an outline so they stay visible.

Usage (from the project root, after src.analysis):
    python -m src.charts                    # both styles
    python -m src.charts --style report     # or carousel
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.offsetbox import AnnotationBbox, OffsetImage  # noqa: E402
from matplotlib.patches import FancyBboxPatch, PathPatch, Rectangle  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402
from PIL import Image  # noqa: E402

try:
    from src.f1_setup import CHARTS_DIR, DATA_DIR, PROJECT_ROOT
except ImportError:
    from f1_setup import CHARTS_DIR, DATA_DIR, PROJECT_ROOT

OUT = DATA_DIR / "outputs"
FONTS_DIR = PROJECT_ROOT / "fonts"

# ----------------------------------------------------------------------------- style
W, H, DPI = 1080, 1350, 100
MARGIN = 64                       # px, left/right
FOOTER = "Data: FastF1 / Jolpica / TracingInsights | Gokul Sajeevan"
FONT = "Titillium Web"

BG = "#0f0f12"                    # carbon surface
F1RED = "#e10600"                 # accent: left stripe, key number/name in headlines
INK = "#f4f4f6"                   # primary text
INK2 = "#a3a3ae"                  # secondary text: subtitle, ticks, footer
GRID = "#26262e"                  # hairline gridlines
AXIS = "#55555f"                  # zero line / baseline
ROW_SHADE = (1, 1, 1, 0.045)      # alternating timing-tower rows
NEUTRAL = "#34343e"               # the "other" part of a split bar
OUTLINE = "#d4d4dc"               # light outline for marks too dark for the background (Cadillac)
TAG_BG = "#1c1c23"                # boxed tags (lap counter, grid slots)
LAP1_GAIN = "#c9c9d1"             # slide 7 grid groups: light grey gained, F1 red lost
COMPOUND = {"SOFT": "#da291c", "MEDIUM": "#ffd12e", "HARD": "#f0f0ec"}  # FastF1 2026 compound colours

PX2PT = 72 / DPI                  # 1 px in points
SIZE = {"head": 46, "head_min": 30, "sub": 22, "label": 24, "small": 20, "tick": 19, "footer": 16, "lap": 16}
N_SLIDES = 8
FOOTER_TOP = H - 100              # content must end above this (px from top)


def register_fonts() -> None:
    files = sorted(FONTS_DIR.glob("TitilliumWeb-*.ttf"))
    if not files:
        raise SystemExit(f"Titillium Web not found in {FONTS_DIR}: see README (fonts/)")
    for f in files:
        font_manager.fontManager.addfont(str(f))


register_fonts()
import logging  # noqa: E402
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # arrow fallback weights
plt.rcParams.update({
    # Titillium has no arrow glyphs: matplotlib falls back per glyph to DejaVu Sans (bundled)
    "font.family": [FONT, "DejaVu Sans"], "font.weight": "normal", "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK, "axes.edgecolor": AXIS,
    "figure.facecolor": BG, "axes.facecolor": "none", "savefig.facecolor": BG,
})


def px(x: float) -> float:
    """Pixels -> figure fraction (horizontal)."""
    return x / W


def py(y: float) -> float:
    """Pixels from the top -> figure fraction (vertical)."""
    return 1 - y / H


def text_width(fig, s: str, size: float, weight="normal") -> float:
    t = fig.text(0, 0, s, fontsize=size, weight=weight)
    w = t.get_window_extent(fig.canvas.get_renderer()).width
    t.remove()
    return w


def wrap(fig, text: str, size: float, width_px: float, weight="normal") -> str:
    """Greedy word wrap measured with the real font."""
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if text_width(fig, trial, size, weight) <= width_px or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return "\n".join(lines)


def text_bottom_px(fig, t) -> float:
    """Bottom edge of a text artist, in px from the top of the slide."""
    return H - t.get_window_extent(fig.canvas.get_renderer()).y0


def rich_text(fig, text: str, highlight: tuple[str, ...], x: float, top: float, width: float,
              size: float, min_size: float | None = None, max_lines: int | None = None,
              weight: str = "black", leading: float = 1.0, color: str = INK, accent: str = F1RED,
              upper: bool = True) -> float:
    """Word-wrapped text with highlighted phrases in the accent colour.

    Shrinks the size (down to min_size) until it fits in max_lines. Returns the
    bottom of the block in px from the top. `\\n` in the text forces a line break.
    """
    if upper:
        text, highlight = text.upper(), tuple(h.upper() for h in highlight)
    mask = np.zeros(len(text), bool)
    for h in highlight:
        i = text.find(h)
        if i >= 0:
            mask[i:i + len(h)] = True
    # words with their colour and a forced-break flag
    words, pos = [], 0
    for para_i, para in enumerate(text.split("\n")):
        for w in para.split(" "):
            if w:
                start = text.find(w, pos)
                pos = start + len(w)
                runs, k = [], start
                while k < pos:
                    j = k
                    while j < pos and mask[j] == mask[k]:
                        j += 1
                    runs.append((text[k:j], accent if mask[k] else color))
                    k = j
                words.append((runs, None, False))
        if para_i < text.count("\n"):
            words.append(("", color, True))

    def layout(sz):
        space = text_width(fig, "A A", sz, weight) - text_width(fig, "AA", sz, weight)
        lines, cur, cur_w = [], [], 0.0
        for w, c, brk in words:
            if brk:
                lines.append(cur)
                cur, cur_w = [], 0.0
                continue
            ww = sum(text_width(fig, t, sz, weight) for t, _ in w)
            add = ww + (space if cur else 0)
            if cur and cur_w + add > width:
                lines.append(cur)
                cur, cur_w = [(w, c, ww)], ww
            else:
                cur.append((w, c, ww))
                cur_w += add
        lines.append(cur)
        return lines, space

    sz = size
    lines, space = layout(sz)
    while max_lines and len(lines) > max_lines and sz > (min_size or sz):
        sz -= 1
        lines, space = layout(sz)
    size_px = sz / PX2PT
    cap = 0.70 * size_px                  # Titillium cap height
    advance = size_px * leading
    for li, line in enumerate(lines):
        baseline = top + cap + li * advance
        xx = x
        for runs, c, ww in line:
            rx = xx
            for t, rc in runs:
                fig.text(px(rx), py(baseline), t, fontsize=sz, weight=weight, color=rc, va="baseline")
                rx += text_width(fig, t, sz, weight)
            xx += ww + space
    return top + cap + (len(lines) - 1) * advance


# ----------------------------------------------------------------------------- background art

def carbon_texture() -> np.ndarray:
    """A very faint 2x2 twill carbon-fibre weave on the base colour."""
    y, x = np.mgrid[0:H, 0:W]
    block = ((x // 14) + (y // 14)) % 2
    diag = np.where(block == 0, (x + y) // 4 % 2, (x - y) // 4 % 2)
    base = np.array([int(BG[i:i + 2], 16) for i in (1, 3, 5)], float)
    shade = (diag * 2.0 + block * 1.0 - 1.5)[..., None]   # about +-2 levels
    # a soft light falloff from the top-left, like a studio graphic
    glow = (1 - np.clip(np.hypot(x / W, y / H) / 1.4, 0, 1))[..., None] * 4
    return np.clip(base + shade + glow, 0, 255).astype(np.uint8)


def checker(cells_x: int, cells_y: int, cell: int, light=(245, 245, 245), dark=(18, 18, 22)) -> np.ndarray:
    y, x = np.mgrid[0:cells_y * cell, 0:cells_x * cell]
    on = ((x // cell) + (y // cell)) % 2 == 0
    img = np.empty((*on.shape, 3), np.uint8)
    img[on], img[~on] = light, dark
    return img


def checker_fade(cell: int = 44, reach: float = 640, peak: float = 0.20) -> np.ndarray:
    """RGBA chequered pattern fading out from the top-right corner."""
    y, x = np.mgrid[0:H, 0:W]
    on = ((x // cell) + (y // cell)) % 2 == 0
    d = np.hypot(W - x, y)
    alpha = peak * np.clip(1 - d / reach, 0, 1) ** 1.6
    img = np.zeros((H, W, 4), float)
    img[..., :3] = 1.0
    img[..., 3] = np.where(on, alpha, 0)
    return img


def flag_icon(cell: int = 5, cols: int = 4, rows: int = 3) -> np.ndarray:
    """Small chequered flag on a pole, RGBA."""
    fw, fh = cols * cell, rows * cell
    pole_w, h_total = 3, fh + 12
    img = np.zeros((h_total, pole_w + 1 + fw, 4), float)
    img[:, :pole_w] = (0.85, 0.85, 0.88, 1)
    flag = checker(cols, rows, cell, light=(245, 245, 245), dark=(25, 25, 30)) / 255
    img[:fh, pole_w + 1:, :3] = flag
    img[:fh, pole_w + 1:, 3] = 1
    return img


TEXTURE = carbon_texture()


# ----------------------------------------------------------------------------- the shared style

def slide(page: int, headline: str | None = None, subtitle: str | None = None,
          highlight: tuple[str, ...] = ()):
    """The shared style for every slide: carbon background, red edge stripe, lap counter,
    uppercase headline (key words in red), subtitle and footer.

    Returns (fig, top_px): top_px is where the content area starts (px from the top).
    Content should stay above FOOTER_TOP.
    """
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
    fig.figimage(TEXTURE, xo=0, yo=0, origin="upper", zorder=-20)
    fig.add_artist(Rectangle((0, 0), px(10), 1, facecolor=F1RED, edgecolor="none",
                             transform=fig.transFigure, zorder=10))
    lap_counter(fig, page)
    width = W - 2 * MARGIN
    top = 104
    if headline:
        top = rich_text(fig, headline, highlight, MARGIN, top, width, SIZE["head"], SIZE["head_min"],
                        max_lines=2, leading=1.0) + 26
    if subtitle:
        t = fig.text(px(MARGIN), py(top), wrap(fig, subtitle, SIZE["sub"], width),
                     fontsize=SIZE["sub"], color=INK2, va="top", linespacing=0.98)
        top = text_bottom_px(fig, t) + 34
    fig.add_artist(plt.Line2D([px(MARGIN), px(W - MARGIN)], [py(H - 78), py(H - 78)],
                              color=GRID, lw=1, transform=fig.transFigure))
    fig.text(px(MARGIN), py(H - 46), FOOTER, fontsize=SIZE["footer"], color=INK2, va="center")
    return fig, top


def lap_counter(fig, page: int) -> None:
    """Broadcast-style 'LAP 3/8' tag, top left."""
    x, yc, h = MARGIN, 50, 34
    lap = fig.text(px(x + 14), py(yc), "LAP", fontsize=SIZE["lap"], weight="semibold", color=INK2, va="center")
    lw = text_width(fig, "LAP", SIZE["lap"], "semibold")
    num = f"{page}/{N_SLIDES}"
    nw = text_width(fig, num, SIZE["lap"] + 2, "bold")
    fig.text(px(x + 14 + lw + 8), py(yc), num, fontsize=SIZE["lap"] + 2, weight="bold", color=INK, va="center")
    box_w = 14 + lw + 8 + nw + 14
    fig.add_artist(FancyBboxPatch((px(x), py(yc + h / 2)), px(box_w), h / H,
                                  boxstyle="round,pad=0,rounding_size=0.004", facecolor=TAG_BG,
                                  edgecolor="#34343e", lw=1, transform=fig.transFigure, zorder=-1))
    fig.add_artist(Rectangle((px(x), py(yc + h / 2)), px(4), h / H, facecolor=F1RED, edgecolor="none",
                             transform=fig.transFigure, zorder=0))
    del lap


def content_axes(fig, top_px: float, bottom_px: float = FOOTER_TOP, left_px: float = MARGIN,
                 right_px: float = W - MARGIN):
    ax = fig.add_axes([px(left_px), py(bottom_px), px(right_px - left_px), (bottom_px - top_px) / H])
    style_axes(ax)
    return ax


def style_axes(ax, value_axis: str = "x") -> None:
    """Minimal chrome: no spines, hairline grid on the value axis only, no tick marks."""
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, labelsize=SIZE["tick"], pad=8)
    ax.grid(False)
    if value_axis:
        ax.grid(axis=value_axis, color=GRID, lw=1, zorder=0)
    ax.set_axisbelow(True)


def axes_px_width(ax) -> float:
    return ax.get_position().width * W


def tower(ax, ys, colors, codes=None, label_px: float = 96, row_h: float = 0.86,
          code_size: float | None = None, right: float = 1.0, shade_from: int = 0) -> None:
    """Timing-tower rows: alternating shading across the row, a team-colour strip on the
    left and the driver code in bold white, in a label column left of the plot."""
    tr = ax.get_yaxis_transform()
    f = label_px / axes_px_width(ax)
    strip = 7 / axes_px_width(ax)
    for k, (y, c) in enumerate(zip(ys, colors)):
        if (k + shade_from) % 2 == 0:
            ax.add_patch(Rectangle((-f, y - row_h / 2), f + right, row_h, transform=tr, facecolor=ROW_SHADE,
                                   edgecolor="none", zorder=-5, clip_on=False))
        if c:
            ax.add_patch(Rectangle((-f, y - row_h * 0.36), strip, row_h * 0.72, transform=tr, facecolor=c,
                                   zorder=1, clip_on=False, **edge_for(c, 1.2)))
        if codes is not None:
            ax.text(-f + strip + 14 / axes_px_width(ax), y, codes[k], transform=tr, ha="left", va="center",
                    fontsize=code_size or SIZE["label"], weight="bold", color=INK, clip_on=False)
    ax.set_yticks([])


# ----------------------------------------------------------------------------- marks

def luminance(hex_: str) -> float:
    rgb = np.array([int(hex_[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    lin = np.where(rgb <= 0.03928, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return float(lin @ [0.2126, 0.7152, 0.0722])


def contrast(a: str, b: str = BG) -> float:
    la, lb = sorted([luminance(a), luminance(b)], reverse=True)
    return (la + 0.05) / (lb + 0.05)


def low_contrast(color: str) -> bool:
    return contrast(color) < 3


def edge_for(color: str, lw: float = 2.0) -> dict:
    """A light outline only for marks that would vanish on the background (< 3:1, e.g. Cadillac)."""
    return {"edgecolor": OUTLINE, "linewidth": lw} if low_contrast(color) else {"edgecolor": "none", "linewidth": 0}


def text_on(color: str) -> str:
    return "#0b0b0e" if luminance(color) > 0.35 else "#ffffff"


def hbar(ax, y: float, x0: float, x1: float, height: float, color: str, r_px: float = 6, z: int = 3,
         edge: bool = True) -> None:
    """Horizontal bar, square at the baseline x0 and rounded at the data end x1.

    Call after the axis limits are final (the radius is converted from pixels).
    """
    if x1 == x0:
        return
    p0, p1 = ax.transData.transform([(0, 0), (1, 1)])
    ppx, ppy = abs(p1[0] - p0[0]), abs(p1[1] - p0[1])
    s = 1 if x1 > x0 else -1
    h2 = height / 2
    rx = min(r_px / ppx, abs(x1 - x0))
    ry = min(r_px / ppy, h2)
    v = [(x0, y - h2), (x1 - s * rx, y - h2), (x1, y - h2), (x1, y - h2 + ry),
         (x1, y + h2 - ry), (x1, y + h2), (x1 - s * rx, y + h2), (x0, y + h2), (x0, y - h2)]
    c = [MPath.MOVETO, MPath.LINETO, MPath.CURVE3, MPath.CURVE3,
         MPath.LINETO, MPath.CURVE3, MPath.CURVE3, MPath.LINETO, MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(v, c), facecolor=color, zorder=z,
                           **(edge_for(color) if edge else {"edgecolor": "none", "linewidth": 0})))


def zero_line(ax, axis: str = "x") -> None:
    (ax.axvline if axis == "x" else ax.axhline)(0, color=AXIS, lw=1.5, zorder=2)


def tyre_ring(fig, x: float, y: float, comp: str, size: float = 40) -> None:
    """A tyre seen side-on: dark rubber ring, compound-colour band, letter in the middle."""
    c = COMPOUND[comp]
    fig.add_artist(plt.Line2D([px(x)], [py(y)], marker="o", ms=size * PX2PT, mfc="#17171c", mec="#2c2c33",
                              mew=2.5, transform=fig.transFigure))
    fig.add_artist(plt.Line2D([px(x)], [py(y)], marker="o", ms=size * 0.74 * PX2PT, mfc="none", mec=c,
                              mew=3.6, transform=fig.transFigure))
    fig.text(px(x), py(y + 1), comp[0], fontsize=15, weight="black", color=c, ha="center", va="center")


CAROUSEL_DIR = CHARTS_DIR / "carousel"
REPORT_DIR = CHARTS_DIR / "report"


def save(fig, name: str, folder: Path = CAROUSEL_DIR, size: tuple[int, int] = (W, H)) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    with Image.open(path) as im:
        assert im.size == size, f"{name} is {im.size}, expected {size}"
    print(f"  {folder.name}/{name}")


# ----------------------------------------------------------------------------- data helpers

def short_team(name: str) -> str:
    return name.replace(" F1 Team", "")


def colours():
    d = pd.read_parquet(DATA_DIR / "drivers.parquet").sort_values("RoundNumber")
    team = d.groupby("TeamName").TeamColor.last().to_dict()
    last = d.groupby("Abbreviation").last()
    driver = last.TeamColor.to_dict()
    names = (last.FirstName + " " + last.LastName).to_dict()
    surname = last.LastName.to_dict()
    return team, driver, names, surname


TEAM_C, DRIVER_C, FULLNAME, SURNAME = colours()


def fmt_signed(x: float, nd: int = 1) -> str:
    if round(x, nd) == 0:
        return f"{0:.{nd}f}"
    return f"{x:+.{nd}f}".replace("-", "−")


def gp(event: str) -> str:
    return event.replace(" Grand Prix", " GP")


def direction_labels(ax, y: float, gap: float) -> None:
    ax.text(gap, y, "PLACES GAINED →", fontsize=SIZE["small"] - 3, weight="semibold", color=INK2,
            ha="left", va="center")
    ax.text(-gap, y, "← LOST", fontsize=SIZE["small"] - 3, weight="semibold", color=INK2,
            ha="right", va="center")


# ----------------------------------------------------------------------------- data prep
# One function per analysis. Both styles (carousel and report) draw from these, so the
# two sets of charts always show the same numbers in the same order.

def prep_team_pace() -> dict:
    tr = pd.read_csv(OUT / "team_pace_trend.csv")
    early, late = [c for c in tr.columns if c.startswith("avg_gap_R")]
    tr = tr.sort_values(late).reset_index(drop=True)
    return dict(
        tr=tr, early=early, late=late,
        e_lbl="Rounds " + early.removeprefix("avg_gap_R").replace("_", "–"),
        l_lbl="Rounds " + late.removeprefix("avg_gap_R").replace("_", "–"),
        best=tr.sort_values("avg_gap_pct").iloc[0],
        imp=tr.sort_values("change_pct").iloc[0],
        closers=int((tr.change_pct < -0.1).sum()),
    )


def prep_teammates() -> dict:
    h = pd.read_csv(OUT / "teammate_h2h.csv")
    h = h[~h.small_sample].copy()
    lead_a = h.quali_A >= h.quali_B
    h["lead"] = np.where(lead_a, h.DriverA, h.DriverB)
    h["other"] = np.where(lead_a, h.DriverB, h.DriverA)
    h["q_lead"] = np.where(lead_a, h.quali_A, h.quali_B)
    h["q_other"] = np.where(lead_a, h.quali_B, h.quali_A)
    h["r_lead"] = np.where(lead_a, h.race_A, h.race_B)
    h["r_other"] = np.where(lead_a, h.race_B, h.race_A)
    h["share"] = h.q_lead / (h.q_lead + h.q_other)
    h = h.sort_values(["share", "q_lead"], ascending=False).reset_index(drop=True)
    return dict(h=h, top=h.iloc[0])


def prep_positions() -> dict:
    p = pd.read_csv(OUT / "positions_gained.csv")
    small = p[p.small_sample]
    p = p[~p.small_sample].sort_values("avg_gained", ascending=False).reset_index(drop=True)
    return dict(p=p, small=small, top=p.iloc[0], bottom=p.iloc[-1])


def prep_tyres() -> dict:
    d = pd.read_csv(OUT / "tyre_degradation.csv")
    st = pd.read_csv(OUT / "tyre_stints.csv")
    order = d.groupby("Team").median_deg_s_per_lap.mean().sort_values().index.tolist()
    kindest = order[0]
    ranks = d.pivot(index="Team", columns="Compound", values="median_deg_s_per_lap").rank()
    return dict(d=d, order=order, kindest=kindest, all_three=bool((ranks.loc[kindest] == 1).all()),
                fuel=st.fuel_correction_s_per_lap.agg(["min", "max"]), comps=["SOFT", "MEDIUM", "HARD"])


def prep_surprise() -> dict:
    s = pd.read_csv(OUT / "surprise_results.csv").head(8).reset_index(drop=True)
    s["pit_lane"] = s.PitLaneStart.astype(str) == "True"
    return dict(s=s, best=s.iloc[0])


def prep_lap1() -> dict:
    g = pd.read_csv(OUT / "lap1_by_grid_group.csv")
    dr = pd.read_csv(OUT / "lap1_by_driver.csv")
    small = dr[dr.small_sample]
    dr = dr[~dr.small_sample].sort_values("avg_lap1_gained", ascending=False)
    sel = pd.concat([dr.head(5), dr.tail(5)]).reset_index(drop=True)
    return dict(g=g, dr=dr, sel=sel, small=small, best=dr.iloc[0], worst=dr.iloc[-1])


# ============================================================================= carousel style

def cover(page: int) -> None:
    fig, _ = slide(page)
    fig.figimage(checker_fade(), xo=0, yo=0, origin="upper", zorder=-10)
    races = pd.read_parquet(DATA_DIR / "race_results.parquet").RoundNumber.nunique()
    laps = len(pd.read_parquet(DATA_DIR / "laps.parquet"))
    teams = sorted(TEAM_C)
    seg = (W - 2 * MARGIN) / len(teams)
    for i, t in enumerate(teams):
        fig.add_artist(Rectangle((px(MARGIN + i * seg + 2), py(262)), px(seg - 4), 10 / H,
                                 facecolor=TEAM_C[t], transform=fig.transFigure, **edge_for(TEAM_C[t], 1.2)))
    bottom = rich_text(fig, "F1 2026\nin 6 charts", ("2026",), MARGIN, 300, W - 2 * MARGIN, 104,
                       weight="black", leading=0.98)
    t = fig.text(px(MARGIN), py(bottom + 40), wrap(fig, f"What {races} Grands Prix and {laps:,} laps of timing "
                                                        "data say about pace, teammates, tyres and starts.",
                                                   27, W - 2 * MARGIN),
                 fontsize=27, color=INK2, va="top", linespacing=0.98)
    items = ["Race pace: who closed the gap", "Teammate head-to-heads", "Who gains places on race day",
             "Tyre degradation by team", "The comeback of the year", "The best starters"]
    y0 = text_bottom_px(fig, t) + 90
    for i, it in enumerate(items):
        y = y0 + i * 66
        if i % 2 == 0:
            fig.add_artist(Rectangle((px(MARGIN), py(y + 30)), px(W - 2 * MARGIN), 60 / H, facecolor=ROW_SHADE,
                                     edgecolor="none", transform=fig.transFigure, zorder=-1))
        fig.text(px(MARGIN + 16), py(y), f"{i + 1:02d}", fontsize=25, weight="black", color=F1RED, va="center")
        fig.text(px(MARGIN + 82), py(y), it.upper(), fontsize=24, weight="semibold", va="center")
    fig.text(px(MARGIN), py(H - 140), "SWIPE →", fontsize=22, weight="black", color=INK, va="center")
    save(fig, f"{page:02d}_cover.png")


def chart_team_pace(page: int) -> None:
    d = prep_team_pace()
    tr, early, late, e_lbl, l_lbl = d["tr"], d["early"], d["late"], d["e_lbl"], d["l_lbl"]
    best, imp, closers = d["best"], d["imp"], d["closers"]

    fig, top = slide(page,
                     f"{short_team(best.TeamName)} had the fastest race pace, but {closers} of "
                     f"{len(tr) - 1} rivals closed the gap",
                     "How much slower each team's typical clean lap was than the fastest team's, in dry "
                     "Grand Prix running. Lower is faster.",
                     highlight=(short_team(best.TeamName),))
    ly = top + 10
    fig.add_artist(plt.Line2D([px(MARGIN + 12)], [py(ly)], marker="o", ms=14, mfc=BG, mec=INK2, mew=2.5,
                              transform=fig.transFigure))
    fig.text(px(MARGIN + 32), py(ly), e_lbl, fontsize=SIZE["small"], color=INK2, va="center")
    fig.add_artist(plt.Line2D([px(MARGIN + 252)], [py(ly)], marker="o", ms=14, mfc=INK2, mec=INK2,
                              transform=fig.transFigure))
    fig.text(px(MARGIN + 272), py(ly), l_lbl, fontsize=SIZE["small"], color=INK2, va="center")
    fig.text(px(W - MARGIN - 30), py(ly), "R" + l_lbl.removeprefix("Rounds "), fontsize=SIZE["small"],
             color=INK2, va="center", ha="right")

    ax = content_axes(fig, top + 50, FOOTER_TOP - 40, left_px=MARGIN + 205, right_px=W - MARGIN - 30)
    n = len(tr)
    xmax = max(tr[early].max(), tr[late].max()) * 1.04
    ax.set_xlim(0, xmax * 1.16)
    ax.set_ylim(n - 0.5, -0.5)
    for i, r in tr.iterrows():
        c = TEAM_C[r.TeamName]
        ring = OUTLINE if low_contrast(c) else c
        ax.plot([r[early], r[late]], [i, i], color=INK2, lw=2, alpha=0.6, zorder=2, solid_capstyle="round")
        ax.plot(r[early], i, "o", ms=16, mfc=BG, mec=ring, mew=3, zorder=3)
        ax.plot(r[late], i, "o", ms=16, mfc=c, mec=OUTLINE if low_contrast(c) else BG, mew=2, zorder=4)
        ax.text(1.0, i, f"{r[late]:.2f}%", transform=ax.get_yaxis_transform(), fontsize=SIZE["small"],
                va="center", ha="right", color=INK,
                weight="bold" if r.TeamName in (best.TeamName, imp.TeamName) else "normal")
    ax.set_yticks(range(n), [short_team(t) for t in tr.TeamName], fontsize=SIZE["label"], weight="semibold")
    ax.set_xticks([0, 1, 2, 3, 4], ["0%", "1%", "2%", "3%", "4%"])
    ax.tick_params(axis="y", pad=14)
    zero_line(ax)
    save(fig, f"{page:02d}_team_pace.png")


def chart_teammates(page: int) -> None:
    d = prep_teammates()
    h, top_row = d["h"], d["top"]
    score = f"{top_row.q_lead}–{top_row.q_other}"

    fig, top = slide(page,
                     f"{SURNAME[top_row.lead]} out-qualified {SURNAME[top_row.other]} "
                     f"{score}: the most one-sided teammate battle",
                     "Qualifying head-to-heads in each team, the driver ahead more often on the left. "
                     "Right column: who finished ahead in races. Pairings of under 5 races not shown.",
                     highlight=(score,))
    ax = content_axes(fig, top + 40, FOOTER_TOP - 20, left_px=MARGIN, right_px=W - MARGIN)
    ax.grid(False)
    n = len(h)
    ax.set_xlim(0, 1)
    ax.set_ylim(n - 0.45, -1.0)
    ax.set_xticks([])
    tower(ax, range(n), [TEAM_C[t] for t in h.TeamName], label_px=0)
    bar_l, bar_r = 0.345, 0.69
    ax.text(bar_l, -0.8, "QUALIFYING", fontsize=SIZE["small"] - 2, weight="semibold", color=INK2, va="center")
    ax.text(0.99, -0.8, "RACES", fontsize=SIZE["small"] - 2, weight="semibold", color=INK2, va="center",
            ha="right")
    for i, r in h.iterrows():
        c = TEAM_C[r.TeamName]
        split = bar_l + (bar_r - bar_l) * r.share
        hbar(ax, i, bar_l, split, 0.4, c, r_px=0)
        hbar(ax, i, bar_r, split + 0.004, 0.4, NEUTRAL, r_px=0, edge=False)
        ax.text(0.028, i, r.lead, fontsize=SIZE["label"], weight="bold", va="center")
        ax.text(0.118, i, f"{int(r.q_lead)}–{int(r.q_other)}", fontsize=SIZE["label"], va="center")
        ax.text(0.245, i, r.other, fontsize=SIZE["label"], weight="bold", color=INK, va="center")
        ax.text(bar_r + 0.025, i, short_team(r.TeamName), fontsize=SIZE["small"], color=INK2, va="center")
        ax.text(0.99, i, f"{int(r.r_lead)}–{int(r.r_other)}", fontsize=SIZE["label"], weight="semibold",
                va="center", ha="right")
    save(fig, f"{page:02d}_teammates.png")


def chart_positions(page: int) -> None:
    d = prep_positions()
    p, small, top_r, bot_r = d["p"], d["small"], d["top"], d["bottom"]
    fig, top = slide(page,
                     f"{SURNAME[top_r.Abbreviation]} gained the most places on race day; "
                     f"{SURNAME[bot_r.Abbreviation]} gave the most back",
                     "Average places gained from grid to flag, classified finishes only (no DNS, retirements "
                     "or pit-lane starts). Back-of-grid starters have more places to gain."
                     + (f" Not shown (under 5 finishes): {', '.join(small.Abbreviation)}." if len(small) else ""),
                     highlight=(SURNAME[top_r.Abbreviation],))
    ax = content_axes(fig, top + 10, FOOTER_TOP - 30, left_px=MARGIN + 100, right_px=W - MARGIN - 20)
    n = len(p)
    lo, hi = np.floor(p.avg_gained.min() - 0.7), np.ceil(p.avg_gained.max() + 0.7)
    ax.set_xlim(lo, hi)
    ax.set_ylim(n - 0.5, -1.5)
    tower(ax, range(n), [DRIVER_C[a] for a in p.Abbreviation], p.Abbreviation.tolist(), label_px=100,
          code_size=SIZE["small"])
    for i, r in p.iterrows():
        hbar(ax, i, 0, r.avg_gained, 0.6, DRIVER_C[r.Abbreviation])
        ha, off = ("left", 0.12) if r.avg_gained >= 0 else ("right", -0.12)
        ax.text(r.avg_gained + off, i, fmt_signed(r.avg_gained), fontsize=SIZE["small"] - 1, va="center", ha=ha,
                weight="bold" if i in (0, n - 1) else "normal")
    ticks = np.arange(lo, hi + 1, 1)
    ax.set_xticks(ticks, [fmt_signed(t, 0) for t in ticks])
    ax.plot([0, 0], [n - 0.5, -0.5], color=AXIS, lw=1.5, zorder=2)
    direction_labels(ax, -1.05, 0.15)
    save(fig, f"{page:02d}_positions_gained.png")


def chart_tyres(page: int) -> None:
    t = prep_tyres()
    d, order, kindest = t["d"], t["order"], t["kindest"]
    fig, top = slide(page,
                     f"{short_team(kindest)} was the kindest to its tyres"
                     + (" on all three compounds" if t["all_three"] else ""),
                     "Time lost per lap as tyres age, after fuel correction. Compare teams, not exact numbers.",
                     highlight=(short_team(kindest),))
    left0 = MARGIN + 170
    gap = 26
    pw = (W - MARGIN - left0 - gap * 2) / 3
    vmax = d.median_deg_s_per_lap.max() * 1.1
    n = len(order)
    for k, comp in enumerate(t["comps"]):
        l = left0 + k * (pw + gap)
        ax = content_axes(fig, top + 76, FOOTER_TOP - 30, left_px=l, right_px=l + pw)
        ax.set_xlim(0, vmax)
        ax.set_ylim(n - 0.5, -0.5)
        sub = d[d.Compound == comp].set_index("Team")
        for i, team in enumerate(order):
            if team in sub.index:
                hbar(ax, i, 0, sub.loc[team, "median_deg_s_per_lap"], 0.6, TEAM_C[team])
        ax.set_xticks([0, 0.04, 0.08], ["0", "0.04", "0.08"] if k == 0 else ["", "0.04", "0.08"])
        if k == 0:
            ax.set_yticks(range(n), [short_team(x) for x in order], fontsize=SIZE["small"], weight="semibold")
        else:
            ax.set_yticks(range(n), [""] * n)
        zero_line(ax)
        tyre_ring(fig, l + 22, top + 30, comp)
        fig.text(px(l + 50), py(top + 30), comp, fontsize=SIZE["label"], weight="black", va="center")
    save(fig, f"{page:02d}_tyres.png")


def chart_surprise(page: int) -> None:
    d = prep_surprise()
    s, b = d["s"], d["best"]
    place = b.EventName.replace(" Grand Prix", "")
    move = f"P{b.GridPosition:.0f} to P{b.Position:.0f}"
    fig, top = slide(page,
                     f"{SURNAME[b.Abbreviation]}'s {move} in {place} was the comeback of the year",
                     "Biggest grid-to-finish climbs of 2026.",
                     highlight=(move,))
    ax = content_axes(fig, top + 20, FOOTER_TOP - 80, left_px=MARGIN + 250, right_px=W - MARGIN)
    yx = ax.get_yaxis_transform()
    n = len(s)
    ax.set_xlim(24.2, -3.2)
    ax.set_ylim(n - 0.5, -0.6)
    flag = flag_icon()
    tag_pt = 23  # half a tag's width in points, so arrows stop at the tag edges
    for i, r in s.iterrows():
        c = DRIVER_C[r.Abbreviation]
        line_c = OUTLINE if low_contrast(c) else c
        ax.annotate("", xy=(r.Position, i), xytext=(r.GridPosition, i),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.7,head_width=0.4", color=line_c, lw=3,
                                    shrinkA=tag_pt + 2, shrinkB=tag_pt + 4), zorder=3)
        ax.text(r.GridPosition, i, f"P{r.GridPosition:.0f}", fontsize=SIZE["small"], weight="bold", color=INK,
                ha="center", va="center", zorder=5,
                bbox=dict(boxstyle="square,pad=0.32", fc=TAG_BG, ec="#8a8a96", lw=1.6))
        ax.text(r.Position, i, f"P{r.Position:.0f}", fontsize=SIZE["small"], weight="black", color=text_on(c),
                ha="center", va="center", zorder=5,
                bbox=dict(boxstyle="square,pad=0.32", fc=c, ec=OUTLINE if low_contrast(c) else c, lw=1.6))
        ax.add_artist(AnnotationBbox(OffsetImage(flag, zoom=1.15), (r.Position, i), xybox=(tag_pt + 12, 0),
                                     boxcoords="offset points", box_alignment=(0, 0.5), frameon=False, zorder=6))
        note = " (pit lane)" if r.pit_lane else ""
        ax.text(-0.02, i - 0.13, r.Abbreviation, transform=yx, fontsize=SIZE["label"], weight="black",
                ha="right", va="center", clip_on=False)
        ax.text(-0.02, i + 0.25, gp(r.EventName) + note, transform=yx, fontsize=SIZE["small"] - 2, color=INK2,
                ha="right", va="center", clip_on=False)
    ax.set_yticks([])
    ax.set_xticks([20, 15, 10, 5, 1], ["P20", "P15", "P10", "P5", "P1"])
    ax.text(1, n - 0.05, "FINISH →", fontsize=SIZE["small"] - 3, weight="semibold", color=INK2, ha="center",
            va="top")
    save(fig, f"{page:02d}_comebacks.png")


def chart_lap1(page: int) -> None:
    d = prep_lap1()
    g, sel, best, worst = d["g"], d["sel"], d["best"], d["worst"]
    gain = f"{best.avg_lap1_gained:.1f}"
    fig, top = slide(page,
                     f"{SURNAME[best.Abbreviation]} was the best starter, gaining "
                     f"{gain} places on lap 1 per race",
                     "Places gained between the grid and the end of lap 1 in Grands Prix "
                     "(no DNS, pit-lane starts or lap-1 retirements).",
                     highlight=(gain,))
    lim = 2.4
    # panel A: grid groups
    fig.text(px(MARGIN), py(top + 8), "BY GRID POSITION", fontsize=SIZE["label"] - 2, weight="black", va="center")
    split_px = top + 8 + 330
    axa = content_axes(fig, top + 40, split_px, left_px=MARGIN + 110, right_px=W - MARGIN - 20)
    axa.set_xlim(-lim, lim)
    axa.set_ylim(len(g) - 0.5, -0.5)
    axa.grid(False)
    tower(axa, range(len(g)), [None] * len(g), [x.replace("-", "–") for x in g.grid_group], label_px=110,
          code_size=SIZE["small"])
    for i, r in g.iterrows():
        hbar(axa, i, 0, r.avg_lap1_gained, 0.56, LAP1_GAIN if r.avg_lap1_gained >= 0 else F1RED)
        ha, off = ("left", 0.08) if r.avg_lap1_gained >= 0 else ("right", -0.08)
        axa.text(r.avg_lap1_gained + off, i, fmt_signed(r.avg_lap1_gained), fontsize=SIZE["small"],
                 va="center", ha=ha)
    axa.set_xticks([])
    zero_line(axa)

    # panel B: best and worst 5
    fig.text(px(MARGIN), py(split_px + 50), "BEST AND WORST STARTERS", fontsize=SIZE["label"] - 2, weight="black",
             va="center")
    axb = content_axes(fig, split_px + 70, FOOTER_TOP - 40, left_px=MARGIN + 110, right_px=W - MARGIN - 20)
    axb.set_xlim(-lim, lim)
    y = [0, 1, 2, 3, 4, 5.6, 6.6, 7.6, 8.6, 9.6]
    axb.set_ylim(10.1, -1.3)
    tower(axb, y, [DRIVER_C[a] for a in sel.Abbreviation], sel.Abbreviation.tolist(), label_px=110,
          code_size=SIZE["small"])
    for yi, (_, r) in zip(y, sel.iterrows()):
        hbar(axb, yi, 0, r.avg_lap1_gained, 0.58, DRIVER_C[r.Abbreviation])
        ha, off = ("left", 0.08) if r.avg_lap1_gained >= 0 else ("right", -0.08)
        axb.text(r.avg_lap1_gained + off, yi, fmt_signed(r.avg_lap1_gained, 2), fontsize=SIZE["small"],
                 va="center", ha=ha, weight="bold" if r.Abbreviation in (best.Abbreviation, worst.Abbreviation)
                 else "normal")
    axb.set_xticks([-2, -1, 0, 1, 2], ["−2", "−1", "0", "+1", "+2"])
    zero_line(axb)
    direction_labels(axb, -0.95, 0.1)
    save(fig, f"{page:02d}_lap1.png")


def closing(page: int) -> None:
    fig, _ = slide(page)
    fig.figimage(checker_fade(), xo=0, yo=0, origin="upper", zorder=-10)
    strip = checker(W // 14 + 1, 2, 14)[:, :W]
    fig.figimage(strip, xo=0, yo=0, origin="upper", zorder=-5)
    bottom = rich_text(fig, "What's your\n2027 prediction?", ("2027",), MARGIN, 300, W - 2 * MARGIN, 86, 56,
                       max_lines=2, weight="black", leading=1.0)
    sub = fig.text(px(MARGIN), py(bottom + 40),
                   wrap(fig, "Champion, surprise team, best rookie: tell me in the comments.", 27, W - 2 * MARGIN),
                   fontsize=27, color=INK2, va="top", linespacing=0.98)
    notes = [
        "How this was made",
        "Results and qualifying: FastF1 (Jolpica/Ergast). Lap times: TracingInsights.",
        "Clean laps exclude lap 1, in/out laps, safety car, VSC and red-flag laps, and laps over 107% "
        "of the driver's median on the same kind of tyre (wet or dry).",
        "Tyre slopes add back an assumed fuel effect of 0.03 s/kg on 100 kg of fuel.",
        "Analysis and charts in Python (pandas, matplotlib).",
    ]
    y = text_bottom_px(fig, sub) + 120
    for i, n_ in enumerate(notes):
        head = i == 0
        t = fig.text(px(MARGIN), py(y), wrap(fig, n_.upper() if head else n_, 20, W - 2 * MARGIN,
                                             "black" if head else "normal"),
                     fontsize=20, color=INK if head else INK2, weight="black" if head else "normal",
                     va="top", linespacing=0.98)
        y = text_bottom_px(fig, t) + 14
    save(fig, f"{page:02d}_closing.png")


def build_carousel() -> None:
    print("Carousel (LinkedIn):")
    builders = [cover, chart_team_pace, chart_teammates, chart_positions, chart_tyres,
                chart_surprise, chart_lap1, closing]
    assert len(builders) == N_SLIDES
    for i, b in enumerate(builders, start=1):
        b(i)
    pngs = sorted(CAROUSEL_DIR.glob("[0-9][0-9]_*.png"))
    images = [Image.open(p).convert("RGB") for p in pngs]
    pdf = CAROUSEL_DIR / "f1_2026_carousel.pdf"
    images[0].save(pdf, save_all=True, append_images=images[1:], resolution=DPI)
    print(f"  carousel/{pdf.name} ({len(images)} pages)")


# ============================================================================= report style
# Clean analytical charts for the README: white background, matplotlib's default font,
# 1600x1000, descriptive titles, labelled axes with units. Team colours are kept; marks
# under 3:1 contrast on white (light cyan, grey, light blue) get a thin dark outline.

RW, RH = 1600, 1000
R_BG = "#ffffff"
R_INK = "#1d1d22"
R_INK2 = "#5a5a64"
R_GRID = "#e4e4ea"
R_AXIS = "#8c8c96"
R_OUTLINE = "#3c3c44"
R_NEUTRAL = "#d3d3da"
R_TRACK = "#9a9aa3"               # comebacks: arrows and grid circles
R_GAIN, R_LOSS = "#2f6fd0", "#cf3b33"
SOURCE = "Data: FastF1 / Jolpica / TracingInsights"
REPORT_RC = {
    "font.family": "DejaVu Sans", "font.weight": "normal", "font.size": 13,
    "text.color": R_INK, "axes.labelcolor": R_INK, "axes.labelsize": 14, "axes.titlesize": 15,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 10,
    "xtick.color": R_INK2, "ytick.color": R_INK, "xtick.labelsize": 12, "ytick.labelsize": 12,
    "axes.edgecolor": R_AXIS, "figure.facecolor": R_BG, "axes.facecolor": R_BG, "savefig.facecolor": R_BG,
    "legend.frameon": False, "legend.fontsize": 12,
}


def r_edge(color: str) -> dict:
    return ({"edgecolor": R_OUTLINE, "linewidth": 0.8} if contrast(color, R_BG) < 3
            else {"edgecolor": "none", "linewidth": 0})


def r_mark_edge(color: str) -> str:
    return R_OUTLINE if contrast(color, R_BG) < 3 else color


def report_fig(title: str, note: str, ncols: int = 1, left: float = 0.13, **kw):
    """The shared report frame: title top-left, notes and source bottom-left."""
    fig, axes = plt.subplots(1, ncols, figsize=(RW / DPI, RH / DPI), dpi=DPI, **kw)
    fig.subplots_adjust(left=left, right=0.97, top=0.885, bottom=0.135, wspace=0.08)
    fig.text(40 / RW, 1 - 34 / RH, title, fontsize=19, weight="bold", va="top")
    fig.text(40 / RW, 40 / RH, f"{note}  {SOURCE}.", fontsize=11, color=R_INK2, va="bottom", wrap=True)
    for ax in np.atleast_1d(axes):
        r_style(ax)
    return fig, axes


def r_style(ax, value_axis: str = "x") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(R_AXIS)
    ax.spines["bottom"].set_color(R_AXIS)
    ax.tick_params(length=3, color=R_AXIS)
    ax.grid(axis=value_axis, color=R_GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)


def report_team_pace(n_: int) -> None:
    d = prep_team_pace()
    tr, early, late = d["tr"], d["early"], d["late"]
    fig, ax = report_fig(
        f"Median clean-lap gap to fastest team, % (dry GPs): {d['e_lbl'].lower()} vs {d['l_lbl'].lower()}",
        "Per race, each team's median clean lap vs the fastest team's, averaged over each half of the season. "
        "Lower is faster. Team-rounds with under 20 clean laps excluded.", left=0.12)
    n = len(tr)
    for i, r in tr.iterrows():
        c = TEAM_C[r.TeamName]
        ax.plot([r[early], r[late]], [i, i], color=R_AXIS, lw=1.5, zorder=2)
        ax.plot(r[early], i, "o", ms=11, mfc=R_BG, mec=r_mark_edge(c), mew=2.2, zorder=3)
        ax.plot(r[late], i, "o", ms=11, mfc=c, mec=r_mark_edge(c), mew=1.2, zorder=4)
        ax.text(max(r[early], r[late]) + 0.08, i, f"{r[early]:.2f} → {r[late]:.2f}", va="center",
                fontsize=11.5, color=R_INK2)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_xlim(0, max(tr[early].max(), tr[late].max()) * 1.18)
    ax.set_yticks(range(n), [short_team(t) for t in tr.TeamName])
    ax.set_xlabel("Gap to fastest team's median clean lap (%)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.1f}%"))
    ax.legend(handles=[
        plt.Line2D([], [], ls="", marker="o", ms=10, mfc=R_BG, mec=R_INK2, mew=2, label=d["e_lbl"]),
        plt.Line2D([], [], ls="", marker="o", ms=10, mfc=R_INK2, mec=R_INK2, label=d["l_lbl"]),
    ], loc="upper right")
    save(fig, f"{n_:02d}_team_pace.png", REPORT_DIR, (RW, RH))


def report_teammates(n_: int) -> None:
    h = prep_teammates()["h"]
    fig, ax = report_fig(
        "Teammate head-to-heads: qualifying sessions ahead, and races finished ahead (pairings with 5+ races)",
        "Qualifying: who was ahead in the last session both drivers reached (Q3, else Q2, else Q1). "
        "Races: classification order, DNS excluded. Sorted by qualifying share. "
        "Coloured bar = sessions the first-named driver was ahead; grey = teammate ahead.", left=0.20)
    n = len(h)
    for i, r in h.iterrows():
        c = TEAM_C[r.TeamName]
        ax.barh(i, r.q_lead, height=0.62, color=c, zorder=3, **r_edge(c))
        ax.barh(i, r.q_other, left=r.q_lead, height=0.62, color=R_NEUTRAL, zorder=3)
        ax.text(r.q_lead + r.q_other + 0.4, i,
                f"Quali {int(r.q_lead)}–{int(r.q_other)}   Races {int(r.r_lead)}–{int(r.r_other)}",
                va="center", fontsize=11.5, color=R_INK2)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_xlim(0, (h.q_lead + h.q_other).max() + 9)
    ax.set_yticks(range(n), [f"{r.lead} vs {r.other} ({short_team(r.TeamName)})" for _, r in h.iterrows()])
    ax.set_xlabel("Qualifying sessions (count)")
    save(fig, f"{n_:02d}_teammates.png", REPORT_DIR, (RW, RH))


def report_positions(n_: int) -> None:
    d = prep_positions()
    p, small = d["p"], d["small"]
    excl = f" Not shown (under 5 classified finishes): {', '.join(small.Abbreviation)}." if len(small) else ""
    fig, ax = report_fig(
        "Average positions gained from grid to finish per classified Grand Prix, by driver",
        "Classified finishes only; DNS and pit-lane starts excluded." + excl, left=0.07)
    r_style(ax, "y")
    ax.grid(False, axis="x")
    x = np.arange(len(p))
    for i, r in p.iterrows():
        c = DRIVER_C[r.Abbreviation]
        ax.bar(i, r.avg_gained, width=0.66, color=c, zorder=3, **r_edge(c))
        off = 0.08 if r.avg_gained >= 0 else -0.08
        ax.text(i, r.avg_gained + off, fmt_signed(r.avg_gained), ha="center",
                va="bottom" if r.avg_gained >= 0 else "top", fontsize=11, color=R_INK2)
    ax.axhline(0, color=R_AXIS, lw=1, zorder=2)
    ax.set_xticks(x, p.Abbreviation)
    ax.set_xlim(-0.6, len(p) - 0.4)
    ax.set_ylim(min(p.avg_gained.min() - 0.45, -0.5), p.avg_gained.max() + 0.5)
    ax.set_ylabel("Average places gained (positions)")
    ax.set_xlabel("Driver")
    save(fig, f"{n_:02d}_positions_gained.png", REPORT_DIR, (RW, RH))


def report_tyres(n_: int) -> None:
    t = prep_tyres()
    d, order, fuel = t["d"], t["order"], t["fuel"]
    fig, axes = report_fig(
        "Median fuel-corrected tyre degradation by team and compound, s/lap (dry GPs, stints of 8+ clean laps)",
        f"Slope of clean lap time vs tyre age per stint, plus an assumed fuel-burn effect of "
        f"{fuel['min']:.3f}–{fuel['max']:.3f} s/lap (0.03 s/kg, 100 kg over the race distance). "
        "The fuel term is most of each value: compare teams, not absolute levels. Wet-affected rounds excluded.",
        ncols=3, left=0.11, sharey=True)
    vmax = d.median_deg_s_per_lap.max() * 1.12
    n = len(order)
    for ax, comp in zip(axes, t["comps"]):
        sub = d[d.Compound == comp].set_index("Team")
        for i, team in enumerate(order):
            if team in sub.index:
                c = TEAM_C[team]
                ax.barh(i, sub.loc[team, "median_deg_s_per_lap"], height=0.66, color=c, zorder=3, **r_edge(c))
        ax.set_xlim(0, vmax)
        ax.set_title(comp.title(), x=0.045)
        ax.set_xlabel("Degradation (s/lap)")
        ax.plot(0.015, 1.03, "o", ms=11, transform=ax.transAxes, clip_on=False, mfc=COMPOUND[comp],
                mec=R_OUTLINE, mew=0.8)
    axes[0].set_ylim(n - 0.5, -0.5)
    axes[0].set_yticks(range(n), [short_team(x) for x in order])
    save(fig, f"{n_:02d}_tyres.png", REPORT_DIR, (RW, RH))


def report_surprise(n_: int) -> None:
    s = prep_surprise()["s"]
    fig, ax = report_fig(
        f"Largest grid-to-finish position gains, 2026 Grands Prix (top {len(s)})",
        "Grid = starting position; finish = classified position.", left=0.20)
    n = len(s)
    for i, r in s.iterrows():
        c = DRIVER_C[r.Abbreviation]
        ax.annotate("", xy=(r.Position, i), xytext=(r.GridPosition, i),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.6,head_width=0.3", color=R_TRACK, lw=2,
                                    shrinkA=7, shrinkB=8), zorder=3)
        ax.plot(r.GridPosition, i, "o", ms=11, mfc=R_BG, mec=R_TRACK, mew=2.2, zorder=4)
        ax.plot(r.Position, i, "o", ms=12, mfc=c, mec=r_mark_edge(c), mew=1.2, zorder=5)
        ax.text(r.Position - 0.6, i, f"P{r.GridPosition:.0f} → P{r.Position:.0f}  (+{r.gained:.0f})",
                va="center", fontsize=11.5, color=R_INK2)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_xlim(23, -4.5)
    ax.set_xticks([22, 20, 15, 10, 5, 1])
    ax.set_yticks(range(n), [f"{r.Abbreviation}, {gp(r.EventName)}" + (" (pit-lane start)" if r.pit_lane else "")
                             for _, r in s.iterrows()])
    ax.set_xlabel("Position (grid → finish)")
    ax.legend(handles=[
        plt.Line2D([], [], ls="", marker="o", ms=10, mfc=R_BG, mec=R_TRACK, mew=2, label="Grid position"),
        plt.Line2D([], [], ls="", marker="o", ms=10, mfc=R_INK2, mec=R_INK2, label="Finishing position"),
    ], loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2)
    save(fig, f"{n_:02d}_comebacks.png", REPORT_DIR, (RW, RH))


def report_lap1(n_: int) -> None:
    d = prep_lap1()
    g, sel, small = d["g"], d["sel"], d["small"]
    excl = f" Drivers with under 5 starts not ranked: {', '.join(small.Abbreviation)}." if len(small) else ""
    fig, (axa, axb) = report_fig(
        "Average positions gained on lap 1 (grid to end of lap 1), 2026 Grands Prix",
        "DNS, pit-lane starts and lap-1 retirements excluded. From the raw lap data (end-of-lap-1 position)."
        + excl, ncols=2, left=0.08, gridspec_kw={"width_ratios": [1, 1.25]})
    fig.subplots_adjust(wspace=0.22)
    for i, r in g.iterrows():
        axa.barh(i, r.avg_lap1_gained, height=0.6, color=R_GAIN if r.avg_lap1_gained >= 0 else R_LOSS, zorder=3)
        axa.text(r.avg_lap1_gained + (0.06 if r.avg_lap1_gained >= 0 else -0.06), i,
                 f"{r.avg_lap1_gained:+.2f}".replace("-", "−"), va="center",
                 ha="left" if r.avg_lap1_gained >= 0 else "right", fontsize=11.5, color=R_INK2)
    axa.set_ylim(len(g) - 0.5, -0.5)
    axa.set_yticks(range(len(g)), [x.replace("-", "–") for x in g.grid_group])
    axa.set_ylabel("Grid position")
    axa.set_title("By grid position")

    y = [0, 1, 2, 3, 4, 5.6, 6.6, 7.6, 8.6, 9.6]
    for yi, (_, r) in zip(y, sel.iterrows()):
        c = DRIVER_C[r.Abbreviation]
        axb.barh(yi, r.avg_lap1_gained, height=0.66, color=c, zorder=3, **r_edge(c))
        axb.text(r.avg_lap1_gained + (0.06 if r.avg_lap1_gained >= 0 else -0.06), yi,
                 f"{r.avg_lap1_gained:+.2f}".replace("-", "−"), va="center",
                 ha="left" if r.avg_lap1_gained >= 0 else "right", fontsize=11.5, color=R_INK2)
    axb.set_ylim(10.1, -0.5)
    axb.set_yticks(y, sel.Abbreviation)
    axb.set_title("Best and worst 5 drivers")
    for ax in (axa, axb):
        ax.axvline(0, color=R_AXIS, lw=1, zorder=2)
        ax.set_xlim(-2.4, 2.4)
        ax.set_xlabel("Average places gained on lap 1 (positions)")
    save(fig, f"{n_:02d}_lap1.png", REPORT_DIR, (RW, RH))


def build_report() -> None:
    print("Report (GitHub):")
    with plt.rc_context(REPORT_RC):
        for i, b in enumerate([report_team_pace, report_teammates, report_positions, report_tyres,
                               report_surprise, report_lap1], start=1):
            b(i)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--style", choices=["carousel", "report", "all"], default="all")
    style = ap.parse_args().style
    if style in ("carousel", "all"):
        build_carousel()
    if style in ("report", "all"):
        build_report()


if __name__ == "__main__":
    main()
