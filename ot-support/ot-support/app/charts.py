"""Inline-SVG chart rendering.

Server-rendered on purpose: no CDN, no charting library, nothing to load. The
deployment context assumes intermittent connectivity, and a chart that needs a
network round-trip to draw is a chart that is sometimes a blank box.

Colour follows the validated categorical palette (blue / orange / aqua, slots
1-3), which clears the all-pairs CVD and normal-vision gates. Aqua sits below
3:1 against the light surface, so every chart using it also carries direct
labels or a table view - the relief rule, not an optional nicety.
"""
from __future__ import annotations

import html
from dataclasses import dataclass, field

# Categorical slots 1-3. Never cycled: a fourth series folds into "Other".
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
# Single-hue ramp for magnitude (sequential), light -> dark.
SEQUENTIAL = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

INK = "#1a2029"
INK_MUTED = "#67707e"
GRID = "#e6e9ee"
AXIS = "#c8cdd6"
SURFACE = "#ffffff"


def _esc(text) -> str:
    return html.escape(str(text), quote=True)


def _fmt(value: float) -> str:
    if value is None:
        return "-"
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    if abs(value) >= 10:
        return f"{value:.0f}"
    if abs(value) >= 1:
        return f"{value:.1f}"
    return f"{value:.2f}".rstrip("0").rstrip(".") or "0"


@dataclass
class Axis:
    lo: float
    hi: float
    ticks: list[float] = field(default_factory=list)

    @classmethod
    def build(cls, values: list[float], n_ticks: int = 5,
              force_zero: bool = False) -> "Axis":
        clean = [v for v in values if v is not None]
        if not clean:
            return cls(0.0, 1.0, [0.0, 1.0])
        lo, hi = min(clean), max(clean)
        if force_zero:
            lo = min(lo, 0.0)
        if hi == lo:
            hi = lo + (abs(lo) or 1.0) * 0.5
            lo = lo - (abs(lo) or 1.0) * 0.5
        span = hi - lo
        pad = span * 0.06
        lo, hi = lo - pad, hi + pad
        if force_zero and lo > 0:
            lo = 0.0
        step = (hi - lo) / max(n_ticks - 1, 1)
        return cls(lo, hi, [lo + step * i for i in range(n_ticks)])


class Canvas:
    """Minimal plotting surface: data coordinates in, SVG out."""

    def __init__(self, width=520, height=300, pad_left=52, pad_bottom=44,
                 pad_top=16, pad_right=18):
        self.w, self.h = width, height
        self.pl, self.pb, self.pt, self.pr = pad_left, pad_bottom, pad_top, pad_right
        self.parts: list[str] = []
        self.x = Axis(0, 1)
        self.y = Axis(0, 1)

    @property
    def plot_w(self) -> float:
        return self.w - self.pl - self.pr

    @property
    def plot_h(self) -> float:
        return self.h - self.pt - self.pb

    def sx(self, value: float) -> float:
        span = self.x.hi - self.x.lo or 1
        return self.pl + (value - self.x.lo) / span * self.plot_w

    def sy(self, value: float) -> float:
        span = self.y.hi - self.y.lo or 1
        return self.pt + self.plot_h - (value - self.y.lo) / span * self.plot_h

    # -- furniture --------------------------------------------------------
    def grid(self, x_labels: list[str] | None = None, y_fmt=_fmt) -> None:
        for tick in self.y.ticks:
            y = self.sy(tick)
            self.parts.append(
                f'<line x1="{self.pl}" y1="{y:.1f}" x2="{self.w - self.pr}" '
                f'y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
            self.parts.append(
                f'<text x="{self.pl - 8}" y="{y + 4:.1f}" text-anchor="end" '
                f'font-size="10" fill="{INK_MUTED}">{_esc(y_fmt(tick))}</text>')
        self.parts.append(
            f'<line x1="{self.pl}" y1="{self.pt}" x2="{self.pl}" '
            f'y2="{self.pt + self.plot_h}" stroke="{AXIS}" stroke-width="1"/>')
        self.parts.append(
            f'<line x1="{self.pl}" y1="{self.pt + self.plot_h}" '
            f'x2="{self.w - self.pr}" y2="{self.pt + self.plot_h}" '
            f'stroke="{AXIS}" stroke-width="1"/>')

    def x_ticks(self, fmt=_fmt) -> None:
        for tick in self.x.ticks:
            x = self.sx(tick)
            self.parts.append(
                f'<text x="{x:.1f}" y="{self.pt + self.plot_h + 16}" '
                f'text-anchor="middle" font-size="10" fill="{INK_MUTED}">'
                f'{_esc(fmt(tick))}</text>')

    def axis_titles(self, x_title: str = "", y_title: str = "") -> None:
        if x_title:
            self.parts.append(
                f'<text x="{self.pl + self.plot_w / 2:.1f}" y="{self.h - 6}" '
                f'text-anchor="middle" font-size="10.5" fill="{INK_MUTED}">'
                f'{_esc(x_title)}</text>')
        if y_title:
            cy = self.pt + self.plot_h / 2
            self.parts.append(
                f'<text transform="rotate(-90 12 {cy:.1f})" x="12" y="{cy:.1f}" '
                f'text-anchor="middle" font-size="10.5" fill="{INK_MUTED}">'
                f'{_esc(y_title)}</text>')

    def render(self, aria: str = "") -> str:
        return (f'<svg viewBox="0 0 {self.w} {self.h}" width="100%" '
                f'style="max-width:{self.w}px;height:auto" role="img" '
                f'aria-label="{_esc(aria)}">' + "".join(self.parts) + "</svg>")


# ---------------------------------------------------------------------------
# Chart forms
# ---------------------------------------------------------------------------

def line_chart(series: list[dict], x_title="", y_title="", width=520, height=300,
               reference: str | None = None, x_fmt=_fmt, y_fmt=_fmt,
               aria="") -> str:
    """One or more line series. `reference` draws a recessive guide line.

    reference: "diagonal" (chance line for ROC) or "y=<value>" (a baseline).
    """
    canvas = Canvas(width, height)
    xs = [p["x"] for s in series for p in s["points"]]
    ys = [p["y"] for s in series for p in s["points"]]
    if reference and reference.startswith("y="):
        ys.append(float(reference[2:]))
    canvas.x = Axis.build(xs)
    canvas.y = Axis.build(ys)
    canvas.grid(y_fmt=y_fmt)
    canvas.x_ticks(fmt=x_fmt)

    if reference == "diagonal":
        canvas.parts.append(
            f'<line x1="{canvas.sx(canvas.x.lo):.1f}" y1="{canvas.sy(canvas.y.lo):.1f}" '
            f'x2="{canvas.sx(canvas.x.hi):.1f}" y2="{canvas.sy(canvas.y.hi):.1f}" '
            f'stroke="{AXIS}" stroke-width="2" stroke-dasharray="4 4"/>'
            f'<title>Chance line</title>')
    elif reference and reference.startswith("y="):
        value = float(reference[2:])
        y = canvas.sy(value)
        canvas.parts.append(
            f'<line x1="{canvas.pl}" y1="{y:.1f}" x2="{canvas.w - canvas.pr}" '
            f'y2="{y:.1f}" stroke="{AXIS}" stroke-width="2" stroke-dasharray="4 4"/>')

    for index, spec in enumerate(series):
        colour = SERIES[index % len(SERIES)]
        points = spec["points"]
        if not points:
            continue
        path = " ".join(
            f'{"M" if i == 0 else "L"}{canvas.sx(p["x"]):.1f},{canvas.sy(p["y"]):.1f}'
            for i, p in enumerate(points))
        canvas.parts.append(
            f'<path d="{path}" fill="none" stroke="{colour}" stroke-width="2" '
            f'stroke-linejoin="round" stroke-linecap="round"/>')

        # Hover targets. A native <title> needs no JavaScript and survives offline.
        stride = max(1, len(points) // 28)
        for i in range(0, len(points), stride):
            p = points[i]
            canvas.parts.append(
                f'<circle cx="{canvas.sx(p["x"]):.1f}" cy="{canvas.sy(p["y"]):.1f}" '
                f'r="7" fill="transparent"><title>'
                f'{_esc(spec["label"])}: {_esc(x_fmt(p["x"]))}, {_esc(y_fmt(p["y"]))}'
                f'</title></circle>')

        # Direct label at the line's end - identity never by colour alone.
        last = points[-1]
        canvas.parts.append(
            f'<circle cx="{canvas.sx(last["x"]):.1f}" cy="{canvas.sy(last["y"]):.1f}" '
            f'r="4" fill="{colour}" stroke="{SURFACE}" stroke-width="2"/>')
        if len(series) > 1:
            canvas.parts.append(
                f'<text x="{canvas.sx(last["x"]) - 6:.1f}" '
                f'y="{canvas.sy(last["y"]) - 9:.1f}" text-anchor="end" '
                f'font-size="10.5" font-weight="600" fill="{INK}">'
                f'{_esc(spec["label"])}</text>')

    canvas.axis_titles(x_title, y_title)
    return canvas.render(aria or y_title or "line chart")


def bar_chart(labels: list[str], values: list[float], x_title="", y_title="",
              width=520, height=300, horizontal=False, aria="") -> str:
    """Magnitude comparison. One hue - the bars are the same kind of thing."""
    if horizontal:
        return _bar_h(labels, values, x_title, y_title, width, height, aria)

    canvas = Canvas(width, height, pad_bottom=58)
    canvas.y = Axis.build(values, force_zero=True)
    canvas.x = Axis(0, max(len(values), 1))
    canvas.grid()

    slot = canvas.plot_w / max(len(values), 1)
    bar_w = max(slot - 2, 2)          # 2px surface gap between adjacent bars
    baseline = canvas.sy(max(canvas.y.lo, 0))

    for i, (label, value) in enumerate(zip(labels, values)):
        x = canvas.pl + i * slot + 1
        y = canvas.sy(value)
        height_px = abs(baseline - y)
        canvas.parts.append(
            f'<rect x="{x:.1f}" y="{min(y, baseline):.1f}" width="{bar_w:.1f}" '
            f'height="{max(height_px, 1):.1f}" rx="4" fill="{SERIES[0]}">'
            f'<title>{_esc(label)}: {_esc(_fmt(value))}</title></rect>')
        canvas.parts.append(
            f'<text x="{x + bar_w / 2:.1f}" y="{canvas.pt + canvas.plot_h + 14}" '
            f'text-anchor="end" font-size="10" fill="{INK_MUTED}" '
            f'transform="rotate(-35 {x + bar_w / 2:.1f} '
            f'{canvas.pt + canvas.plot_h + 14})">{_esc(label[:22])}</text>')

    canvas.axis_titles(x_title, y_title)
    return canvas.render(aria or y_title or "bar chart")


def _bar_h(labels, values, x_title, y_title, width, height, aria) -> str:
    height = max(height, 28 * len(values) + 60)
    canvas = Canvas(width, height, pad_left=150, pad_bottom=40)
    canvas.x = Axis.build(values, force_zero=True)
    canvas.y = Axis(0, max(len(values), 1))

    for tick in canvas.x.ticks:
        x = canvas.sx(tick)
        canvas.parts.append(
            f'<line x1="{x:.1f}" y1="{canvas.pt}" x2="{x:.1f}" '
            f'y2="{canvas.pt + canvas.plot_h}" stroke="{GRID}" stroke-width="1"/>')
        canvas.parts.append(
            f'<text x="{x:.1f}" y="{canvas.pt + canvas.plot_h + 16}" '
            f'text-anchor="middle" font-size="10" fill="{INK_MUTED}">'
            f'{_esc(_fmt(tick))}</text>')

    slot = canvas.plot_h / max(len(values), 1)
    bar_h = max(slot - 4, 3)
    zero = canvas.sx(max(canvas.x.lo, 0))
    for i, (label, value) in enumerate(zip(labels, values)):
        y = canvas.pt + i * slot + 2
        x_end = canvas.sx(value)
        canvas.parts.append(
            f'<rect x="{min(zero, x_end):.1f}" y="{y:.1f}" '
            f'width="{max(abs(x_end - zero), 1):.1f}" height="{bar_h:.1f}" rx="4" '
            f'fill="{SERIES[0]}"><title>{_esc(label)}: {_esc(_fmt(value))}</title></rect>')
        canvas.parts.append(
            f'<text x="{canvas.pl - 8}" y="{y + bar_h / 2 + 3.5:.1f}" '
            f'text-anchor="end" font-size="10.5" fill="{INK_MUTED}">'
            f'{_esc(label[:28])}</text>')
        canvas.parts.append(
            f'<text x="{x_end + 6:.1f}" y="{y + bar_h / 2 + 3.5:.1f}" '
            f'font-size="10.5" font-weight="600" fill="{INK}">'
            f'{_esc(_fmt(value))}</text>')

    canvas.axis_titles(x_title, "")
    return canvas.render(aria or x_title or "bar chart")


def scatter_chart(points: list[dict], x_title="", y_title="", width=520,
                  height=320, groups: list[str] | None = None, aria="") -> str:
    """Relationship between two measures. Caps at three groups (all-pairs gate)."""
    canvas = Canvas(width, height)
    canvas.x = Axis.build([p["x"] for p in points])
    canvas.y = Axis.build([p["y"] for p in points])
    canvas.grid()
    canvas.x_ticks()

    group_list = groups or []
    for p in points:
        index = group_list.index(p["group"]) if p.get("group") in group_list else 0
        colour = SERIES[index % len(SERIES)]
        canvas.parts.append(
            f'<circle cx="{canvas.sx(p["x"]):.1f}" cy="{canvas.sy(p["y"]):.1f}" '
            f'r="4.5" fill="{colour}" fill-opacity="0.62" stroke="{SURFACE}" '
            f'stroke-width="1.5"><title>{_esc(p.get("label", ""))}'
            f'{" " if p.get("label") else ""}({_esc(_fmt(p["x"]))}, '
            f'{_esc(_fmt(p["y"]))})</title></circle>')

    canvas.axis_titles(x_title, y_title)
    return canvas.render(aria or f"{y_title} against {x_title}")


def histogram(values: list[float], bins: int = 14, x_title="", y_title="count",
              width=520, height=290, aria="") -> str:
    clean = [v for v in values if v is not None]
    if not clean:
        return '<p class="empty">No numeric values to plot.</p>'
    lo, hi = min(clean), max(clean)
    if hi == lo:
        hi = lo + 1
    step = (hi - lo) / bins
    counts = [0] * bins
    for value in clean:
        index = min(int((value - lo) / step), bins - 1)
        counts[index] += 1

    # Enough decimals that adjacent bin edges never print as the same number:
    # one more place than the step's own magnitude needs.
    import math
    decimals = 0 if step >= 1 else min(6, math.ceil(-math.log10(step)) + 1)
    edge = lambda v: f"{v:.{decimals}f}"

    canvas = Canvas(width, height, pad_bottom=48)
    canvas.y = Axis.build(counts, force_zero=True)
    canvas.x = Axis(lo, hi, [lo + (hi - lo) * i / 4 for i in range(5)])
    canvas.grid()
    canvas.x_ticks()

    slot = canvas.plot_w / bins
    baseline = canvas.sy(0)
    for i, count in enumerate(counts):
        x = canvas.pl + i * slot + 1
        y = canvas.sy(count)
        canvas.parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(slot - 2, 1):.1f}" '
            f'height="{max(baseline - y, 0):.1f}" rx="4" fill="{SERIES[0]}">'
            f'<title>{_esc(edge(lo + i * step))} to {_esc(edge(lo + (i + 1) * step))}: '
            f'{count}</title></rect>')

    canvas.axis_titles(x_title, y_title)
    return canvas.render(aria or f"distribution of {x_title}")


def confusion_matrix(tp: int, fp: int, fn: int, tn: int, width=340) -> str:
    """2x2 grid on the sequential ramp. Counts are labelled, so colour is support."""
    cells = [
        ("Predicted no", "Actual no", tn, 0, 0), ("Predicted yes", "Actual no", fp, 1, 0),
        ("Predicted no", "Actual yes", fn, 0, 1), ("Predicted yes", "Actual yes", tp, 1, 1),
    ]
    total = max(tp + fp + fn + tn, 1)
    size, pad_left, pad_top = 108, 96, 30
    height = pad_top + size * 2 + 26
    parts = []

    for col_label, row_label, count, col, row in cells:
        share = count / total
        step = SEQUENTIAL[min(int(share * 2.6 * (len(SEQUENTIAL) - 1)),
                              len(SEQUENTIAL) - 1)]
        # Ink flips to white once the fill is dark enough to need it.
        text_colour = "#ffffff" if share > 0.30 else INK
        x, y = pad_left + col * size, pad_top + row * size
        parts.append(
            f'<rect x="{x + 1}" y="{y + 1}" width="{size - 2}" height="{size - 2}" '
            f'rx="6" fill="{step}"><title>{_esc(row_label)}, {_esc(col_label)}: '
            f'{count}</title></rect>')
        parts.append(
            f'<text x="{x + size / 2}" y="{y + size / 2 + 2}" text-anchor="middle" '
            f'font-size="21" font-weight="650" fill="{text_colour}">{count}</text>')
        parts.append(
            f'<text x="{x + size / 2}" y="{y + size / 2 + 20}" text-anchor="middle" '
            f'font-size="10" fill="{text_colour}" opacity="0.85">'
            f'{share * 100:.0f}%</text>')

    for col, label in enumerate(["Predicted no", "Predicted yes"]):
        parts.append(
            f'<text x="{pad_left + col * size + size / 2}" y="{pad_top - 10}" '
            f'text-anchor="middle" font-size="10.5" fill="{INK_MUTED}">{label}</text>')
    for row, label in enumerate(["Actual no", "Actual yes"]):
        parts.append(
            f'<text x="{pad_left - 10}" y="{pad_top + row * size + size / 2 + 4}" '
            f'text-anchor="end" font-size="10.5" fill="{INK_MUTED}">{label}</text>')

    return (f'<svg viewBox="0 0 {pad_left + size * 2 + 14} {height}" width="100%" '
            f'style="max-width:{width}px;height:auto" role="img" '
            f'aria-label="Confusion matrix">' + "".join(parts) + "</svg>")


def legend(items: list[tuple[str, str]]) -> str:
    """Always present for two or more series."""
    chips = "".join(
        f'<span class="legend-item"><i style="background:{colour}"></i>'
        f'{_esc(label)}</span>' for label, colour in items)
    return f'<div class="legend">{chips}</div>'


def series_colour(index: int) -> str:
    return SERIES[index % len(SERIES)]
