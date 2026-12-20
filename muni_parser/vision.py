"""Pixel-level primitives: color masks, connected components, track rows."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image
from scipy import ndimage

CONNECT8 = np.ones((3, 3), dtype=bool)


def load_rgb(path):
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB")).astype(int)


def masks(img):
    R, G, B = img[..., 0], img[..., 1], img[..., 2]
    return {
        "cyan": (R < 100) & (G > 180) & (B > 180),
        "orange": (R > 180) & (G > 80) & (G < 200) & (B < 100),
        "white": (R > 170) & (G > 170) & (B > 170),
        "black": (R < 80) & (G < 80) & (B < 80),
        # station label text is black or navy; both have low R and G
        "dark_text": (R < 100) & (G < 100),
        # authority arrows are drawn over the cyan track, so their strokes
        # anti-alias toward cyan: R stays low but G/B can be anything
        "ink": (R < 100) & ~((G > 180) & (B > 180)),
        # station platform boxes are solid navy
        "navy": (R < 90) & (G < 90) & (B > 110),
    }


@dataclass
class Component:
    pixels: np.ndarray = field(repr=False, compare=False)  # (N, 2) array of (y, x)
    x0: int = field(init=False)
    x1: int = field(init=False)
    y0: int = field(init=False)
    y1: int = field(init=False)
    n: int = field(init=False)
    cx: float = field(init=False)
    cy: float = field(init=False)

    def __post_init__(self):
        ys, xs = self.pixels[:, 0], self.pixels[:, 1]
        self.x0, self.x1 = int(xs.min()), int(xs.max())
        self.y0, self.y1 = int(ys.min()), int(ys.max())
        self.n = len(self.pixels)
        self.cx = float(xs.mean())
        self.cy = float(ys.mean())

    @property
    def w(self):
        return self.x1 - self.x0 + 1

    @property
    def h(self):
        return self.y1 - self.y0 + 1

    def bitmap(self):
        bm = np.zeros((self.h, self.w), bool)
        bm[self.pixels[:, 0] - self.y0, self.pixels[:, 1] - self.x0] = True
        return bm


def components(mask):
    """8-connected components of a boolean mask."""
    labeled, _ = ndimage.label(mask, structure=CONNECT8)
    out = []
    for label_id, slices in enumerate(ndimage.find_objects(labeled), start=1):
        if slices is None:
            continue
        ys, xs = np.nonzero(labeled[slices] == label_id)
        pixels = np.column_stack((ys + slices[0].start, xs + slices[1].start))
        out.append(Component(pixels))
    return out


def track_rows(cyan):
    """y-centers of the two main horizontal track bands."""
    counts = cyan.sum(axis=1)
    strong = np.nonzero(counts > cyan.shape[1] * 0.3)[0]
    if len(strong) == 0:
        raise ValueError("no track rows found")
    groups = np.split(strong, np.where(np.diff(strong) > 2)[0] + 1)
    if len(groups) != 2:
        raise ValueError(f"expected 2 track bands, found {len(groups)}")
    return tuple(float(np.mean(g)) for g in groups)


def section_spans(cyan, y_top, y_bot, min_gap=30):
    """Horizontal x-extents of the main and right track sections, plus the
    gap midpoint separating them, derived from the cyan track rows."""
    h, w = cyan.shape
    band = np.zeros(w, dtype=bool)
    for y in (y_top, y_bot):
        lo = max(0, round(y) - 3)
        hi = min(h, round(y) + 4)
        band |= cyan[lo:hi].any(axis=0)
    xs = np.nonzero(band)[0]
    if len(xs) == 0:
        raise ValueError("no horizontal track pixels found")
    splits = np.where(np.diff(xs) > min_gap)[0]
    if len(splits) != 1:
        raise ValueError(f"expected 2 track sections, found {len(splits) + 1}")
    i = int(splits[0])
    main_x1 = int(xs[i])
    right_x0 = int(xs[i + 1])
    right_x1 = int(xs[-1])
    gap_x = (main_x1 + right_x0) // 2
    spans = {
        "main": (0, min(w - 1, main_x1 + 7)),
        "right": (max(0, right_x0 - 5), min(w - 1, right_x1 + 5)),
    }
    return spans, gap_x


@dataclass(frozen=True)
class DubocePortal:
    """Geometry of the two stacked Duboce portal tracks (horizontal + diagonal).

    The upper track exits westbound from the top main rail; the lower track
    enters eastbound, descending diagonally across the top rail to join the
    bottom main rail.
    """

    x_lo: int
    x_hi: int
    y_mid_horiz: float
    slope: float
    b_lower: float
    b_upper: float

    def lower_x(self, y: float) -> float:
        return self.slope * y + self.b_lower

    def upper_x(self, y: float) -> float:
        return self.slope * y + self.b_upper

    def mid_x(self, y: float) -> float:
        return (self.lower_x(y) + self.upper_x(y)) / 2.0


def duboce_portal_geometry(
    cyan, y_top: float, main_span: tuple[int, int]
) -> DubocePortal | None:
    """Measure the two parallel Duboce portal diagonals from the cyan mask."""
    span_w = main_span[1] - main_span[0]
    x_lo = int(main_span[0] + 0.34 * span_w)
    x_hi = int(main_span[0] + 0.45 * span_w)
    lower_pts: list[tuple[int, float]] = []
    upper_pts: list[tuple[int, float]] = []
    single_pts: list[tuple[int, float]] = []
    y_start = max(0, round(y_top) - 34)
    y_end = max(0, round(y_top) - 8)
    for y in range(y_start, y_end):
        xs = np.nonzero(cyan[y, x_lo:x_hi])[0] + x_lo
        if len(xs) == 0:
            continue
        runs = np.split(xs, np.where(np.diff(xs) > 2)[0] + 1)
        centers = [float(r.mean()) for r in runs if 3 <= len(r) <= 14]
        if len(centers) == 2 and 20 <= centers[1] - centers[0] <= 40:
            lower_pts.append((y, centers[0]))
            upper_pts.append((y, centers[1]))
        elif len(centers) == 1:
            single_pts.append((y, centers[0]))

    if len(lower_pts) >= 2:
        ly = np.array([p[0] for p in lower_pts], dtype=float)
        lx = np.array([p[1] for p in lower_pts], dtype=float)
        uy = np.array([p[0] for p in upper_pts], dtype=float)
        ux = np.array([p[1] for p in upper_pts], dtype=float)
        m_l = float(np.polyfit(ly, lx, 1)[0])
        m_u = float(np.polyfit(uy, ux, 1)[0])
        slope = (m_l + m_u) / 2.0
        b_lower = float(np.median(lx - slope * ly))
        b_upper = float(np.median(ux - slope * uy))
    elif len(single_pts) >= 2:
        sy = np.array([p[0] for p in single_pts], dtype=float)
        sx = np.array([p[1] for p in single_pts], dtype=float)
        slope = float(np.polyfit(sy, sx, 1)[0])
        b = float(np.median(sx - slope * sy))
        # Distinguish whether the visible diagonal is lower or upper by
        # checking its x-position relative to the portal search window.
        mid_window = (x_lo + x_hi) / 2.0
        if float(sx.mean()) > mid_window:
            b_upper, b_lower = b, b - 28.5
        else:
            b_lower, b_upper = b, b + 28.5
    else:
        return None

    return DubocePortal(
        x_lo=x_lo,
        x_hi=x_hi,
        y_mid_horiz=y_top - 52.0,
        slope=slope,
        b_lower=b_lower,
        b_upper=b_upper,
    )
