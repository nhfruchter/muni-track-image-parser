"""Bitmap glyph segmentation and template matching.

The board uses a fixed bitmap font, so glyphs are recognized by IoU against
bitmap templates stored in templates.json.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

TEMPLATES_PATH = Path(__file__).resolve().parent / "templates.json"

# white ident glyphs (letters ~7x10 and unidentified-train '*' glyphs ~4x4)
IDENT_GLYPH = {"w": (2, 10), "h": (4, 24), "n": 7}


def rows_to_bitmap(rows):
    return np.array([[c == "#" for c in row] for row in rows], bool)


@lru_cache(maxsize=1)
def load_templates():
    with TEMPLATES_PATH.open() as f:
        raw = json.load(f)
    return {
        kind: {
            letter: [rows_to_bitmap(v) for v in variants]
            for letter, variants in letters.items()
        }
        for kind, letters in raw.items()
    }


_IOU_SHIFTS = ((0, 0), (0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1))


def iou(a, b):
    """Best IoU over +-1px alignment shifts (JPEG noise can shave or add a
    boundary row/column, shifting the trimmed bbox)."""
    ha, wa = a.shape
    hb, wb = b.shape
    total = int(a.sum()) + int(b.sum())
    if not total:
        return 0.0
    best = 0.0
    for dy, dx in _IOU_SHIFTS:
        ay0, by0 = max(0, -dy), max(0, dy)
        ax0, bx0 = max(0, -dx), max(0, dx)
        h = min(ha - ay0, hb - by0)
        w = min(wa - ax0, wb - bx0)
        if h <= 0 or w <= 0:
            continue
        inter = int(
            (a[ay0 : ay0 + h, ax0 : ax0 + w] & b[by0 : by0 + h, bx0 : bx0 + w]).sum()
        )
        if inter:
            best = max(best, inter / (total - inter))
    return best


def match_glyph(bm, letter_templates, min_score=0.55):
    best, best_score = "?", 0.0
    for letter, variants in letter_templates.items():
        for tpl in variants:
            s = iou(bm, tpl)
            if s > best_score:
                best, best_score = letter, s
    return (best if best_score >= min_score else "?"), best_score


def glyph_components(comps, spec):
    return [
        c
        for c in comps
        if spec["w"][0] <= c.w <= spec["w"][1]
        and spec["h"][0] <= c.h <= spec["h"][1]
        and c.n >= spec["n"]
    ]


@dataclass
class Glyph:
    """A single glyph bitmap positioned in the image (possibly one piece of a
    component that held several touching letters)."""

    bm: np.ndarray = field(repr=False, compare=False)
    x0: int
    y0: int
    x1: int = field(init=False)
    y1: int = field(init=False)
    cx: float = field(init=False)
    cy: float = field(init=False)

    def __post_init__(self):
        ys, xs = np.nonzero(self.bm)
        # trim to true ink bbox so template alignment is stable
        self.bm = self.bm[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        self.x0 = self.x0 + int(xs.min())
        self.y0 = self.y0 + int(ys.min())
        self.x1 = self.x0 + self.bm.shape[1] - 1
        self.y1 = self.y0 + self.bm.shape[0] - 1
        self.cx = self.x0 + float(xs.mean() - xs.min())
        self.cy = self.y0 + float(ys.mean() - ys.min())

    def bitmap(self):
        return self.bm


def split_wide_glyph(bm, max_w=12):
    """Split horizontally touching letters at the sparsest interior column."""
    if bm.shape[1] <= max_w:
        return [(bm, 0)]
    counts = bm.sum(axis=0)
    # search only right around the midpoint: letters with sparse interiors
    # (C, O) can have emptier columns than the actual junction
    mid = bm.shape[1] // 2
    lo, hi = max(1, mid - 2), min(bm.shape[1] - 1, mid + 3)
    cut = lo + int(np.argmin(counts[lo:hi]))
    return [(piece, off) for piece, off in split_wide_glyph(bm[:, :cut])] + [
        (piece, cut + off) for piece, off in split_wide_glyph(bm[:, cut:])
    ]


def station_glyphs(comps, img):
    """Letter glyphs from dark-text components in a station-label band.

    Berth outline rectangles share the bands and pass the dark-text mask, but
    their strokes are a lighter gray (mean R/G ~50-64) than label text
    (~28-34); solid navy platform rectangles are dark but filled.
    """
    out = []
    for c in comps:
        # station letters are uniformly 10px tall; berth outlines are 8
        if not (9 <= c.h <= 13 and c.n >= 10 and c.w >= 2):
            continue
        ys, xs = c.pixels[:, 0], c.pixels[:, 1]
        if img[ys, xs, :2].mean() > 43:
            continue  # berth outline gray, not text
        bm = c.bitmap()
        if c.w > 12:
            # dense letters (M, N) reach fill 0.76, but they are never this
            # wide; only platform rectangles are both wide and solid
            if c.w > 26 or c.n / (c.w * c.h) > 0.65:
                continue
            for piece, off in split_wide_glyph(bm):
                if piece.any():
                    out.append(Glyph(piece, c.x0 + off, c.y0))
        else:
            out.append(Glyph(bm, c.x0, c.y0))
    return out


def split_tall_glyph(bm, max_h=13):
    """Split a bitmap of vertically touching stacked glyphs at its sparsest
    interior row."""
    if bm.shape[0] <= max_h:
        return [bm]
    counts = bm.sum(axis=1)
    mid = bm.shape[0] // 2
    lo, hi = max(1, mid - 4), min(bm.shape[0] - 1, mid + 5)
    cut = lo + int(np.argmin(counts[lo:hi]))
    return [bm[:cut], bm[cut:]]


@dataclass
class Stack:
    """A vertical stack of white ident glyphs ('M' over 'M', or a lone 'J')."""

    comps: list
    cx: float = field(init=False)
    y0: int = field(init=False)
    y1: int = field(init=False)

    def __post_init__(self):
        self.comps = sorted(self.comps, key=lambda c: c.y0)
        self.cx = float(np.mean([c.cx for c in self.comps]))
        self.y0 = min(c.y0 for c in self.comps)
        self.y1 = max(c.y1 for c in self.comps)

    @property
    def cy(self):
        return (self.y0 + self.y1) / 2.0

    def read(self, letter_templates):
        text = ""
        for c in self.comps:
            for bm in split_tall_glyph(c.bitmap()):
                letter, _ = match_glyph(bm, letter_templates)
                text += letter
        return text


def group_stacks(comps):
    """Cluster glyph components into vertical stacks (x-aligned, small gaps)."""
    stacks = []
    for c in sorted(comps, key=lambda c: (c.y0, c.cx)):
        for s in stacks:
            if abs(c.cx - s.cx) <= 5 and -2 <= (c.y0 - s.y1) <= 9:
                s.comps.append(c)
                s.cx = float(np.mean([k.cx for k in s.comps]))
                s.y1 = max(s.y1, c.y1)
                break
        else:
            stacks.append(Stack([c]))
    return stacks


@dataclass
class Label:
    """A horizontal run of dark station-code glyphs ('FHL', 'BF', ...)."""

    comps: list
    cx: float = field(init=False)
    cy: float = field(init=False)

    def __post_init__(self):
        self.comps = sorted(self.comps, key=lambda c: c.x0)
        self.cx = float(np.mean([c.cx for c in self.comps]))
        self.cy = float(np.mean([c.cy for c in self.comps]))

    def read(self, letter_templates):
        return "".join(match_glyph(c.bitmap(), letter_templates)[0] for c in self.comps)


def group_labels(comps, max_gap=3):
    """Cluster glyph components into horizontal label runs."""
    labels = []
    for c in sorted(comps, key=lambda c: c.x0):
        for lab in labels:
            last = lab.comps[-1]
            if c.x0 - last.x1 <= max_gap and abs(c.cy - lab.cy) <= 4:
                lab.comps.append(c)
                lab.cx = float(np.mean([k.cx for k in lab.comps]))
                lab.cy = float(np.mean([k.cy for k in lab.comps]))
                break
        else:
            labels.append(Label([c]))
    return [lab for lab in labels if len(lab.comps) >= 2]
