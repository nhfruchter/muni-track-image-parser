"""Parse an SFMTA Muni Metro control-board capture into structured board data."""

from __future__ import annotations

import io
import os
import re
import subprocess
from dataclasses import dataclass, field
from typing import BinaryIO, TextIO

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.cluster.hierarchy import DisjointSet

from . import glyphs, vision

GAP_X = 1492  # fallback boundary between the main and right sections
SECTION_SPAN = {"main": (0, 1460), "right": (1524, 1859)}
ARROW_WINDOW = 45  # px ahead of a train scanned for authority triangles
CROSSOVER_WINDOW = 15  # ditto for the inter-row band; authority chains are
# drawn contiguously from the nose, and the tighter window keeps junction
# signal glyphs from matching
BEHIND_PENALTY = 3.0  # nearest_label prefers stations ahead of the nose
LABEL_BAND_ABOVE = (-62, -18)
LABEL_BAND_BELOW = (24, 62)
CANONICAL_DIR = {"top": -1, "bottom": 1}
ZONE_MARGIN = 15  # px around entering/exiting zone boundary stations
PLATFORM_VICINITY = 35  # max |dy| between a train and its platform box
METADATA_RE = re.compile(r"(\d{2}/\d{2}/\d{2})\s+(\d{1,2}:\d{2}:\d{2})\s*([ap]m)")

# Maps 2-letter station codes (keys of Board.stations and the first two letters
# of Train.nearest_label) to human-readable station or portal names.
# The labels from the image use "L" suffix for inbound platforms and "R" for outbound,
# where inbound = going west (Market), or going north (Central)
STATION_NAMES: dict[str, str] = {
    "WE": "West Portal",  # trains from further west appear here, the tunnel portal is also the station
    "FH": "Forest Hill",
    "CA": "Castro",
    "CH": "Church",
    "VN": "Van Ness",
    "CC": "Civic Center",
    "PO": "Powell",
    "MO": "Montgomery",
    "EM": "Embarcadero",
    "MN": "Embarcadero Storage Tracks",  # area between Embarcadero station and the exit to the surface
    "FP": "Embarcadero/Folsom Tunnel Portal",  # tunnel portal past Embarcadero/Folsom intersection
    "TT": "Chinatown Tail Track",  # storage area behind Chinatown station
    "CT": "Chinatown",
    "US": "Union Square",
    "YB": "Yerba Buena",
    "BP": "4th/Bryant Tunnel Portal",  # tunnel portal past 4th/Bryant intersection (under I80)
    "BF": "4th/Bryant Tunnel Portal",  # cover for occasional bad OCR of P/F
}


@dataclass(frozen=True)
class Train:
    """A train detected on the control board."""

    ident: str
    length: int
    in_service: bool
    track: str | None
    direction: int | None
    x_center: int
    progress_along_track: float
    has_arrows: bool
    nearest_label: str | None


@dataclass(frozen=True)
class StationTrain:
    """A train assigned to a station or pseudo-station zone."""

    ident: str
    track: str | None
    x_center: int
    status: str | None = None


@dataclass(frozen=True)
class BoardMetadata:
    """Timestamp printed in the bottom-right corner of the board."""

    date: str
    time: str


@dataclass(frozen=True)
class Board:
    """Parsed representation of a Muni Metro control-board snapshot."""

    trains: dict[str, list[Train]]
    stations: dict[str, list[StationTrain]]
    metadata: BoardMetadata


@dataclass
class _DetectedTrain:
    x0: int
    y0: int
    x1: int
    y1: int
    pixels: np.ndarray | None = field(repr=False, compare=False)
    track: str | None = None
    direction: int | None = None  # -1 left, +1 right, None unknown
    ident: str = "?"
    has_arrows: bool = False
    nearest_label: str | None = None
    nearest_label_cx: float | None = None
    section_span: tuple[int, int] | None = field(default=None, repr=False)
    portal_side: str | None = field(default=None, repr=False)

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2.0

    @property
    def x_center(self) -> int:
        return round(self.cx)

    @property
    def length(self) -> int:
        """Number of cars: one per ident letter (NN = 2-car train)."""
        return len(self.ident)

    @property
    def in_service(self) -> bool:
        """X / XX idents mark out-of-service trains."""
        return set(self.ident) != {"X"}

    @property
    def progress_along_track(self) -> float:
        """Position within the track section, direction-relative: 0 = start
        of the run, 1 = end, following the train's nose. Trains with unknown
        direction (diagonal boxes) report the left-to-right fraction."""
        x0, x1 = (
            self.section_span
            if self.section_span is not None
            else SECTION_SPAN["main" if self.cx < GAP_X else "right"]
        )
        frac = (self.x_center - x0) / (x1 - x0)
        frac = min(1.0, max(0.0, frac))
        if self.direction == -1:
            frac = 1.0 - frac
        return round(frac, 3)

    def to_train(self) -> Train:
        return Train(
            ident=self.ident,
            length=self.length,
            in_service=self.in_service,
            track=self.track,
            direction=self.direction,
            x_center=self.x_center,
            progress_along_track=self.progress_along_track,
            has_arrows=self.has_arrows,
            nearest_label=self.nearest_label,
        )


def has_black_border(comp, img):
    """Train shapes always carry a 1px black border; orange (occupied) and
    red (closed) track segments do not. Measured on the samples: train
    components' surrounding rings are 47-100% dark, segments' 0-2%."""
    local = np.zeros((comp.h + 2, comp.w + 2), bool)
    local[comp.pixels[:, 0] - comp.y0 + 1, comp.pixels[:, 1] - comp.x0 + 1] = True
    ring = ndimage.binary_dilation(local, structure=vision.CONNECT8) & ~local
    ys, xs = np.nonzero(ring)
    iy, ix = ys + comp.y0 - 1, xs + comp.x0 - 1
    H, W = img.shape[:2]
    ok = (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W)
    if not ok.any():
        return False
    px = img[iy[ok], ix[ok]]
    return (px.max(axis=1) < 120).mean() >= 0.3


def find_trains(orange, img):
    # the border test drops track segments (and stray noise) before merging,
    # so a segment can never absorb a train passing next to it; bordered
    # fragments of one train (split by overlaid marks) survive, since their
    # rings are the border and the mark itself
    comps = [c for c in vision.components(orange) if has_black_border(c, img)]

    # black marks drawn on a train (stationary box, car numbers) split its
    # orange into fragments; union components whose bboxes come within 2px
    ds = DisjointSet(range(len(comps)))
    for i, c in enumerate(comps):
        for j in range(i + 1, len(comps)):
            o = comps[j]
            if (
                c.x0 <= o.x1 + 2
                and o.x0 <= c.x1 + 2
                and c.y0 <= o.y1 + 2
                and o.y0 <= c.y1 + 2
            ):
                ds.merge(i, j)

    merged = [
        vision.Component(np.concatenate([comps[i].pixels for i in subset]))
        for subset in ds.subsets()
    ]

    trains = []
    for c in merged:
        # trains are thick blobs (~17x11, possibly drawn diagonal); stray
        # JPEG noise is tiny, residual line fragments are thin. Overlaid
        # black glyphs (car counts) can fragment the orange, so judge by
        # bbox, not contiguous runs.
        if c.n < 40 or c.h < 8 or c.h > 24 or c.w < 9:
            continue
        # touching/overlapping trains fuse into one component; only compact
        # (horizontal) fusions are split
        if c.w >= 26 and c.h <= 14:
            k = round(c.w / 17.5)
            for i in range(k):
                sx0 = c.x0 + i * c.w // k
                sx1 = c.x0 + (i + 1) * c.w // k - 1
                sel = (c.pixels[:, 1] >= sx0) & (c.pixels[:, 1] <= sx1)
                trains.append(_DetectedTrain(sx0, c.y0, sx1, c.y1, c.pixels[sel]))
        else:
            trains.append(_DetectedTrain(c.x0, c.y0, c.x1, c.y1, c.pixels))
    return trains


def duboce_portal_side(
    t: _DetectedTrain,
    y_top: float,
    y_bot: float,
    portal: vision.DubocePortal | None,
) -> str | None:
    """Return 'upper' (exit / market-westbound) or 'lower' (entrance /
    market-eastbound) when a train sits on either Duboce portal track
    (horizontal or diagonal), else None."""
    if portal is None:
        return None
    x_lower = portal.lower_x(t.cy)
    x_upper = portal.upper_x(t.cy)
    # Above the top main rail: both horizontal berths and both diagonal ramps.
    if t.cy < y_top - 7 and portal.x_lo <= t.cx <= portal.x_hi:
        if t.cy < portal.y_mid_horiz:
            return "upper"
        return "upper" if t.cx > portal.mid_x(t.cy) else "lower"
    # Diagonal train crossing the top main rail on either Duboce ramp.
    is_diagonal = (t.y1 - t.y0 + 1) > 14
    if is_diagonal and abs(t.cy - y_top) <= 7:
        if abs(t.cx - x_lower) <= 15:
            return "lower"
        if abs(t.cx - x_upper) <= 15:
            return "upper"
    # Lower portal diagonal continuing between the top and bottom main rails.
    if y_top + 7 < t.cy < y_bot - 7 and abs(t.cx - x_lower) <= 15:
        return "lower"
    return None


def classify_track(
    t: _DetectedTrain,
    y_top: float,
    y_bot: float,
    gap_x: int = GAP_X,
    portal_side: str | None = None,
) -> str:
    if portal_side is not None:
        return "duboce_portal"
    if abs(t.cy - y_top) <= 7:
        return "top"
    if abs(t.cy - y_bot) <= 7:
        return "bottom"
    if t.cy < y_top - 7 and t.cx < gap_x:
        return "duboce_portal"
    if t.cy < y_top - 7:
        return "top"
    return "middle"


def detect_nose(t, width):
    """Direction of the pentagon nose, from the column-height taper."""
    if t.y1 - t.y0 > 14 or t.x0 <= 0 or t.x1 >= width - 1:
        return None  # diagonal or cut off at the image edge
    bm = np.zeros((t.y1 - t.y0 + 1, t.x1 - t.x0 + 1), bool)
    bm[t.pixels[:, 0] - t.y0, t.pixels[:, 1] - t.x0] = True
    counts = bm.sum(axis=0)
    body = counts.max()
    left_taper = body - counts[:3].mean()
    right_taper = body - counts[-3:].mean()
    if abs(left_taper - right_taper) < 2:
        return None
    return -1 if left_taper > right_taper else 1


def is_arrow(comp):
    """Authority arrows are hollow triangles or open chevrons (sometimes a
    merged run of them): some column spans the full glyph height while an end
    column holds just the 1-2px apex tip. Circles, bars and diagonal track
    edges crossing the strip have no such profile."""
    if not (4 <= comp.w <= 28 and 5 <= comp.h <= 10 and 8 <= comp.n <= 140):
        return False
    bm = comp.bitmap()
    extents = []
    for col in bm.T:
        ys = np.nonzero(col)[0]
        extents.append(ys.max() - ys.min() + 1 if len(ys) else 0)
    # apex tip at either end, or strong end asymmetry (an arrow fused with a
    # train's vertical border bar keeps the taper on its free side)
    return max(extents) >= 5 and (
        extents[0] <= 2 or extents[-1] <= 2 or abs(extents[0] - extents[-1]) >= 3
    )


def has_arrows(t, ink, cyan, trains, y_top, y_bot):
    """Look for authority triangles on the train's own track row, ahead of
    the nose (both sides when the nose is unknown).

    The ink mask is cut to a thin horizontal strip first: every train -
    including those on the duboce ramp or storage tracks - berths on a
    horizontal cyan segment, and the strip severs arrows from the long dark
    anti-aliasing line that runs along the track edge.
    """
    if t.track == "top":
        track_y = y_top
    elif t.track == "bottom":
        track_y = y_bot
    else:
        track_y = t.cy
    lo = max(0, round(track_y) - 4)
    hi = round(track_y) + 4
    strip = np.zeros_like(ink)
    strip[lo : hi + 1] = ink[lo : hi + 1]

    for c in vision.components(strip):
        if not is_arrow(c):
            continue
        # arrows can touch the nose they start at, so judge by centroid:
        # train borders (and border+arrow fusions) center inside the box
        if any(
            o.x0 - 1 <= c.cx <= o.x1 + 1 and o.y0 - 1 <= c.cy <= o.y1 + 1
            for o in trains
        ):
            continue
        if not cyan[max(0, c.y0 - 2) : c.y1 + 3, max(0, c.x0 - 2) : c.x1 + 3].any():
            continue  # arrows sit on track; stray glyphs do not
        if t.direction in (1, None) and t.x1 < c.cx <= t.x1 + ARROW_WINDOW:
            return True
        if t.direction in (-1, None) and t.x0 - ARROW_WINDOW <= c.cx < t.x0:
            return True

    if t.direction is None:
        return False
    # a train actively crossing over has its arrows drawn on the diagonal
    # between the rows (continuing on the destination track), so scan the
    # inter-row band ahead of the nose as well
    lo = round(min(y_top, y_bot)) + 6
    hi = round(max(y_top, y_bot)) - 6
    band = np.zeros_like(ink)
    band[lo : hi + 1] = ink[lo : hi + 1]
    for c in vision.components(band):
        if not is_arrow(c):
            continue
        if any(
            o.x0 - 1 <= c.cx <= o.x1 + 1 and o.y0 - 1 <= c.cy <= o.y1 + 1
            for o in trains
        ):
            continue
        if not cyan[max(0, c.y0 - 2) : c.y1 + 3, max(0, c.x0 - 2) : c.x1 + 3].any():
            continue
        if t.direction == 1 and t.x1 < c.cx <= t.x1 + CROSSOVER_WINDOW:
            return True
        if t.direction == -1 and t.x0 - CROSSOVER_WINDOW <= c.cx < t.x0:
            return True
    return False


def assign_idents(trains, stacks, templates):
    pairs = []
    for t in trains:
        for s in stacks:
            # idents sit below bottom-track trains, above all others; diagonal
            # trains' labels can nearly touch the box, so compare centers
            if t.track == "bottom":
                if s.cy <= t.cy:
                    continue
            elif s.cy >= t.cy:
                continue
            dx = abs(s.cx - t.cx)
            if dx <= 20:
                pairs.append((dx, t, s))
    pairs.sort(key=lambda p: p[0])
    taken_t, taken_s = set(), set()
    for _, t, s in pairs:
        if id(t) in taken_t or id(s) in taken_s:
            continue
        t.ident = s.read(templates["ident"])
        taken_t.add(id(t))
        taken_s.add(id(s))


def read_station_labels(dark_comps, img, templates, y_top, y_bot):
    bands = {
        "above": (y_top + LABEL_BAND_ABOVE[0], y_top + LABEL_BAND_ABOVE[1]),
        "below": (y_bot + LABEL_BAND_BELOW[0], y_bot + LABEL_BAND_BELOW[1]),
    }
    out = {}
    for side, (lo, hi) in bands.items():
        in_band = [c for c in dark_comps if lo <= c.cy <= hi]
        labels = glyphs.group_labels(glyphs.station_glyphs(in_band, img))
        read = [(lab.read(templates["station"]), lab.cx) for lab in labels]
        out[side] = [(code, cx) for code, cx in read if "?" not in code]
    return out


def nearest_label(t, labels):
    """Returns (code, label_x) of the train's station label."""
    use_below = t.track == "bottom" or t.portal_side == "lower"
    side = labels["below"] if use_below else labels["above"]
    best, best_cost = (None, None), None
    for code, cx in side:
        dx = cx - t.cx
        ahead = t.direction is not None and dx * t.direction > 0
        cost = abs(dx) * (1.0 if t.direction is None or ahead else BEHIND_PENALTY)
        if best_cost is None or cost < best_cost:
            best, best_cost = (code, cx), cost
    return best


def find_platforms(navy_comps):
    """Solid navy station platform boxes."""
    return [
        c
        for c in navy_comps
        if c.w >= 12 and 5 <= c.h <= 14 and c.n / (c.w * c.h) > 0.5
    ]


def build_stations(trains, labels, platforms) -> dict[str, list[StationTrain]]:
    """Group trains by station. Paired track labels (WEL/WER) collapse to a
    two-letter station key; trains there carry a status: at (overlapping the
    navy platform box), approaching, or departing. Location-based pseudo
    stations (duboce_portal, storage, entering, exiting) have status=None."""
    above = dict(labels["above"])
    below = dict(labels["below"])
    stations: dict[str, list[StationTrain]] = {}
    for code, _ in sorted(labels["above"] + labels["below"], key=lambda lc: lc[1]):
        stations.setdefault(code[:2], [])
    for key in ("duboce_portal", "storage", "entering", "exiting"):
        stations[key] = []

    def in_zone(band, lo_code, hi_code, x):
        lo, hi = band.get(lo_code), band.get(hi_code)
        # margins keep trains berthed at the boundary stations out of the
        # zone, so they read 'at' instead
        return (
            lo is not None
            and hi is not None
            and lo + ZONE_MARGIN < x < hi - ZONE_MARGIN
        )

    for t in trains:
        if t.track == "duboce_portal":
            stations["duboce_portal"].append(StationTrain(t.ident, t.track, t.x_center))
        elif t.track == "middle":
            stations["entering" if t.has_arrows else "storage"].append(
                StationTrain(t.ident, t.track, t.x_center)
            )
        elif t.track == "top" and (
            in_zone(above, "EML", "FPL", t.cx)
            or ("YBL" in above and t.cx > above["YBL"] + ZONE_MARGIN)
        ):
            stations["entering"].append(StationTrain(t.ident, t.track, t.x_center))
        elif t.track == "bottom" and (
            in_zone(below, "EMR", "FPR", t.cx)
            or ("YBR" in below and t.cx > below["YBR"] + ZONE_MARGIN)
        ):
            stations["exiting"].append(StationTrain(t.ident, t.track, t.x_center))
        elif t.nearest_label is not None:
            if any(
                p.x1 >= t.x0
                and p.x0 <= t.x1
                and abs((p.y0 + p.y1) / 2 - t.cy) <= PLATFORM_VICINITY
                for p in platforms
            ):
                status = "at"
            else:
                d = t.direction if t.direction is not None else CANONICAL_DIR[t.track]
                ahead = (t.nearest_label_cx - t.cx) * d > 0
                status = "approaching" if ahead else "departing"
            stations.setdefault(t.nearest_label[:2], []).append(
                StationTrain(t.ident, t.track, t.x_center, status=status)
            )

    for trains_here in stations.values():
        trains_here.sort(key=lambda e: e.x_center)
    return stations


def read_metadata(pil_img) -> BoardMetadata:
    strip = pil_img.convert("L").crop((1380, 745, 1740, 795))
    strip = strip.resize((strip.width * 4, strip.height * 4), Image.LANCZOS)
    strip = strip.point(lambda p: 0 if p < 105 else 255)
    buf = io.BytesIO()
    strip.save(buf, format="PNG")
    proc = subprocess.run(
        ["tesseract", "stdin", "stdout", "--psm", "7"],
        input=buf.getvalue(),
        capture_output=True,
        check=True,
    )
    text = proc.stdout.decode("utf-8", "replace")
    m = METADATA_RE.search(text)
    if not m:
        raise RuntimeError(f"could not read metadata text: {text.strip()!r}")
    return BoardMetadata(date=m.group(1), time=f"{m.group(2)} {m.group(3)}")


def _unwrap_source(source: str | os.PathLike[str] | BinaryIO | TextIO):
    if isinstance(source, io.TextIOBase) and hasattr(source, "buffer"):
        return source.buffer
    return source


def _group_trains(trains: list[_DetectedTrain], gap_x: int) -> dict[str, list[Train]]:
    groups: dict[str, list[_DetectedTrain]] = {
        "market-westbound": [],
        "market-eastbound": [],
        "central-northbound": [],
        "central-southbound": [],
    }
    for t in trains:
        if t.cx < gap_x:
            if t.track == "duboce_portal":
                is_eastbound = (
                    t.portal_side == "lower"
                    if t.portal_side is not None
                    else t.direction == 1
                )
            else:
                is_eastbound = t.track == "bottom" or (
                    t.track != "top" and t.direction == 1
                )
            key = "market-eastbound" if is_eastbound else "market-westbound"
        else:
            is_southbound = t.track == "bottom" or (
                t.track != "top" and t.direction == 1
            )
            key = "central-southbound" if is_southbound else "central-northbound"
        groups[key].append(t)

    # Order each section in its direction of travel: top tracks run
    # right-to-left (descending x), bottom tracks run left-to-right.
    groups["market-westbound"].sort(key=lambda t: -t.cx)
    groups["market-eastbound"].sort(key=lambda t: t.cx)
    groups["central-northbound"].sort(key=lambda t: -t.cx)
    groups["central-southbound"].sort(key=lambda t: t.cx)
    return {name: [t.to_train() for t in ts] for name, ts in groups.items()}


def parse(source: str | os.PathLike[str] | BinaryIO | TextIO) -> Board:
    """Parse a Muni control-board capture from a path or open file object."""
    with Image.open(_unwrap_source(source)) as pil_img:
        img = np.asarray(pil_img.convert("RGB")).astype(int)
        metadata = read_metadata(pil_img)
    width = img.shape[1]
    m = vision.masks(img)
    templates = glyphs.load_templates()
    y_top, y_bot = vision.track_rows(m["cyan"])
    sections, gap_x = vision.section_spans(m["cyan"], y_top, y_bot)
    portal = vision.duboce_portal_geometry(m["cyan"], y_top, sections["main"])

    trains = find_trains(m["orange"], img)
    for t in trains:
        t.section_span = sections["main" if t.cx < gap_x else "right"]
        t.portal_side = duboce_portal_side(t, y_top, y_bot, portal)
        t.track = classify_track(t, y_top, y_bot, gap_x, t.portal_side)
        t.direction = detect_nose(t, width)
        if t.direction is None and t.x0 > 0 and t.x1 < width - 1:
            if t.track in ("top", "bottom"):
                # default running direction; nose may be hidden by JPEG noise
                t.direction = -1 if t.track == "top" else 1
            elif t.portal_side is not None and (t.y1 - t.y0) <= 14:
                t.direction = -1 if t.portal_side == "upper" else 1

    stacks = glyphs.group_stacks(
        glyphs.glyph_components(vision.components(m["white"]), glyphs.IDENT_GLYPH)
    )
    labels = read_station_labels(
        vision.components(m["dark_text"]), img, templates, y_top, y_bot
    )
    for t in trains:
        t.has_arrows = has_arrows(t, m["ink"], m["cyan"], trains, y_top, y_bot)
        t.nearest_label, t.nearest_label_cx = nearest_label(t, labels)
    assign_idents(trains, stacks, templates)

    return Board(
        trains=_group_trains(trains, gap_x),
        stations=build_stations(
            trains, labels, find_platforms(vision.components(m["navy"]))
        ),
        metadata=metadata,
    )
