"""Unit and end-to-end tests for muni_parser (no external sample images required)."""

from __future__ import annotations

import io
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from muni_parser import (
    STATION_NAMES,
    Board,
    BoardMetadata,
    StationTrain,
    Train,
    glyphs,
    parse,
    vision,
)
from muni_parser.parser import (
    _DetectedTrain,
    _group_trains,
    build_stations,
    duboce_portal_side,
)

PORTAL_SAMPLES = Path(__file__).resolve().parent.parent / "portal-samples"

BG = (128, 128, 128)
CYAN = (0, 255, 255)
ORANGE = (255, 165, 0)
BLACK = (10, 10, 10)
WHITE = (245, 245, 245)
NAVY = (10, 20, 160)


def _stamp_bitmap(canvas: np.ndarray, bm: np.ndarray, x0: int, y0: int, color):
    ys, xs = np.nonzero(bm)
    canvas[y0 + ys, x0 + xs] = color


def _draw_label(canvas, templates, code, x0, y0):
    x = x0
    for ch in code:
        bm = templates["station"][ch][0]
        _stamp_bitmap(canvas, bm, x, y0, BLACK)
        x += bm.shape[1] + 2


def _draw_ident(canvas, templates, ident, cx, y0):
    y = y0
    for ch in ident:
        bm = templates["ident"][ch][0]
        _stamp_bitmap(canvas, bm, cx - bm.shape[1] // 2, y, WHITE)
        y += bm.shape[0] + 2


def _draw_train(canvas, x0, y0, w=17, h=10, direction=-1):
    # 1px black border around an orange rectangle with a subtle 3px nose taper
    canvas[y0 - 1 : y0 + h + 1, x0 - 1 : x0 + w + 1] = BLACK
    canvas[y0 : y0 + h, x0 : x0 + w] = ORANGE
    if direction == -1:
        for i in range(3):
            trim = 3 - i
            canvas[y0 : y0 + trim, x0 + i] = BLACK
            canvas[y0 + h - trim : y0 + h, x0 + i] = BLACK
    elif direction == 1:
        for i in range(3):
            trim = 3 - i
            col = x0 + w - 1 - i
            canvas[y0 : y0 + trim, col] = BLACK
            canvas[y0 + h - trim : y0 + h, col] = BLACK


def _draw_arrow(canvas, x0, cy, direction=-1):
    # 7x7 hollow triangle on the cyan track
    for dx in range(6):
        span = dx if direction == -1 else (5 - dx)
        if span == 0:
            canvas[cy, x0 + dx] = BLACK
        else:
            canvas[cy - span : cy + span + 1, x0 + dx] = BLACK
            if 0 < dx < 5 and span > 1:
                canvas[cy - span + 1 : cy + span, x0 + dx] = CYAN


def _build_synthetic_board() -> Image.Image:
    """Render a minimal 1860x800 control board with trains in all 4 sections."""
    templates = glyphs.load_templates()
    canvas = np.full((800, 1860, 3), BG, dtype=np.uint8)

    # Cyan track rows: main (20..1434) and right (1509..1843)
    y_top, y_bot = 408, 469
    canvas[y_top - 3 : y_top + 4, 20:1435] = CYAN
    canvas[y_bot - 3 : y_bot + 4, 20:1435] = CYAN
    canvas[y_top - 3 : y_top + 4, 1509:1844] = CYAN
    canvas[y_bot - 3 : y_bot + 4, 1509:1844] = CYAN

    # Station labels (above and below) + navy platforms
    for code, x in [
        ("WE", 35),
        ("EM", 1150),
        ("FP", 1405),
        ("TT", 1506),
        ("CT", 1534),
        ("US", 1690),
        ("YB", 1775),
        ("BP", 1824),
    ]:
        _draw_label(canvas, templates, f"{code}L", x, y_top - 42)
        _draw_label(canvas, templates, f"{code}R", x, y_bot + 32)
        if code in ("WE", "EM", "CT", "US", "YB"):
            canvas[y_top + 12 : y_top + 19, x : x + 22] = NAVY
            canvas[y_bot - 19 : y_bot - 12, x : x + 22] = NAVY

    # Stacked Duboce portal tracks (upper exit & lower entrance, horiz + diag)
    canvas[y_top - 67 : y_top - 61, 523:572] = CYAN
    canvas[y_top - 43 : y_top - 37, 523:558] = CYAN
    for y in range(y_top - 64, y_top):
        x_u = round(0.573 * y + 371.4)
        canvas[y, x_u - 4 : x_u + 5] = CYAN
    for y in range(y_top - 40, y_bot):
        x_l = round(0.573 * y + 343.1)
        canvas[y, x_l - 4 : x_l + 5] = CYAN

    # Unbordered orange track segment (must be rejected as a non-train)
    canvas[430:458, 1085:1105] = ORANGE

    # Duboce portal trains: J exiting on upper track (westbound),
    # ** unidentified 2-car entering on lower track (eastbound)
    _draw_train(canvas, 540, y_top - 69, direction=-1)
    _draw_ident(canvas, templates, "J", 548, y_top - 102)

    _draw_train(canvas, 524, y_top - 45, w=13, h=10, direction=None)
    _draw_ident(canvas, templates, "**", 522, y_top - 104)

    # 1. Market westbound (top): NN at EM (with arrow), K at WE
    _draw_train(canvas, 1152, y_top - 5, direction=-1)
    _draw_ident(canvas, templates, "NN", 1160, y_top - 85)
    _draw_arrow(canvas, 1130, y_top, direction=-1)

    _draw_train(canvas, 37, y_top - 5, direction=-1)
    _draw_ident(canvas, templates, "K", 45, y_top - 75)

    # 2. Market eastbound (bottom): M at WE (with arrow), XX near EM
    _draw_train(canvas, 37, y_bot - 5, direction=1)
    _draw_ident(canvas, templates, "M", 45, y_bot + 65)
    _draw_arrow(canvas, 68, y_bot, direction=1)

    _draw_train(canvas, 1152, y_bot - 5, direction=1)
    _draw_ident(canvas, templates, "XX", 1160, y_bot + 65)

    # 3. Central northbound (top): TT at YB, TT at CT
    _draw_train(canvas, 1776, y_top - 5, direction=-1)
    _draw_ident(canvas, templates, "TT", 1784, y_top - 85)

    _draw_train(canvas, 1536, y_top - 5, direction=-1)
    _draw_ident(canvas, templates, "TT", 1544, y_top - 85)

    # 4. Central southbound (bottom): TT at US, TT exiting at BP
    _draw_train(canvas, 1692, y_bot - 5, direction=1)
    _draw_ident(canvas, templates, "TT", 1700, y_bot + 65)

    _draw_train(canvas, 1826, y_bot - 5, direction=1)
    _draw_ident(canvas, templates, "TT", 1834, y_bot + 65)

    return Image.fromarray(canvas)


def test_parse_synthetic_board_and_sources(tmp_path, monkeypatch):
    from muni_parser import parser as parser_mod

    monkeypatch.setattr(
        parser_mod,
        "read_metadata",
        lambda _img: BoardMetadata(date="12/19/26", time="07:00:00 pm"),
    )

    img = _build_synthetic_board()
    img_path = tmp_path / "snapshot.png"
    img.save(img_path)

    board = parse(img_path)
    assert isinstance(board, Board)
    assert board.metadata == BoardMetadata(date="12/19/26", time="07:00:00 pm")

    # Four track sections, each ordered in its direction of travel
    assert list(board.trains.keys()) == [
        "market-westbound",
        "market-eastbound",
        "central-northbound",
        "central-southbound",
    ]
    assert [t.ident for t in board.trains["market-westbound"]] == ["NN", "J", "K"]
    assert [t.ident for t in board.trains["market-eastbound"]] == ["M", "**", "XX"]
    assert [t.nearest_label for t in board.trains["central-northbound"]] == [
        "YBL",
        "CTL",
    ]
    assert [t.nearest_label for t in board.trains["central-southbound"]] == [
        "USR",
        "BPR",
    ]

    # Arrows, car counts, in_service flag, and progress ordering
    nn, j_portal, k = board.trains["market-westbound"]
    assert nn.length == 2
    assert nn.has_arrows is True
    assert j_portal.track == "duboce_portal"
    assert k.has_arrows is False
    assert (
        nn.progress_along_track < j_portal.progress_along_track < k.progress_along_track
    )

    m, unid_portal, xx = board.trains["market-eastbound"]
    assert m.has_arrows is True
    assert unid_portal.track == "duboce_portal"
    assert unid_portal.length == 2
    assert unid_portal.direction == 1
    assert xx.in_service is False
    assert (
        m.progress_along_track
        < unid_portal.progress_along_track
        < xx.progress_along_track
    )

    # Station groupings (duboce_portal renamed from n_portal, TT/CT separated)
    assert "n_portal" not in board.stations
    assert [(e.ident, e.status) for e in board.stations["duboce_portal"]] == [
        ("**", None),
        ("J", None),
    ]
    assert [e.ident for e in board.stations["CT"]] == ["TT"]
    assert board.stations["TT"] == []
    assert [e.ident for e in board.stations["US"]] == ["TT"]
    assert [e.ident for e in board.stations["YB"]] == ["TT"]
    assert [e.ident for e in board.stations["exiting"]] == ["TT"]
    assert all(isinstance(e, StationTrain) for v in board.stations.values() for e in v)
    assert all(isinstance(t, Train) for v in board.trains.values() for t in v)

    # Accepts open binary file, open text file, and BytesIO
    with img_path.open("rb") as f:
        assert parse(f) == board
    with img_path.open() as f:
        assert parse(f) == board
    assert parse(io.BytesIO(img_path.read_bytes())) == board

    # Cleanly converts to JSON-serializable primitives via dataclasses.asdict
    raw = asdict(board)
    assert json.loads(json.dumps(raw)) == raw


def test_group_trains_handles_middle_and_portal():
    def make(x, track, direction, portal_side=None):
        t = _DetectedTrain(x - 8, 403, x + 8, 413, None)
        t.ident = "N"
        t.track = track
        t.direction = direction
        t.portal_side = portal_side
        return t

    trains = [
        make(200, "top", -1),
        make(900, "top", -1),
        make(570, "duboce_portal", None, portal_side="upper"),
        make(582, "duboce_portal", None, portal_side="lower"),
        make(1250, "middle", -1),
        make(1200, "middle", 1),
        make(300, "bottom", 1),
        make(1545, "top", -1),
        make(1785, "top", -1),
        make(1700, "bottom", 1),
        make(1835, "bottom", 1),
    ]
    grouped = _group_trains(trains, gap_x=1471)
    assert [t.x_center for t in grouped["market-westbound"]] == [1250, 900, 570, 200]
    assert [t.x_center for t in grouped["market-eastbound"]] == [300, 582, 1200]
    assert [t.x_center for t in grouped["central-northbound"]] == [1785, 1545]
    assert [t.x_center for t in grouped["central-southbound"]] == [1700, 1835]


def test_duboce_portal_diagonal_classification():
    portal = vision.DubocePortal(
        x_lo=489,
        x_hi=648,
        y_mid_horiz=355.5,
        slope=0.573,
        b_lower=343.1,
        b_upper=371.4,
    )

    def make_box(cx, cy, w=16, h=10):
        return _DetectedTrain(
            round(cx - w / 2),
            round(cy - h / 2),
            round(cx + w / 2),
            round(cy + h / 2),
            None,
        )

    assert duboce_portal_side(make_box(548, 344), 407.5, 468.5, portal) == "upper"
    assert (
        duboce_portal_side(make_box(594, 389, 15, 17), 407.5, 468.5, portal) == "upper"
    )
    assert duboce_portal_side(make_box(537, 368), 407.5, 468.5, portal) == "lower"
    assert (
        duboce_portal_side(make_box(566, 389, 15, 17), 407.5, 468.5, portal) == "lower"
    )
    assert (
        duboce_portal_side(make_box(577, 408, 15, 17), 407.5, 468.5, portal) == "lower"
    )
    assert (
        duboce_portal_side(make_box(582, 417, 15, 17), 407.5, 468.5, portal) == "lower"
    )
    assert (
        duboce_portal_side(make_box(572, 407.5, 17, 10), 407.5, 468.5, portal) is None
    )
    assert (
        duboce_portal_side(make_box(1248, 438.5, 17, 10), 407.5, 468.5, portal) is None
    )


@pytest.mark.skipif(
    not PORTAL_SAMPLES.is_dir(),
    reason="local portal-samples fixtures not present",
)
@pytest.mark.parametrize(
    ("filename", "expected_ident", "expected_section", "expected_dir"),
    [
        ("j-entering-duboce-bottom-track.jpg", "J", "market-eastbound", 1),
        ("j-exiting-duboce-top-track.jpg", "J", "market-westbound", -1),
        ("n-entering-bottom-track.jpg", "NN", "market-eastbound", 1),
        ("n-entering-bottom-track-2.jpg", "NN", "market-eastbound", 1),
        ("n-exiting-duboce-top-track.jpg", "NN", "market-westbound", -1),
        ("unidentified-entering-bottom-track.jpg", "**", "market-eastbound", 1),
    ],
)
def test_portal_samples(filename, expected_ident, expected_section, expected_dir):
    board = parse(PORTAL_SAMPLES / filename)
    portal_station = board.stations["duboce_portal"]
    assert len(portal_station) == 1
    assert portal_station[0].ident == expected_ident
    assert portal_station[0].track == "duboce_portal"
    assert portal_station[0].status is None

    other_section = (
        "market-westbound"
        if expected_section == "market-eastbound"
        else "market-eastbound"
    )
    in_expected = [
        t for t in board.trains[expected_section] if t.track == "duboce_portal"
    ]
    in_other = [t for t in board.trains[other_section] if t.track == "duboce_portal"]
    assert len(in_expected) == 1
    assert in_other == []
    assert in_expected[0].ident == expected_ident
    assert in_expected[0].length == len(expected_ident)
    assert in_expected[0].direction == expected_dir


def test_central_subway_yb_vs_portal_zones():
    labels = {
        "above": [("USL", 1701), ("YBL", 1784), ("BPL", 1833)],
        "below": [("USR", 1702), ("YBR", 1786), ("BPR", 1835)],
    }

    def make(x, track, nearest, nearest_cx):
        t = _DetectedTrain(
            x - 8,
            404 if track == "top" else 464,
            x + 8,
            414 if track == "top" else 474,
            None,
        )
        t.ident = "TT"
        t.track = track
        t.direction = -1 if track == "top" else 1
        t.nearest_label = nearest
        t.nearest_label_cx = nearest_cx
        return t

    approaching_yb = make(1750, "bottom", "YBR", 1786)
    exiting_bp = make(1835, "bottom", "BPR", 1835)
    entering_bp = make(1833, "top", "BPL", 1833)
    st = build_stations([approaching_yb, exiting_bp, entering_bp], labels, [])
    assert [(e.x_center, e.status) for e in st["YB"]] == [(1750, "approaching")]
    assert [e.x_center for e in st["exiting"]] == [1835]
    assert [e.x_center for e in st["entering"]] == [1833]


def test_section_spans_dynamic():
    cyan = np.zeros((800, 1860), dtype=bool)
    cyan[405:412, 17:1435] = True
    cyan[466:473, 17:1435] = True
    cyan[405:412, 1509:1844] = True
    cyan[466:473, 1509:1844] = True
    y_top, y_bot = vision.track_rows(cyan)
    spans, gap_x = vision.section_spans(cyan, y_top, y_bot)
    assert spans == {"main": (0, 1441), "right": (1504, 1848)}
    assert gap_x == 1471


def test_station_names():
    for code in (
        "WE",
        "FH",
        "CA",
        "CH",
        "VN",
        "CC",
        "PO",
        "MO",
        "EM",
        "MN",
        "FP",
        "TT",
        "CT",
        "US",
        "YB",
        "BP",
        "BF",
    ):
        assert code in STATION_NAMES
        assert isinstance(STATION_NAMES[code], str)
        assert STATION_NAMES[code]
    assert STATION_NAMES["EM"] == "Embarcadero"
    assert STATION_NAMES["CT"] == "Chinatown"
    assert STATION_NAMES["BP"] == "4th/Bryant Tunnel Portal"
    assert STATION_NAMES["BF"] == "4th/Bryant Tunnel Portal"
