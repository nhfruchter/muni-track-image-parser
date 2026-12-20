# muni-parser

This is a Python module that serves as a computer vision parser for the SFMTA's Muni Metro subway [track snapshot](#notes).

Images are parsed using color segmentation and bitmap template matching (no ML). You can parse an image to extract lots of salient features, including:

* live train positions, including their route and car counts,
* direction of travel,
* movement authority arrows
* station groupings
* the image's timestamp 

## Purpose {#notes}

Muni is San Francisco's public transit agency. It runs trains, including two main subway segments (the Market St and Central subways). 

All major transit and mapping apps provide Muni train times , but the agency helpfully provides screenshots from the subway's control system which manages and drives the trains in the subway. These screenshots provide more accurate info than the general public data feed. For example, you can see why all the trains are stuck 1 minute away (train traffic jam?), or you can see unscheduled S Shuttle trains. Neither of these show up on the standard data feed.

### Getting data

Live board snapshots are provided by SFMTA at [sfmunicentral.com](http://sfmunicentral.com/), and are ©SFMTA. As stated on that website, these snapshots were initially created for internal agency use and are being provided to the public on an as-is basis. This is a very nice thing for them to do, so please be kind to their website. 

If you want to build an application with public transit data from SFMTA/Muni, I recommend doing so with [511 Open Data](https://511.org/open-data). They provide both GTFS and GTFS-Realtime data.

## License and Acknowledgments

This module is made available under the MIT License. 

This project is unaffiliated with SFMTA and is not endorsed by SFMTA or the City and County of San Francisco. The repository does not include or redistribute any data from SFMTA, including copies of any images.

## Requirements

- Python 3.9+
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) 

## Installation

Install with `pip install`, or just directly import the module after cloning the repository.

## Usage

First, [obtain a snapshot image](#notes) from the site. Then:

```python
from dataclasses import asdict
import json

from muni_parser import STATION_NAMES, parse

with open("snapshot.jpg", "rb") as f:
    board = parse(f)

print(board.metadata)
# BoardMetadata(date='12/19/26', time='06:37:30 pm')

for train in board.trains["market-westbound"]:
    station = STATION_NAMES.get((train.nearest_label or "")[:2], train.nearest_label)
    print(f"{train.ident} ({train.length}-car) on {train.track} near {station}")

# Convert to plain dicts for JSON, YAML, etc.
payload = json.dumps(asdict(board), indent=2)
```

`parse()` accepts an open file object, a `pathlib.Path`, or a filesystem path string.

## API

### `parse(source) -> Board`

Returns a frozen `Board` dataclass:

- `board.trains: dict[str, list[Train]]` — trains grouped by track section (each ordered in its direction of travel):
  - `"market-westbound"`: Market St subway top track (Embarcadero → West Portal), including the upper Duboce portal exit track
  - `"market-eastbound"`: Market St subway bottom track (West Portal → Embarcadero), including the lower Duboce portal entrance track
  - `"central-northbound"`: Central Subway top track (4th/Bryant → Chinatown)
  - `"central-southbound"`: Central Subway bottom track (Chinatown → 4th/Bryant)
- `board.stations: dict[str, list[StationTrain]]` — trains grouped by 2-letter station code (`"WE"`, `"FH"`, ..., `"BP"`) plus four location-based zones:
  - `"duboce_portal"`: Duboce portal tracks (upper exit and lower entrance, horizontal and diagonal)
  - `"storage"`: middle/storage tracks 
  - `"entering"`: trains entering service from storage or portals
  - `"exiting"`: trains exiting the subway past the final station
- `board.metadata: BoardMetadata` — `date` and `time` strings read from the bottom-right corner of the board.

Each `Train` has:

| Field | Type | Description |
| --- | --- | --- |
| `ident` | `str` | Route/car identifier read from the board (e.g. `"NN"`, `"J"`, `"XX"`, `"**"`) |
| `length` | `int` | Number of cars (`len(ident)`) |
| `in_service` | `bool` | `False` for out-of-service (`X` / `XX`) trains |
| `track` | `str \| None` | `"top"`, `"bottom"`, `"middle"`, or `"duboce_portal"` |
| `direction` | `int \| None` | `-1` (leftward), `1` (rightward), or `None` (diagonal / unknown) |
| `x_center` | `int` | Horizontal center in image pixels |
| `progress_along_track` | `float` | Direction-relative position along the section (`0.0` to `1.0`) |
| `has_arrows` | `bool` | Whether movement-authority triangles are drawn ahead of the train |
| `nearest_label` | `str \| None` | Nearest board track label (e.g. `"EML"`, `"POR"`, `"BPR"`) |

Each `StationTrain` has `ident`, `track`, `x_center`, and `status` (`"at"`, `"approaching"`, `"departing"`, or `None` for the four special zones).

### `STATION_NAMES: dict[str, str]`

Maps the 2-letter station codes (keys of `board.stations` and `train.nearest_label[:2]`) to human-readable names (e.g. `"EM": "Embarcadero"`, `"CT": "Chinatown"`, `"BP": "4th/Bryant Tunnel Portal"`).

## How it works

The snapshot has a fixed palette and bitmap font. From what the agency says publicly, these are direct (or close to it) screengrabs from an industrial control system, so we can expect predictable features and text bitmaps. At a high level, parsing works like this:

1. Cyan track masks locate the two main horizontal track bands, which are used to measure the image zones to read.
2. Orange connected components with a dark 1px border identify trains while ignoring recolored orange/red track segments.
3. White stacked glyphs and dark station codes are segmented and matched using a [similarity measure](https://en.wikipedia.org/wiki/Jaccard_index) against bitmap templates stored in `muni_parser/templates.json`.
4. Movement authority triangles are detected from dark areas along the track band ahead of each train's nose.
5. The board timestamp in the bottom-right corner is read via Tesseract (`--psm 7`).
