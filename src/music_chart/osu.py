"""Native 4K .osu parsing and continuous-time hierarchical chart features.

Timing fragments follow uninherited points, including metronome resets. A reset
inside a nominal bar ends a partial fragment. Omitted display barlines are kept
as metadata; they do not remove timing points. No notes are snapped or merged.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np


@dataclass(frozen=True)
class TimingPoint:
    time_ms: float
    beat_length_ms: float
    meter: int = 4
    omit_first_barline: bool = False


@dataclass(frozen=True)
class Note:
    start_ms: float
    end_ms: float
    lane: int
    kind: int  # 0 tap (end=-1), 1 hold


@dataclass
class Chart:
    path: Path
    audio_filename: str
    metadata: dict
    notes: list[Note]
    timing_points: list[TimingPoint]
    format_version: int
    inherited_count: int = 0

    @property
    def last_event_ms(self) -> float:
        return max(n.end_ms if n.kind else n.start_ms for n in self.notes)


@dataclass(frozen=True)
class Bar:
    start_ms: float
    end_ms: float
    beat_length_ms: float
    meter: int
    partial: bool
    omit_first_barline: bool


def _number(text: str, label: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"nonfinite {label}")
    return value


def parse_osu(path: str | Path) -> Chart:
    """Parse native four-key maps, rejecting ambiguous or unrepresentable events."""
    path = Path(path).resolve()
    text = path.read_text(encoding="utf-8-sig")
    match = re.search(r"^osu file format v(\d+)", text, re.MULTILINE)
    if not match:
        raise ValueError("missing osu format version")
    version = int(match.group(1))
    # Early formats need client-level offsets; native mania was introduced later.
    if version < 5:
        raise ValueError("unsupported pre-v5 timing convention")
    sections: dict[str, dict[str, str]] = {}
    timing_rows: list[tuple[int, str]] = []
    object_rows: list[tuple[int, str]] = []
    section = ""
    for line_no, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("//"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1]
            continue
        if section == "TimingPoints":
            timing_rows.append((line_no, line))
        elif section == "HitObjects":
            object_rows.append((line_no, line))
        elif ":" in line:
            key, value = line.split(":", 1)
            sections.setdefault(section, {})[key.strip()] = value.strip()
    general = sections.get("General", {})
    difficulty = sections.get("Difficulty", {})
    if int(general.get("Mode", "0")) != 3:
        raise ValueError("not native osu!mania (Mode=3 required)")
    if float(difficulty.get("CircleSize", "0")) != 4:
        raise ValueError("not exactly four keys (CircleSize=4 required)")
    audio_filename = general.get("AudioFilename", "").strip('"')
    if not audio_filename:
        raise ValueError("missing AudioFilename")
    timing: list[TimingPoint] = []
    inherited_count = 0
    for line_no, row in timing_rows:
        try:
            fields = [s.strip() for s in row.split(",")]
            time = _number(fields[0], "timing offset")
            inherited = len(fields) > 6 and fields[6] == "0"
            if inherited:
                inherited_count += 1
                continue
            beat_length = _number(fields[1], "beat length")
            meter = int(fields[2]) if len(fields) > 2 and fields[2] else 4
            if meter == 0:  # official legacy default
                meter = 4
            if beat_length <= 0 or meter < 1:
                raise ValueError("nonpositive beat length or meter")
            effects = int(fields[7]) if len(fields) > 7 else 0
            timing.append(TimingPoint(time, beat_length, meter, bool(effects & 8)))
        except (ValueError, IndexError) as exc:
            raise ValueError(f"timing line {line_no}: {exc}") from exc
    if not timing:
        raise ValueError("no usable uninherited timing point")
    timing.sort(key=lambda t: t.time_ms)
    if any(a.time_ms == b.time_ms for a, b in zip(timing, timing[1:])):
        raise ValueError("multiple uninherited points at one time; ambiguous reset")
    notes: list[Note] = []
    for line_no, row in object_rows:
        try:
            fields = row.split(",")
            x = _number(fields[0], "x")
            start = _number(fields[2], "note time")
            flags = int(fields[3])
            base_type = flags & (1 | 2 | 8 | 128)
            lane = min(3, max(0, math.floor(x * 4 / 512)))
            if base_type == 1:
                note = Note(start, -1.0, lane, 0)
            elif base_type == 128:
                end = _number(fields[5].split(":", 1)[0], "hold end")
                if end <= start:
                    raise ValueError("hold must have positive duration")
                note = Note(start, end, lane, 1)
            else:
                raise ValueError(f"unsupported/ambiguous object bitflags {flags}")
            notes.append(note)
        except (ValueError, IndexError) as exc:
            raise ValueError(f"object line {line_no}: {exc}") from exc
    notes.sort(key=lambda n: n.start_ms)  # stable, preserves simultaneous source order
    if not notes:
        raise ValueError("chart has no notes")
    lane_end = [-math.inf] * 4
    lane_start = [-math.inf] * 4
    for note in notes:
        if note.start_ms == lane_start[note.lane]:
            raise ValueError(f"multiple onsets in lane {note.lane} at {note.start_ms}")
        if note.start_ms < lane_end[note.lane]:
            raise ValueError(f"overlapping objects in lane {note.lane} at {note.start_ms}")
        lane_start[note.lane] = note.start_ms
        lane_end[note.lane] = note.end_ms if note.kind else note.start_ms
    source_meta = sections.get("Metadata", {})
    metadata = {
        "artist": source_meta.get("Artist", ""),
        "title": source_meta.get("Title", ""),
        "artist_unicode": source_meta.get("ArtistUnicode", ""),
        "title_unicode": source_meta.get("TitleUnicode", ""),
        "mapper": source_meta.get("Creator", ""),
        "difficulty_name": source_meta.get("Version", ""),
        "beatmap_id": int(source_meta.get("BeatmapID", "-1")),
        "beatmapset_id": int(source_meta.get("BeatmapSetID", "-1")),
    }
    return Chart(path, audio_filename, metadata, notes, timing, version, inherited_count)


def note_content_hash(notes: list[Note]) -> str:
    """Canonical gameplay hash; chart text, labels, and SV are deliberately absent."""
    rows = sorted((n.start_ms, n.end_ms, n.lane, n.kind) for n in notes)
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def make_bars(timing: list[TimingPoint], first_ms: float, last_ms: float) -> list[Bar]:
    """Cover both endpoints with complete bars or reset-bounded fragments.

    The first ranked timing section is extrapolated backward if necessary. The
    last event (including a hold release) belongs to the bar starting at that
    boundary, so no endpoint is dropped. Ends are not clipped to audio duration.
    """
    if not timing or first_ms > last_ms:
        raise ValueError("invalid timing/coverage")
    bars: list[Bar] = []
    for j, point in enumerate(timing):
        stop = timing[j + 1].time_ms if j + 1 < len(timing) else math.inf
        length = point.beat_length_ms * point.meter
        if stop <= first_ms:
            continue
        k = math.floor((first_ms - point.time_ms) / length) if j == 0 else max(0, math.floor((first_ms - point.time_ms) / length))
        while True:
            start = point.time_ms + k * length
            if start >= stop or start > last_ms:
                break
            end = min(point.time_ms + (k + 1) * length, stop)
            if end > first_ms:
                if end <= start:
                    raise ValueError("non-increasing bar boundaries")
                bars.append(Bar(start, end, point.beat_length_ms, point.meter,
                                not math.isclose(end - start, length, abs_tol=1e-7, rel_tol=1e-12),
                                point.omit_first_barline and k == 0))
                if len(bars) > 100000:
                    raise ValueError("over 100000 bars; implausible timing")
            k += 1
        if stop > last_ms:
            break
    if not bars or bars[0].start_ms > first_ms or bars[-1].end_ms <= last_ms:
        raise ValueError("timing grid failed to cover all events")
    return bars


def beat_coordinates(times: np.ndarray, timing: list[TimingPoint]) -> np.ndarray:
    starts = np.array([t.time_ms for t in timing], dtype=np.float64)
    lengths = np.array([t.beat_length_ms for t in timing], dtype=np.float64)
    base = np.concatenate(([0.0], np.cumsum(np.diff(starts) / lengths[:-1])))
    indices = np.maximum(0, np.searchsorted(starts, times, side="right") - 1)
    return base[indices] + (times - starts[indices]) / lengths[indices]


def encode_chart(chart: Chart, shared_bars: list[Bar], timing: list[TimingPoint]) -> dict[str, np.ndarray]:
    rows: dict[float, list[int]] = {}
    for note in chart.notes:
        masks = rows.setdefault(note.start_ms, [0, 0, 0])
        masks[note.kind] |= 1 << note.lane
        if note.kind:
            rows.setdefault(note.end_ms, [0, 0, 0])[2] |= 1 << note.lane
    times = np.array(sorted(rows), dtype=np.float64)
    masks = np.array([rows[t] for t in times], dtype=np.int64)
    full_starts = np.array([b.start_ms for b in shared_bars], dtype=np.float64)
    first_bar = int(np.searchsorted(full_starts, times[0], side="right") - 1)
    last_bar = int(np.searchsorted(full_starts, times[-1], side="right") - 1)
    if first_bar < 0 or times[-1] >= shared_bars[last_bar].end_ms:
        raise ValueError("events outside shared ranked timing grid")
    bars = shared_bars[first_bar:last_bar + 1]
    bounds = np.array([(b.start_ms, b.end_ms) for b in bars], dtype=np.float64)
    boundaries = np.concatenate((bounds[:, 0], bounds[-1:, 1]))
    offsets = np.searchsorted(times, boundaries, side="left").astype(np.int64)
    bar_indices = np.searchsorted(bounds[:, 0], times, side="right") - 1
    lengths = np.array([b.beat_length_ms for b in bars])
    durations = bounds[:, 1] - bounds[:, 0]
    local_ms = times - bounds[bar_indices, 0]
    deltas = np.diff(times, prepend=times[0])
    beat_times = beat_coordinates(times, timing)
    delta_beats = np.diff(beat_times, prepend=beat_times[0])
    features = np.column_stack((local_ms / durations[bar_indices],
                                local_ms / lengths[bar_indices], local_ms / 1000,
                                deltas / 1000, delta_beats, np.log1p(deltas))).astype(np.float32)
    extent = bounds[-1, 1] - bounds[0, 0]
    bar_features = np.array([
        [b.meter / 4, math.log(b.beat_length_ms / 500), (b.end_ms - b.start_ms) / 1000,
         (b.end_ms - b.start_ms) / b.beat_length_ms / 4, float(b.partial),
         float(b.omit_first_barline), (b.start_ms - bounds[0, 0]) / extent,
         (b.start_ms - bounds[0, 0]) / 60000] for b in bars], dtype=np.float32)
    holds = [n for n in chart.notes if n.kind]
    held = np.zeros(len(boundaries), dtype=np.int64)
    for note in holds:
        held[(note.start_ms < boundaries) & (boundaries <= note.end_ms)] |= 1 << note.lane
    bar_hold = np.column_stack((held[:-1], held[1:]))
    raw_notes = np.array([[n.start_ms, n.end_ms, n.lane, n.kind] for n in chart.notes], dtype=np.float64)
    result = {
        "event_masks": masks, "event_features": features, "event_time_ms": times,
        "bar_offsets": offsets, "bar_features": bar_features,
        "bar_hold": bar_hold, "notes": raw_notes, "bar_bounds_ms": bounds,
        "timing_points": np.array([[t.time_ms, t.beat_length_ms, t.meter, int(t.omit_first_barline)] for t in timing], dtype=np.float64),
    }
    if not all(np.isfinite(a).all() for a in result.values()):
        raise ValueError("nonfinite encoded feature")
    if offsets[0] != 0 or offsets[-1] != len(times):
        raise ValueError("event coverage invariant failed")
    return result
