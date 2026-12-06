"""Canonical lane/time images derived solely from existing chart-bar arrays.

Earlier time is at the top. Rasterization is deliberately a lossy second view;
the original event representation is retained and collision counts are audited.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class RenderConfig:
    height: int = 256
    width: int = 64

    def __post_init__(self):
        if self.height < 8 or self.width < 16 or self.width % 4:
            raise ValueError("Rendering requires height>=8 and width>=16 divisible by four")


RENDER_SCHEMA = 1


def renderer_fingerprint(config: RenderConfig) -> dict:
    return {
        "schema": RENDER_SCHEMA, **asdict(config), "channels": 3,
        "time_axis": "top_to_bottom_normalized_actual_bar_duration",
        "source": "event_masks,event_features.phase,bar_offsets,bar_hold",
        "palette": "tap_cyan_start_green_end_magenta_hold_darkgreen",
        "carry_markers": "yellow_top_and_or_bottom_lane_edges",
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def chart_content_fingerprint(chart: dict) -> str:
    digest = hashlib.sha256()
    for key in ("event_masks", "event_features", "bar_offsets", "bar_features", "bar_hold"):
        value = np.ascontiguousarray(chart[key])
        digest.update(key.encode())
        digest.update(str(value.dtype).encode())
        digest.update(json.dumps(value.shape).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def render_chart(chart: dict, config: RenderConfig | dict | None = None) -> tuple[np.ndarray, dict]:
    """Return uint8 [bars,3,height,width] images and mechanical collision audit.

    Carry-in/out are separate boundary markers, so continuation is distinguishable
    from a hold newly started at a boundary. Release-before-start processing
    preserves an end and a restart at the same original timestamp.
    """
    config = config if isinstance(config, RenderConfig) else RenderConfig(**(config or {}))
    masks = np.asarray(chart["event_masks"])
    features = np.asarray(chart["event_features"])
    offsets = np.asarray(chart["bar_offsets"])
    holds = np.asarray(chart["bar_hold"])
    if masks.ndim != 2 or masks.shape[1] != 3 or features.shape[0] != len(masks):
        raise ValueError("Invalid chart event arrays")
    if features.ndim != 2 or features.shape[1] < 1 or not np.isfinite(features).all():
        raise ValueError("Invalid chart event features")
    if np.any(masks < 0) or np.any(masks > 15) or np.any(holds < 0) or np.any(holds > 15):
        raise ValueError("Lane masks must be in [0,15]")
    bars = len(holds)
    if holds.shape != (bars, 2) or bars < 1 or offsets.shape != (bars + 1,):
        raise ValueError("Invalid bar/hold arrays")
    if offsets[0] != 0 or offsets[-1] != len(masks) or np.any(np.diff(offsets) < 0):
        raise ValueError("Bar offsets must cover every event")
    images = np.zeros((bars, 3, config.height, config.width), dtype=np.uint8)
    lane_width = config.width // 4
    palette = ((0, 220, 255), (50, 255, 50), (255, 64, 180))
    all_actions = 0
    action_collisions = 0
    onset_collisions = 0

    def paint(image, y0, y1, x0, x1, color):
        if y1 > y0:
            block = image[:, y0:y1, x0:x1]
            np.maximum(block, np.asarray(color, dtype=np.uint8)[:, None, None], out=block)

    for bar in range(bars):
        image = images[bar]
        start, end = int(offsets[bar]), int(offsets[bar + 1])
        phase = features[start:end, 0].astype(np.float64)
        if np.any(phase < 0) or np.any(phase > 1.000001) or np.any(np.diff(phase) < 0):
            raise ValueError("Bar phases must be chronological and in [0,1]")
        # Float32 chart phases can round an event immediately before a boundary
        # to exactly one; it remains in its original bar and maps to its last row.
        rows = np.minimum((phase * config.height).astype(np.int64), config.height - 1)
        seen_actions, seen_onsets = set(), set()
        for lane in range(4):
            bit = 1 << lane
            margin = min(2, max(1, (lane_width - 1) // 2))
            x0, x1 = lane * lane_width + margin, (lane + 1) * lane_width - margin
            center = lane * lane_width + lane_width // 2
            active = 0 if int(holds[bar, 0]) & bit else None
            for local, y in enumerate(rows):
                event = masks[start + local]
                if int(event[2]) & bit:
                    if active is None:
                        raise ValueError("Hold release without active hold in rendered bar")
                    paint(image, active, int(y) + 1, center - 1, center + 2, (0, 100, 0))
                    active = None
                if int(event[1]) & bit:
                    if active is not None:
                        raise ValueError("Overlapping hold starts in rendered bar")
                    active = int(y)
            expected = bool(int(holds[bar, 1]) & bit)
            if (active is not None) != expected:
                raise ValueError("Carry-out disagrees with rendered hold state")
            if active is not None:
                paint(image, active, config.height, center - 1, center + 2, (0, 100, 0))
            # Carry markers occupy lane edges, away from note glyphs.
            if int(holds[bar, 0]) & bit:
                paint(image, 0, 2, lane * lane_width, lane * lane_width + 2, (255, 255, 0))
            if int(holds[bar, 1]) & bit:
                paint(image, config.height - 2, config.height, lane * lane_width, lane * lane_width + 2, (255, 255, 0))
            for local, y in enumerate(rows):
                event = masks[start + local]
                for field in range(3):
                    if not int(event[field]) & bit:
                        continue
                    all_actions += 1
                    address = (lane, int(y), field)
                    if address in seen_actions:
                        action_collisions += 1
                    seen_actions.add(address)
                    if field in (0, 1):
                        address_onset = (lane, int(y))
                        if address_onset in seen_onsets:
                            onset_collisions += 1
                        seen_onsets.add(address_onset)
                    # One row per note head keeps the audited pixel collision
                    # definition exact (no extra overlap from glyph thickness).
                    paint(image, int(y), int(y) + 1, x0, x1, palette[field])
    audit = {
        "bars": bars, "event_rows": int(len(masks)), "lane_actions": all_actions,
        "same_action_pixel_collisions": action_collisions,
        "onset_pixel_collisions": onset_collisions,
        "height": config.height, "width": config.width,
    }
    return images, audit
