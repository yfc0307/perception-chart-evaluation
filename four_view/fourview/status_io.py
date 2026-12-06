"""Runner-only JSON persistence that tolerates Windows progress readers.

The numerical extraction adapter stays unchanged so valid cached outputs retain
their exact fingerprint. The runner records this helper's hash separately.
"""
from pathlib import Path
import time
import warnings

from music_chart.audio import atomic_json as _write_json


_STATUS_FILES = {"amt_progress.json", "amt_last_report.json", "amt_job.json"}
_RETRY_DELAYS = (0.05, 0.1, 0.2, 0.4, 0.8)


def atomic_json(path, value):
    """Retry sharing/access errors; only expendable telemetry may be skipped.

    A reader holding a Windows handle without delete sharing can briefly block
    atomic replacement. Never truncate the destination as a workaround. Model
    manifests and audits remain mandatory writes; other I/O errors still raise.
    """
    path = Path(path)
    for attempt in range(len(_RETRY_DELAYS) + 1):
        try:
            _write_json(path, value)
            return True
        except PermissionError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33):
                raise
            if attempt < len(_RETRY_DELAYS):
                time.sleep(_RETRY_DELAYS[attempt])
                continue
            if path.name not in _STATUS_FILES:
                raise
            warnings.warn(
                f"Status update skipped after Windows sharing-error retries: {path}. "
                "Extraction continues; the next update will retry.",
                RuntimeWarning,
            )
            return False
