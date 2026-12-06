import copy
import importlib.util
from pathlib import Path
import sys

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import run_quality_extensions as runner


def cached():
    item = dict(chart_id="c", recording_id="r", family_id="f", source="mug")
    rows = [{**item, "seed": s, "method": m, "score": .2} for s in runner.base.SEEDS for m in runner.PROTOCOL["methods"]]
    return item, {"rows": rows, "identity_errors": [0.] * 9}


def test_resume_requires_complete_unique_methods_and_seeds():
    item, saved = cached()
    runner.verify_scored_entry(saved, item, "generated")
    saved["rows"][-1] = saved["rows"][0].copy()
    with pytest.raises(ValueError, match="mismatched"):
        runner.verify_scored_entry(saved, item, "generated")


@pytest.mark.parametrize("values", [[], [-1.] * 9, [float("nan")] * 9, [.1] * 9])
def test_resume_cannot_hide_invalid_identity_controls(values):
    item, saved = cached()
    saved["identity_errors"] = values
    with pytest.raises(ValueError, match="identity controls"):
        runner.verify_scored_entry(saved, item, "generated")


def test_cached_identity_and_source_are_bound_to_manifest():
    item, saved = cached()
    saved["rows"][0]["source"] = "ranked"
    with pytest.raises(ValueError, match="source"):
        runner.verify_scored_entry(saved, item, "generated")
    saved["rows"][0]["source"] = "mug"
    saved["rows"][0]["recording_id"] = "different"
    with pytest.raises(ValueError, match="identity"):
        runner.verify_scored_entry(saved, item, "generated")


def test_source_hash_is_checked_even_for_resumed_results(tmp_path):
    array = tmp_path / "array.npz"
    array.write_bytes(b"original")
    item = {"array_path": str(array), "array_sha256": runner.base.sha256_file(array)}
    runner.verify_entry_inputs(item, "generated")
    array.write_bytes(b"modified")
    with pytest.raises(ValueError, match="input changed"):
        runner.verify_entry_inputs(item, "generated")
