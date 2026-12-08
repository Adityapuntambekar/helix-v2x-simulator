"""
Integration test for examples/run_full_pipeline.py.

Ensures the full sensor-fusion -> geofence -> real SRM wire encode ->
real MockRSU.receive_srm() chain runs end to end against the actual
helix_v2x.geofence / helix_v2x.rsu modules (no compat shims), and that
at least one preemption request is GRANTED -- guarding against the
lane/bearing geometry regression found during integration (intersections
placed off the vehicle's true path caused every request to be spuriously
DENIED_BEARING_MISMATCH even though geofence + RSU logic were both correct).
"""
import sys
import os
import importlib.util

import pytest

EXAMPLES_DIR = os.path.join(os.path.dirname(__file__), "..", "examples")
sys.path.insert(0, EXAMPLES_DIR)

spec = importlib.util.spec_from_file_location(
    "run_full_pipeline", os.path.join(EXAMPLES_DIR, "run_full_pipeline.py")
)
run_full_pipeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_full_pipeline)


def test_pipeline_produces_nonempty_log():
    df, events_df, ix_df, rsu = run_full_pipeline.run()
    assert len(df) > 0
    assert len(ix_df) == 2


def test_pipeline_triggers_at_least_one_geofence_event():
    df, events_df, ix_df, rsu = run_full_pipeline.run()
    assert len(events_df) > 0, "expected at least one APPROACH/PREEMPT/EXIT_CLEARED event"


def test_pipeline_grants_at_least_one_preemption():
    """Regression guard: a real vehicle driving down an actual inbound lane
    must be able to get GRANTED, not rejected purely due to intersection/lane
    geometry not matching the simulated route."""
    df, events_df, ix_df, rsu = run_full_pipeline.run()
    granted = [r for r in rsu.log if r.status.name == "GRANTED"]
    assert len(granted) > 0, "expected at least one GRANTED preemption/priority request"


def test_pipeline_uses_real_geofence_state_labels():
    df, events_df, ix_df, rsu = run_full_pipeline.run()
    valid_labels = {"IDLE", "APPROACH", "PREEMPT", "EXIT_CLEARED"}
    for ix_id in ix_df["intersection_id"]:
        col = f"geofence_state_ix{ix_id}"
        assert set(df[col].unique()).issubset(valid_labels)


def test_one_clean_pass_per_intersection():
    """Regression: geofence chatter used to send 7+ requests per
    intersection, several of them denied on the outbound leg."""
    df, events_df, ix_df, rsu = run_full_pipeline.run()
    for ix_id in ix_df["intersection_id"]:
        ev = events_df[events_df["intersection_id"] == ix_id]
        assert list(ev["state"]) == ["APPROACH", "PREEMPT", "EXIT_CLEARED"]
        assert ev["request_id"].nunique() == 1
    assert not events_df["result"].str.startswith("DENIED").any()
