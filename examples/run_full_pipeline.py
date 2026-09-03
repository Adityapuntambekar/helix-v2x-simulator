"""
helix_v2x.examples.run_full_pipeline

End-to-end HELIX pipeline runner:

  noisy IMU+GPS --> KalmanFusion --> GeofenceEngine.update(lat, lon, heading)
    --> on ENTER_APPROACH/ENTER_PREEMPT, build a real J2735 SignalRequestMessage,
        serialize it to bytes, and hand those bytes to MockRSU.receive_srm()
        exactly as if they'd arrived over ESP-NOW/radio
    --> on EXIT_CLEARED, build+send a PREEMPTION_CANCELLATION SRM

Uses the REAL helix_v2x.geofence.geofence and helix_v2x.rsu.mock_rsu modules
directly -- no fallback/compat shims. This keeps the demo honest: if those
modules' interfaces change, this script (and its tests) will fail loudly
instead of silently running against a fake stand-in.

Produces helix_pipeline_log.csv / helix_events_log.csv / helix_intersections.csv
consumed by the Streamlit dashboard (app.py).

Run from the project root:
    python examples/run_full_pipeline.py
"""

import sys
import os
import math

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd

from helix_v2x.estimation.simulate_route import generate_route
from helix_v2x.geofence.geofence import GeofenceEngine, Intersection, GeofenceEvent, GeofenceState
from helix_v2x.rsu.mock_rsu import MockRSU
from helix_v2x.messages.bsm import BasicSafetyMessage
from helix_v2x.messages.srm import (
    SignalRequestMessage, SignalRequest, RequestorDescription, RequestorType,
    RequestorPositionVector, PriorityRequestType, BasicVehicleRole,
)
from helix_v2x.messages.special_vehicle_extensions import (
    SpecialVehicleExtensions, SirenUse, LightbarInUse, ResponseType, ResponderGroupAffected,
)

ORIGIN_LAT, ORIGIN_LON = 18.5204, 73.8567
VEHICLE_ID = 0xA5B6C7D8

# GeofenceState is an internal enum on the engine; the CSV/dashboard use these
# plain string labels instead so app.py doesn't need to import geofence internals.
STATE_LABELS = {
    GeofenceState.OUTSIDE: "IDLE",
    GeofenceState.APPROACHING: "APPROACH",
    GeofenceState.PREEMPTING: "PREEMPT",
    GeofenceState.CLEARED: "EXIT_CLEARED",
}


def latlon_offset(lat0, lon0, dx, dy):
    R = 6371000.0
    lat0_rad = math.radians(lat0)
    lat = lat0 + math.degrees(dy / R)
    lon = lon0 + math.degrees(dx / (R * math.cos(lat0_rad)))
    return lat, lon


def build_intersections() -> list[Intersection]:
    """Placed directly ON the synthetic route's actual ground track (see
    generate_route: heading ~0 deg northbound until t~35s, then a turn to a
    steady ~45 deg leg) so the vehicle genuinely drives down a real inbound
    lane at each one, instead of only clipping the geofence radius
    diagonally. Each lane_bearing_map range is centered on the bearing the
    vehicle actually has to the intersection while truly approaching on that
    lane, which is what let a first draft (intersections placed off to the
    side of the path) produce spurious DENIED_BEARING_MISMATCH results even
    though the geofence engine itself was working correctly -- the geometry
    just didn't correspond to a real approach.
    """
    # ix1 sits ahead on the northbound leg (~t=27s along the route, before the turn)
    ix1_lat, ix1_lon = latlon_offset(ORIGIN_LAT, ORIGIN_LON, dx=0, dy=400)
    # ix2 sits further along the post-turn ~45 deg leg
    ix2_lat, ix2_lon = latlon_offset(ORIGIN_LAT, ORIGIN_LON, dx=550, dy=950)

    ix1 = Intersection(
        intersection_id=1, name="FC Road x JM Road",
        latitude=ix1_lat, longitude=ix1_lon,
        # vehicle approaches from the south (bearing-to-ix ~0 deg) on lane 1
        lane_bearing_map={(330.0, 360.0): 1, (0.0, 30.0): 1, (30.0, 120.0): 2,
                           (120.0, 210.0): 3, (210.0, 330.0): 4},
    )
    ix2 = Intersection(
        intersection_id=2, name="Karve Road x Erandwane Bridge",
        latitude=ix2_lat, longitude=ix2_lon,
        # vehicle approaches from the southwest (bearing-to-ix ~45 deg) on lane 1
        lane_bearing_map={(0.0, 90.0): 1, (90.0, 180.0): 2, (180.0, 270.0): 3, (270.0, 360.0): 4},
    )
    return [ix1, ix2]


def _outward_bearings_from_lane_map(ix: Intersection) -> dict:
    """Derive each lane's outward bearing centerline (deg, pointing away from
    the intersection) directly from the SAME lane_bearing_map the geofence
    engine uses, instead of hand-typing a second table that can silently
    drift out of sync with it (that mismatch was the root cause of spurious
    DENIED_BEARING_MISMATCH results during integration testing).

    lane_bearing_map keys are (low, high) ranges of "bearing FROM vehicle TO
    intersection" -> lane_id. A vehicle correctly approaching on that lane
    has bearing-to-intersection roughly in the middle of that range, so the
    lane's outward centerline (pointing back the way the vehicle came from)
    is that midpoint + 180 deg.
    """
    outward: dict = {}
    for (low, high), lane_id in ix.lane_bearing_map.items():
        mid = (low + high) / 2.0
        outward.setdefault(lane_id, []).append((mid + 180.0) % 360.0)
    # average duplicate ranges mapping to the same lane (e.g. wrap-around split)
    return {lane_id: sum(vals) / len(vals) for lane_id, vals in outward.items()}


def build_rsu(intersections: list[Intersection]) -> MockRSU:
    """One shared MockRSU covering all intersections -- mirrors a real
    deployment where a single Priority Request Server / TMC backend
    typically serves multiple signalized intersections."""
    rsu = MockRSU()
    for ix in intersections:
        rsu.register_intersection(
            ix.intersection_id, ix.latitude, ix.longitude,
            lane_bearings=_outward_bearings_from_lane_map(ix),
        )
    return rsu


def make_srm(intersection_id: int, request_id: int, lane_id: int,
             request_type: PriorityRequestType, second: int,
             lat: float, lon: float, heading_deg: float, speed_mps: float) -> SignalRequestMessage:
    return SignalRequestMessage(
        sequence_number=request_id % 256,
        second=second,
        expected_duration_s=25,
        request=SignalRequest(
            intersection_id=intersection_id, request_id=request_id,
            request_type=request_type, in_bound_lane_id=lane_id,
        ),
        requestor=RequestorDescription(
            vehicle_id=VEHICLE_ID,
            requestor_type=RequestorType(role=BasicVehicleRole.EMERGENCY, request_importance_level=7),
            position=RequestorPositionVector(latitude=lat, longitude=lon, heading_deg=heading_deg, speed_mps=speed_mps),
        ),
    )


def make_bsm(msg_cnt: int, second: int, lat: float, lon: float, heading_deg: float, speed_mps: float) -> BasicSafetyMessage:
    return BasicSafetyMessage(
        msg_cnt=msg_cnt % 128, temp_id=VEHICLE_ID, sec_mark=second % 65536,
        latitude=lat, longitude=lon, elevation=560.0,
        speed_mps=speed_mps, heading_deg=heading_deg,
        special_vehicle_ext=SpecialVehicleExtensions(
            siren_use=SirenUse.IN_USE, lightbar_use=LightbarInUse.IN_USE,
            response_type=ResponseType.EMERGENCY, responder_type=ResponderGroupAffected.EMS,
        ),
    )


def run():
    df = generate_route(origin_lat=ORIGIN_LAT, origin_lon=ORIGIN_LON, duration_s=90.0)

    intersections = build_intersections()
    engine = GeofenceEngine(intersections)
    rsu = build_rsu(intersections)

    for ix in intersections:
        df[f"geofence_state_ix{ix.intersection_id}"] = STATE_LABELS[GeofenceState.OUTSIDE]

    events_log = []
    for i, row in df.iterrows():
        second = int(row.t * 1000) % 65536
        bsm = make_bsm(i, second, row.fused_lat, row.fused_lon, row.fused_heading_deg, row.fused_speed_mps)
        bsm_wire = bsm.encode()
        decoded_bsm = BasicSafetyMessage.decode(bsm_wire)  # simulate RX round trip

        updates = engine.update(row.fused_lat, row.fused_lon, row.fused_heading_deg)
        for upd in updates:
            col = f"geofence_state_ix{upd.intersection.intersection_id}"
            df.at[i, col] = STATE_LABELS[upd.state]

            if upd.event in (GeofenceEvent.ENTER_APPROACH, GeofenceEvent.ENTER_PREEMPT):
                request_type = (PriorityRequestType.PREEMPTION_REQUEST
                                 if upd.event == GeofenceEvent.ENTER_PREEMPT
                                 else PriorityRequestType.PRIORITY_REQUEST)
                srm = make_srm(upd.intersection.intersection_id, upd.request_id, upd.lane_id,
                                request_type, second, row.fused_lat, row.fused_lon,
                                row.fused_heading_deg, row.fused_speed_mps)
                record, ssm = rsu.receive_srm(srm.encode(), bsm_for_correlation=decoded_bsm)
                events_log.append({
                    "t": row.t, "intersection_id": upd.intersection.intersection_id,
                    "state": STATE_LABELS[upd.state], "distance_m": upd.distance_m,
                    "bearing_to_ix": upd.bearing_deg, "lane_id": upd.lane_id,
                    "request_id": upd.request_id, "result": record.status.name,
                })
            elif upd.event == GeofenceEvent.EXIT_CLEARED and upd.request_id is not None:
                cancel_srm = make_srm(upd.intersection.intersection_id, upd.request_id, upd.lane_id,
                                       PriorityRequestType.PREEMPTION_CANCELLATION, second,
                                       row.fused_lat, row.fused_lon, row.fused_heading_deg, row.fused_speed_mps)
                record, ssm = rsu.receive_srm(cancel_srm.encode())
                events_log.append({
                    "t": row.t, "intersection_id": upd.intersection.intersection_id,
                    "state": STATE_LABELS[upd.state], "distance_m": upd.distance_m,
                    "bearing_to_ix": upd.bearing_deg, "lane_id": upd.lane_id,
                    "request_id": upd.request_id, "result": record.status.name,
                })

    # Forward-fill geofence state columns (only written on transition ticks)
    for ix in intersections:
        col = f"geofence_state_ix{ix.intersection_id}"
        last = STATE_LABELS[GeofenceState.OUTSIDE]
        vals = []
        for v in df[col]:
            if v != "" and pd.notna(v):
                last = v
            vals.append(last)
        df[col] = vals

    events_df = pd.DataFrame(events_log)
    ix_df = pd.DataFrame([{
        "intersection_id": ix.intersection_id, "name": ix.name,
        "lat": ix.latitude, "lon": ix.longitude,
        "approach_radius_m": ix.approach_radius_m, "preempt_radius_m": ix.preempt_radius_m,
        "clearance_radius_m": ix.clearance_radius_m,
    } for ix in intersections])

    return df, events_df, ix_df, rsu


if __name__ == "__main__":
    df, events_df, ix_df, rsu = run()
    out_dir = os.path.dirname(os.path.abspath(__file__))
    df.to_csv(os.path.join(out_dir, "helix_pipeline_log.csv"), index=False)
    events_df.to_csv(os.path.join(out_dir, "helix_events_log.csv"), index=False)
    ix_df.to_csv(os.path.join(out_dir, "helix_intersections.csv"), index=False)
    print(f"pipeline log: {df.shape}, events log: {events_df.shape}")
    print(f"RSU processed {len(rsu.log)} SRM(s), "
          f"{sum(1 for r in rsu.log if r.status.name == 'GRANTED')} granted")
    if len(events_df):
        print(events_df.tail(10).to_string(index=False))
