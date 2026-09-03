"""
end_to_end_demo.py
=====================
Runs a full HELIX V2X pipeline simulation end to end:

  1. Simulate an ambulance driving toward an intersection (synthetic
     lat/lon/speed/heading track -- in the full HELIX system this would
     instead be fed by the Kalman-fused IMU+GPS state).
  2. On every tick: build and serialize a BSM (with SpecialVehicleExtensions
     showing siren+lightbar active) as if broadcasting over ESP-NOW at 10 Hz.
  3. Feed the same position into the GeofenceEngine watching a known
     intersection.
  4. When the geofence escalates to PREEMPTING, build and transmit an SRM
     preemption request "over the air" (as raw bytes).
  5. A MockRSU receives the raw SRM bytes, decodes them, validates them
     against its own knowledge of the intersection, and grants/denies
     preemption -- printing a Signal Status Message reply.

Run:
    python examples/end_to_end_demo.py
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from helix_v2x.messages.bsm import BasicSafetyMessage
from helix_v2x.messages.srm import (
    SignalRequestMessage, SignalRequest, RequestorDescription, RequestorType,
    RequestorPositionVector, PriorityRequestType, BasicVehicleRole,
)
from helix_v2x.messages.special_vehicle_extensions import (
    SpecialVehicleExtensions, SirenUse, LightbarInUse, ResponseType, ResponderGroupAffected,
)
from helix_v2x.geofence import Intersection, GeofenceEngine, GeofenceEvent
from helix_v2x.rsu.mock_rsu import MockRSU

# Intersection: FC Road x JM Road, Pune (arbitrary demo coordinates)
INTERSECTION_ID = 1042
INTERSECTION_LAT = 18.5236
INTERSECTION_LON = 73.8478
VEHICLE_ID = 0xA5B6C7D8


def build_synthetic_track(num_ticks=60):
    """Straight-line approach from ~400m south of the intersection, heading
    due north at ~55 km/h (typical code-3 urban response speed), continuing
    ~60m past it so the geofence can observe clearance too."""
    speed_mps = 15.3  # ~55 km/h
    start_offset_m = 400.0
    dt = 0.5  # seconds per tick (2 Hz for demo readability; real BSM TX is 10Hz)
    track = []
    dist_remaining = start_offset_m
    for i in range(num_ticks):
        dlat = -dist_remaining / 111320.0
        lat = INTERSECTION_LAT + dlat
        lon = INTERSECTION_LON
        track.append((lat, lon, 0.0, speed_mps))  # heading 0 = north
        dist_remaining -= speed_mps * dt
        if dist_remaining < -60:
            break
    return track


def main():
    intersection = Intersection(
        intersection_id=INTERSECTION_ID,
        name="FC Road x JM Road",
        latitude=INTERSECTION_LAT,
        longitude=INTERSECTION_LON,
        approach_radius_m=300.0,
        preempt_radius_m=120.0,
        clearance_radius_m=40.0,
    )
    geofence = GeofenceEngine([intersection])

    rsu = MockRSU()
    rsu.register_intersection(
        INTERSECTION_ID, INTERSECTION_LAT, INTERSECTION_LON,
        lane_bearings={1: 180.0, 2: 270.0, 3: 0.0, 4: 90.0},
    )

    ext = SpecialVehicleExtensions(
        siren_use=SirenUse.IN_USE,
        lightbar_use=LightbarInUse.IN_USE,
        response_type=ResponseType.EMERGENCY,
        responder_type=ResponderGroupAffected.EMS,
    )

    track = build_synthetic_track()
    print(f"{'tick':>4} {'lat':>10} {'lon':>10} {'speed(kmh)':>10} {'dist(m)':>8} {'state':>12} {'event':>14}")
    print("-" * 80)

    msg_cnt = 0
    bsm_wire_bytes = 0
    srm_count = 0

    latest_bsm = None
    for i, (lat, lon, heading, speed) in enumerate(track):
        # --- 1 & 2: build + "transmit" BSM ---
        bsm = BasicSafetyMessage(
            msg_cnt=msg_cnt % 128,
            temp_id=VEHICLE_ID,
            sec_mark=BasicSafetyMessage.sec_mark_now(),
            latitude=lat, longitude=lon,
            elevation=560.0,
            speed_mps=speed, heading_deg=heading,
            special_vehicle_ext=ext,
        )
        wire = bsm.encode()
        bsm_wire_bytes += len(wire)
        latest_bsm = BasicSafetyMessage.decode(wire)  # simulate RX on the other end
        msg_cnt += 1

        # --- 3: feed geofence engine ---
        updates = geofence.update(lat, lon, heading)

        state_str = geofence.state_of(INTERSECTION_ID).name
        dist = updates[0].distance_m if updates else None
        event_str = updates[0].event.name if updates else ""
        dist_str = f"{dist:.1f}" if dist is not None else "-"

        print(f"{i:>4} {lat:>10.6f} {lon:>10.6f} {speed*3.6:>10.1f} {dist_str:>8} {state_str:>12} {event_str:>14}")

        # --- 4 & 5: on escalation events, build SRM and send to mock RSU ---
        for upd in updates:
            if upd.event in (GeofenceEvent.ENTER_APPROACH, GeofenceEvent.ENTER_PREEMPT):
                req_type = (PriorityRequestType.PREEMPTION_REQUEST
                            if upd.event == GeofenceEvent.ENTER_PREEMPT
                            else PriorityRequestType.PRIORITY_REQUEST)
                srm = SignalRequestMessage(
                    sequence_number=srm_count % 256,
                    second=BasicSafetyMessage.sec_mark_now(),
                    expected_duration_s=25,
                    request=SignalRequest(
                        intersection_id=upd.intersection.intersection_id,
                        request_id=upd.request_id,
                        request_type=req_type,
                        in_bound_lane_id=upd.lane_id,
                    ),
                    requestor=RequestorDescription(
                        vehicle_id=VEHICLE_ID,
                        requestor_type=RequestorType(role=BasicVehicleRole.EMERGENCY, request_importance_level=7),
                        position=RequestorPositionVector(
                            latitude=lat, longitude=lon, heading_deg=heading, speed_mps=speed,
                        ),
                    ),
                )
                srm_count += 1
                record, ssm = rsu.receive_srm(srm.encode(), bsm_for_correlation=latest_bsm)
                print(f"      >> SRM sent: {req_type.name} (reqId={upd.request_id}, lane={upd.lane_id})"
                      f" | RSU decoded loc=({record.decoded_latitude:.6f},{record.decoded_longitude:.6f})"
                      f" speed={record.decoded_speed_mps:.1f}m/s heading={record.decoded_heading_deg:.1f}deg"
                      f" -> {record.status.name}")

            elif upd.event == GeofenceEvent.EXIT_CLEARED and upd.request_id is not None:
                cancel_srm = SignalRequestMessage(
                    sequence_number=srm_count % 256,
                    second=BasicSafetyMessage.sec_mark_now(),
                    request=SignalRequest(
                        intersection_id=upd.intersection.intersection_id,
                        request_id=upd.request_id,
                        request_type=PriorityRequestType.PREEMPTION_CANCELLATION,
                        in_bound_lane_id=upd.lane_id,
                    ),
                    requestor=RequestorDescription(
                        vehicle_id=VEHICLE_ID,
                        requestor_type=RequestorType(role=BasicVehicleRole.EMERGENCY),
                        position=RequestorPositionVector(latitude=lat, longitude=lon, heading_deg=heading, speed_mps=speed),
                    ),
                )
                srm_count += 1
                record, ssm = rsu.receive_srm(cancel_srm.encode())
                print(f"      >> SRM cancellation sent (reqId={upd.request_id}) -> RSU: {record.status.name}")

    print("-" * 80)
    print(f"Total BSM ticks: {len(track)} | total wire bytes TX'd (BSM only): {bsm_wire_bytes}")
    print(f"Total SRM messages sent: {srm_count}")
    print(f"RSU processed {len(rsu.log)} SRM(s), {sum(1 for r in rsu.log if r.status.name == 'GRANTED')} granted")


if __name__ == "__main__":
    main()
