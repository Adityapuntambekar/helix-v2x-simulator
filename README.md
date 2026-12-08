# HELIX V2X Messaging Simulator

Part of **System HELIX** — Emergency Vehicle V2X Path-Clearing System.

A Python simulator that constructs standards-informed V2X messages —
Basic Safety Message (BSM) and Signal Request Message (SRM) — with
`SpecialVehicleExtensions` for siren/lightbar status, drives them through a
proximity-based geofencing trigger, and verifies them against a mock
Roadside Unit (RSU) that mimics how a real traffic signal controller
validates emergency vehicle preemption requests.

This is deliberately built in Python first so the message logic, geofence
state machine, and RSU validation rules can be fully unit-tested and
iterated on quickly (Colab/Streamlit-friendly) before porting to C++ for
the ESP32. Every field, scaling factor, and message layout mirrors
[SAE J2735](https://www.sae.org/standards/content/j2735/) so that port is
mechanical rather than a redesign.

## Why this exists

The full HELIX system fuses IMU + GPS via a Kalman filter on an ESP32 to
track an ambulance's position, then needs to (a) broadcast that state in a
V2X-style safety message and (b) request signal preemption from
intersections it approaches. This module is the messaging + decision layer
that sits on top of that fused position estimate.

## Standards this implementation is informed by

- **SAE J2735** — V2X Communications Message Set Dictionary. Defines the
  ASN.1 structure, data elements, and scaling for `BasicSafetyMessage` and
  `SignalRequestMessage`, including `DF_SpecialVehicleExtensions` /
  `EmergencyDetails` (siren/lightbar status) and `DF_RequestorDescription`
  / `RequestorPositionVector` (requestor location/speed/heading).
  ([SAE International](https://www.sae.org/standards/content/j2735/),
  [J2735 ASN.1 reference](http://www.itsware.net/ITSschemas/dsrc/DSRC-03-00-29/DSRCJ2735Rev29/body.html))
- **NTCIP 1218** — Signal Control and Prioritization (SCP) object model.
  Defines how a Priority Request Server (PRS) receives, validates, and
  forwards priority/preemption requests to an actuated signal controller.
  The `MockRSU` class in this project sits at the same validation layer a
  real PRS occupies, even though it speaks J2735-style SRM rather than the
  NTCIP SNMP object model directly.
- **NTCIP 1202** — Object definitions for Actuated Traffic Signal
  Controller Units (ASC), the layer that ultimately executes a granted
  preemption against real signal phases.

> Note: this is a hobbyist/portfolio-grade simulator, not a certified
> implementation of either standard. Message layouts use J2735's field
> definitions and scaling factors, but are packed as flat binary structs
> rather than full ASN.1 UPER encoding, since a from-scratch ASN.1 codec is
> out of scope for an ESP32 class project. See "Known simplifications"
> below.

## Project layout

```
helix_v2x/
  app.py                             # Streamlit dashboard (run from project root)
  helix_v2x/
    messages/
      special_vehicle_extensions.py   # DF_SpecialVehicleExtensions (siren/lightbar/response type)
      bsm.py                          # BasicSafetyMessage (BSMcoreData Part I + Part II ext)
      srm.py                          # SignalRequestMessage (SignalRequest + RequestorDescription)
    geofence/
      geofence.py                     # Intersection model + GeofenceEngine state machine
    rsu/
      mock_rsu.py                     # MockRSU: decode/validate/grant-or-deny SRM preemption
    estimation/
      kalman_fusion.py                # 5-state Extended Kalman Filter (IMU predict / GPS update)
      road_route.py                   # real road polyline (OSRM/OSM), resampling, curvature-aware speed limits
      simulate_route.py               # noisy IMU+GPS drive along that road for the demo/dashboard
    utils/
      j2735_units.py                  # lat/lon/speed/heading scaling, haversine distance/bearing
  tests/
    test_special_vehicle_extensions.py
    test_bsm.py
    test_srm.py
    test_geofence.py
    test_mock_rsu.py
    test_kalman_fusion.py
    test_simulate_route.py
    test_road_route.py                # ground truth stays on the road, junctions on route
    test_run_full_pipeline.py         # integration test against the REAL geofence/RSU modules
  examples/
    end_to_end_demo.py                # ambulance approach -> BSM/SRM -> RSU grant/deny, printed live
    run_full_pipeline.py              # EKF -> GeofenceEngine -> real SRM wire bytes -> MockRSU, writes CSVs
  requirements.txt
  pytest.ini
  setup.py
```

## Message design

### BasicSafetyMessage (BSM) — `helix_v2x/messages/bsm.py`

Implements J2735 `BSMcoreData` (Part I, mandatory, sent every broadcast):
`msgCnt`, `id` (TemporaryID), `secMark`, `lat`/`long`/`elev`,
`PositionalAccuracy`, `speed`, `heading`, `VehicleSize`. All fields use the
same fixed-point scaling as the standard (e.g. latitude/longitude in
1/10 micro-degree integers, speed in 0.02 m/s steps, heading in 0.0125°
steps) via `helix_v2x/utils/j2735_units.py`, so round-tripping through
`encode()`/`decode()` reproduces the same precision limits a real BSM would
have on the wire.

`SpecialVehicleExtensions` (Part II regional extension) is attached only
when the transmitting unit is an emergency vehicle, mirroring how BSM
Part II content is optional and policy-driven in the real standard.

### SpecialVehicleExtensions — `helix_v2x/messages/special_vehicle_extensions.py`

Implements J2735's `DF_SpecialVehicleExtensions` → `EmergencyDetails`:
`sirenUse` (`SirenInUse`), `lightbarUse` (`LightbarInUse`), `responseType`,
`responderType` (EMS/fire/police), and a multi-vehicle-response flag.
`is_actively_responding()` requires **both** siren and lightbar active —
this is the same gate a real Priority Request Server / RSU applies before
honoring a preemption request, so a vehicle merely equipped as an
ambulance but not currently running hot won't get free green lights.

### SignalRequestMessage (SRM) — `helix_v2x/messages/srm.py`

Implements J2735 `MSG_SignalRequestMessage`: `SignalRequest`
(`intersectionId`, `requestID`, `PriorityRequestType`, inbound/outbound
lane) plus `RequestorDescription` → `RequestorPositionVector`, which
carries the **location, speed, and heading** of the requesting vehicle —
the exact fields called out as needing correct encoding/decoding in this
project's requirements. `requestor.vehicle_id` intentionally reuses the
same ID as the vehicle's BSM `temp_id` so an RSU can correlate the two
messages, matching J2735's own `VehicleID` correlation convention.

`PriorityRequestType` extends the standard's 4 values with explicit
`PREEMPTION_REQUEST` / `PREEMPTION_CANCELLATION` members, since agencies
(and NTCIP 1218) treat EVP preemption as a distinct, higher-priority class
of request than transit/freight signal priority.

## Geofencing module — `helix_v2x/geofence/geofence.py`

`GeofenceEngine` tracks one or more `Intersection` objects, each with two
concentric radii (mirroring how real GPS-based EVP systems like Opticom
configure zones):

- `approach_radius_m` (default 300 m) — crossing inward triggers a
  `PRIORITY_REQUEST` (early warning)
- `preempt_radius_m` (default 120 m) — crossing inward escalates to
  `PREEMPTION_REQUEST` (hard preemption)
- `clearance_radius_m` (default 40 m) — once the vehicle has come within
  this ring and then moved `pass_margin_m` (5 m) back out, it has passed
  through: the engine emits `EXIT_CLEARED` and the demo sends a
  `PREEMPTION_CANCELLATION` (on the lane the request was made for). A
  vehicle that turns off before reaching the ring is cleared once it has
  moved `leave_margin_m` (15 m) away from its closest approach.

`CLEARED` is latched until the vehicle is `exit_hysteresis_m` (20 m)
beyond the approach radius, so the outbound leg never re-triggers a
request, and the margins absorb the few metres of jitter in a fused
position. (Earlier versions decided "moving away" from a single tick's
distance change, which made the state flap and send a new request every
few ticks near the stop bar.)

On every position update, the engine also resolves a `bearing_to_ix` and
maps it to the correct **inbound lane id** via each intersection's
`lane_bearing_map`, so the SRM's `in_bound_lane_id` reflects the vehicle's
actual approach direction rather than a hardcoded value.

Call `GeofenceEngine.update(lat, lon, heading_deg)` on every new position
fix (10 Hz to match BSM broadcast rate, or whatever rate the Kalman filter
produces fixes at in the full HELIX pipeline). It returns a list of
`GeofenceUpdate` events only when a state transition actually occurred.

## Mock RSU — `helix_v2x/rsu/mock_rsu.py`

`MockRSU` simulates the receiving side: an intersection controller / NTCIP
Priority Request Server that receives raw SRM bytes "over the radio link"
and must decide whether to grant preemption. It performs the checks a real
PRS/RSU would apply before trusting a request:

1. **Structural validity** — the frame decodes as a well-formed SRM
   (`DENIED_MALFORMED` on truncated/corrupt frames).
2. **Cancellation handling** — `PRIORITY_CANCELLATION` /
   `PREEMPTION_CANCELLATION` requests are honored only from the vehicle
   that holds the grant (`DENIED_NOT_OWNER` otherwise), so a third party
   can't cancel an ambulance's preemption by replaying its request id.
   Requests for an intersection the RSU doesn't serve are
   `DENIED_UNKNOWN_INTERSECTION`.
3. **Requestor role** — only `EMERGENCY`, `FIRE`, or `ROAD_RESCUE`
   `BasicVehicleRole` values are authorized for preemption
   (`DENIED_INVALID_ROLE` otherwise).
4. **Location plausibility** — the decoded requestor position must be
   within `MAX_REQUESTOR_DISTANCE_M` (1000 m) of the RSU's own known
   intersection coordinates — a basic anti-spoofing distance check
   (`DENIED_OUT_OF_RANGE`).
5. **Speed plausibility** — decoded speed must fall within
   `[0, MAX_PLAUSIBLE_SPEED_MPS]` (`DENIED_IMPLAUSIBLE_SPEED`).
6. **Bearing / lane consistency** — decoded heading must be consistent
   (within `BEARING_TOLERANCE_DEG`) with the claimed inbound lane's known
   geometry (`DENIED_BEARING_MISMATCH`) — this is what stops a request
   claiming to approach from a lane the vehicle's heading doesn't support.
7. **Active-response cross-check** — if a correlated BSM is supplied, its
   `temp_id` must match the SRM's `vehicle_id` and its
   `SpecialVehicleExtensions.is_actively_responding()` must be true
   (`DENIED_NOT_ACTIVELY_RESPONDING`), matching NTCIP 1218 policy that
   preemption should only be granted to vehicles actively signaling an
   emergency response, not merely equipped ones.

Every processed request is appended to `MockRSU.log` as a `PreemptionRecord`
carrying the **decoded** location/speed/heading exactly as the RSU saw
them — this is what the unit tests inspect to confirm the encode → transmit
→ decode round trip preserved the data correctly.

## Running the tests

```bash
cd helix_v2x
pip install -r requirements.txt
pytest -v
```

133 unit/integration tests cover:

- `test_special_vehicle_extensions.py` — packet round-trip for every
  siren/lightbar combination, truncated-data error handling.
- `test_bsm.py` — BSM Part I + Part II round-trip precision (lat/lon down
  to ~1cm, speed to 0.02 m/s, heading to 0.0125°), edge coordinates
  (poles, antimeridian, negative lat/lon), malformed message-id rejection.
- `test_srm.py` — SRM round-trip, and explicit tests that **location,
  speed, and heading are correctly encoded** (the core requirement), plus
  vehicle-ID correlation with BSM.
- `test_geofence.py` — approach/preempt/clearance state transitions,
  request-id persistence across escalation, multi-intersection isolation,
  lane resolution from bearing.
- `test_mock_rsu.py` — grant/deny logic for every validation rule above,
  explicitly re-checking that the **RSU's decoded location/speed/heading**
  match what was transmitted.
- `test_kalman_fusion.py` — EKF predict/update math: constant-velocity
  dead reckoning, heading integration from gyro rate, GPS updates pulling
  the estimate toward the measurement, uncertainty growth during dropout
  and reset on GPS reacquisition.
- `test_simulate_route.py` — synthetic route generator determinism (same
  seed -> identical output), GPS dropout-zone behavior, and that the fused
  estimate tracks tighter than raw noisy GPS on average.
- `test_run_full_pipeline.py` — integration test running the **real**
  `GeofenceEngine`/`MockRSU` (not a stand-in) end to end and asserting at
  least one preemption is genuinely `GRANTED`.

## Running the end-to-end demo

```bash
cd helix_v2x
python examples/end_to_end_demo.py
```

Simulates an ambulance driving a straight line toward (and through) an
intersection at ~55 km/h, printing every BSM tick, the geofence state
machine transitions, and each SRM's grant/deny outcome as decoded by the
mock RSU: a priority request, escalation to preemption, and a
cancellation once the vehicle has cleared the intersection.

## Simulated route: real roads

The demo drives along a real road route instead of a straight line in a
flat x/y plane (which, drawn on OpenStreetMap, cut across the Mula-Mutha
river). `helix_v2x/estimation/road_route.py` embeds a ~2.3 km OSRM driving
route up FC Road (Deccan Gymkhana → Ganeshkhind Road, Pune); the vehicle
follows it with a speed limit that slows for curves and stops at the end,
and the two demo intersections sit on real junctions of that route.

To simulate a different route, fetch one once and pass it in (network
needed for the fetch only):

```python
from helix_v2x.estimation.road_route import RoadPath, fetch_osrm_polyline
from helix_v2x.estimation.simulate_route import generate_route

pts = fetch_osrm_polyline((18.5074, 73.8077), (18.5590, 73.7868))  # (lat, lon) start, end
df = generate_route(path=RoadPath.from_latlon(pts))
```

Intersections for a new route should be placed on it, e.g. with
`RoadPath.nearest_point(lat, lon)`.

## Sensor-fusion pipeline + live dashboard

A second, richer demo layers a 5-state Extended Kalman Filter (EKF) and a
Streamlit dashboard on top of the same message/geofence/RSU stack:

```
noisy IMU (100 Hz) + noisy GPS (5 Hz, with a simulated dropout)
  --> KalmanFusion (helix_v2x/estimation/kalman_fusion.py)
  --> GeofenceEngine.update(lat, lon, heading)      [REAL module, same as above]
  --> on state transition: build a real BasicSafetyMessage / SignalRequestMessage,
      encode to wire bytes, and hand them to MockRSU.receive_srm()  [REAL module]
  --> CSV logs --> Streamlit dashboard (map, filter confidence, RSU decision log)
```

Generate the logs, then launch the dashboard from the project root:

```bash
cd helix_v2x
pip install -r requirements.txt
python examples/run_full_pipeline.py   # writes examples/helix_{pipeline,events,intersections}_log.csv
streamlit run app.py
```

The dashboard shows: a live map of the ground-truth track, raw noisy GPS
fixes, and the Kalman-fused estimate overlaid on the two demo intersections;
a filter-confidence panel showing position uncertainty growing during the
simulated GPS dropout and snapping back on reacquisition; speed/heading
traces; a fused-vs-raw-GPS error comparison; and a scrollable/scrubbable log
of every geofence event and the RSU's grant/deny decision for it.

**Design note on `run_full_pipeline.py`:** it calls the exact same
`GeofenceEngine`/`MockRSU`/message classes used by the unit tests and
`end_to_end_demo.py` — there is no separate "simplified" interface. This
was a deliberate integration fix: an earlier draft used `_compat` shim
modules with a different (invented) interface as a fallback if the real
modules didn't import cleanly, which meant it could silently run against
untested fake logic instead of the real, tested pipeline. Those shims were
removed. The RSU's lane-bearing table is also derived directly from each
`Intersection.lane_bearing_map` (`_outward_bearings_from_lane_map` in
`run_full_pipeline.py`) rather than hand-typed separately, so the two
can't silently drift out of agreement the way they did in an earlier draft
(which caused every preemption request to be spuriously denied).

## Known simplifications (vs. a certified implementation)

- **No ASN.1 UPER encoding.** Messages are packed as flat big-endian
  binary structs with identical field scaling to J2735, not run through a
  real ASN.1 compiler/codec. This keeps the ESP32 port simple (no ASN.1
  runtime needed) at the cost of not being byte-compatible with a real
  J2735 UPER stream.
- **No cryptographic security.** Real V2X deployments require IEEE 1609.2
  message signing to prevent spoofed preemption requests; this simulator's
  "anti-spoofing" is limited to the plausibility checks in `MockRSU`
  (distance/speed/bearing), which is a reasonable placeholder to flag in
  interviews as a known gap, not a substitute for real security.
- **No radio layer.** BSM/SRM bytes are passed directly between objects in
  memory; a real ESP32 port would move these bytes over ESP-NOW (or DSRC/
  C-V2X hardware) instead.
- **NTCIP 1218 object model not implemented literally.** `MockRSU`
  reproduces the *validation logic* a PRS performs, not its SNMP MIB
  objects — appropriate for a message-set simulator, but not something you
  could point an NTCIP conformance test at.

## Porting to ESP32 C++ (next step)

Because every module keeps a 1:1 field/scaling mapping to J2735:

- `j2735_units.py` → header-only C++ functions using `int32_t`/`int16_t`
  fixed-point math (no floats needed on the wire).
- `bsm.py` / `srm.py` → C++ `struct`s with the same field order, packed
  with `#pragma pack(1)` or manual byte packing, replacing Python's
  `struct.pack`/`unpack` with direct memory layout.
- `geofence.py` → a straightforward state-machine port; `haversine_distance_m`
  and `bearing_deg` are pure math, portable as-is.
- `mock_rsu.py` → becomes the actual RSU-side firmware (or stays as a PC-side
  test harness that talks to the real ESP32 over serial/ESP-NOW).
