"""Unit tests for helix_v2x.estimation.kalman_fusion."""
import math

import pytest

from helix_v2x.estimation.kalman_fusion import KalmanFusion, KalmanConfig, GeoOrigin

ORIGIN_LAT, ORIGIN_LON = 18.5204, 73.8567


def test_geo_origin_round_trip():
    origin = GeoOrigin(ORIGIN_LAT, ORIGIN_LON)
    x, y = origin.to_xy(ORIGIN_LAT + 0.001, ORIGIN_LON + 0.001)
    lat2, lon2 = origin.to_latlon(x, y)
    assert lat2 == pytest.approx(ORIGIN_LAT + 0.001, abs=1e-9)
    assert lon2 == pytest.approx(ORIGIN_LON + 0.001, abs=1e-9)


def test_geo_origin_zero_offset_is_origin():
    origin = GeoOrigin(ORIGIN_LAT, ORIGIN_LON)
    x, y = origin.to_xy(ORIGIN_LAT, ORIGIN_LON)
    assert x == pytest.approx(0.0, abs=1e-9)
    assert y == pytest.approx(0.0, abs=1e-9)


def test_initialize_sets_state_to_given_pose():
    kf = KalmanFusion(ORIGIN_LAT, ORIGIN_LON)
    kf.initialize(ORIGIN_LAT, ORIGIN_LON, heading_deg=90.0, speed_mps=10.0)
    state = kf.current_state()
    assert state["lat"] == pytest.approx(ORIGIN_LAT, abs=1e-9)
    assert state["lon"] == pytest.approx(ORIGIN_LON, abs=1e-9)
    assert state["heading_deg"] == pytest.approx(90.0, abs=1e-6)
    assert state["speed_mps"] == pytest.approx(10.0, abs=1e-6)


def test_predict_before_initialize_is_noop():
    kf = KalmanFusion(ORIGIN_LAT, ORIGIN_LON)
    state = kf.predict(dt=0.01, accel_forward=1.0, gyro_heading_rate=0.0)
    # Uninitialized filter should just report the zero state without raising.
    assert state["speed_mps"] == pytest.approx(0.0, abs=1e-9)


def test_predict_moves_vehicle_forward_along_heading():
    kf = KalmanFusion(ORIGIN_LAT, ORIGIN_LON)
    kf.initialize(ORIGIN_LAT, ORIGIN_LON, heading_deg=0.0, speed_mps=10.0)
    # Heading 0 = due north -> latitude should increase, longitude ~unchanged.
    state = None
    for _ in range(100):  # 1 second at 100 Hz with zero accel/gyro (constant velocity)
        state = kf.predict(dt=0.01, accel_forward=0.0, gyro_heading_rate=0.0)
    assert state["lat"] > ORIGIN_LAT
    assert state["lon"] == pytest.approx(ORIGIN_LON, abs=1e-5)
    assert state["speed_mps"] == pytest.approx(10.0, rel=0.05)


def test_predict_accelerates_speed():
    kf = KalmanFusion(ORIGIN_LAT, ORIGIN_LON)
    kf.initialize(ORIGIN_LAT, ORIGIN_LON, heading_deg=0.0, speed_mps=0.0)
    state = kf.predict(dt=1.0, accel_forward=2.0, gyro_heading_rate=0.0)
    assert state["speed_mps"] == pytest.approx(2.0, abs=1e-6)


def test_predict_turns_heading_with_gyro():
    kf = KalmanFusion(ORIGIN_LAT, ORIGIN_LON)
    kf.initialize(ORIGIN_LAT, ORIGIN_LON, heading_deg=0.0, speed_mps=5.0)
    gyro_rate = math.radians(90.0)  # 90 deg/s turn rate
    state = kf.predict(dt=1.0, accel_forward=0.0, gyro_heading_rate=gyro_rate)
    assert state["heading_deg"] == pytest.approx(90.0, abs=1e-3)


def test_predict_grows_uncertainty_without_gps():
    kf = KalmanFusion(ORIGIN_LAT, ORIGIN_LON)
    kf.initialize(ORIGIN_LAT, ORIGIN_LON, heading_deg=0.0, speed_mps=10.0)
    unc_before = kf.current_state()["pos_uncertainty_m"]
    for _ in range(50):
        state = kf.predict(dt=0.01, accel_forward=0.1, gyro_heading_rate=0.0)
    assert state["pos_uncertainty_m"] >= unc_before
    assert state["gps_dropout_s"] == pytest.approx(0.5, abs=1e-6)


def test_gps_update_pulls_estimate_toward_measurement():
    kf = KalmanFusion(ORIGIN_LAT, ORIGIN_LON, KalmanConfig(gps_pos_noise_std=3.0))
    kf.initialize(ORIGIN_LAT, ORIGIN_LON, heading_deg=0.0, speed_mps=10.0)
    for _ in range(200):  # drift for 2s of dead reckoning
        kf.predict(dt=0.01, accel_forward=0.0, gyro_heading_rate=0.0)

    # GPS fix far from current dead-reckoned estimate.
    offset_lat = ORIGIN_LAT + 0.0005
    state_before = kf.current_state()
    state_after = kf.update_gps(offset_lat, ORIGIN_LON)

    err_before = abs(state_before["lat"] - offset_lat)
    err_after = abs(state_after["lat"] - offset_lat)
    assert err_after < err_before, "GPS update should reduce error toward the new fix"


def test_gps_update_resets_dropout_timer():
    kf = KalmanFusion(ORIGIN_LAT, ORIGIN_LON)
    kf.initialize(ORIGIN_LAT, ORIGIN_LON, heading_deg=0.0, speed_mps=10.0)
    for _ in range(50):
        kf.predict(dt=0.01, accel_forward=0.0, gyro_heading_rate=0.0)
    assert kf.current_state()["gps_dropout_s"] > 0.0
    state = kf.update_gps(ORIGIN_LAT, ORIGIN_LON)
    assert state["gps_dropout_s"] == pytest.approx(0.0, abs=1e-9)


def test_gps_update_before_initialize_bootstraps_filter():
    kf = KalmanFusion(ORIGIN_LAT, ORIGIN_LON)
    state = kf.update_gps(ORIGIN_LAT + 0.001, ORIGIN_LON)
    assert state["lat"] == pytest.approx(ORIGIN_LAT + 0.001, abs=1e-9)
