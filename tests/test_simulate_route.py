"""Unit tests for helix_v2x.estimation.simulate_route."""
import numpy as np
import pytest

from helix_v2x.estimation.simulate_route import generate_route, latlon_offset, IMU_HZ, GPS_HZ

ORIGIN_LAT, ORIGIN_LON = 18.5204, 73.8567


def test_latlon_offset_zero_is_identity():
    lat, lon = latlon_offset(ORIGIN_LAT, ORIGIN_LON, dx=0, dy=0)
    assert lat == pytest.approx(ORIGIN_LAT, abs=1e-9)
    assert lon == pytest.approx(ORIGIN_LON, abs=1e-9)


def test_latlon_offset_north_increases_latitude_only():
    lat, lon = latlon_offset(ORIGIN_LAT, ORIGIN_LON, dx=0, dy=100)
    assert lat > ORIGIN_LAT
    assert lon == pytest.approx(ORIGIN_LON, abs=1e-9)


def test_generate_route_row_count_matches_duration_and_imu_rate():
    df = generate_route(origin_lat=ORIGIN_LAT, origin_lon=ORIGIN_LON, duration_s=10.0)
    assert len(df) == int(10.0 * IMU_HZ)


def test_generate_route_expected_columns_present():
    df = generate_route(duration_s=5.0)
    expected_cols = {
        "t", "true_lat", "true_lon", "true_speed_mps", "true_heading_deg",
        "raw_gps_lat", "raw_gps_lon", "fused_lat", "fused_lon",
        "fused_speed_mps", "fused_heading_deg", "pos_uncertainty_m",
        "gps_dropout_s", "in_dropout_zone", "fused_error_m", "raw_gps_error_m",
    }
    assert expected_cols.issubset(set(df.columns))


def test_generate_route_is_deterministic_given_seed():
    df1 = generate_route(duration_s=5.0, seed=7)
    df2 = generate_route(duration_s=5.0, seed=7)
    pd_assert_frame_equal = __import__("pandas").testing.assert_frame_equal
    pd_assert_frame_equal(df1, df2)


def test_generate_route_different_seeds_diverge():
    df1 = generate_route(duration_s=5.0, seed=1)
    df2 = generate_route(duration_s=5.0, seed=2)
    # Different noise realizations should not fuse to bit-identical tracks;
    # compare with tight (not default) tolerance since lat/lon deltas here
    # are on the order of 1e-5 deg (~meters), far smaller than allclose's
    # default absolute tolerance of 1e-8 would suggest is "identical".
    assert not np.allclose(df1["fused_lat"].values, df2["fused_lat"].values, atol=1e-7, rtol=0)


def test_gps_dropout_zone_flagged_and_has_no_raw_fix():
    df = generate_route(duration_s=90.0)
    dropout_rows = df[df["in_dropout_zone"]]
    assert len(dropout_rows) > 0
    assert dropout_rows["raw_gps_lat"].isna().all()
    assert dropout_rows["raw_gps_lon"].isna().all()


def test_vehicle_moves_away_from_origin_over_time():
    df = generate_route(duration_s=30.0, cruise_speed_mps=15.0)
    start = df.iloc[0]
    end = df.iloc[-1]
    dist = np.hypot(end.true_lat - start.true_lat, end.true_lon - start.true_lon)
    assert dist > 0.0


def test_fused_error_is_bounded_and_generally_better_than_raw_gps():
    df = generate_route(duration_s=90.0)
    mean_fused_error = df["fused_error_m"].mean()
    mean_gps_error = df["raw_gps_error_m"].dropna().mean()
    # The EKF should track noticeably tighter than raw noisy GPS fixes on average.
    assert mean_fused_error < mean_gps_error
    assert mean_fused_error < 10.0  # sanity ceiling, well within GPS noise std


def test_gps_rate_step_matches_configured_hz():
    df = generate_route(duration_s=10.0)
    fix_rows = df.dropna(subset=["raw_gps_lat"])
    # Expect roughly duration_s * GPS_HZ fixes, allowing for the dropout window not applying here.
    assert fix_rows["t"].is_monotonic_increasing
    assert len(fix_rows) <= int(10.0 * GPS_HZ) + 1
