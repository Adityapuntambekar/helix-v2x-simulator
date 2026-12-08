"""
helix_v2x.estimation.simulate_route

Generates a synthetic ambulance drive along a real road polyline
(see road_route.py): ground-truth path, noisy GPS fixes
(5 Hz) with an injected dropout zone, and noisy IMU readings (100 Hz), then
runs KalmanFusion over it. Produces a logged DataFrame consumed by the
Streamlit dashboard AND directly usable as input to GeofenceEngine.update().
"""

from __future__ import annotations
import math
import numpy as np
import pandas as pd

from helix_v2x.estimation.kalman_fusion import KalmanFusion, KalmanConfig
from helix_v2x.estimation.road_route import RoadPath

IMU_HZ = 100.0
GPS_HZ = 5.0
EARTH_RADIUS_M = 6371000.0


def latlon_offset(lat0, lon0, dx, dy):
    lat0_rad = math.radians(lat0)
    lat = lat0 + math.degrees(dy / EARTH_RADIUS_M)
    lon = lon0 + math.degrees(dx / (EARTH_RADIUS_M * math.cos(lat0_rad)))
    return lat, lon


def generate_route(origin_lat=None, origin_lon=None, duration_s=None,
                   cruise_speed_mps=15.0, seed=42, path: RoadPath | None = None,
                   dropout_window_s=(50.0, 62.0)):
    """Simulate an ambulance driving along a real road polyline.

    path:       RoadPath to follow. Defaults to RoadPath.default() (FC Road,
                Pune), so the ground truth stays on actual streets.
    origin_*:   local tangent-plane origin for the EKF; defaults to the
                path's start point.
    duration_s: fixed simulation length. None (default) runs until the
                vehicle has driven the whole route and stopped.
    """
    rng = np.random.default_rng(seed)
    if path is None:
        path = RoadPath.default()
    if origin_lat is None or origin_lon is None:
        origin_lat, origin_lon = path.origin_lat, path.origin_lon
    if (origin_lat, origin_lon) != (path.origin_lat, path.origin_lon):
        # re-project the path around the requested origin so every frame agrees
        lat_p, lon_p = path.to_latlon(path.x, path.y)
        path = RoadPath.from_latlon(list(zip(lat_p, lon_p)), origin_lat, origin_lon)
    dt_imu = 1.0 / IMU_HZ

    # --- kinematics: follow a curvature-aware speed limit along the road ---
    v_limit = path.speed_limit_profile(cruise_speed_mps)
    max_accel, max_decel = 2.0, 3.0
    s_hist, v_hist = [0.0], [0.0]
    s, v = 0.0, 0.0
    max_steps = int((duration_s if duration_s is not None else 3600.0) * IMU_HZ)
    stopped_steps = 0
    while len(s_hist) < max_steps:
        target = float(np.interp(s, path.s, v_limit))
        if s >= path.length_m - 0.5:
            target = 0.0
        v = v + float(np.clip(target - v, -max_decel * dt_imu, max_accel * dt_imu))
        v = max(v, 0.0)
        s = min(s + v * dt_imu, path.length_m)
        s_hist.append(s); v_hist.append(v)
        if duration_s is None:
            stopped_steps = stopped_steps + 1 if (v < 0.05 and s > 1.0) else 0
            if stopped_steps >= int(2.0 * IMU_HZ):   # parked for 2 s at the end
                break
    s_arr, speed_profile = np.array(s_hist), np.array(v_hist)
    n_imu = len(s_arr)
    t = np.arange(n_imu) * dt_imu

    x_true, y_true, heading_rad = path.sample(s_arr)
    heading_profile_deg = np.degrees(heading_rad) % 360.0

    accel_true = np.gradient(speed_profile, dt_imu)
    gyro_true = np.gradient(heading_rad, dt_imu)

    accel_noise_std, gyro_noise_std = 0.35, 0.05
    accel_meas = accel_true + rng.normal(0, accel_noise_std, size=n_imu)
    gyro_meas = gyro_true + rng.normal(0, gyro_noise_std, size=n_imu)

    gps_step = int(IMU_HZ / GPS_HZ)
    gps_idx = np.arange(0, n_imu, gps_step)
    dropout_start, dropout_end = dropout_window_s
    gps_pos_noise_std = 3.0

    lats_true, lons_true = path.to_latlon(x_true, y_true)

    gps_records = {}
    for i in gps_idx:
        ti = t[i]
        if dropout_start <= ti <= dropout_end:
            continue
        nx = x_true[i] + rng.normal(0, gps_pos_noise_std)
        ny = y_true[i] + rng.normal(0, gps_pos_noise_std)
        glat, glon = latlon_offset(origin_lat, origin_lon, nx, ny)
        gps_records[i] = (glat, glon)

    kf = KalmanFusion(origin_lat, origin_lon, KalmanConfig(
        accel_noise_std=accel_noise_std, gyro_noise_std=gyro_noise_std,
        gps_pos_noise_std=gps_pos_noise_std,
    ))
    kf.initialize(lats_true[0], lons_true[0], heading_deg=heading_profile_deg[0],
                  speed_mps=speed_profile[0])

    rows = []
    for i in range(n_imu):
        accel_input = accel_meas[i] if i > 0 else 0.0
        gyro_input = gyro_meas[i] if i > 0 else 0.0
        est = kf.predict(dt_imu, accel_input, gyro_input)

        gps_fix_lat, gps_fix_lon = np.nan, np.nan
        if i in gps_records:
            gps_fix_lat, gps_fix_lon = gps_records[i]
            est = kf.update_gps(gps_fix_lat, gps_fix_lon)

        rows.append({
            "t": t[i],
            "true_lat": lats_true[i], "true_lon": lons_true[i],
            "true_speed_mps": speed_profile[i], "true_heading_deg": heading_profile_deg[i],
            "raw_gps_lat": gps_fix_lat, "raw_gps_lon": gps_fix_lon,
            "fused_lat": est["lat"], "fused_lon": est["lon"],
            "fused_speed_mps": est["speed_mps"], "fused_heading_deg": est["heading_deg"],
            "pos_uncertainty_m": est["pos_uncertainty_m"],
            "gps_dropout_s": est["gps_dropout_s"],
            "in_dropout_zone": dropout_start <= t[i] <= dropout_end,
        })

    df = pd.DataFrame(rows)

    def haversine_m(lat1, lon1, lat2, lon2):
        R = EARTH_RADIUS_M
        phi1, phi2 = np.radians(lat1), np.radians(lat2)
        dphi = np.radians(lat2 - lat1)
        dlambda = np.radians(lon2 - lon1)
        a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2) ** 2
        return 2 * R * np.arcsin(np.sqrt(a))

    df["fused_error_m"] = haversine_m(df.true_lat, df.true_lon, df.fused_lat, df.fused_lon)
    df["raw_gps_error_m"] = haversine_m(df.true_lat, df.true_lon, df.raw_gps_lat, df.raw_gps_lon)
    return df


if __name__ == "__main__":
    df = generate_route()
    df.to_csv("helix_route_log.csv", index=False)
    print(df[["fused_error_m"]].describe())