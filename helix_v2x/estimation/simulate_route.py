"""
helix_v2x.estimation.simulate_route

Generates a synthetic ambulance drive: ground-truth path, noisy GPS fixes
(5 Hz) with an injected dropout zone, and noisy IMU readings (100 Hz), then
runs KalmanFusion over it. Produces a logged DataFrame consumed by the
Streamlit dashboard AND directly usable as input to GeofenceEngine.update().
"""

from __future__ import annotations
import math
import numpy as np
import pandas as pd

from helix_v2x.estimation.kalman_fusion import KalmanFusion, KalmanConfig

IMU_HZ = 100.0
GPS_HZ = 5.0
EARTH_RADIUS_M = 6371000.0


def latlon_offset(lat0, lon0, dx, dy):
    lat0_rad = math.radians(lat0)
    lat = lat0 + math.degrees(dy / EARTH_RADIUS_M)
    lon = lon0 + math.degrees(dx / (EARTH_RADIUS_M * math.cos(lat0_rad)))
    return lat, lon


def generate_route(origin_lat=18.5204, origin_lon=73.8567,
                    duration_s=90.0, cruise_speed_mps=15.0, seed=42):
    rng = np.random.default_rng(seed)
    dt_imu = 1.0 / IMU_HZ
    n_imu = int(duration_s * IMU_HZ)
    t = np.arange(n_imu) * dt_imu

    speed_profile = np.piecewise(
        t, [t < 8, (t >= 8) & (t < 70), t >= 70],
        [lambda t: cruise_speed_mps * (t / 8), cruise_speed_mps,
         lambda t: np.maximum(cruise_speed_mps * (1 - (t - 70) / 20), 2.0)]
    )
    heading_profile_deg = np.full_like(t, 0.0)
    turn_mask = (t >= 35) & (t < 45)
    heading_profile_deg[turn_mask] = np.linspace(0, 45, np.sum(turn_mask))
    heading_profile_deg[t >= 45] = 45.0

    heading_rad = np.radians(heading_profile_deg)
    vx_true = speed_profile * np.sin(heading_rad)
    vy_true = speed_profile * np.cos(heading_rad)
    x_true = np.cumsum(vx_true) * dt_imu
    y_true = np.cumsum(vy_true) * dt_imu

    accel_true = np.gradient(speed_profile, dt_imu)
    gyro_true = np.gradient(heading_rad, dt_imu)

    accel_noise_std, gyro_noise_std = 0.35, 0.05
    accel_meas = accel_true + rng.normal(0, accel_noise_std, size=n_imu)
    gyro_meas = gyro_true + rng.normal(0, gyro_noise_std, size=n_imu)

    gps_step = int(IMU_HZ / GPS_HZ)
    gps_idx = np.arange(0, n_imu, gps_step)
    dropout_start, dropout_end = 50.0, 62.0
    gps_pos_noise_std = 3.0

    lats_true, lons_true = [], []
    for xi, yi in zip(x_true, y_true):
        lat, lon = latlon_offset(origin_lat, origin_lon, xi, yi)
        lats_true.append(lat); lons_true.append(lon)
    lats_true, lons_true = np.array(lats_true), np.array(lons_true)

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