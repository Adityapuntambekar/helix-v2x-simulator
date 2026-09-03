"""
helix_v2x.estimation.kalman_fusion

Extended Kalman Filter fusing noisy IMU (accelerometer + gyro heading rate)
and GPS fixes into a continuous vehicle state estimate: position (lat, lon),
velocity, and heading.

Designed to plug directly into GeofenceEngine.update(lat, lon, heading_deg):
every call to predict()/update_gps() returns the current best estimate in
exactly that (lat, lon, heading_deg) shape, so the existing geofence/BSM/SRM/
RSU pipeline needs no changes to consume it.

State vector (5x1): [x, y, vx, vy, theta]
  x, y   -- local tangent-plane position in meters (ENU, origin at init point)
  vx, vy -- velocity components in m/s
  theta  -- heading in radians, 0 = North, clockwise positive

Predict runs at IMU rate (~100 Hz) using accel/gyro as control input.
Update runs at GPS rate (~5 Hz) using GPS-derived (x, y) as measurement.
"""

from __future__ import annotations
import math
from dataclasses import dataclass
import numpy as np

EARTH_RADIUS_M = 6371000.0


@dataclass
class GeoOrigin:
    lat0: float
    lon0: float

    def to_xy(self, lat: float, lon: float):
        lat0_rad = math.radians(self.lat0)
        dlat = math.radians(lat - self.lat0)
        dlon = math.radians(lon - self.lon0)
        x = dlon * EARTH_RADIUS_M * math.cos(lat0_rad)
        y = dlat * EARTH_RADIUS_M
        return x, y

    def to_latlon(self, x: float, y: float):
        lat0_rad = math.radians(self.lat0)
        lat = self.lat0 + math.degrees(y / EARTH_RADIUS_M)
        lon = self.lon0 + math.degrees(x / (EARTH_RADIUS_M * math.cos(lat0_rad)))
        return lat, lon


@dataclass
class KalmanConfig:
    accel_noise_std: float = 0.35
    gyro_noise_std: float = 0.05
    gps_pos_noise_std: float = 3.0
    initial_pos_var: float = 25.0
    initial_vel_var: float = 4.0
    initial_theta_var: float = 0.3


class KalmanFusion:
    STATE_DIM = 5

    def __init__(self, origin_lat: float, origin_lon: float, config: KalmanConfig | None = None):
        self.origin = GeoOrigin(origin_lat, origin_lon)
        self.cfg = config or KalmanConfig()
        self.x = np.zeros((self.STATE_DIM, 1))
        self.P = np.diag([
            self.cfg.initial_pos_var, self.cfg.initial_pos_var,
            self.cfg.initial_vel_var, self.cfg.initial_vel_var,
            self.cfg.initial_theta_var,
        ])
        self._initialized = False
        self.last_gps_residual_m: float = 0.0
        self.gps_dropout_s: float = 0.0

    def initialize(self, lat: float, lon: float, heading_deg: float, speed_mps: float = 0.0):
        x, y = self.origin.to_xy(lat, lon)
        theta = math.radians(heading_deg)
        self.x = np.array([[x], [y],
                            [speed_mps * math.sin(theta)],
                            [speed_mps * math.cos(theta)],
                            [theta]])
        self._initialized = True

    def predict(self, dt: float, accel_forward: float, gyro_heading_rate: float):
        if not self._initialized:
            return self.current_state()

        theta = float(self.x[4, 0])
        vx, vy = float(self.x[2, 0]), float(self.x[3, 0])
        speed = math.hypot(vx, vy)

        ax = accel_forward * math.sin(theta)
        ay = accel_forward * math.cos(theta)

        F = np.eye(self.STATE_DIM)
        F[0, 2] = dt
        F[1, 3] = dt

        x_pred = self.x.copy()
        x_pred[0, 0] += vx * dt + 0.5 * ax * dt * dt
        x_pred[1, 0] += vy * dt + 0.5 * ay * dt * dt
        new_speed = max(speed + accel_forward * dt, 0.0)
        new_theta = theta + gyro_heading_rate * dt
        x_pred[2, 0] = new_speed * math.sin(new_theta)
        x_pred[3, 0] = new_speed * math.cos(new_theta)
        x_pred[4, 0] = new_theta

        q_a = self.cfg.accel_noise_std ** 2
        q_g = self.cfg.gyro_noise_std ** 2
        Q = np.diag([
            0.25 * q_a * dt ** 4, 0.25 * q_a * dt ** 4,
            q_a * dt ** 2, q_a * dt ** 2,
            q_g * dt ** 2,
        ])

        self.x = x_pred
        self.P = F @ self.P @ F.T + Q
        self.gps_dropout_s += dt
        return self.current_state()

    def update_gps(self, lat: float, lon: float, gps_speed_mps: float | None = None):
        if not self._initialized:
            self.initialize(lat, lon, heading_deg=0.0)
            return self.current_state()

        zx, zy = self.origin.to_xy(lat, lon)
        z = np.array([[zx], [zy]])

        H = np.zeros((2, self.STATE_DIM))
        H[0, 0] = 1.0
        H[1, 1] = 1.0
        R = np.eye(2) * (self.cfg.gps_pos_noise_std ** 2)

        y_resid = z - H @ self.x
        self.last_gps_residual_m = float(np.linalg.norm(y_resid))

        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)

        self.x = self.x + K @ y_resid
        self.P = (np.eye(self.STATE_DIM) - K @ H) @ self.P
        self.gps_dropout_s = 0.0
        return self.current_state()

    def current_state(self) -> dict:
        x, y, vx, vy, theta = self.x.flatten()
        lat, lon = self.origin.to_latlon(x, y)
        heading_deg = math.degrees(theta) % 360.0
        speed_mps = math.hypot(vx, vy)
        pos_std_m = math.sqrt(max(self.P[0, 0], 0) + max(self.P[1, 1], 0))
        return {
            "lat": lat, "lon": lon, "heading_deg": heading_deg,
            "speed_mps": speed_mps, "pos_uncertainty_m": pos_std_m,
            "gps_dropout_s": self.gps_dropout_s,
        }