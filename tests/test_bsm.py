"""Unit tests for Basic Safety Message (BSM) packet serialization."""
import pytest

from helix_v2x.messages.bsm import BasicSafetyMessage, PositionalAccuracy, VehicleSize, BSM_MSG_ID
from helix_v2x.messages.special_vehicle_extensions import (
    SpecialVehicleExtensions, SirenUse, LightbarInUse, ResponseType,
)


def make_bsm(**overrides) -> BasicSafetyMessage:
    defaults = dict(
        msg_cnt=42,
        temp_id=0xDEADBEEF,
        sec_mark=12345,
        latitude=18.5204303,
        longitude=73.8567437,   # Pune, MH coordinates
        elevation=560.0,
        accuracy=PositionalAccuracy(semi_major_m=1.5, semi_minor_m=1.2, orientation_deg=45.0),
        speed_mps=22.3,
        heading_deg=87.5,
        vehicle_size=VehicleSize(width_cm=210, length_cm=620),
    )
    defaults.update(overrides)
    return BasicSafetyMessage(**defaults)


def test_bsm_msg_id_matches_j2735_standard():
    # basicSafetyMessage is msgID 20 per SAE J2735 DSRC message list
    assert BSM_MSG_ID == 20
    assert BasicSafetyMessage.MSG_ID == 20


def test_round_trip_without_special_vehicle_extensions():
    bsm = make_bsm()
    encoded = bsm.encode()
    decoded = BasicSafetyMessage.decode(encoded)

    assert decoded.msg_cnt == bsm.msg_cnt
    assert decoded.temp_id == bsm.temp_id
    assert decoded.sec_mark == bsm.sec_mark
    assert decoded.latitude == pytest.approx(bsm.latitude, abs=1e-6)
    assert decoded.longitude == pytest.approx(bsm.longitude, abs=1e-6)
    assert decoded.elevation == pytest.approx(bsm.elevation, abs=0.1)
    assert decoded.speed_mps == pytest.approx(bsm.speed_mps, abs=0.02)
    assert decoded.heading_deg == pytest.approx(bsm.heading_deg, abs=0.0125)
    assert decoded.vehicle_size.width_cm == bsm.vehicle_size.width_cm
    assert decoded.vehicle_size.length_cm == bsm.vehicle_size.length_cm
    assert decoded.special_vehicle_ext is None


def test_round_trip_with_special_vehicle_extensions():
    ext = SpecialVehicleExtensions(
        siren_use=SirenUse.IN_USE,
        lightbar_use=LightbarInUse.IN_USE,
        response_type=ResponseType.EMERGENCY,
    )
    bsm = make_bsm(special_vehicle_ext=ext)
    encoded = bsm.encode()
    decoded = BasicSafetyMessage.decode(encoded)

    assert decoded.special_vehicle_ext is not None
    assert decoded.special_vehicle_ext.siren_use == SirenUse.IN_USE
    assert decoded.special_vehicle_ext.lightbar_use == LightbarInUse.IN_USE
    assert decoded.special_vehicle_ext.is_actively_responding() is True


def test_msg_cnt_wraps_to_7_bits():
    bsm = make_bsm(msg_cnt=200)  # exceeds 7-bit range (0-127)
    decoded = BasicSafetyMessage.decode(bsm.encode())
    assert decoded.msg_cnt == 200 & 0x7F


def test_decode_rejects_wrong_msg_id():
    bsm = make_bsm()
    encoded = bytearray(bsm.encode())
    encoded[0] = 29  # SRM's msgId, not BSM's
    with pytest.raises(ValueError):
        BasicSafetyMessage.decode(bytes(encoded))


@pytest.mark.parametrize("lat,lon", [
    (18.5204303, 73.8567437),   # Pune
    (-33.8688, 151.2093),        # Sydney (negative lat)
    (40.7128, -74.0060),          # NYC (negative lon)
    (0.0, 0.0),                    # equator/prime meridian edge case
    (89.9999999, 179.9999999),    # near max range
    (-89.9999999, -179.9999999),  # near min range
])
def test_lat_lon_round_trip_precision(lat, lon):
    bsm = make_bsm(latitude=lat, longitude=lon)
    decoded = BasicSafetyMessage.decode(bsm.encode())
    assert decoded.latitude == pytest.approx(lat, abs=1e-6)
    assert decoded.longitude == pytest.approx(lon, abs=1e-6)


def test_speed_zero_and_max_round_trip():
    for speed in (0.0, 50.0, 163.8):
        bsm = make_bsm(speed_mps=speed)
        decoded = BasicSafetyMessage.decode(bsm.encode())
        assert decoded.speed_mps == pytest.approx(speed, abs=0.02)


def test_heading_wraps_correctly_at_boundary():
    for heading in (0.0, 90.0, 180.0, 270.0, 359.9875):
        bsm = make_bsm(heading_deg=heading)
        decoded = BasicSafetyMessage.decode(bsm.encode())
        assert decoded.heading_deg == pytest.approx(heading, abs=0.02)


def test_to_dict_includes_special_vehicle_extensions_when_present():
    ext = SpecialVehicleExtensions(siren_use=SirenUse.IN_USE, lightbar_use=LightbarInUse.IN_USE)
    bsm = make_bsm(special_vehicle_ext=ext)
    d = bsm.to_dict()
    assert "specialVehicleExtensions" in d
    assert d["specialVehicleExtensions"]["activelyResponding"] is True


def test_to_dict_omits_special_vehicle_extensions_when_absent():
    bsm = make_bsm()
    d = bsm.to_dict()
    assert "specialVehicleExtensions" not in d


def test_positional_accuracy_round_trip():
    acc = PositionalAccuracy(semi_major_m=2.5, semi_minor_m=1.8, orientation_deg=120.0)
    decoded = PositionalAccuracy.decode(acc.encode())
    assert decoded.semi_major_m == pytest.approx(2.5, abs=0.05)
    assert decoded.semi_minor_m == pytest.approx(1.8, abs=0.05)
    assert decoded.orientation_deg == pytest.approx(120.0, abs=0.01)
