"""Unit tests for SpecialVehicleExtensions packet serialization."""
import pytest

from helix_v2x.messages.special_vehicle_extensions import (
    SpecialVehicleExtensions, SirenUse, LightbarInUse, ResponseType, ResponderGroupAffected,
)


def test_encoded_size_is_two_bytes():
    ext = SpecialVehicleExtensions()
    assert len(ext.encode()) == 2 == SpecialVehicleExtensions.ENCODED_SIZE


def test_round_trip_default_values():
    ext = SpecialVehicleExtensions()
    decoded = SpecialVehicleExtensions.decode(ext.encode())
    assert decoded == ext


def test_round_trip_actively_responding_ambulance():
    ext = SpecialVehicleExtensions(
        siren_use=SirenUse.IN_USE,
        lightbar_use=LightbarInUse.IN_USE,
        response_type=ResponseType.EMERGENCY,
        responder_type=ResponderGroupAffected.EMS,
        multi_vehicle_response=False,
    )
    encoded = ext.encode()
    decoded = SpecialVehicleExtensions.decode(encoded)
    assert decoded == ext
    assert decoded.is_actively_responding() is True


def test_not_actively_responding_when_siren_off():
    ext = SpecialVehicleExtensions(siren_use=SirenUse.NOT_IN_USE, lightbar_use=LightbarInUse.IN_USE)
    assert ext.is_actively_responding() is False


def test_not_actively_responding_when_lightbar_off():
    ext = SpecialVehicleExtensions(siren_use=SirenUse.IN_USE, lightbar_use=LightbarInUse.NOT_IN_USE)
    assert ext.is_actively_responding() is False


@pytest.mark.parametrize("siren", list(SirenUse))
@pytest.mark.parametrize("lightbar", list(LightbarInUse))
def test_all_siren_lightbar_combinations_round_trip(siren, lightbar):
    ext = SpecialVehicleExtensions(siren_use=siren, lightbar_use=lightbar)
    decoded = SpecialVehicleExtensions.decode(ext.encode())
    assert decoded.siren_use == siren
    assert decoded.lightbar_use == lightbar


def test_multi_vehicle_response_flag_round_trips():
    ext_true = SpecialVehicleExtensions(multi_vehicle_response=True)
    ext_false = SpecialVehicleExtensions(multi_vehicle_response=False)
    assert SpecialVehicleExtensions.decode(ext_true.encode()).multi_vehicle_response is True
    assert SpecialVehicleExtensions.decode(ext_false.encode()).multi_vehicle_response is False


def test_decode_raises_on_truncated_data():
    with pytest.raises(ValueError):
        SpecialVehicleExtensions.decode(b"\x00")


def test_to_dict_reflects_active_state():
    ext = SpecialVehicleExtensions(siren_use=SirenUse.IN_USE, lightbar_use=LightbarInUse.IN_USE)
    d = ext.to_dict()
    assert d["sirenUse"] == "IN_USE"
    assert d["lightbarInUse"] == "IN_USE"
    assert d["activelyResponding"] is True
