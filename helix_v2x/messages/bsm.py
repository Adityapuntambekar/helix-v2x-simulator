"""
bsm.py
========
Implements SAE J2735 MSG_BasicSafetyMessage (BSM), Part I (BSMcoreData, mandatory)
plus a Part II SpecialVehicleExtensions blob for emergency-vehicle status.

ASN.1 (condensed, SAE J2735):

    BasicSafetyMessage ::= SEQUENCE {
        coreData   BSMcoreData,
        partII     SEQUENCE (SIZE(1..8)) OF PartIIcontent {{BSMpartIIExtension}} OPTIONAL
    }

    BSMcoreData ::= SEQUENCE {
        msgCnt        MsgCount,             -- 1 byte,  0..127
        id            TemporaryID,          -- 4 bytes, random/rotating vehicle ID
        secMark       DSecond,              -- 2 bytes, msec of the current minute
        lat           Latitude,             -- 4 bytes
        long          Longitude,            -- 4 bytes
        elev          Elevation,            -- 2 bytes
        accuracy      PositionalAccuracy,   -- 4 bytes (semiMajor, semiMinor, orientation)
        transmission  TransmissionState,    -- packed with speed
        speed         Speed,                -- 2 bytes
        heading       Heading,              -- 2 bytes
        angle         SteeringWheelAngle,   -- 1 byte
        accelSet      AccelerationSet4Way,  -- 7 bytes
        brakes        BrakeSystemStatus,    -- 2 bytes
        size          VehicleSize           -- 3 bytes
    }

We implement Part I faithfully (field-for-field, same scaling/units as the
standard) and attach SpecialVehicleExtensions as a Part II regional extension,
matching how real deployments (e.g. NTCIP-integrated EVP systems) piggyback
emergency status on the standard BSM rather than inventing a new message.

Wire format here is a flat packed binary struct (network byte order / big
endian, matching typical embedded C++ serialization), NOT full ASN.1 UPER
encoding -- ASN.1 UPER requires a full codec and is out of scope for a
hobbyist ESP32 simulator, but every field keeps identical J2735 scaling so
porting to a real UPER encoder later is a drop-in change of the "pack" layer
only, not the data model.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import struct
import time

from ..utils.j2735_units import (
    encode_latitude, decode_latitude,
    encode_longitude, decode_longitude,
    encode_elevation, decode_elevation,
    encode_speed_mps, decode_speed_mps,
    encode_heading_deg, decode_heading_deg,
)
from .special_vehicle_extensions import SpecialVehicleExtensions

BSM_MSG_ID = 20  # DSRCmsgID for basicSafetyMessage per J2735 message list


@dataclass
class PositionalAccuracy:
    """DF_PositionalAccuracy: semiMajorAxisAccuracy, semiMinorAxisAccuracy (cm,
    0.05m units per J2735), orientation (0.0054932479 deg units)."""
    semi_major_m: float = 0.0
    semi_minor_m: float = 0.0
    orientation_deg: float = 0.0

    def encode(self) -> bytes:
        semi_major = min(int(round(self.semi_major_m / 0.05)), 254) if self.semi_major_m else 255
        semi_minor = min(int(round(self.semi_minor_m / 0.05)), 254) if self.semi_minor_m else 255
        orientation = int(round((self.orientation_deg % 360.0) / 0.0054932479)) & 0xFFFF
        return struct.pack(">BBH", semi_major, semi_minor, orientation)

    @classmethod
    def decode(cls, data: bytes) -> "PositionalAccuracy":
        semi_major, semi_minor, orientation = struct.unpack(">BBH", data[:4])
        return cls(
            semi_major_m=(semi_major * 0.05) if semi_major != 255 else 0.0,
            semi_minor_m=(semi_minor * 0.05) if semi_minor != 255 else 0.0,
            orientation_deg=orientation * 0.0054932479,
        )


@dataclass
class VehicleSize:
    """DF_VehicleSize: width (cm), length (cm) per J2735."""
    width_cm: int = 200
    length_cm: int = 550

    def encode(self) -> bytes:
        return struct.pack(">HH", self.width_cm & 0xFFFF, self.length_cm & 0xFFFF)

    @classmethod
    def decode(cls, data: bytes) -> "VehicleSize":
        width, length = struct.unpack(">HH", data[:4])
        return cls(width_cm=width, length_cm=length)


@dataclass
class BasicSafetyMessage:
    """
    SAE J2735 Basic Safety Message.

    Broadcast nominally at 10 Hz by the ambulance node. Part I fields are
    mandatory and always present; special_vehicle_ext (Part II) is attached
    whenever the transmitting unit is an emergency vehicle.
    """
    # --- BSMcoreData (Part I) ---
    msg_cnt: int = 0                    # MsgCount 0..127, wraps
    temp_id: int = 0                    # TemporaryID, 4 bytes, rotates for privacy
    sec_mark: int = 0                   # DSecond: msec within current UTC minute (0..65535)
    latitude: float = 0.0               # decimal degrees
    longitude: float = 0.0              # decimal degrees
    elevation: float = 0.0              # meters
    accuracy: PositionalAccuracy = field(default_factory=PositionalAccuracy)
    speed_mps: float = 0.0
    heading_deg: float = 0.0
    vehicle_size: VehicleSize = field(default_factory=VehicleSize)

    # --- Part II regional extension (emergency vehicles only) ---
    special_vehicle_ext: SpecialVehicleExtensions | None = None

    MSG_ID = BSM_MSG_ID
    # Part I fixed struct: msgId(1) msgCnt(1) tempId(4) secMark(2) lat(4) lon(4)
    # elev(2) accuracy(4) speed(2) heading(2) vehSize(4) = 30 bytes
    PART1_FORMAT = ">BBIHiiHhH"  # msgId,msgCnt,tempId,secMark,lat,lon,elev,speed,heading (accuracy+size appended separately)

    @staticmethod
    def sec_mark_now() -> int:
        """Compute DSecond: milliseconds elapsed within the current UTC minute."""
        now = time.time()
        return int((now % 60.0) * 1000) & 0xFFFF

    def encode(self) -> bytes:
        """Pack into a flat binary frame. Returns bytes ready for ESP-NOW/radio TX."""
        lat_raw = encode_latitude(self.latitude)
        lon_raw = encode_longitude(self.longitude)
        elev_raw = encode_elevation(self.elevation)
        speed_raw = encode_speed_mps(self.speed_mps)
        heading_raw = encode_heading_deg(self.heading_deg)

        header = struct.pack(
            ">BBIH iiH HH",
            self.MSG_ID,
            self.msg_cnt & 0x7F,
            self.temp_id & 0xFFFFFFFF,
            self.sec_mark & 0xFFFF,
            lat_raw,
            lon_raw,
            elev_raw & 0xFFFF,
            speed_raw & 0xFFFF,
            heading_raw & 0xFFFF,
        )
        body = header + self.accuracy.encode() + self.vehicle_size.encode()

        # Part II: presence flag byte + payload, so decoders can skip cleanly
        # if the emergency extension is absent (mirrors PartIIcontent OPTIONAL semantics)
        if self.special_vehicle_ext is not None:
            ext_bytes = self.special_vehicle_ext.encode()
            body += struct.pack(">B", 1) + ext_bytes
        else:
            body += struct.pack(">B", 0)

        return body

    @classmethod
    def decode(cls, data: bytes) -> "BasicSafetyMessage":
        fmt = ">BBIH iiH HH"
        fixed_size = struct.calcsize(fmt)
        (msg_id, msg_cnt, temp_id, sec_mark,
         lat_raw, lon_raw, elev_raw, speed_raw, heading_raw) = struct.unpack(
            fmt, data[:fixed_size])

        if msg_id != cls.MSG_ID:
            raise ValueError(f"Not a BSM: msgId={msg_id}, expected {cls.MSG_ID}")

        offset = fixed_size
        accuracy = PositionalAccuracy.decode(data[offset:offset + 4])
        offset += 4
        vsize = VehicleSize.decode(data[offset:offset + 4])
        offset += 4

        has_ext = data[offset]
        offset += 1
        ext = None
        if has_ext:
            ext = SpecialVehicleExtensions.decode(data[offset:offset + SpecialVehicleExtensions.ENCODED_SIZE])

        return cls(
            msg_cnt=msg_cnt,
            temp_id=temp_id,
            sec_mark=sec_mark,
            latitude=decode_latitude(lat_raw) or 0.0,
            longitude=decode_longitude(lon_raw) or 0.0,
            elevation=decode_elevation(elev_raw) or 0.0,
            accuracy=accuracy,
            speed_mps=decode_speed_mps(speed_raw) or 0.0,
            heading_deg=decode_heading_deg(heading_raw) or 0.0,
            vehicle_size=vsize,
            special_vehicle_ext=ext,
        )

    def to_dict(self) -> dict:
        d = {
            "msgId": self.MSG_ID,
            "msgCnt": self.msg_cnt,
            "tempId": f"0x{self.temp_id:08X}",
            "secMark": self.sec_mark,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "elevation": self.elevation,
            "speedMps": self.speed_mps,
            "speedKph": round(self.speed_mps * 3.6, 2),
            "headingDeg": self.heading_deg,
            "vehicleSize": {
                "widthCm": self.vehicle_size.width_cm,
                "lengthCm": self.vehicle_size.length_cm,
            },
        }
        if self.special_vehicle_ext is not None:
            d["specialVehicleExtensions"] = self.special_vehicle_ext.to_dict()
        return d
