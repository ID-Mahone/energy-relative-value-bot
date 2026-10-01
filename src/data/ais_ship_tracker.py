"""AIS ship tracker: aisstream.io live stream + NMEA (AIVDM) history → point-in-time record log for LNG carriers.

Alt-data module 3 (branch ``feature/ais-lng-tracker``, DOCUMENTATION.md §4q). **Data layer only**: no price or
return is read here. The unloading-event metric that consumes the record log lives in
``src.features.lng_supply_metrics``; the terminal geofences in ``src.data.lng_terminal_registry``.

Sources
-------
* **Live - aisstream.io** WebSocket ``wss://stream.aisstream.io/v0/stream`` (terrestrial AIS from volunteer receivers,
  free, *no history*). The subscription ``{"APIKey", "BoundingBoxes", "FiltersShipMMSI", "FilterMessageTypes"}`` must
  be sent within 3 s of the connect; boxes are ``[[lat, lon], [lat, lon]]`` corners; ≤ 200 MMSI filters, one
  subscription update per second, three connections per account. The key is read **only** from ``AISSTREAM_API_KEY``,
  inserted into the subscription at send time and never logged, cached or written (``Subscription.redacted``). An
  answer ``{"error": …}`` (invalid key or subscription) stops the stream (exit 4); an invalid key was also observed to be
  dropped silently (2026-10-01: connection closed without a frame) - after ``EMPTY_SESSION_ALERT`` consecutive
  connections without a single message an error names the key (the stream keeps retrying with backoff ≤ 300 s, since a
  network fault looks the same). Messages used: ``PositionReport``
  (AIS types 1/2/3) and ``ShipStaticData`` (type 5); ``MetaData.time_utc`` (``"2024-12-09 02:27:43.237370229 +0000
  UTC"``) is the aggregator's receipt time.
* **History - NMEA 0183 AIVDM/AIVDO** sentences (any talker ``!xxVDM``), incl. NMEA 4.10 tag blocks
  (``\\c:<unix time>*hh\\``), checksums, multi-sentence type 5 (fragments expire after ``fragment_timeout_s``). This is
  the interchange format of commercial AIS extracts; there is **no free ship-level AIS archive for the NW-European LNG
  terminals** (the Danish Maritime Authority and NOAA archives cover other waters), so a backtest needs a purchased
  extract - or the forward log recorded here from the first live run on.

Fields extracted (per message)
------------------------------
Position (types 1/2/3): ``mmsi``, ``latitude`` / ``longitude`` (lat 91 / lon 181 = not available → None),
``speed_over_ground`` (kn, 102.3 → None), ``course_over_ground``, ``true_heading`` (511 → None), ``nav_status``.
Static & voyage (type 5): ``mmsi``, ``imo``, ``ship_name``, ``call_sign``, ``ship_type``, dimensions A/B/C/D (→ length
overall A + B, beam C + D), ``current_draft`` (static draught in m, resolution 0.1 m, 0 → None), ``destination_port``,
``eta_utc`` (month/day/hour/minute without a year: resolved to the occurrence nearest to the receipt time; 0 / 24 / 60
= not available → None). Draught, destination and ETA are **entered by the crew** and updated irregularly - the
feature layer measures how often they are.

Causal timing
-------------
Every record carries ``received_at_utc`` - the *measured* moment this process received it (live) or the tag-block /
``time_utc`` receipt stamp of a replayed record (``source`` ends in ``_replay``). It is the only availability time a
decision may use. ``station_time_utc`` (aggregator / receiver stamp) is the event time of positions; a station stamp
more than ``max_station_skew_s`` *after* the receipt is refused (clock error).

Recording filter (frozen in ``IngestSpec``, part of the feature-spec hash)
-------------------------------------------------------------------------
The stream carries every vessel in the approach boxes; the log keeps what the unloading metric needs:
* positions of tankers (AIS type 80-89) within ``watch_radius_m`` (5 km) of a registered berth, at most one per
  ``position_min_interval_s`` (60 s) per vessel - except geofence transitions (enter / leave a terminal), which are
  always kept - and positions of *any* vessel inside a berth geofence (diagnostics: LNG calls broadcasting a
  non-tanker type);
* static reports of tankers and of every vessel seen inside a berth geofence in the last ``follow_up_hours``, on any
  change of the static signature or at least every ``static_heartbeat_s`` (30 min) - the heartbeat proves "draught
  not updated" as opposed to "not heard".
A second, *follow-up* subscription (global box, MMSI filter) listens to tankers for ``follow_up_hours`` (72 h) after
they left a berth, because crews often update the draught only after departure. A global box is never sent without
an MMSI filter (that would be the world firehose).

Storage
-------
``data/ais/records/<YYYY-MM-DD>.jsonl`` (UTC day of receipt; append + fsync; a truncated last line is skipped,
corruption elsewhere raises; failed writes stay buffered) - gitignored. **Not reproducible**: the log is the only
record of the live stream (vintage) - back it up.

Usage::

    AISSTREAM_API_KEY=… python3 -m src.data.ais_ship_tracker --stream             # live, runs until stopped
    python3 -m src.data.ais_ship_tracker --subscription                           # print the subscription (redacted)
    python3 -m src.data.ais_ship_tracker --replay-nmea extract.nmea --record-dir data/ais/replay
    python3 -m src.data.ais_ship_tracker --parse-json cached_messages.jsonl        # offline aisstream payloads
    python3 -m src.data.ais_ship_tracker --stats                                  # summary of the record log
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import math
import os
import re
import sys
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Final, Protocol

import pandas as pd

from src.data.lng_terminal_registry import (
    SHIP_TYPE_FILTER_TANKER,
    SHIP_TYPE_FILTERS,
    BoundingBox,
    approach_boxes,
    distance_to_nearest_berth_m,
    is_lng_candidate_ship_type,
    locate,
    normalise_ship_name,
    valid_coordinate,
)

logger = logging.getLogger(__name__)

AISSTREAM_URL: Final[str] = "wss://stream.aisstream.io/v0/stream"
API_KEY_ENV: Final[str] = "AISSTREAM_API_KEY"
SUBSCRIBE_DEADLINE_S: Final[float] = 3.0
EMPTY_SESSION_ALERT: Final[int] = 5      # consecutive connections closed before the first message → key/subscription?
MAX_MMSI_FILTER: Final[int] = 200
GLOBAL_BOX: Final[BoundingBox] = BoundingBox(-90.0, -180.0, 90.0, 180.0)
POSITION_MESSAGE: Final[str] = "PositionReport"
STATIC_MESSAGE: Final[str] = "ShipStaticData"
POSITION_TYPES: Final[frozenset[int]] = frozenset({1, 2, 3})
STATIC_TYPE: Final[int] = 5

DATA_DIR: Final[Path] = Path(__file__).resolve().parents[2] / "data" / "ais"
RECORD_DIR: Final[Path] = DATA_DIR / "records"

SOURCE_AISSTREAM: Final[str] = "aisstream"
SOURCE_AISSTREAM_REPLAY: Final[str] = "aisstream_replay"
SOURCE_NMEA: Final[str] = "nmea"
SOURCE_NMEA_REPLAY: Final[str] = "nmea_replay"
SOURCES: Final[frozenset[str]] = frozenset({SOURCE_AISSTREAM, SOURCE_AISSTREAM_REPLAY, SOURCE_NMEA, SOURCE_NMEA_REPLAY})

EXIT_OK: Final[int] = 0
EXIT_CONFIG: Final[int] = 2
EXIT_PARTIAL: Final[int] = 3
EXIT_AUTH: Final[int] = 4


class AisPayloadError(ValueError):
    """A single message is malformed (bad JSON, checksum, bit length, clock) - counted and skipped, never fatal."""


class AisStreamAuthError(RuntimeError):
    """The stream answered ``{"error": …}`` (invalid key or subscription) - fatal for the stream."""


class AisConfigError(ValueError):
    """Missing API key or an invalid subscription."""


class AisLogError(ValueError):
    """The record log is corrupt (a bad line other than a truncated last line)."""


class AisStreamSilentError(RuntimeError):
    """No message for longer than the silence timeout - the connection is recycled."""


def utc_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def _as_utc(value: object) -> pd.Timestamp:
    ts = pd.Timestamp(value)  # type: ignore[arg-type]
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


# ---------------------------------------------------------------------------------------------------------------------
# Specification of the recording layer (frozen; hashed into the feature specification)
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class IngestSpec:
    """What the live recorder keeps (see module docstring). ``sha256()`` enters ``LngSupplySpec``."""

    version: str = "ais-ingest-v1-2026-10-01"
    message_types: tuple[str, ...] = (POSITION_MESSAGE, STATIC_MESSAGE)
    watch_radius_m: float = 5_000.0
    position_min_interval_s: float = 60.0
    static_heartbeat_s: float = 1_800.0
    follow_up_hours: float = 72.0
    max_follow_up_mmsis: int = MAX_MMSI_FILTER
    fragment_timeout_s: float = 60.0
    max_station_skew_s: float = 300.0
    ship_type_filter: str = SHIP_TYPE_FILTER_TANKER

    def __post_init__(self) -> None:
        if set(self.message_types) != {POSITION_MESSAGE, STATIC_MESSAGE}:
            raise AisConfigError("Nur PositionReport + ShipStaticData werden abonniert.")
        if self.watch_radius_m < 1_000.0 or self.position_min_interval_s <= 0 or self.static_heartbeat_s <= 0:
            raise AisConfigError("watch_radius_m ≥ 1 km, Intervalle > 0 verlangt.")
        if not 0 < self.max_follow_up_mmsis <= MAX_MMSI_FILTER or self.follow_up_hours <= 0:
            raise AisConfigError(f"Follow-up: 1 … {MAX_MMSI_FILTER} MMSI, Dauer > 0.")
        if self.fragment_timeout_s <= 0 or self.max_station_skew_s < 0:
            raise AisConfigError("fragment_timeout_s > 0, max_station_skew_s ≥ 0 verlangt.")
        if self.ship_type_filter not in SHIP_TYPE_FILTERS:
            raise AisConfigError(f"Unbekannter Schiffstyp-Filter {self.ship_type_filter!r}.")

    def sha256(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


INGEST_SPEC: Final[IngestSpec] = IngestSpec()


# ---------------------------------------------------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------------------------------------------------
def _iso(ts: pd.Timestamp | None) -> str | None:
    return None if ts is None else ts.isoformat()


def _opt_ts(value: object) -> pd.Timestamp | None:
    return None if value is None else _as_utc(value)


def _opt_float(value: object) -> float | None:
    if value is None:
        return None
    number = float(value)  # type: ignore[arg-type]
    return number if math.isfinite(number) else None


def _opt_int(value: object) -> int | None:
    return None if value is None else int(value)  # type: ignore[call-overload]


@dataclass(frozen=True, slots=True)
class AisPosition:
    """Position report (AIS types 1/2/3). ``received_at_utc`` is the availability time."""

    kind: ClassVar[str] = "position"
    mmsi: int
    msg_type: int
    received_at_utc: pd.Timestamp
    station_time_utc: pd.Timestamp | None
    latitude: float | None
    longitude: float | None
    speed_over_ground: float | None
    course_over_ground: float | None
    true_heading: int | None
    nav_status: int | None
    ship_name: str | None
    source: str

    @property
    def event_time_utc(self) -> pd.Timestamp:
        """Best estimate of when the vessel was at the position (station stamp, else receipt)."""
        return self.station_time_utc if self.station_time_utc is not None else self.received_at_utc

    @property
    def has_position(self) -> bool:
        return valid_coordinate(self.latitude, self.longitude)

    def to_record(self) -> dict[str, Any]:
        return {"kind": self.kind, "mmsi": self.mmsi, "msg_type": self.msg_type,
                "received_at_utc": _iso(self.received_at_utc), "station_time_utc": _iso(self.station_time_utc),
                "latitude": self.latitude, "longitude": self.longitude,
                "speed_over_ground": self.speed_over_ground, "course_over_ground": self.course_over_ground,
                "true_heading": self.true_heading, "nav_status": self.nav_status, "ship_name": self.ship_name,
                "source": self.source}

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> AisPosition:
        return cls(int(record["mmsi"]), int(record["msg_type"]), _as_utc(record["received_at_utc"]),
                   _opt_ts(record.get("station_time_utc")), _opt_float(record.get("latitude")),
                   _opt_float(record.get("longitude")), _opt_float(record.get("speed_over_ground")),
                   _opt_float(record.get("course_over_ground")), _opt_int(record.get("true_heading")),
                   _opt_int(record.get("nav_status")), record.get("ship_name"), str(record["source"]))


@dataclass(frozen=True, slots=True)
class AisStatic:
    """Static and voyage related data (AIS type 5). ``current_draft`` in metres (None = not available)."""

    kind: ClassVar[str] = "static"
    mmsi: int
    msg_type: int
    received_at_utc: pd.Timestamp
    station_time_utc: pd.Timestamp | None
    imo: int | None
    call_sign: str | None
    ship_name: str | None
    ship_type: int | None
    dim_a: int | None
    dim_b: int | None
    dim_c: int | None
    dim_d: int | None
    current_draft: float | None
    destination_port: str | None
    eta_raw: tuple[int, int, int, int] | None
    eta_utc: pd.Timestamp | None
    source: str

    @property
    def event_time_utc(self) -> pd.Timestamp:
        return self.station_time_utc if self.station_time_utc is not None else self.received_at_utc

    @property
    def loa_m(self) -> float | None:
        """Length overall = A + B (None if either is 0 / not available)."""
        if not self.dim_a or not self.dim_b:
            return None
        return float(self.dim_a + self.dim_b)

    @property
    def beam_m(self) -> float | None:
        if not self.dim_c or not self.dim_d:
            return None
        return float(self.dim_c + self.dim_d)

    def signature(self) -> tuple[Any, ...]:
        """Everything a heartbeat would not add information to."""
        return (self.imo, self.call_sign, self.ship_name, self.ship_type, self.dim_a, self.dim_b, self.dim_c,
                self.dim_d, self.current_draft, self.destination_port, self.eta_raw)

    def to_record(self) -> dict[str, Any]:
        return {"kind": self.kind, "mmsi": self.mmsi, "msg_type": self.msg_type,
                "received_at_utc": _iso(self.received_at_utc), "station_time_utc": _iso(self.station_time_utc),
                "imo": self.imo, "call_sign": self.call_sign, "ship_name": self.ship_name,
                "ship_type": self.ship_type, "dim_a": self.dim_a, "dim_b": self.dim_b, "dim_c": self.dim_c,
                "dim_d": self.dim_d, "current_draft": self.current_draft, "destination_port": self.destination_port,
                "eta_raw": list(self.eta_raw) if self.eta_raw is not None else None, "eta_utc": _iso(self.eta_utc),
                "source": self.source}

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> AisStatic:
        eta_raw = record.get("eta_raw")
        return cls(int(record["mmsi"]), int(record["msg_type"]), _as_utc(record["received_at_utc"]),
                   _opt_ts(record.get("station_time_utc")), _opt_int(record.get("imo")), record.get("call_sign"),
                   record.get("ship_name"), _opt_int(record.get("ship_type")), _opt_int(record.get("dim_a")),
                   _opt_int(record.get("dim_b")), _opt_int(record.get("dim_c")), _opt_int(record.get("dim_d")),
                   _opt_float(record.get("current_draft")), record.get("destination_port"),
                   tuple(int(v) for v in eta_raw) if eta_raw is not None else None,  # type: ignore[arg-type]
                   _opt_ts(record.get("eta_utc")), str(record["source"]))


AisRecord = AisPosition | AisStatic


def record_from_dict(record: Mapping[str, Any]) -> AisRecord:
    """Inverse of ``to_record``.

    Raises:
        AisLogError: unknown ``kind`` or a missing / invalid field.
    """
    try:
        if record["kind"] == AisPosition.kind:
            return AisPosition.from_record(record)
        if record["kind"] == AisStatic.kind:
            return AisStatic.from_record(record)
    except (KeyError, TypeError, ValueError) as exc:
        raise AisLogError(f"Ungültiger AIS-Record ({exc}).") from None
    raise AisLogError(f"Unbekannte Record-Art {record.get('kind')!r}.")


# ---------------------------------------------------------------------------------------------------------------------
# Field semantics shared by both decoders (ITU-R M.1371-5)
# ---------------------------------------------------------------------------------------------------------------------
def _clean_text(text: str | None) -> str | None:
    if text is None:
        return None
    cleaned = " ".join(text.replace("@", " ").split())
    return cleaned or None


def _lat(value: float) -> float | None:
    return None if value == 91.0 or not -90.0 <= value <= 90.0 else round(value, 6)


def _lon(value: float) -> float | None:
    return None if value == 181.0 or not -180.0 <= value <= 180.0 else round(value, 6)


def _sog(value: float) -> float | None:
    return None if value >= 102.3 or value < 0 else round(value, 1)


def _cog(value: float) -> float | None:
    return None if value >= 360.0 or value < 0 else round(value, 1)


def _heading(value: int) -> int | None:
    return None if value == 511 or not 0 <= value <= 359 else value


def _draught(value: float) -> float | None:
    return None if value <= 0 else round(value, 1)


def _positive(value: int | None) -> int | None:
    return value if value else None


def resolve_eta(month: int, day: int, hour: int, minute: int, reference: pd.Timestamp) -> pd.Timestamp | None:
    """AIS ETA (no year) → UTC timestamp nearest to ``reference``; None if any field is 'not available' or invalid."""
    if not (1 <= month <= 12 and 1 <= day <= 31 and 0 <= hour <= 23 and 0 <= minute <= 59):
        return None
    candidates: list[pd.Timestamp] = []
    for year in (reference.year - 1, reference.year, reference.year + 1):
        try:
            candidates.append(pd.Timestamp(year=year, month=month, day=day, hour=hour, minute=minute, tz="UTC"))
        except ValueError:
            continue
    if not candidates:
        return None
    return min(candidates, key=lambda ts: (abs((ts - reference).total_seconds()), ts < reference))


def _check_skew(station: pd.Timestamp | None, received: pd.Timestamp, spec: IngestSpec) -> None:
    if station is not None and (station - received).total_seconds() > spec.max_station_skew_s:
        raise AisPayloadError(f"Stationszeit {station.isoformat()} liegt nach dem Empfang {received.isoformat()}.")


# ---------------------------------------------------------------------------------------------------------------------
# aisstream.io JSON
# ---------------------------------------------------------------------------------------------------------------------
def parse_time_utc(text: str) -> pd.Timestamp:
    """``"2024-12-09 02:27:43.237370229 +0000 UTC"`` (Go time format of aisstream) → UTC timestamp.

    Raises:
        AisPayloadError: unparseable stamp.
    """
    cleaned = text.strip()
    if cleaned.endswith(" UTC"):
        cleaned = cleaned[: -len(" UTC")]
    try:
        return _as_utc(cleaned)
    except (ValueError, TypeError) as exc:
        raise AisPayloadError(f"time_utc {text!r} nicht lesbar ({exc}).") from None


def _meta(meta: Mapping[str, Any], *names: str) -> Any:
    for name in names:
        if name in meta:
            return meta[name]
    return None


def parse_aisstream_message(payload: str | bytes, received_at_utc: pd.Timestamp, *,
                            source: str = SOURCE_AISSTREAM, spec: IngestSpec = INGEST_SPEC) -> AisRecord | None:
    """One aisstream.io message → record; None for other message types or ``Valid = false``.

    Raises:
        AisStreamAuthError: the payload is an error answer (``{"error": …}``).
        AisPayloadError: malformed payload.
    """
    try:
        text = payload.decode("utf-8") if isinstance(payload, bytes) else payload
        obj = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AisPayloadError(f"Kein JSON ({exc}).") from None
    if not isinstance(obj, dict):
        raise AisPayloadError("Nachricht ist kein JSON-Objekt.")
    if "error" in obj:
        raise AisStreamAuthError(f"aisstream.io: {obj['error']}")
    message_type = obj.get("MessageType")
    if message_type not in (POSITION_MESSAGE, STATIC_MESSAGE):
        return None
    meta = obj.get("MetaData")
    body = obj.get("Message", {}).get(message_type) if isinstance(obj.get("Message"), dict) else None
    if not isinstance(meta, dict) or not isinstance(body, dict):
        raise AisPayloadError(f"{message_type}: MetaData/Message fehlt.")
    try:
        mmsi = int(_meta(meta, "MMSI") if _meta(meta, "MMSI") is not None else body["UserID"])
        if "UserID" in body and int(body["UserID"]) != mmsi:
            raise AisPayloadError(f"MMSI {mmsi} ≠ UserID {body['UserID']}.")
        if not body.get("Valid", True):
            return None
        stamp = _meta(meta, "time_utc", "TimeUtc")
        station = parse_time_utc(stamp) if isinstance(stamp, str) else None
        _check_skew(station, received_at_utc, spec)
        ship_name = _clean_text(_meta(meta, "ShipName"))
        if message_type == POSITION_MESSAGE:
            msg_id = int(body.get("MessageID", 1))
            if msg_id not in POSITION_TYPES:
                return None
            return AisPosition(
                mmsi, msg_id, received_at_utc, station, _lat(float(body["Latitude"])), _lon(float(body["Longitude"])),
                _sog(float(body["Sog"])), _cog(float(body["Cog"])), _heading(int(body["TrueHeading"])),
                int(body["NavigationalStatus"]), ship_name, source)
        eta = body.get("Eta") or {}
        raw = (int(eta.get("Month", 0)), int(eta.get("Day", 0)), int(eta.get("Hour", 24)), int(eta.get("Minute", 60)))
        dims = body.get("Dimension") or {}
        return AisStatic(
            mmsi, STATIC_TYPE, received_at_utc, station, _positive(int(body.get("ImoNumber", 0))),
            _clean_text(body.get("CallSign")), _clean_text(body.get("Name")) or ship_name,
            _positive(int(body.get("Type", 0))), _positive(int(dims.get("A", 0))), _positive(int(dims.get("B", 0))),
            _positive(int(dims.get("C", 0))), _positive(int(dims.get("D", 0))),
            _draught(float(body.get("MaximumStaticDraught", 0.0))), _clean_text(body.get("Destination")),
            raw, resolve_eta(*raw, received_at_utc), source)
    except AisPayloadError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise AisPayloadError(f"{message_type}: Feld fehlt oder ungültig ({exc!r}).") from None


# ---------------------------------------------------------------------------------------------------------------------
# NMEA 0183 AIVDM / AIVDO
# ---------------------------------------------------------------------------------------------------------------------
_SENTENCE = re.compile(r"^!([A-Z]{2})(VDM|VDO),([1-9]),([1-9]),(\d?),([ABab12]?),([0-9:;<=>?@A-W`a-w]*),([0-5])\*"
                       r"([0-9A-Fa-f]{2})$")
_SIXBIT_TEXT: Final[str] = "@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_ !\"#$%&'()*+,-./0123456789:;<=>?"


def nmea_checksum(body: str) -> int:
    """XOR of all characters between the leading '!'/'$'/'\\' and the '*'."""
    value = 0
    for char in body:
        value ^= ord(char)
    return value


def split_tag_block(line: str) -> tuple[dict[str, str], str]:
    """``\\c:1700000000,s:rcv*hh\\!AIVDM…`` → (tags, sentence). A tag block with a bad checksum is refused.

    Raises:
        AisPayloadError: malformed tag block or checksum.
    """
    text = line.strip()
    if not text.startswith("\\"):
        return {}, text
    end = text.find("\\", 1)
    if end < 0:
        raise AisPayloadError("Tag-Block ohne Abschluss.")
    block, sentence = text[1:end], text[end + 1:]
    if "*" not in block:
        raise AisPayloadError("Tag-Block ohne Prüfsumme.")
    content, checksum = block.rsplit("*", 1)
    try:
        if nmea_checksum(content) != int(checksum, 16):
            raise AisPayloadError("Tag-Block-Prüfsumme falsch.")
    except ValueError:
        raise AisPayloadError("Tag-Block-Prüfsumme nicht lesbar.") from None
    tags: dict[str, str] = {}
    for item in content.split(","):
        if ":" in item:
            key, value = item.split(":", 1)
            tags[key] = value
    return tags, sentence


def tag_block_time(tags: Mapping[str, str]) -> pd.Timestamp | None:
    """``c:`` = receiver UNIX time in seconds (milliseconds if > 10¹¹)."""
    if "c" not in tags:
        return None
    try:
        value = float(tags["c"])
    except ValueError:
        raise AisPayloadError(f"Tag c:{tags['c']!r} nicht lesbar.") from None
    unit = "ms" if value > 1e11 else "s"
    return pd.Timestamp(value, unit=unit, tz="UTC")


def _armor_to_bits(payload: str, fill_bits: int) -> tuple[int, int]:
    value = 0
    for char in payload:
        code = ord(char) - 48
        if code > 40:
            code -= 8
        if not 0 <= code < 64:
            raise AisPayloadError(f"Ungültiges Payload-Zeichen {char!r}.")
        value = (value << 6) | code
    nbits = 6 * len(payload) - fill_bits
    return value >> fill_bits, nbits


class _Bits:
    """Big-endian bit reader over the decoded payload."""

    __slots__ = ("value", "nbits")

    def __init__(self, value: int, nbits: int) -> None:
        self.value = value
        self.nbits = nbits

    def uint(self, start: int, length: int) -> int:
        if start + length > self.nbits:
            raise AisPayloadError(f"Bitfeld {start}+{length} > {self.nbits} Bits.")
        return (self.value >> (self.nbits - start - length)) & ((1 << length) - 1)

    def sint(self, start: int, length: int) -> int:
        raw = self.uint(start, length)
        return raw - (1 << length) if raw & (1 << (length - 1)) else raw

    def text(self, start: int, length: int) -> str:
        return "".join(_SIXBIT_TEXT[self.uint(start + i, 6)] for i in range(0, length, 6))


def _decode_position(bits: _Bits, msg_type: int, received: pd.Timestamp, station: pd.Timestamp | None,
                     source: str) -> AisPosition:
    if bits.nbits < 168:
        raise AisPayloadError(f"Typ {msg_type}: {bits.nbits} < 168 Bits.")
    return AisPosition(
        mmsi=bits.uint(8, 30), msg_type=msg_type, received_at_utc=received, station_time_utc=station,
        latitude=_lat(bits.sint(89, 27) / 600_000.0), longitude=_lon(bits.sint(61, 28) / 600_000.0),
        speed_over_ground=_sog(bits.uint(50, 10) / 10.0), course_over_ground=_cog(bits.uint(116, 12) / 10.0),
        true_heading=_heading(bits.uint(128, 9)), nav_status=bits.uint(38, 4), ship_name=None, source=source)


def _decode_static(bits: _Bits, received: pd.Timestamp, station: pd.Timestamp | None, source: str) -> AisStatic:
    if bits.nbits < 420:
        raise AisPayloadError(f"Typ 5: {bits.nbits} < 420 Bits.")
    raw = (bits.uint(274, 4), bits.uint(278, 5), bits.uint(283, 5), bits.uint(288, 6))
    return AisStatic(
        mmsi=bits.uint(8, 30), msg_type=STATIC_TYPE, received_at_utc=received, station_time_utc=station,
        imo=_positive(bits.uint(40, 30)), call_sign=_clean_text(bits.text(70, 42)),
        ship_name=_clean_text(bits.text(112, 120)), ship_type=_positive(bits.uint(232, 8)),
        dim_a=_positive(bits.uint(240, 9)), dim_b=_positive(bits.uint(249, 9)), dim_c=_positive(bits.uint(258, 6)),
        dim_d=_positive(bits.uint(264, 6)), current_draft=_draught(bits.uint(294, 8) / 10.0),
        destination_port=_clean_text(bits.text(302, min(120, (bits.nbits - 302) // 6 * 6))),
        eta_raw=raw, eta_utc=resolve_eta(*raw, received), source=source)


@dataclass(slots=True)
class _Pending:
    fragments: dict[int, str]
    total: int
    fill_bits: int
    first_received: pd.Timestamp
    station: pd.Timestamp | None


class NmeaAssembler:
    """Stateful AIVDM/AIVDO decoder: checksum, tag blocks, multi-sentence messages, fragment expiry.

    Only message types 1, 2, 3 and 5 are decoded; every other type returns None (counted as ``ignored_type``).
    """

    def __init__(self, spec: IngestSpec = INGEST_SPEC) -> None:
        self.spec = spec
        self._pending: dict[tuple[str, str, int], _Pending] = {}
        self.counters: Counter[str] = Counter()

    def _expire(self, now: pd.Timestamp) -> None:
        limit = pd.Timedelta(seconds=self.spec.fragment_timeout_s)
        for key in [k for k, p in self._pending.items() if now - p.first_received > limit]:
            del self._pending[key]
            self.counters["fragment_expired"] += 1

    def feed(self, line: str, received_at_utc: pd.Timestamp | None = None, *,
             replay: bool = False) -> AisRecord | None:
        """Decode one line. ``replay``: the tag-block time is the receipt time (required for replays).

        Raises:
            AisPayloadError: malformed sentence, checksum, tag block or missing replay time.
        """
        tags, sentence = split_tag_block(line)
        station = tag_block_time(tags)
        if replay:
            if station is None:
                raise AisPayloadError("Replay ohne Tag-Block-Zeit (c:) - Empfangszeit unbekannt.")
            received, source = station, SOURCE_NMEA_REPLAY
        else:
            received, source = (received_at_utc if received_at_utc is not None else utc_now()), SOURCE_NMEA
        _check_skew(station, received, self.spec)
        match = _SENTENCE.match(sentence)
        if match is None:
            raise AisPayloadError(f"Kein AIVDM/AIVDO-Satz: {sentence[:40]!r}.")
        talker, formatter, total_s, number_s, seq_id, _channel, payload, fill_s, checksum = match.groups()
        if nmea_checksum(sentence[1:sentence.rindex("*")]) != int(checksum, 16):
            raise AisPayloadError("NMEA-Prüfsumme falsch.")
        total, number, fill = int(total_s), int(number_s), int(fill_s)
        if number > total:
            raise AisPayloadError(f"Fragment {number} > {total}.")
        self._expire(received)
        if total > 1:
            key = (talker + formatter, seq_id, total)
            pending = self._pending.get(key)
            if pending is None or number == 1 and 1 in pending.fragments:
                pending = _Pending({}, total, 0, received, station)
                self._pending[key] = pending
            pending.fragments[number] = payload
            if number == total:
                pending.fill_bits = fill
            if len(pending.fragments) < total:
                return None
            del self._pending[key]
            payload = "".join(pending.fragments[i] for i in range(1, total + 1))
            fill, station = pending.fill_bits, pending.station if pending.station is not None else station
        value, nbits = _armor_to_bits(payload, fill)
        bits = _Bits(value, nbits)
        if nbits < 38:
            raise AisPayloadError(f"Nachricht zu kurz ({nbits} Bits).")
        msg_type = bits.uint(0, 6)
        if msg_type in POSITION_TYPES:
            return _decode_position(bits, msg_type, received, station, source)
        if msg_type == STATIC_TYPE:
            return _decode_static(bits, received, station, source)
        self.counters["ignored_type"] += 1
        return None


# ---------------------------------------------------------------------------------------------------------------------
# Recording filter
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(slots=True)
class _VesselState:
    ship_type: int | None = None
    terminal_id: str | None = None
    last_inside_at: pd.Timestamp | None = None
    left_at: pd.Timestamp | None = None
    last_position_written: pd.Timestamp | None = None
    last_static_written: pd.Timestamp | None = None
    last_static_signature: tuple[Any, ...] | None = None
    last_seen: pd.Timestamp | None = None


class RecordingFilter:
    """Decides which records enter the log (module docstring) and which MMSIs the follow-up stream tracks."""

    PRUNE_EVERY: ClassVar[int] = 50_000

    def __init__(self, spec: IngestSpec = INGEST_SPEC) -> None:
        self.spec = spec
        self._state: dict[int, _VesselState] = {}
        self.counters: Counter[str] = Counter()
        self._seen = 0

    def _prune(self, now: pd.Timestamp) -> None:
        """Forget vessels silent for longer than the follow-up window + 1 day (bounded memory, 24/7)."""
        horizon = now - pd.Timedelta(hours=self.spec.follow_up_hours + 24.0)
        stale = [m for m, s in self._state.items() if s.last_seen is not None and s.last_seen < horizon]
        for mmsi in stale:
            del self._state[mmsi]
        self.counters["pruned"] += len(stale)

    def _tanker(self, state: _VesselState) -> bool:
        return is_lng_candidate_ship_type(state.ship_type, self.spec.ship_type_filter)

    def _recent_visitor(self, state: _VesselState, now: pd.Timestamp) -> bool:
        return state.last_inside_at is not None and \
            now - state.last_inside_at <= pd.Timedelta(hours=self.spec.follow_up_hours)

    def admit(self, record: AisRecord) -> bool:
        now = record.received_at_utc
        self._seen += 1
        if self._seen % self.PRUNE_EVERY == 0:
            self._prune(now)
        state = self._state.setdefault(record.mmsi, _VesselState())
        state.last_seen = now
        if isinstance(record, AisStatic):
            if record.ship_type is not None:
                state.ship_type = record.ship_type
            if not (self._tanker(state) or self._recent_visitor(state, now)):
                self.counters["static_dropped"] += 1
                return False
            signature = record.signature()
            due = state.last_static_written is None or \
                (now - state.last_static_written).total_seconds() >= self.spec.static_heartbeat_s
            if signature == state.last_static_signature and not due:
                self.counters["static_rate_limited"] += 1
                return False
            state.last_static_written, state.last_static_signature = now, signature
            self.counters["static_written"] += 1
            return True
        if not record.has_position:
            self.counters["position_invalid"] += 1
            return False
        hit = locate(record.latitude, record.longitude)
        terminal_id = hit.terminal.terminal_id if hit is not None else None
        transition = terminal_id != state.terminal_id
        if transition and terminal_id is None:
            state.left_at = now
        state.terminal_id = terminal_id
        if hit is not None:
            state.last_inside_at = now
        near = distance_to_nearest_berth_m(record.latitude, record.longitude) <= self.spec.watch_radius_m
        relevant = hit is not None or (self._tanker(state) and near) or \
            (transition and (self._tanker(state) or self._recent_visitor(state, now)))
        if not relevant:
            self.counters["position_dropped"] += 1
            return False
        if not transition and state.last_position_written is not None and \
                (now - state.last_position_written).total_seconds() < self.spec.position_min_interval_s:
            self.counters["position_rate_limited"] += 1
            return False
        state.last_position_written = now
        self.counters["position_written"] += 1
        return True

    def follow_up_mmsis(self, now: pd.Timestamp) -> tuple[int, ...]:
        """Tankers that left a berth geofence within ``follow_up_hours`` and are outside now (newest first, capped)."""
        window = pd.Timedelta(hours=self.spec.follow_up_hours)
        candidates = [(state.last_inside_at, mmsi) for mmsi, state in self._state.items()
                      if state.terminal_id is None and state.last_inside_at is not None
                      and now - state.last_inside_at <= window and self._tanker(state)]
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return tuple(sorted(mmsi for _, mmsi in candidates[: self.spec.max_follow_up_mmsis]))


# ---------------------------------------------------------------------------------------------------------------------
# Subscription
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Subscription:
    """aisstream.io subscription (without the key - the key is inserted by :meth:`to_json` at send time)."""

    boxes: tuple[BoundingBox, ...]
    mmsis: tuple[int, ...] = ()
    message_types: tuple[str, ...] = (POSITION_MESSAGE, STATIC_MESSAGE)

    def __post_init__(self) -> None:
        if not self.boxes:
            raise AisConfigError("Mindestens eine Bounding Box verlangt.")
        if len(self.mmsis) > MAX_MMSI_FILTER:
            raise AisConfigError(f"Höchstens {MAX_MMSI_FILTER} MMSI-Filter.")
        if GLOBAL_BOX in self.boxes and not self.mmsis:
            raise AisConfigError("Globale Box ohne MMSI-Filter (weltweiter Vollstrom) verweigert.")

    def payload(self) -> dict[str, Any]:
        body: dict[str, Any] = {"BoundingBoxes": [box.as_aisstream() for box in self.boxes],
                                "FilterMessageTypes": list(self.message_types)}
        if self.mmsis:
            body["FiltersShipMMSI"] = [str(m) for m in self.mmsis]
        return body

    def to_json(self, api_key: str) -> str:
        if not api_key:
            raise AisConfigError(f"{API_KEY_ENV} fehlt.")
        return json.dumps({"APIKey": api_key, **self.payload()}, separators=(",", ":"))

    def redacted(self) -> str:
        return json.dumps({"APIKey": "***", **self.payload()}, separators=(",", ":"))


def approach_subscription() -> Subscription:
    """The registered approach boxes of all terminals."""
    return Subscription(approach_boxes())


def follow_up_subscription(mmsis: Sequence[int]) -> Subscription | None:
    """Global box filtered to the given MMSIs; None when there is nobody to follow."""
    return Subscription((GLOBAL_BOX,), tuple(sorted(mmsis))) if mmsis else None


def api_key_from_env(env: Mapping[str, str] | None = None) -> str:
    """``AISSTREAM_API_KEY`` from the environment.

    Raises:
        AisConfigError: not set.
    """
    key = (env if env is not None else os.environ).get(API_KEY_ENV, "").strip()
    if not key:
        raise AisConfigError(f"{API_KEY_ENV} ist nicht gesetzt (kostenloser Schlüssel: https://aisstream.io).")
    return key


# ---------------------------------------------------------------------------------------------------------------------
# Record log
# ---------------------------------------------------------------------------------------------------------------------
class RecordSink(Protocol):
    def write(self, records: Sequence[AisRecord]) -> None: ...


class DailyJsonlLog:
    """``<directory>/<YYYY-MM-DD>.jsonl`` by UTC day of receipt; append + fsync."""

    def __init__(self, directory: Path = RECORD_DIR) -> None:
        self.directory = directory

    def path_for(self, received: pd.Timestamp) -> Path:
        return self.directory / f"{received.strftime('%Y-%m-%d')}.jsonl"

    def write(self, records: Sequence[AisRecord]) -> None:
        """Append records.

        Raises:
            OSError: the log cannot be written (the caller keeps the records and retries).
        """
        by_path: dict[Path, list[str]] = {}
        for record in records:
            line = json.dumps(record.to_record(), ensure_ascii=False, sort_keys=True)
            by_path.setdefault(self.path_for(record.received_at_utc), []).append(line)
        if not by_path:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        for path, lines in by_path.items():
            with path.open("a", encoding="utf-8") as handle:
                handle.write("\n".join(lines) + "\n")
                handle.flush()
                os.fsync(handle.fileno())


def read_record_file(path: Path) -> list[AisRecord]:
    """Read one log file. A truncated *last* line (crash during a write) is skipped with a warning.

    Raises:
        AisLogError: a corrupt line anywhere but at the end, or an invalid record.
    """
    lines = path.read_text(encoding="utf-8").split("\n")
    while lines and not lines[-1].strip():
        lines.pop()
    records: list[AisRecord] = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            if number == len(lines):
                logger.warning("⚠️  %s: letzte Zeile %d unvollständig - übersprungen (%s).", path.name, number, exc)
                break
            raise AisLogError(f"{path.name}: Zeile {number} ist kein JSON ({exc}).") from None
        try:
            records.append(record_from_dict(obj))
        except AisLogError as exc:
            raise AisLogError(f"{path.name}: Zeile {number}: {exc}") from None
    return records


def read_records(directory: Path = RECORD_DIR) -> list[AisRecord]:
    """All records of a log directory, sorted (stably) by receipt time."""
    records: list[AisRecord] = []
    for path in sorted(directory.glob("*.jsonl")):
        records.extend(read_record_file(path))
    records.sort(key=lambda r: r.received_at_utc)
    return records


# ---------------------------------------------------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------------------------------------------------
class AisIngestor:
    """Parse → filter → buffered write. One instance serves every stream of a process."""

    def __init__(self, sink: RecordSink, spec: IngestSpec = INGEST_SPEC, *, flush_every: int = 200,
                 flush_seconds: float = 10.0) -> None:
        self.sink = sink
        self.spec = spec
        self.filter = RecordingFilter(spec)
        self.nmea = NmeaAssembler(spec)
        self.counters: Counter[str] = Counter()
        self._buffer: list[AisRecord] = []
        self._last_flush: pd.Timestamp | None = None
        self.flush_every = flush_every
        self.flush_seconds = flush_seconds

    def _accept(self, record: AisRecord | None) -> AisRecord | None:
        if record is None:
            self.counters["ignored"] += 1
            return None
        self.counters[f"parsed_{record.kind}"] += 1
        if not self.filter.admit(record):
            return None
        self._buffer.append(record)
        self._maybe_flush(record.received_at_utc)
        return record

    def handle_aisstream(self, payload: str | bytes, received_at_utc: pd.Timestamp, *,
                         source: str = SOURCE_AISSTREAM) -> AisRecord | None:
        """One stream message. Malformed payloads are counted and logged; an error answer propagates.

        Raises:
            AisStreamAuthError: the stream rejected key or subscription.
        """
        try:
            record = parse_aisstream_message(payload, received_at_utc, source=source, spec=self.spec)
        except AisPayloadError as exc:
            self.counters["payload_error"] += 1
            logger.warning("⚠️  AIS-Nachricht verworfen: %s", exc)
            return None
        return self._accept(record)

    def handle_nmea(self, line: str, received_at_utc: pd.Timestamp | None = None, *,
                    replay: bool = False) -> AisRecord | None:
        try:
            record = self.nmea.feed(line, received_at_utc, replay=replay)
        except AisPayloadError as exc:
            self.counters["payload_error"] += 1
            logger.debug("NMEA verworfen: %s", exc)
            return None
        if record is None:
            return None
        return self._accept(record)

    def _maybe_flush(self, now: pd.Timestamp) -> None:
        if self._last_flush is None:
            self._last_flush = now
        if len(self._buffer) >= self.flush_every or (now - self._last_flush).total_seconds() >= self.flush_seconds:
            self.flush(now)

    def flush(self, now: pd.Timestamp | None = None) -> bool:
        """Write the buffer; on failure keep it (logged) and return False."""
        self._last_flush = now if now is not None else utc_now()
        if not self._buffer:
            return True
        try:
            self.sink.write(self._buffer)
        except OSError as exc:
            logger.error("❌ AIS-Log nicht beschreibbar (%d Records gepuffert): %s", len(self._buffer), exc)
            return False
        self.counters["written"] += len(self._buffer)
        self._buffer = []
        return True

    @property
    def pending(self) -> int:
        return len(self._buffer)

    @property
    def decoded(self) -> int:
        """Records decoded so far (before the recording filter)."""
        return self.counters["parsed_position"] + self.counters["parsed_static"]


# ---------------------------------------------------------------------------------------------------------------------
# WebSocket stream
# ---------------------------------------------------------------------------------------------------------------------
class WebSocketLike(Protocol):
    async def send(self, message: str) -> None: ...

    async def recv(self) -> str | bytes: ...


ConnectFactory = Callable[[str], AbstractAsyncContextManager[WebSocketLike]]


def _default_connect(url: str) -> AbstractAsyncContextManager[WebSocketLike]:
    import websockets  # optional dependency: imported only for the live stream

    return websockets.connect(url, open_timeout=10, ping_interval=20, ping_timeout=20, close_timeout=5,
                              max_size=2 ** 20)


def _transport_errors() -> tuple[type[BaseException], ...]:
    errors: list[type[BaseException]] = [OSError, asyncio.TimeoutError, EOFError, AisStreamSilentError]
    try:
        from websockets.exceptions import ConnectionClosed, InvalidHandshake
    except ImportError:
        return tuple(errors)
    return (*errors, ConnectionClosed, InvalidHandshake)


async def run_stream(provider: Callable[[], Subscription | None],
                     handle: Callable[[str | bytes, pd.Timestamp], object], *, api_key: str, name: str = "approach",
                     url: str = AISSTREAM_URL, connect: ConnectFactory | None = None,
                     clock: Callable[[], pd.Timestamp] = utc_now,
                     sleep: Callable[[float], Awaitable[None]] = asyncio.sleep, stop: asyncio.Event | None = None,
                     refresh_s: float = 60.0, silence_timeout_s: float = 300.0, max_backoff_s: float = 300.0,
                     max_connections: int | None = None) -> int:
    """Keep one aisstream.io connection alive: subscribe, receive, re-subscribe on change, reconnect with backoff.

    Returns:
        ``EXIT_AUTH`` if the stream rejected key / subscription, ``EXIT_OK`` when ``stop`` is set or
        ``max_connections`` (tests) is reached.
    """
    open_connection = connect if connect is not None else _default_connect
    transport = _transport_errors()
    backoff, connections, empty_streak = 1.0, 0, 0
    while stop is None or not stop.is_set():
        subscription = provider()
        if subscription is None:
            await sleep(refresh_s)
            continue
        opened = received = False
        try:
            async with open_connection(url) as ws:
                connections += 1
                opened = True
                await asyncio.wait_for(ws.send(subscription.to_json(api_key)), timeout=SUBSCRIBE_DEADLINE_S)
                logger.info("🛰️  %s: verbunden, abonniert %s", name, subscription.redacted()[:160])
                current, last_message, last_refresh = subscription, clock(), clock()
                while stop is None or not stop.is_set():
                    try:
                        payload: str | bytes | None = await asyncio.wait_for(
                            ws.recv(), timeout=min(refresh_s, silence_timeout_s))
                    except asyncio.TimeoutError:
                        payload = None
                    now = clock()
                    if payload is not None:
                        last_message = now
                        backoff, received, empty_streak = 1.0, True, 0
                        handle(payload, now)
                    elif (now - last_message).total_seconds() >= silence_timeout_s:
                        raise AisStreamSilentError(f"{name}: {silence_timeout_s:.0f} s ohne Nachricht.")
                    if (now - last_refresh).total_seconds() >= refresh_s:
                        last_refresh = now
                        updated = provider()
                        if updated is None:
                            logger.info("🛰️  %s: nichts mehr zu verfolgen - Verbindung geschlossen.", name)
                            break
                        if updated != current:
                            await ws.send(updated.to_json(api_key))
                            current = updated
                            logger.info("🛰️  %s: Abo aktualisiert (%d MMSI).", name, len(updated.mmsis))
        except AisStreamAuthError as exc:
            logger.error("❌ %s: %s - Stream gestoppt.", name, exc)
            return EXIT_AUTH
        except transport as exc:
            logger.warning("⚠️  %s: Verbindung verloren (%s: %s) - neuer Versuch in %.0f s.", name,
                           type(exc).__name__, exc, backoff)
            if opened and not received:
                empty_streak += 1
                if empty_streak == EMPTY_SESSION_ALERT:
                    logger.error("❌ %s: %d Verbindungen in Folge ohne eine einzige Nachricht geschlossen - "
                                 "%s und Abo prüfen (aisstream.io schließt bei ungültigem Schlüssel wortlos).",
                                 name, empty_streak, API_KEY_ENV)
            if max_connections is not None and connections >= max_connections:
                return EXIT_OK
            await sleep(backoff)
            backoff = min(2.0 * backoff, max_backoff_s)
            continue
        if max_connections is not None and connections >= max_connections:
            return EXIT_OK
    return EXIT_OK


async def run_live(ingestor: AisIngestor, *, api_key: str, follow_up: bool = True,
                   connect: ConnectFactory | None = None, clock: Callable[[], pd.Timestamp] = utc_now,
                   stats_every_s: float = 600.0) -> int:
    """Approach stream (+ follow-up stream) until one of them fails fatally; flushes the log on exit."""
    stop = asyncio.Event()
    approach = approach_subscription()

    def handle(payload: str | bytes, now: pd.Timestamp) -> None:
        ingestor.handle_aisstream(payload, now)

    async def guarded(coro: Awaitable[int]) -> int:
        code = await coro
        stop.set()
        return code

    async def stats() -> int:
        while not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), timeout=stats_every_s)
            except asyncio.TimeoutError:
                ingestor.flush(clock())
                logger.info("📊 AIS: %s | Filter: %s", dict(ingestor.counters), dict(ingestor.filter.counters))
        return EXIT_OK

    tasks = [guarded(run_stream(lambda: approach, handle, api_key=api_key, name="approach", connect=connect,
                                clock=clock, stop=stop))]
    if follow_up:
        tasks.append(guarded(run_stream(
            lambda: follow_up_subscription(ingestor.filter.follow_up_mmsis(clock())), handle, api_key=api_key,
            name="follow-up", connect=connect, clock=clock, stop=stop)))
    try:
        codes = await asyncio.gather(*tasks, stats())
    finally:
        ingestor.flush(clock())
    return max(codes)


# ---------------------------------------------------------------------------------------------------------------------
# Offline paths and CLI
# ---------------------------------------------------------------------------------------------------------------------
def replay_nmea_lines(lines: Iterable[str], ingestor: AisIngestor) -> int:
    """Replay historical NMEA (tag-block ``c:`` time = receipt time). Returns the number of decoded records."""
    before = ingestor.decoded
    for line in lines:
        if line.strip():
            ingestor.handle_nmea(line, replay=True)
    ingestor.flush()
    return ingestor.decoded - before


def replay_aisstream_lines(lines: Iterable[str], ingestor: AisIngestor) -> int:
    """Replay cached aisstream payloads (one JSON per line): ``MetaData.time_utc`` is the receipt time."""
    before = ingestor.decoded
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            stamp = obj["MetaData"]["time_utc"]
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            ingestor.counters["payload_error"] += 1
            logger.warning("⚠️  Zeile %d: kein aisstream-Payload mit time_utc (%s).", number, exc)
            continue
        try:
            received = parse_time_utc(stamp)
        except AisPayloadError as exc:
            ingestor.counters["payload_error"] += 1
            logger.warning("⚠️  Zeile %d: %s", number, exc)
            continue
        ingestor.handle_aisstream(line, received, source=SOURCE_AISSTREAM_REPLAY)
    ingestor.flush()
    return ingestor.decoded - before


def iter_lines(paths: Sequence[str]) -> Iterator[str]:
    for name in paths:
        with Path(name).open(encoding="utf-8", errors="replace") as handle:
            yield from handle


def record_log_stats(records: Sequence[AisRecord]) -> dict[str, Any]:
    """Counts of the record log (per kind, vessels, days, terminals touched)."""
    kinds = Counter(r.kind for r in records)
    touched: Counter[str] = Counter()
    for record in records:
        if isinstance(record, AisPosition):
            hit = locate(record.latitude, record.longitude)
            if hit is not None:
                touched[hit.terminal.terminal_id] += 1
    days = sorted({r.received_at_utc.strftime("%Y-%m-%d") for r in records})
    return {"records": len(records), "kinds": dict(kinds), "vessels": len({r.mmsi for r in records}),
            "first_day": days[0] if days else None, "last_day": days[-1] if days else None,
            "positions_inside_berths": dict(sorted(touched.items())),
            "named_vessels": len({normalise_ship_name(r.ship_name) for r in records
                                  if isinstance(r, AisStatic) and r.ship_name})}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AIS LNG ship tracker (aisstream.io live + NMEA history).")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stream", action="store_true", help="live stream until stopped (needs AISSTREAM_API_KEY)")
    mode.add_argument("--subscription", action="store_true", help="print the approach subscription (key redacted)")
    mode.add_argument("--replay-nmea", nargs="+", metavar="FILE", help="historical NMEA with tag-block times")
    mode.add_argument("--parse-json", nargs="+", metavar="FILE", help="cached aisstream payloads, one per line")
    mode.add_argument("--stats", action="store_true", help="summary of the record log")
    parser.add_argument("--record-dir", type=Path, default=RECORD_DIR)
    parser.add_argument("--no-follow-up", action="store_true", help="live: no post-departure follow-up stream")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if args.subscription:
        print(approach_subscription().redacted())
        return EXIT_OK
    if args.stats:
        print(json.dumps(record_log_stats(read_records(args.record_dir)), indent=2))
        return EXIT_OK
    ingestor = AisIngestor(DailyJsonlLog(args.record_dir))
    if args.replay_nmea:
        decoded = replay_nmea_lines(iter_lines(args.replay_nmea), ingestor)
    elif args.parse_json:
        decoded = replay_aisstream_lines(iter_lines(args.parse_json), ingestor)
    else:
        try:
            key = api_key_from_env()
        except AisConfigError as exc:
            logger.error("❌ %s", exc)
            return EXIT_CONFIG
        try:
            return asyncio.run(run_live(ingestor, api_key=key, follow_up=not args.no_follow_up))
        except KeyboardInterrupt:
            ingestor.flush()
            logger.info("⏹️  Stream beendet (%s).", dict(ingestor.counters))
            return EXIT_OK
    print(json.dumps({"decoded": decoded, **dict(ingestor.counters), "filter": dict(ingestor.filter.counters),
                      "nmea": dict(ingestor.nmea.counters)}, indent=2))
    return EXIT_PARTIAL if ingestor.pending else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
