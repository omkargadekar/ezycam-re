"""WebRTC live-view sessions for one camera at a time (Phase 5/6).

Protocol source: the portal's ``playback`` bundle. Nothing here is invented.

Pipeline::

    rtc/config ──► ice servers + auth + motoId + protocolVersion + skill
    hybrid/getMsid ──► msid + password ──► MQTT over WSS (shared)
    subscribe /av/u/{msid}
    publish   /av/moto/{motoId}/u/{devId}
        offer  {sdp, auth, mode:"webrtc", datachannel_enable,
                token:<ices>, stream_type, replay:{is_replay:0}}
        candidate {candidate:"a=...", mode:"webrtc"}
    inbound (protocol 302 + header.sessionid match)
        answer    {sdp}
        candidate {candidate}
        disconnect {sdk_code|info}

Codec note: the portal maps ``codecType 2 -> H.264`` and ``4 -> H.265/HEVC``,
and its HEVC path runs a WASM FMP4 pipeline over a data channel. aiortc/PyAV
has no H.265 decoder here, so sessions **prefer an H.264 stream** and fall back
with a warning rather than silently producing no video.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
import io
import json
import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Mapping

from .client import EzykamClient
from .errors import EzykamProtocolError, EzykamTransportError
from .models import Camera
from .mqtt import (
    CLARITY_HD,
    CLARITY_SD,
    PROTOCOL_COMMAND,
    PROTOCOL_SIGNALING,
    SPEAKER_CLOSE,
    SPEAKER_OPEN,
    TYPE_ANSWER,
    TYPE_CANDIDATE,
    TYPE_DISCONNECT,
    TYPE_OFFER,
    TYPE_PLAYBACK_FINISH,
    TYPE_PLAYBACK_OPERATION,
    TYPE_PLAYBACK_START,
    TYPE_RECORD_QUERY_BY_DAY,
    TYPE_RESOLUTION,
    TYPE_SPEAKER,
    EzykamMqttClient,
    SignalingChannel,
    format_outbound_candidate,
    new_session_id,
    normalise_inbound_candidate,
    should_signal_candidate,
)

_LOGGER = logging.getLogger(__name__)

PROFILE_MAIN = "main"
PROFILE_SUB = "sub"

#: ``skill.videos[].streamType`` values (portal ``STREAM_TYPE`` enum).
_SKILL_STREAM_MAIN = 2
_SKILL_STREAM_SUB = 4

#: ``skill.videos[].codecType`` values, read from portal source.
CODEC_H264 = 2
CODEC_HEVC = 4

#: Offer ``stream_type`` mapping: mainStream(2)->0, substream(4)->1.
_OFFER_STREAM_TYPE = {_SKILL_STREAM_MAIN: 0, _SKILL_STREAM_SUB: 1}

DEFAULT_CONNECT_TIMEOUT = 30.0
_ANSWER_TIMEOUT = 20.0

_CANDIDATE_TYPE_RE = re.compile(r"\btyp\s+(\w+)")


def _count_candidate_types(candidates: list[str]) -> dict[str, int]:
    """Tally ``host`` / ``srflx`` / ``relay`` entries in SDP candidate lines."""
    counts: dict[str, int] = {}
    for line in candidates:
        match = _CANDIDATE_TYPE_RE.search(line)
        key = match.group(1) if match else "unknown"
        counts[key] = counts.get(key, 0) + 1
    return counts


@dataclass(slots=True)
class StreamProfile:
    """One resolved entry from the camera's ``skill`` JSON."""

    name: str
    stream_type: int
    codec_type: int
    width: int
    height: int

    @property
    def codec(self) -> str:
        return "H264" if self.codec_type == CODEC_H264 else "HEVC"

    @property
    def is_h264(self) -> bool:
        return self.codec_type == CODEC_H264

    @property
    def offer_stream_type(self) -> int:
        return _OFFER_STREAM_TYPE.get(self.stream_type, 0)

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "width": self.width,
            "height": self.height,
            "codec": self.codec,
        }


def parse_skill(skill: Any) -> dict[str, Any]:
    """``skill`` arrives as a JSON *string*; tolerate it already being an object."""
    if isinstance(skill, dict):
        return skill
    if isinstance(skill, str) and skill:
        try:
            parsed = json.loads(skill)
        except json.JSONDecodeError as exc:
            raise EzykamProtocolError("rtc config 'skill' was not valid JSON") from exc
        if isinstance(parsed, dict):
            return parsed
    raise EzykamProtocolError("rtc config did not contain a usable 'skill'")


def list_profiles(rtc_config: Mapping[str, Any] | Any) -> list[StreamProfile]:
    """Extract every stream profile advertised by the camera."""
    skill = parse_skill(rtc_config.get("skill") if isinstance(rtc_config, dict) else None)
    videos = skill.get("videos") or []
    profiles: list[StreamProfile] = []
    for entry in videos:
        if not isinstance(entry, dict):
            continue
        stream_type = entry.get("streamType")
        if stream_type == _SKILL_STREAM_MAIN:
            name = PROFILE_MAIN
        elif stream_type == _SKILL_STREAM_SUB:
            name = PROFILE_SUB
        else:
            continue
        profiles.append(
            StreamProfile(
                name=name,
                stream_type=int(stream_type),
                codec_type=int(entry.get("codecType", CODEC_H264)),
                width=int(entry.get("width", 0)),
                height=int(entry.get("height", 0)),
            )
        )
    return profiles


def resolve_profile(
    rtc_config: Any, requested: str = PROFILE_MAIN, *, require_h264: bool = True
) -> StreamProfile:
    """Pick the profile to stream, preferring an H.264 one.

    ``requested`` is honoured when it can actually be decoded; otherwise we
    fall back to an H.264 profile and log why. Raises if nothing is usable, so
    a mis-selected profile fails loudly instead of showing a black image.
    """
    profiles = list_profiles(rtc_config)
    if not profiles:
        raise EzykamProtocolError("camera advertised no stream profiles")

    by_name = {p.name: p for p in profiles}
    # `requested` wins when present, then main, then whatever is advertised.
    chosen = by_name.get(requested) or by_name.get(PROFILE_MAIN) or profiles[0]

    if require_h264 and not chosen.is_h264:
        fallback = next((p for p in profiles if p.is_h264), None)
        if fallback is None:
            raise EzykamProtocolError(
                f"camera offers no H.264 stream (profiles="
                f"{[p.as_dict() for p in profiles]})"
            )
        _LOGGER.warning(
            "Requested %s stream is %s (%dx%d) which this player cannot decode; "
            "falling back to %s (%dx%d)",
            chosen.name,
            chosen.codec,
            chosen.width,
            chosen.height,
            fallback.name,
            fallback.width,
            fallback.height,
        )
        chosen = fallback
    return chosen


@dataclass(slots=True)
class SkillCapabilities:
    """Capability bitmasks and hardware features decoded from ``rtc/config``."""

    webrtc_bits: int = 0
    is_speaker: bool = False
    support_clarity: bool = False
    support_webrtc_record: bool = False
    supports_ptz: bool = False
    low_power: bool = False
    call_modes: list[int] = field(default_factory=list)
    profiles: list[StreamProfile] = field(default_factory=list)

    @property
    def has_hevc(self) -> bool:
        return any(p.codec_type == CODEC_HEVC for p in self.profiles)

    @property
    def all_h264(self) -> bool:
        return bool(self.profiles) and all(p.is_h264 for p in self.profiles)

    def as_dict(self) -> dict[str, Any]:
        return {
            "webrtc_bits": self.webrtc_bits,
            "is_speaker": self.is_speaker,
            "support_clarity": self.support_clarity,
            "support_webrtc_record": self.support_webrtc_record,
            "supports_ptz": self.supports_ptz,
            "low_power": self.low_power,
            "call_modes": list(self.call_modes),
            "has_hevc": self.has_hevc,
            "all_h264": self.all_h264,
        }


def parse_capabilities(rtc_config: Mapping[str, Any] | Any) -> SkillCapabilities:
    """Extract portal bitmasks and audio/PTZ capabilities from ``rtc/config``."""
    skill = parse_skill(rtc_config.get("skill") if isinstance(rtc_config, Mapping) else None)
    bits = int(skill.get("webrtc") or 0)
    audio_attrs = rtc_config.get("audioAttributes") if isinstance(rtc_config, Mapping) else None
    call_modes = [
        int(x)
        for x in ((audio_attrs or {}).get("callMode") or [])
        if isinstance(x, (int, float))
    ]
    profiles = list_profiles(rtc_config)
    return SkillCapabilities(
        webrtc_bits=bits,
        is_speaker=bool(bits & (1 << 4)),
        support_clarity=bool(bits & (1 << 5)),
        support_webrtc_record=bool(
            (isinstance(rtc_config, Mapping) and rtc_config.get("supportWebrtcRecord"))
            or (bits & (1 << 6))
        ),
        supports_ptz=bool(isinstance(rtc_config, Mapping) and rtc_config.get("supportsPtz")),
        low_power=bool(skill.get("lowPower")),
        call_modes=call_modes,
        profiles=profiles,
    )


class Fmp4SegmentAssembler:
    """Reassemble 4-byte framed ``fmp4Stream`` DataChannel chunks into ISO-BMFF boxes.

    Wire framing observed verbatim from live Ezykam HEVC cameras::

        byte 0..1 : uint16 big-endian segment sequence id (``1, 2, 3, ...``)
        byte 2    : total fragment count in this segment
        byte 3    : 1-based fragment index (``1..total_frags``)
        byte 4..  : raw fMP4 fragment payload (typically up to 65,500 bytes)
    """

    def __init__(self, *, max_pending: int = 8) -> None:
        self._max_pending = max(2, int(max_pending))
        self._pending: OrderedDict[int, tuple[int, dict[int, bytes]]] = OrderedDict()
        self.init_segment: bytes = b""
        self.segments_completed: int = 0
        self.segments_dropped: int = 0

    def feed(self, chunk: bytes) -> tuple[bool, bytes] | None:
        """Ingest one DataChannel binary message.

        Returns ``(is_init_segment, segment_bytes)`` once every fragment of a
        segment has arrived, or ``None`` if more fragments are still pending.
        """
        if not isinstance(chunk, (bytes, bytearray)) or len(chunk) <= 4:
            return None
        raw = bytes(chunk)
        seg_id = (raw[0] << 8) | raw[1]
        total_frags = raw[2]
        frag_idx = raw[3]
        if total_frags <= 0 or frag_idx <= 0 or frag_idx > total_frags:
            return None
        payload = raw[4:]

        entry = self._pending.get(seg_id)
        if entry is None:
            while len(self._pending) >= self._max_pending:
                self._pending.popitem(last=False)
                self.segments_dropped += 1
            entry = (total_frags, {})
            self._pending[seg_id] = entry
        expected_total, parts = entry
        parts[frag_idx] = payload
        if len(parts) < expected_total:
            return None

        self._pending.pop(seg_id, None)
        if any(i not in parts for i in range(1, expected_total + 1)):
            return None
        blob = b"".join(parts[i] for i in range(1, expected_total + 1))
        self.segments_completed += 1
        is_init = b"ftyp" in blob[:16] and b"moov" in blob[: min(len(blob), 8192)]
        if is_init:
            self.init_segment = blob
        return (is_init, blob)


def decode_fmp4_segment(init_segment: bytes, media_segment: bytes) -> list[Any]:
    """Decode one complete ISO-BMFF media segment (HEVC/H.264) via PyAV."""
    if not init_segment or not media_segment:
        return []
    import av

    frames: list[Any] = []
    with av.open(io.BytesIO(init_segment + media_segment), format="mp4") as container:
        if container.streams.video:
            for frame in container.decode(video=0):
                frames.append(frame)
    return frames


async def query_sd_records_mqtt(
    client: EzykamClient,
    mqtt: EzykamMqttClient,
    router: "SessionRouter",
    camera: Camera,
    *,
    year: int,
    month: int,
    day: int,
    channel: int = 0,
    event: str = "all",
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Query SD-card clips for a calendar day over MQTT protocol ``312``.

    Mirrors portal module ``56438`` (``recordQueryByDay``), handling multi-page
    results, ``-6`` busy backoff retries, and non-zero error codes (such as ``-4``
    unsupported or ``-23`` no SD card / empty).
    """
    rtc_config = await client.rtc_config(camera.device_id)
    if not isinstance(rtc_config, dict):
        raise EzykamProtocolError("rtc/config did not return an object")
    p2p = rtc_config.get("p2pConfig") or {}
    moto_id = str(p2p.get("motoId") or "")
    if not moto_id:
        raise EzykamProtocolError("rtc/config did not include p2pConfig.motoId")

    sid = new_session_id()
    msid = mqtt.username.removeprefix("web_")
    chan = SignalingChannel(
        msid=msid,
        device_id=camera.device_id,
        moto_id=moto_id,
        session_id=sid,
        protocol_version=str(rtc_config.get("protocolVersion") or "2.2"),
    )
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    async def _on_msg(data: dict[str, Any]) -> None:
        hdr = data.get("header") or {}
        if hdr.get("type") == TYPE_RECORD_QUERY_BY_DAY:
            await queue.put(data)

    router.register(sid, _on_msg)
    try:
        files: list[dict[str, Any]] = []
        pages = 0
        last_res_code: int | None = None
        retries = 0
        deadline = time.monotonic() + timeout

        async def _send_query() -> None:
            env = chan.encode(
                PROTOCOL_COMMAND,
                TYPE_RECORD_QUERY_BY_DAY,
                {
                    "mode": "webrtc",
                    "pageId": -1,
                    "channel": int(channel),
                    "event": str(event),
                    "year": int(year),
                    "month": int(month),
                    "day": int(day),
                },
                tid=uuid.uuid4().hex,
            )
            await mqtt.publish(chan.out_topic, env, qos=1)

        await _send_query()
        while time.monotonic() < deadline:
            remaining = max(0.05, deadline - time.monotonic())
            try:
                data = await asyncio.wait_for(queue.get(), timeout=remaining)
            except asyncio.TimeoutError:
                return {
                    "supported": False,
                    "res_code": last_res_code,
                    "timed_out": True,
                    "files": files,
                    "pages": pages,
                    "detail": "Timed out waiting for recordQueryByDay MQTT response",
                }
            msg = data.get("msg") if isinstance(data.get("msg"), dict) else {}
            res_code = msg.get("resCode")
            last_res_code = int(res_code) if res_code is not None else None
            if res_code == -6 and retries < 3:
                retries += 1
                await asyncio.sleep(0.2 * retries)
                await _send_query()
                continue
            if res_code == -4:
                return {
                    "supported": False,
                    "res_code": -4,
                    "timed_out": False,
                    "files": [],
                    "pages": pages,
                    "detail": "Device reports WebRTC SD playback unsupported (resCode=-4)",
                }
            if res_code != 0:
                detail = (
                    "Camera reports no SD card / unavailable for WebRTC SD query (resCode=-23)"
                    if res_code == -23
                    else f"Device returned resCode={res_code}"
                )
                return {
                    "supported": False,
                    "res_code": last_res_code,
                    "timed_out": False,
                    "files": [],
                    "pages": pages,
                    "detail": detail,
                }

            batch = msg.get("files") or []
            if isinstance(batch, list):
                files.extend(item for item in batch if isinstance(item, dict))
            pages += 1
            page_id = msg.get("pageId")
            total_pages = msg.get("totalPageNum")
            if page_id == total_pages or total_pages is None:
                return {
                    "supported": True,
                    "res_code": 0,
                    "timed_out": False,
                    "files": files,
                    "pages": pages,
                    "detail": f"Retrieved {len(files)} recording(s) across {pages} page(s)",
                }

        return {
            "supported": False,
            "res_code": last_res_code,
            "timed_out": True,
            "files": files,
            "pages": pages,
            "detail": "Timed out collecting paginated SD recordings",
        }
    finally:
        router.unregister(sid)


async def query_sd_records_jarvis(
    client: EzykamClient,
    camera: Camera,
    *,
    year: int,
    month: int,
    day: int,
    connect_timeout: float = 12.0,
) -> dict[str, Any]:
    """Query SD-card clips for a calendar day via the Jarvis WebRTC SD pipeline.

    Required on HEVC-capable cameras (and supported on all inspected V3 cameras)
    where standalone MQTT ``312 recordQueryByDay`` returns ``resCode=-23``: allocates
    a WebRTC SD session via ``/api/jarvis/sd/allocate`` first, negotiates ICE,
    queries ``/api/jarvis/sd/list``, and tears down with ``/api/jarvis/sd/close``.
    """
    from .compat import ensure_lenient_dtls_identity
    from aiortc import RTCPeerConnection, RTCConfiguration, RTCSessionDescription

    ensure_lenient_dtls_identity()
    rtc_config = await client.rtc_config(camera.device_id)
    if not isinstance(rtc_config, dict):
        return {
            "supported": False,
            "clips": [],
            "detail": "rtc/config did not return an object",
        }
    p2p = rtc_config.get("p2pConfig") or {}
    caps = parse_capabilities(rtc_config)
    sid = new_session_id()
    pc = RTCPeerConnection(configuration=RTCConfiguration(iceServers=build_ice_servers(p2p)))
    allocated = False
    try:
        if caps.has_hevc:
            pc.addTransceiver("audio", direction="sendonly")
            pc.createDataChannel("fmp4Stream", maxRetransmits=5)
        else:
            pc.addTransceiver("audio", direction="sendrecv")
            pc.addTransceiver("video", direction="recvonly")

        offer = await pc.createOffer()
        await pc.setLocalDescription(offer)
        alloc = await client.jarvis_sd_allocate(
            camera.device_id, session_id=sid, sdp=pc.localDescription.sdp
        )
        ans_sdp = (
            ((alloc.get("answer") or {}).get("value"))
            if isinstance(alloc, dict)
            else None
        )
        if not isinstance(ans_sdp, str) or not ans_sdp:
            return {
                "supported": False,
                "clips": [],
                "detail": "Jarvis /sd/allocate returned no answer SDP",
            }
        allocated = True
        await pc.setRemoteDescription(RTCSessionDescription(sdp=ans_sdp, type="answer"))

        deadline = time.monotonic() + min(connect_timeout, 8.0)
        while time.monotonic() < deadline:
            if pc.connectionState in ("connected", "failed"):
                break
            await asyncio.sleep(0.15)

        raw_clips = await client.jarvis_sd_list(
            camera.device_id,
            year=int(year),
            month=int(month),
            day=int(day),
            session_id=sid,
        )
        clips: list[dict[str, Any]] = []
        if isinstance(raw_clips, list):
            for entry in raw_clips:
                if isinstance(entry, dict) and entry.get("st") is not None:
                    clips.append(
                        {
                            "st": int(entry["st"]),
                            "ed": int(entry.get("ed") or entry["st"]),
                        }
                    )
            clips.sort(key=lambda c: c["st"])
        return {
            "supported": True,
            "clips": clips,
            "clip_count": len(clips),
            "connection_state": pc.connectionState,
            "detail": f"Retrieved {len(clips)} SD clip(s) via Jarvis SD pipeline",
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "supported": False,
            "clips": [],
            "clip_count": 0,
            "detail": f"Jarvis SD query failed: {exc}",
        }
    finally:
        if allocated:
            try:
                await client.jarvis_sd_close(camera.device_id, session_id=sid)
            except Exception:  # noqa: BLE001
                pass
        try:
            await pc.close()
        except Exception:  # noqa: BLE001
            pass


def _is_turn_url(urls: Any) -> bool:
    seq = [urls] if isinstance(urls, str) else list(urls or [])
    return any(str(u).strip().lower().startswith(("turn:", "turns:")) for u in seq)


def build_ice_servers(p2p_config: Any, *, allow_turn: bool = True) -> list[Any]:
    """Convert ``p2pConfig.ices`` into aiortc ``RTCIceServer`` objects.

    TURN ``username``/``credential`` are read here (they are required to
    connect) but are never logged — see :mod:`ezykam.core.redact`.
    When ``allow_turn=False`` (Store-Edge LAN/STUN mode), TURN entries are
    stripped so zero bytes route through cloud relays.
    """
    from aiortc import RTCIceServer

    servers: list[RTCIceServer] = []
    if not isinstance(p2p_config, dict):
        return servers
    for entry in p2p_config.get("ices") or []:
        if not isinstance(entry, dict):
            continue
        urls = entry.get("urls") or entry.get("url")
        if not urls:
            continue
        if not allow_turn and _is_turn_url(urls):
            continue
        servers.append(
            RTCIceServer(
                urls=urls,
                username=entry.get("username"),
                credential=entry.get("credential"),
            )
        )
    return servers


def extract_candidates(sdp: str) -> list[str]:
    """Pull ``a=candidate:`` lines out of a local SDP.

    aiortc is non-trickle (it gathers everything during ``setLocalDescription``)
    and emits no ``icecandidate`` events, so candidates are recovered from the
    SDP and then signalled separately — mirroring what the portal does.
    """
    out: list[str] = []
    for line in sdp.splitlines():
        line = line.strip()
        if line.startswith("a=candidate:"):
            out.append(line)
    return out


@dataclass(slots=True)
class StreamStats:
    """Observable outcome of one session — used for diagnostics and tests."""

    profile: dict[str, Any] = field(default_factory=dict)
    ice_connection_state: str = "new"
    connection_state: str = "new"
    video_frames: int = 0
    audio_frames: int = 0
    last_width: int = 0
    last_height: int = 0
    offer_sent_at: float = 0.0
    answer_received_at: float = 0.0
    connected_at: float = 0.0
    candidates_sent: int = 0
    candidates_received: int = 0
    local_candidates: list[str] = field(default_factory=list)
    remote_candidates: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    capabilities: dict[str, Any] = field(default_factory=dict)
    dc_bytes_received: int = 0
    dc_segments_received: int = 0
    command_acks: int = 0
    active_clarity: str = ""
    selected_pair: dict[str, Any] | None = None
    last_media_at: float = 0.0

    @property
    def is_connected(self) -> bool:
        return self.connection_state == "connected"

    @property
    def elapsed_to_answer_ms(self) -> float:
        if not self.offer_sent_at or not self.answer_received_at:
            return 0.0
        return (self.answer_received_at - self.offer_sent_at) * 1000

    def as_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "ice_connection_state": self.ice_connection_state,
            "connection_state": self.connection_state,
            "video_frames": self.video_frames,
            "audio_frames": self.audio_frames,
            "last_width": self.last_width,
            "last_height": self.last_height,
            "answer_ms": round(self.elapsed_to_answer_ms, 1),
            "candidates_sent": self.candidates_sent,
            "candidates_received": self.candidates_received,
            "errors": list(self.errors),
            "capabilities": dict(self.capabilities),
            "dc_bytes_received": self.dc_bytes_received,
            "dc_segments_received": self.dc_segments_received,
            "command_acks": self.command_acks,
            "active_clarity": self.active_clarity,
            "selected_pair": dict(self.selected_pair) if self.selected_pair else None,
        }

    def describe_ice_path(self, *, forced_relay: bool = False) -> dict[str, Any]:
        """Report ICE path accurately, using live ``pc.getStats()`` pair selection when available."""
        local = _count_candidate_types(self.local_candidates)
        remote = _count_candidate_types(self.remote_candidates)

        if forced_relay:
            path = "turn-relay (forced)"
        elif self.selected_pair:
            if self.selected_pair.get("uses_relay"):
                path = "turn-relay (selected)"
            elif (
                self.selected_pair.get("local_type") == "host"
                and self.selected_pair.get("remote_type") == "host"
            ):
                path = "direct-lan (host)"
            else:
                path = "direct-stun (srflx/prflx)"
        elif local.get("relay") or remote.get("relay"):
            path = "relay-available (selection not observable)"
        elif local or remote:
            path = "direct-or-stun"
        else:
            path = "unknown"

        return {
            "path": path,
            "forced_relay": forced_relay,
            "selected_pair": dict(self.selected_pair) if self.selected_pair else None,
            "local_candidate_types": local,
            "remote_candidate_types": remote,
            "local_candidates": list(self.local_candidates),
            "remote_candidates": list(self.remote_candidates),
        }


class SessionRouter:
    """Demultiplex inbound MQTT messages to per-camera sessions.

    One MQTT connection serves every camera: each session registers its
    ``sessionid`` and only receives messages addressed to it, exactly as the
    portal filters on ``data.header.sessionid``.
    """

    def __init__(self) -> None:
        self._sessions: dict[str, Callable[[dict[str, Any]], Awaitable[None]]] = {}

    def register(self, session_id: str, handler: Callable[[dict[str, Any]], Awaitable[None]]) -> None:
        self._sessions[session_id] = handler

    def unregister(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    @property
    def session_ids(self) -> tuple[str, ...]:
        return tuple(self._sessions)

    async def dispatch(self, topic: str, payload: Any) -> None:
        if not isinstance(payload, dict):
            return
        data = payload.get("data")
        if not isinstance(data, dict):
            return
        header = data.get("header")
        if not isinstance(header, dict):
            return
        session_id = header.get("sessionid")
        handler = self._sessions.get(str(session_id)) if session_id else None
        if handler is None:
            return
        await handler(data)


class WebRtcSession:
    """One live view of one camera."""

    def __init__(
        self,
        *,
        client: EzykamClient,
        mqtt: EzykamMqttClient,
        router: SessionRouter,
        camera: Camera,
        profile: str = PROFILE_MAIN,
        on_video_frame: Callable[[Any], Awaitable[None] | None] | None = None,
        ice_transport_policy: str | None = None,
        allow_hevc: bool = False,
        auto_enforce_clarity: bool = False,
        replay: Mapping[str, int] | None = None,
        on_fmp4_segment: Callable[[bytes, bool], Awaitable[None] | None] | None = None,
        on_h264_au: Callable[[bytes, int], Awaitable[None] | None] | None = None,
        on_event: Callable[[str, dict[str, Any]], Awaitable[None] | None] | None = None,
        allow_turn: bool = True,
        decode_video_frames: bool = True,
        hevc_decode_interval_s: float = 0.0,
    ) -> None:
        self.client = client
        self.mqtt = mqtt
        self.router = router
        self.camera = camera
        self.requested_profile = profile
        self.on_video_frame = on_video_frame
        #: ``"relay"`` forces traffic through TURN — used to prove that the
        #: cloud relay path works rather than assuming it does.
        self.ice_transport_policy = ice_transport_policy
        self.allow_turn = bool(allow_turn)
        self.allow_hevc = allow_hevc
        self.auto_enforce_clarity = auto_enforce_clarity
        self.replay = dict(replay) if replay is not None else None
        self.on_fmp4_segment = on_fmp4_segment
        self.on_h264_au = on_h264_au
        self.on_event = on_event
        self.decode_video_frames = bool(decode_video_frames)
        self.hevc_decode_interval_s = max(0.0, float(hevc_decode_interval_s))
        self._last_hevc_decode_mono: float = 0.0
        self._h264_hooked: bool = False

        self.session_id = new_session_id()
        self.stats = StreamStats()
        self._pc: Any = None
        self._channel: SignalingChannel | None = None
        self._resolved: StreamProfile | None = None
        self._capabilities: SkillCapabilities | None = None
        self._use_hevc_datachannel: bool = False
        self._fmp4_assembler: Fmp4SegmentAssembler | None = None
        self._dc: Any = None
        self._dc_decode_tasks: set[asyncio.Task[None]] = set()
        self._dc_decode_lock = asyncio.Lock()
        self._pending_commands: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._answer_event = asyncio.Event()
        self._answer_sdp: str | None = None
        self._tracks: list[Any] = []
        #: Remote candidates that arrived before the answer did. aiortc refuses
        #: addIceCandidate without a remote description, so they are buffered.
        self._pending_remote: list[str] = []
        self._started = False
        self._jarvis_sd_allocated = False

    # ------------------------------------------------------------------
    @property
    def resolved_profile(self) -> StreamProfile | None:
        return self._resolved

    @property
    def capabilities(self) -> SkillCapabilities | None:
        return self._capabilities

    def set_decode_policy(
        self,
        *,
        decode_video_frames: bool | None = None,
        hevc_decode_interval_s: float | None = None,
    ) -> None:
        """Adjust continuous software frame decoding without restarting the stream."""
        if decode_video_frames is not None:
            self.decode_video_frames = bool(decode_video_frames)
        if hevc_decode_interval_s is not None:
            self.hevc_decode_interval_s = max(0.0, float(hevc_decode_interval_s))

    # ------------------------------------------------------------------
    async def start(self, *, connect_timeout: float = DEFAULT_CONNECT_TIMEOUT) -> StreamStats:
        """Fetch config, connect signaling, negotiate and wait for media."""
        from .compat import ensure_lenient_dtls_identity

        # Must be in place before the peer connection performs its DTLS
        # handshake; see core.compat for why this is needed.
        ensure_lenient_dtls_identity()

        from aiortc import RTCPeerConnection, RTCConfiguration, RTCSessionDescription

        rtc_config = await self.client.rtc_config(self.camera.device_id)
        if not isinstance(rtc_config, dict):
            raise EzykamProtocolError("rtc/config did not return an object")

        self._capabilities = parse_capabilities(rtc_config)
        self.stats.capabilities = self._capabilities.as_dict()
        self._resolved = resolve_profile(
            rtc_config,
            self.requested_profile,
            require_h264=not self.allow_hevc,
        )
        self.stats.profile = self._resolved.as_dict()
        self.stats.active_clarity = self._resolved.name
        self._use_hevc_datachannel = self._resolved.codec_type == CODEC_HEVC
        if self._use_hevc_datachannel:
            self._fmp4_assembler = Fmp4SegmentAssembler()

        p2p = rtc_config.get("p2pConfig") or {}
        moto_id = str(p2p.get("motoId") or "")
        if not moto_id:
            raise EzykamProtocolError("rtc/config did not include p2pConfig.motoId")
        auth = p2p.get("auth") or rtc_config.get("auth")
        if not auth:
            raise EzykamProtocolError("rtc/config did not include an auth token")

        msid = self.mqtt.username.removeprefix("web_")
        self._channel = SignalingChannel(
            msid=msid,
            device_id=self.camera.device_id,
            moto_id=moto_id,
            session_id=self.session_id,
            protocol_version=str(rtc_config.get("protocolVersion") or "2.2"),
        )
        self.router.register(self.session_id, self._handle_signaling)

        from aiortc.rtcconfiguration import RTCIceTransportPolicy

        config_kwargs: dict[str, Any] = {}
        if self.ice_transport_policy:
            # aiortc expects the enum member, not the bare string.
            config_kwargs["iceTransportPolicy"] = RTCIceTransportPolicy(
                self.ice_transport_policy
            )
        pc = RTCPeerConnection(
            configuration=RTCConfiguration(
                iceServers=build_ice_servers(p2p, allow_turn=self.allow_turn), **config_kwargs
            )
        )
        self._pc = pc

        @pc.on("connectionstatechange")
        async def _on_conn_state() -> None:  # pragma: no cover - event driven
            self.stats.connection_state = pc.connectionState
            _LOGGER.debug("pc connectionState=%s", pc.connectionState)

        @pc.on("iceconnectionstatechange")
        async def _on_ice_state() -> None:  # pragma: no cover - event driven
            self.stats.ice_connection_state = pc.iceConnectionState
            _LOGGER.debug("pc iceConnectionState=%s", pc.iceConnectionState)

        @pc.on("track")
        async def _on_track(track: Any) -> None:  # pragma: no cover - event driven
            self._tracks.append(track)
            kind = getattr(track, "kind", "?")
            _LOGGER.info("Track received: %s (%s)", kind, getattr(track, "codec", None))
            if kind == "video":
                self._consume_video(track)
            else:
                self._consume_audio(track)

        if self._use_hevc_datachannel:
            # Portal's HEVC pipeline: audio sendonly + fmp4Stream datachannel.
            pc.addTransceiver("audio", direction="sendonly")
            dc = pc.createDataChannel("fmp4Stream", maxRetransmits=5)
            self._dc = dc

            @dc.on("open")
            def _on_dc_open() -> None:  # pragma: no cover - event driven
                try:
                    dc.send("start")
                except Exception as exc:  # noqa: BLE001
                    self.stats.errors.append(f"fmp4Stream open send failed: {exc}")

            @dc.on("message")
            def _on_dc_message(message: Any) -> None:  # pragma: no cover - event driven
                if isinstance(message, (bytes, bytearray)):
                    self.stats.dc_bytes_received += len(message)
                    task = asyncio.create_task(self._handle_fmp4_chunk(bytes(message)))
                    self._dc_decode_tasks.add(task)
                    task.add_done_callback(self._dc_decode_tasks.discard)
        else:
            # Portal's H.264 transceiver layout: audio sendrecv, video recvonly.
            pc.addTransceiver("audio", direction="sendrecv")
            pc.addTransceiver("video", direction="recvonly")

        offer = await pc.createOffer()
        await pc.setLocalDescription(offer)
        sdp = pc.localDescription.sdp

        if self.replay and self.replay.get("start_time") is not None:
            alloc = await self.client.jarvis_sd_allocate(
                self.camera.device_id, session_id=self.session_id, sdp=sdp
            )
            ans_sdp = (
                ((alloc.get("answer") or {}).get("value"))
                if isinstance(alloc, dict)
                else None
            )
            if not isinstance(ans_sdp, str) or not ans_sdp:
                raise EzykamProtocolError("Jarvis /sd/allocate returned no answer SDP")
            self._jarvis_sd_allocated = True
            self._answer_sdp = ans_sdp
            self.stats.answer_received_at = time.monotonic()
            self._started = True
            await pc.setRemoteDescription(
                RTCSessionDescription(sdp=self._answer_sdp, type="answer")
            )
            await self._wait_connected(connect_timeout)
            st = int(self.replay["start_time"])
            ed = int(self.replay.get("end_time", st))
            pt = int(self.replay.get("play_time", st))
            await self.client.jarvis_sd_play(
                self.camera.device_id,
                session_id=self.session_id,
                start_time=st,
                end_time=ed,
                play_time=pt,
            )
            return self.stats

        await self._send_offer(sdp, auth=str(auth), p2p=p2p)
        self._send_candidates_from_sdp(sdp)

        self._started = True
        try:
            await asyncio.wait_for(self._answer_event.wait(), timeout=_ANSWER_TIMEOUT)
        except asyncio.TimeoutError as exc:
            self.stats.errors.append("no answer within timeout")
            raise EzykamTransportError(
                f"No SDP answer from {self.camera.device_id} within {_ANSWER_TIMEOUT}s"
            ) from exc

        assert self._answer_sdp is not None
        await pc.setRemoteDescription(
            RTCSessionDescription(sdp=self._answer_sdp, type="answer")
        )
        await self._flush_pending_remote()

        await self._wait_connected(connect_timeout)
        self._hook_h264_receiver()
        if (
            self.auto_enforce_clarity
            and not self._use_hevc_datachannel
            and self._capabilities is not None
            and self._capabilities.support_clarity
            and self._capabilities.all_h264
            and self.replay is None
        ):
            try:
                await self.set_clarity(self._resolved.name == PROFILE_MAIN, timeout=5.0)
            except Exception as exc:  # noqa: BLE001 - best effort clarity upgrade
                _LOGGER.debug("Auto clarity command failed: %s", exc)
        return self.stats

    async def _send_offer(self, sdp: str, *, auth: str, p2p: Mapping[str, Any]) -> None:
        assert self._channel is not None
        profile = self._resolved
        assert profile is not None
        replay_block: dict[str, int]
        if self.replay and self.replay.get("start_time") is not None:
            replay_block = {
                "is_replay": 1,
                "start_time": int(self.replay["start_time"]),
                "end_time": int(self.replay.get("end_time", self.replay["start_time"])),
            }
        else:
            replay_block = {"is_replay": 0}
        raw_ices = list(p2p.get("ices") or [])
        filtered_ices = (
            raw_ices
            if self.allow_turn
            else [e for e in raw_ices if not (isinstance(e, dict) and _is_turn_url(e.get("urls") or e.get("url")))]
        )
        msg = {
            "sdp": sdp,
            "auth": auth,
            "mode": "webrtc",
            "datachannel_enable": profile.codec == "HEVC",
            "token": filtered_ices,
            "stream_type": profile.offer_stream_type,
            "replay": replay_block,
        }
        payload = self._channel.encode(PROTOCOL_SIGNALING, TYPE_OFFER, msg)
        await self.mqtt.publish(self._channel.out_topic, payload, qos=1)
        self.stats.offer_sent_at = time.monotonic()
        _LOGGER.info(
            "Offer sent for %s (%s %dx%d, stream_type=%d)",
            self.camera.device_id,
            profile.codec,
            profile.width,
            profile.height,
            profile.offer_stream_type,
        )

    def _send_candidates_from_sdp(self, sdp: str) -> None:
        """Mirror the portal's trickle behaviour from our gathered SDP."""
        if self._channel is None:
            return
        self.stats.local_candidates = extract_candidates(sdp)

        async def _send_all() -> None:
            for line in self.stats.local_candidates:
                if not should_signal_candidate(line):
                    continue
                msg = {"candidate": format_outbound_candidate(line), "mode": "webrtc"}
                payload = self._channel.encode(  # type: ignore[union-attr]
                    PROTOCOL_SIGNALING, TYPE_CANDIDATE, msg
                )
                try:
                    await self.mqtt.publish(self._channel.out_topic, payload, qos=1)  # type: ignore[union-attr]
                    self.stats.candidates_sent += 1
                except EzykamTransportError:
                    return

        asyncio.create_task(_send_all())

    # ------------------------------------------------------------------
    async def _handle_signaling(self, data: dict[str, Any]) -> None:
        header = data.get("header") or {}
        msg = data.get("msg") or {}
        msg_type = header.get("type")

        if msg_type == TYPE_ANSWER:
            sdp = msg.get("sdp") if isinstance(msg, dict) else None
            if not isinstance(sdp, str) or not sdp:
                _LOGGER.warning("Answer carried no sdp")
                return
            self._answer_sdp = sdp
            self.stats.answer_received_at = time.monotonic()
            self._answer_event.set()
            _LOGGER.debug("SDP answer received (%d bytes)", len(sdp))
            return

        if msg_type == TYPE_CANDIDATE:
            raw = msg.get("candidate") if isinstance(msg, dict) else None
            if isinstance(raw, str) and raw:
                await self._add_remote_candidate(raw)
            return

        if msg_type == TYPE_DISCONNECT:
            info = msg.get("info") if isinstance(msg, dict) else None
            code = msg.get("sdk_code") if isinstance(msg, dict) else None
            if code == 12 or info == "refused":
                self.stats.errors.append("session overflow (refused by cloud)")
                _LOGGER.warning("Cloud refused the session (session overflow)")
            else:
                self.stats.errors.append(f"device disconnect code={code}")
                _LOGGER.info("Device sent disconnect (code=%s)", code)
            return

        tid = header.get("tid")
        if isinstance(tid, str) and tid in self._pending_commands:
            fut = self._pending_commands.pop(tid)
            if not fut.done():
                self.stats.command_acks += 1
                fut.set_result(msg if isinstance(msg, dict) else {})
            return

        if msg_type in (TYPE_PLAYBACK_START, TYPE_PLAYBACK_FINISH) and self.on_event is not None:
            res = self.on_event(str(msg_type), msg if isinstance(msg, dict) else {})
            if asyncio.iscoroutine(res):
                await res
            return

        _LOGGER.debug("Ignoring signaling message type=%s", msg_type)

    async def send_command(
        self, msg_type: str, msg: dict[str, Any], *, timeout: float = 8.0
    ) -> dict[str, Any]:
        """Send one MQTT protocol ``312`` in-session command and await its ACK."""
        if self._channel is None:
            raise EzykamTransportError("Signaling channel is not open")
        tid = uuid.uuid4().hex
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending_commands[tid] = fut
        try:
            payload = self._channel.encode(PROTOCOL_COMMAND, msg_type, msg, tid=tid)
            await self.mqtt.publish(self._channel.out_topic, payload, qos=1)
            return await asyncio.wait_for(fut, timeout=timeout)
        finally:
            self._pending_commands.pop(tid, None)

    async def set_clarity(self, hd: bool, *, timeout: float = 8.0) -> dict[str, Any]:
        """Switch live H.264 stream quality in-session (0=HD main, 1=SD sub)."""
        cmd_val = CLARITY_HD if hd else CLARITY_SD
        ack = await self.send_command(
            TYPE_RESOLUTION, {"mode": "webrtc", "cmdValue": cmd_val}, timeout=timeout
        )
        if isinstance(ack, dict) and ack.get("resCode") == 0:
            self.stats.active_clarity = PROFILE_MAIN if hd else PROFILE_SUB
        return ack

    async def set_speaker(self, enabled: bool, *, timeout: float = 8.0) -> dict[str, Any]:
        """Enable or disable two-way intercom speaker over protocol ``312``."""
        return await self.send_command(
            TYPE_SPEAKER,
            {"mode": "webrtc", "cmdValue": SPEAKER_OPEN if enabled else SPEAKER_CLOSE},
            timeout=timeout,
        )

    async def playback_operation(
        self,
        operation: str,
        *,
        st: int | None = None,
        ed: int | None = None,
        play_time: int | None = None,
        timeout: float = 8.0,
    ) -> dict[str, Any]:
        """Send SD-replay transport control (``start``, ``pause``, ``resume``, ``stop``)."""
        if operation == "start":
            if st is None or ed is None:
                raise ValueError("playback_operation('start') requires st and ed")
            return await self.send_command(
                TYPE_PLAYBACK_START,
                {
                    "mode": "webrtc",
                    "operation": "start",
                    "st": int(st),
                    "ed": int(ed),
                    "playTime": int(play_time if play_time is not None else st),
                    "webrtc_sessionid": self.session_id,
                },
                timeout=timeout,
            )
        return await self.send_command(
            TYPE_PLAYBACK_OPERATION,
            {"mode": "webrtc", "operation": str(operation)},
            timeout=timeout,
        )

    async def collect_webrtc_stats(self) -> dict[str, Any]:
        """Return redacted RTP and ICE candidate-pair metrics from ``RTCPeerConnection``."""
        out: dict[str, Any] = {
            "video_packets": 0,
            "video_packets_lost": 0,
            "video_bytes": 0,
            "video_jitter_ms": 0.0,
            "audio_packets": 0,
            "audio_bytes": 0,
            "rtt_ms": None,
            "transport_bytes": 0,
            "dc_bytes_received": self.stats.dc_bytes_received,
            "dc_segments_received": self.stats.dc_segments_received,
        }
        pc = self._pc
        if pc is None:
            return out
        try:
            report = await pc.getStats()
        except Exception:  # noqa: BLE001
            return out
        by_id = dict(report.items()) if hasattr(report, "items") else {}
        selected_pair_id: str | None = None
        nominated_pair: Any = None
        for _sid, stat in report.items():
            stype = getattr(stat, "type", None)
            kind = getattr(stat, "kind", None)
            if stype == "inbound-rtp" and kind == "video":
                out["video_packets"] = int(getattr(stat, "packetsReceived", 0) or 0)
                out["video_packets_lost"] = int(getattr(stat, "packetsLost", 0) or 0)
                out["video_bytes"] = int(getattr(stat, "bytesReceived", 0) or 0)
                jitter = getattr(stat, "jitter", None)
                if jitter is not None:
                    out["video_jitter_ms"] = round(float(jitter) * 1000.0, 2)
            elif stype == "inbound-rtp" and kind == "audio":
                out["audio_packets"] = int(getattr(stat, "packetsReceived", 0) or 0)
                out["audio_bytes"] = int(getattr(stat, "bytesReceived", 0) or 0)
            elif stype == "candidate-pair" and getattr(stat, "state", None) == "succeeded":
                if getattr(stat, "nominated", False):
                    nominated_pair = stat
                if int(getattr(stat, "packetsReceived", 0) or 0) > 0:
                    rtt = getattr(stat, "currentRoundTripTime", None)
                    if rtt is not None:
                        out["rtt_ms"] = round(float(rtt) * 1000.0, 1)
            elif stype == "transport":
                out["transport_bytes"] = int(getattr(stat, "bytesReceived", 0) or 0)
                selected_pair_id = getattr(stat, "selectedCandidatePairId", None) or selected_pair_id

        pair = by_id.get(selected_pair_id) if selected_pair_id else nominated_pair
        if pair is None:
            pair = nominated_pair
        if pair is not None:
            lc = by_id.get(getattr(pair, "localCandidateId", None))
            rc = by_id.get(getattr(pair, "remoteCandidateId", None))
            l_type = str(getattr(lc, "candidateType", "") or "").lower()
            r_type = str(getattr(rc, "candidateType", "") or "").lower()
            uses_relay = (l_type == "relay") or (r_type == "relay")
            is_lan = (l_type == "host") and (r_type == "host")
            pair_info = {
                "local_type": l_type or "unknown",
                "remote_type": r_type or "unknown",
                "protocol": str(getattr(lc, "protocol", "") or getattr(rc, "protocol", "") or "udp").lower(),
                "uses_relay": uses_relay,
                "is_direct_lan": is_lan,
                "rtt_ms": out["rtt_ms"],
            }
            self.stats.selected_pair = pair_info
            out["selected_pair"] = pair_info
        return out

    async def _handle_fmp4_chunk(self, chunk: bytes) -> None:
        asm = self._fmp4_assembler
        if asm is None:
            return
        assembled = asm.feed(chunk)
        if assembled is None:
            return
        is_init, blob = assembled
        now = time.monotonic()
        self.stats.last_media_at = now
        self.stats.dc_segments_received = asm.segments_completed
        if self.on_fmp4_segment is not None:
            res = self.on_fmp4_segment(blob, is_init)
            if asyncio.iscoroutine(res):
                await res
        if is_init or not asm.init_segment:
            return
        sparse_only = False
        if not self.decode_video_frames:
            if self.hevc_decode_interval_s <= 0.0:
                return
            if (now - self._last_hevc_decode_mono) < self.hevc_decode_interval_s:
                return
            self._last_hevc_decode_mono = now
            sparse_only = True
        elif self.hevc_decode_interval_s > 0.0:
            if (now - self._last_hevc_decode_mono) < self.hevc_decode_interval_s:
                return
            self._last_hevc_decode_mono = now

        loop = asyncio.get_running_loop()
        async with self._dc_decode_lock:
            try:
                frames = await loop.run_in_executor(
                    None, decode_fmp4_segment, asm.init_segment, blob
                )
            except Exception as exc:  # noqa: BLE001
                self.stats.errors.append(f"fmp4 decode error: {exc}")
                return
            if sparse_only:
                if frames:
                    await self._emit_video_frame(frames[0])
            else:
                for frame in frames:
                    await self._emit_video_frame(frame)

    async def _emit_video_frame(self, frame: Any) -> None:
        self.stats.video_frames += 1
        self.stats.last_media_at = time.monotonic()
        self.stats.last_width = frame.width
        self.stats.last_height = frame.height
        if self.on_video_frame is not None:
            result = self.on_video_frame(frame)
            if asyncio.iscoroutine(result):
                await result

    async def _add_remote_candidate(self, raw: str) -> None:
        if self._pc is None:
            return
        self.stats.candidates_received += 1
        self.stats.remote_candidates.append(normalise_inbound_candidate(raw))

        # The device may trickle candidates before the answer lands; aiortc
        # logs a warning (and drops them) until a remote description exists.
        if self._pc.remoteDescription is None:
            self._pending_remote.append(raw)
            _LOGGER.debug(
                "Buffering remote candidate until the answer is applied (%d pending)",
                len(self._pending_remote),
            )
            return

        await self._apply_remote_candidate(raw)

    async def _apply_remote_candidate(self, raw: str) -> None:
        if self._pc is None:
            return
        from aiortc.sdp import candidate_from_sdp

        try:
            sdp_line = normalise_inbound_candidate(raw)
            candidate = candidate_from_sdp(sdp_line)
            candidate.sdpMid = "0"
            candidate.sdpMLineIndex = 0
            await self._pc.addIceCandidate(candidate)
        except Exception as exc:  # noqa: BLE001 - one bad candidate must not kill the stream
            _LOGGER.debug("Dropping unusable remote candidate: %s", type(exc).__name__)

    async def _flush_pending_remote(self) -> None:
        """Apply candidates that arrived before the remote description."""
        pending, self._pending_remote = self._pending_remote, []
        for raw in pending:
            await self._apply_remote_candidate(raw)
        if pending:
            _LOGGER.debug("Applied %d buffered remote candidate(s)", len(pending))

    # ------------------------------------------------------------------
    async def _wait_connected(self, timeout: float) -> None:
        assert self._pc is not None
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            state = self._pc.connectionState
            if state == "connected":
                self.stats.connected_at = time.monotonic()
                self.stats.connection_state = state
                return
            if state == "failed":
                raise EzykamTransportError(
                    f"WebRTC connection to {self.camera.device_id} failed"
                )
            await asyncio.sleep(0.1)
        raise EzykamTransportError(
            f"WebRTC did not connect within {timeout:.0f}s "
            f"(state={self._pc.connectionState}, "
            f"ice={self._pc.iceConnectionState})"
        )

    def _hook_h264_receiver(self) -> None:
        """Intercept depayloaded H.264 Annex-B frames before aiortc decodes them."""
        if self._use_hevc_datachannel or self._pc is None or self._h264_hooked:
            return
        for tr in self._pc.getTransceivers():
            if getattr(tr, "kind", None) == "video" and getattr(tr, "receiver", None) is not None:
                rx = tr.receiver
                q = getattr(rx, "_RTCRtpReceiver__decoder_queue", None)
                if q is None:
                    continue
                orig_put = q.put
                loop = asyncio.get_running_loop()

                def _tap_put(item: Any) -> Any:
                    if item is not None:
                        _codec, enc = item
                        self.stats.last_media_at = time.monotonic()
                        cb = self.on_h264_au
                        if cb is not None:
                            try:
                                res = cb(bytes(enc.data), int(enc.timestamp))
                                if asyncio.iscoroutine(res):
                                    loop.create_task(res)
                            except Exception as exc:  # noqa: BLE001
                                _LOGGER.debug("on_h264_au callback error: %s", exc)
                        if not self.decode_video_frames:
                            return None
                    return orig_put(item)

                q.put = _tap_put
                self._h264_hooked = True
                break

    def _consume_video(self, track: Any) -> None:
        self._hook_h264_receiver()

        async def _run() -> None:
            try:
                # aiortc tracks are NOT async iterators: they expose recv().
                while True:
                    frame = await track.recv()
                    await self._emit_video_frame(frame)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - end-of-stream etc.
                self.stats.errors.append(
                    f"video track ended: {type(exc).__name__}: {exc}"
                )
                _LOGGER.debug("Video track ended: %s: %s", type(exc).__name__, exc)

        asyncio.create_task(_run())

    def _consume_audio(self, track: Any) -> None:
        async def _run() -> None:
            try:
                while True:
                    await track.recv()
                    self.stats.audio_frames += 1
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                _LOGGER.debug("Audio track ended: %s: %s", type(exc).__name__, exc)
                return

        asyncio.create_task(_run())

    # ------------------------------------------------------------------
    async def stop(self) -> None:
        """Tear down signaling, Jarvis SD replay allocation, and the peer connection."""
        if self._jarvis_sd_allocated:
            self._jarvis_sd_allocated = False
            try:
                await self.client.jarvis_sd_close(
                    self.camera.device_id, session_id=self.session_id
                )
            except Exception:  # noqa: BLE001 - best effort on the way out
                pass
        if self._channel is not None:
            self.router.unregister(self.session_id)
            try:
                msg = {"type": "disconnect", "reason": 4}
                payload = self._channel.encode(
                    PROTOCOL_SIGNALING, TYPE_DISCONNECT, msg
                )
                await self.mqtt.publish(self._channel.out_topic, payload, qos=1)
            except Exception:  # noqa: BLE001 - best effort on the way out
                pass
            self._channel = None

        pc = self._pc
        self._pc = None
        for task in list(self._dc_decode_tasks):
            task.cancel()
        self._dc_decode_tasks.clear()
        for fut in list(self._pending_commands.values()):
            if not fut.done():
                fut.cancel()
        self._pending_commands.clear()
        self._dc = None
        if pc is not None:
            try:
                await pc.close()
            except Exception:  # noqa: BLE001
                pass
        self._started = False
        _LOGGER.debug("Session %s stopped", self.session_id)
