"""Core orchestration and telemetry engine for Ezykam Probe Studio."""

from __future__ import annotations

import asyncio
import datetime as dt
import importlib.util
import io
import json
import logging
import os
import re
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable

from custom_components.ezykam.core import (
    EzykamClient,
    EzykamError,
    QrLoginError,
    QrLoginFlow,
    SessionExpiredError,
    discover,
)
from custom_components.ezykam.core.discovery import DiscoveryResult
from custom_components.ezykam.core.errors import EzykamProtocolError
from custom_components.ezykam.core.models import AuthSession, Camera, QrChallenge
from custom_components.ezykam.core.mqtt import EzykamMqttClient, user_topic
from custom_components.ezykam.core.redact import redact
from custom_components.ezykam.core.webrtc import (
    PROFILE_MAIN,
    PROFILE_SUB,
    SessionRouter,
    SkillCapabilities,
    StreamProfile,
    WebRtcSession,
    list_profiles,
    parse_capabilities,
    parse_skill,
    query_sd_records_jarvis,
    query_sd_records_mqtt,
    resolve_profile,
)

from .bakeoff import build_bakeoff_report
from .digest import DigestEngine
from .edge import EdgeStoreAgent
from .health_monitor import CameraHealthMonitor
from .notifier import AlertNotifier
from .pos import PosCorrelationEngine
from .recorder import (
    ChunkVault,
    FpsRateLimiter,
    RecorderPolicy,
    RecorderSession,
    SegmentRingBuffer,
)
from .shards import ShardManager, compute_session_ttl_status
from .telemetry import collect_fleet_metrics, render_prometheus
from .vision import (
    CameraVisionWorker,
    VisionConfig,
    YoloOnnxDetector,
    render_annotated_jpeg,
)

_LOGGER = logging.getLogger(__name__)

SESSION_LIFETIME_DAYS = 3.0
SESSION_EXPIRY_WARN_DAYS = 2.5
DEFAULT_QR_TIMEOUT = 300.0
DEFAULT_JPEG_QUALITY = 82
STREAM_STALL_THRESHOLD_S = 12.0


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _restrict_file(path: Path) -> None:
    """Apply owner-only permissions (0600) where supported."""
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _parse_sd_storage(dps: dict[str, Any] | Any) -> dict[str, Any] | None:
    """Parse Tuya microSD status & capacity datapoints (dp109/dp110/dp150/dp151)."""
    if not isinstance(dps, dict):
        return None
    raw_109 = dps.get("109")
    total_kb = used_kb = free_kb = None
    if isinstance(raw_109, str) and "|" in raw_109:
        parts = raw_109.split("|")
        if len(parts) >= 3:
            try:
                total_kb = int(parts[0])
                used_kb = int(parts[1])
                free_kb = int(parts[2])
            except ValueError:
                total_kb = used_kb = free_kb = None
    if total_kb is None and "110" not in dps and "150" not in dps:
        return None
    gib = 1024.0 * 1024.0
    total_gb = round(total_kb / gib, 2) if total_kb is not None else None
    used_gb = round(used_kb / gib, 2) if used_kb is not None else None
    free_gb = round(free_kb / gib, 2) if free_kb is not None else None
    used_pct = (
        round((used_kb / total_kb) * 100.0, 1)
        if total_kb and used_kb is not None
        else None
    )
    return {
        "raw_109": raw_109,
        "total_kb": total_kb,
        "used_kb": used_kb,
        "free_kb": free_kb,
        "total_gb": total_gb,
        "used_gb": used_gb,
        "free_gb": free_gb,
        "used_pct": used_pct,
        "status_code": dps.get("110"),
        "record_enabled": dps.get("150"),
        "record_mode": str(dps["151"]) if "151" in dps else None,
    }


def _frame_to_jpeg(frame: Any, *, quality: int = DEFAULT_JPEG_QUALITY) -> bytes:
    """Encode an ``av.VideoFrame`` (or PIL-compatible object) to JPEG bytes."""
    if hasattr(frame, "to_image"):
        image = frame.to_image()
    elif hasattr(frame, "to_ndarray"):
        from PIL import Image

        image = Image.fromarray(frame.to_ndarray(format="rgb24"))
    else:
        raise TypeError(f"Unsupported frame object: {type(frame).__name__}")

    if image.mode != "RGB":
        image = image.convert("RGB")
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _frame_to_png(frame: Any) -> bytes:
    """Encode a decoded video frame to PNG bytes for lossless snapshot export."""
    if hasattr(frame, "to_image"):
        image = frame.to_image()
    elif hasattr(frame, "to_ndarray"):
        from PIL import Image

        image = Image.fromarray(frame.to_ndarray(format="rgb24"))
    else:
        raise TypeError(f"Unsupported frame object: {type(frame).__name__}")

    if image.mode != "RGB":
        image = image.convert("RGB")
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


@dataclass(slots=True)
class CameraAssessment:
    """Redacted RTC capability and OpenCV/AI readiness report for one camera."""

    device_id: str
    probed_at: str
    rtc_config_ms: float
    supports_webrtc: bool
    protocol_version: str
    supports_ptz: bool
    supports_webrtc_record: bool
    profiles: list[dict[str, Any]]
    audios: list[dict[str, Any]]
    ice_servers_redacted: Any
    selected_for_main: dict[str, Any] | None
    selected_for_sub: dict[str, Any] | None
    fallback_to_sub_on_main: bool
    ai_verdict: str
    ai_verdict_detail: str
    capabilities: dict[str, Any] = field(default_factory=dict)
    hevc_datachannel_supported: bool = False
    error: str | None = None
    raw_rtc_redacted: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "device_id": self.device_id,
            "probed_at": self.probed_at,
            "rtc_config_ms": round(self.rtc_config_ms, 1),
            "supports_webrtc": self.supports_webrtc,
            "protocol_version": self.protocol_version,
            "supports_ptz": self.supports_ptz,
            "supports_webrtc_record": self.supports_webrtc_record,
            "profiles": self.profiles,
            "audios": self.audios,
            "ice_servers": self.ice_servers_redacted,
            "selected_for_main": self.selected_for_main,
            "selected_for_sub": self.selected_for_sub,
            "fallback_to_sub_on_main": self.fallback_to_sub_on_main,
            "ai_verdict": self.ai_verdict,
            "ai_verdict_detail": self.ai_verdict_detail,
            "capabilities": self.capabilities,
            "hevc_datachannel_supported": self.hevc_datachannel_supported,
            "error": self.error,
        }


@dataclass
class ActiveStreamState:
    """Runtime container for one live camera WebRTC session + telemetry."""

    device_id: str
    camera_name: str
    requested_profile: str
    force_relay: bool
    session: WebRtcSession
    target_fps: float = 0.0
    allow_hevc: bool = True
    is_replay: bool = False
    replay_window: dict[str, int] | None = None
    fps_limiter: FpsRateLimiter = field(default_factory=lambda: FpsRateLimiter(None))
    status: str = "negotiating"  # negotiating | streaming | stopped | error
    started_at_monotonic: float = field(default_factory=time.monotonic)
    started_at_iso: str = field(default_factory=_utcnow_iso)
    negotiate_ms: float = 0.0
    time_to_first_frame_ms: float | None = None
    frame_seq: int = 0
    raw_frames_received: int = 0
    latest_frame: Any = None
    cached_jpeg_seq: int = -1
    cached_jpeg: bytes | None = None
    last_encode_ms: float = 0.0
    first_frame_monotonic: float = 0.0
    last_frame_monotonic: float = 0.0
    last_media_monotonic: float = 0.0
    decode_video_frames: bool = True
    hevc_decode_interval_s: float = 0.0
    frame_timestamps: deque[float] = field(default_factory=lambda: deque(maxlen=60))
    frame_condition: asyncio.Condition = field(default_factory=asyncio.Condition)
    webrtc_stats: dict[str, Any] = field(default_factory=dict)
    _prev_bytes: int = 0
    _prev_bytes_at: float = 0.0
    bitrate_kbps: float = 0.0
    last_error: str | None = None
    monitor_task: asyncio.Task[None] | None = None
    recorder_status_provider: Callable[[], dict[str, Any] | None] | None = None
    ring_buffer: SegmentRingBuffer = field(default_factory=SegmentRingBuffer)
    vision_worker: CameraVisionWorker | None = None
    watchdog_reconnects: int = 0
    auto_watchdog: bool = True
    shard_id: str = "primary"
    hd_boosted: bool = False
    hd_boost_strategy: str | None = None
    hd_boost_reason: str | None = None
    hd_boost_until_mono: float = 0.0
    hd_boost_count: int = 0
    allow_turn: bool = True
    ice_mode: str = "all"

    @property
    def live_fps(self) -> float:
        now = time.monotonic()
        if not self.frame_timestamps or (now - self.frame_timestamps[-1]) > 4.0:
            return 0.0
        cutoff = now - 5.0
        recent = [ts for ts in self.frame_timestamps if ts >= cutoff]
        if len(recent) < 2:
            return 0.0
        span = recent[-1] - recent[0]
        if span < 0.5:
            # Batched fMP4 GOP bursts arrive inside <1 ms wall time; average over
            # observed stream lifetime (min 1 s) instead of dividing by sub-ms deltas.
            since_first = (
                now - self.first_frame_monotonic
                if self.first_frame_monotonic > 0
                else 1.0
            )
            span = max(span, min(5.0, max(1.0, since_first)))
            return min(60.0, len(recent) / span)
        return (len(recent) - 1) / span

    def update_webrtc_stats(self, raw_stats: dict[str, Any]) -> None:
        now = time.monotonic()
        total_bytes = int(
            raw_stats.get("video_bytes")
            or raw_stats.get("dc_bytes_received")
            or raw_stats.get("transport_bytes")
            or 0
        )
        if self._prev_bytes_at > 0 and now > self._prev_bytes_at and total_bytes >= self._prev_bytes:
            dt_s = now - self._prev_bytes_at
            self.bitrate_kbps = round(((total_bytes - self._prev_bytes) * 8.0) / (dt_s * 1000.0), 1)
        self._prev_bytes = total_bytes
        self._prev_bytes_at = now
        self.webrtc_stats = dict(raw_stats)

    def get_or_encode_jpeg(self) -> bytes | None:
        if self.latest_frame is None:
            return None
        if self.cached_jpeg is not None and self.cached_jpeg_seq == self.frame_seq:
            return self.cached_jpeg
        t0 = time.perf_counter()
        jpeg = _frame_to_jpeg(self.latest_frame)
        self.last_encode_ms = (time.perf_counter() - t0) * 1000.0
        self.cached_jpeg = jpeg
        self.cached_jpeg_seq = self.frame_seq
        return jpeg

    def telemetry_dict(self) -> dict[str, Any]:
        stats = self.session.stats
        resolved = self.session.resolved_profile
        width = stats.last_width or (resolved.width if resolved else 0)
        height = stats.last_height or (resolved.height if resolved else 0)
        uptime_s = max(0.0, time.monotonic() - self.started_at_monotonic)
        ice_path = stats.describe_ice_path(forced_relay=self.force_relay)
        stalled = (
            self.status == "streaming"
            and self.last_frame_monotonic > 0
            and (time.monotonic() - self.last_frame_monotonic) > STREAM_STALL_THRESHOLD_S
        )
        return {
            "device_id": self.device_id,
            "camera_name": self.camera_name,
            "status": self.status,
            "stalled": stalled,
            "requested_profile": self.requested_profile,
            "force_relay": self.force_relay,
            "allow_hevc": self.allow_hevc,
            "is_replay": self.is_replay,
            "replay_window": self.replay_window,
            "target_fps": self.target_fps,
            "limiter": self.fps_limiter.snapshot(),
            "resolved_profile": resolved.as_dict() if resolved else None,
            "started_at": self.started_at_iso,
            "uptime_s": round(uptime_s, 1),
            "negotiate_ms": round(self.negotiate_ms, 1),
            "time_to_first_frame_ms": (
                round(self.time_to_first_frame_ms, 1)
                if self.time_to_first_frame_ms is not None
                else None
            ),
            "live_fps": round(self.live_fps, 1),
            "frame_seq": self.frame_seq,
            "raw_frames_received": self.raw_frames_received,
            "last_encode_ms": round(self.last_encode_ms, 2),
            "bitrate_kbps": self.bitrate_kbps,
            "webrtc_stats": dict(self.webrtc_stats),
            "recorder": (
                self.recorder_status_provider()
                if self.recorder_status_provider is not None
                else None
            ),
            "opencv_shape": [height, width, 3] if width and height else None,
            "opencv_dtype": "uint8" if width and height else None,
            "bgr24_frame_bytes": (width * height * 3) if width and height else None,
            "stats": stats.as_dict(),
            "ice_path": redact(ice_path),
            "ring_buffer": self.ring_buffer.status(),
            "vision": self.vision_worker.status() if self.vision_worker is not None else None,
            "watchdog_reconnects": self.watchdog_reconnects,
            "auto_watchdog": self.auto_watchdog,
            "shard_id": self.shard_id,
            "allow_turn": self.allow_turn,
            "ice_mode": self.ice_mode,
            "hd_boost": {
                "active": self.hd_boosted,
                "strategy": self.hd_boost_strategy,
                "reason": self.hd_boost_reason,
                "remaining_s": (
                    max(0.0, round(self.hd_boost_until_mono - time.monotonic(), 1))
                    if self.hd_boosted and self.hd_boost_until_mono > 0
                    else 0.0
                ),
                "boost_count": self.hd_boost_count,
            },
            "last_error": self.last_error,
        }


ClientFactory = Callable[..., EzykamClient]
MqttFactory = Callable[..., EzykamMqttClient]
SessionFactory = Callable[..., WebRtcSession]
DiscoverFn = Callable[[EzykamClient], Awaitable[DiscoveryResult]]


def evaluate_rtc_capability(device_id: str, cfg: Any, *, rtc_ms: float) -> CameraAssessment:
    """Turn a raw ``rtc/config`` payload into a redacted AI-readiness assessment."""
    if not isinstance(cfg, dict):
        raise EzykamProtocolError("rtc/config did not return a dictionary")

    supports_webrtc = bool(cfg.get("supportsWebrtc"))
    protocol_version = str(cfg.get("protocolVersion") or "unknown")
    supports_ptz = bool(cfg.get("supportsPtz"))
    supports_record = bool(cfg.get("supportWebrtcRecord"))

    raw_skill = cfg.get("skill")
    parsed_skill: dict[str, Any] = {}
    profiles: list[StreamProfile] = []
    audios: list[dict[str, Any]] = []
    skill_error: str | None = None

    if raw_skill:
        try:
            parsed_skill = parse_skill(raw_skill)
            profiles = list_profiles(cfg)
            audios = [
                {
                    "codec_type": a.get("codecType"),
                    "channels": a.get("channels"),
                    "sample_rate": a.get("sampleRate"),
                    "data_bit": a.get("dataBit"),
                }
                for a in (parsed_skill.get("audios") or [])
                if isinstance(a, dict)
            ]
        except EzykamProtocolError as exc:
            skill_error = str(exc)

    selected_main: StreamProfile | None = None
    selected_sub: StreamProfile | None = None
    main_error: str | None = None
    sub_error: str | None = None

    if profiles:
        try:
            selected_main = resolve_profile(cfg, PROFILE_MAIN, require_h264=True)
        except EzykamProtocolError as exc:
            main_error = str(exc)
        try:
            selected_sub = resolve_profile(cfg, PROFILE_SUB, require_h264=True)
        except EzykamProtocolError as exc:
            sub_error = str(exc)

    raw_main = next((p for p in profiles if p.name == PROFILE_MAIN), None)
    fallback_to_sub = bool(
        raw_main and not raw_main.is_h264 and selected_main and selected_main.name == PROFILE_SUB
    )

    if not supports_webrtc:
        verdict = "BLOCKED_NO_WEBRTC"
        detail = "Camera reported supportsWebrtc=false; cloud WebRTC unavailable."
    elif skill_error:
        verdict = "BLOCKED_PROTOCOL"
        detail = f"Unusable stream skill metadata: {skill_error}"
    elif not profiles:
        verdict = "BLOCKED_NO_PROFILES"
        detail = "Camera advertised no main/sub video profiles in skill JSON."
    elif selected_main is None and selected_sub is None:
        verdict = "BLOCKED_HEVC_ONLY"
        detail = main_error or "Camera only offers H.265/HEVC; aiortc/PyAV path requires H.264."
    elif fallback_to_sub and selected_main is not None and raw_main is not None:
        verdict = "FALLBACK_SUB"
        detail = (
            f"Main stream is {raw_main.codec} ({raw_main.width}x{raw_main.height}); "
            f"auto-falls back to H.264 {selected_main.name} ({selected_main.width}x{selected_main.height})."
        )
    elif selected_main is not None:
        verdict = "READY_MAIN"
        detail = (
            f"H.264 main stream supported directly ({selected_main.width}x{selected_main.height}) "
            "for full-res OpenCV/AI frames."
        )
    else:
        assert selected_sub is not None
        verdict = "READY_SUB_ONLY"
        detail = f"H.264 substream available ({selected_sub.width}x{selected_sub.height})."

    p2p = cfg.get("p2pConfig") if isinstance(cfg.get("p2pConfig"), dict) else {}
    ices_redacted = redact(p2p.get("ices") or [])
    raw_redacted = redact(cfg)
    if isinstance(raw_redacted, dict) and parsed_skill:
        raw_redacted["skill_parsed"] = redact(parsed_skill)

    caps = SkillCapabilities()
    if parsed_skill or isinstance(cfg, dict):
        try:
            caps = parse_capabilities(cfg)
        except EzykamProtocolError:
            pass
    hevc_dc_supported = any(p.codec == "HEVC" for p in profiles)

    return CameraAssessment(
        device_id=device_id,
        probed_at=_utcnow_iso(),
        rtc_config_ms=rtc_ms,
        supports_webrtc=supports_webrtc,
        protocol_version=protocol_version,
        supports_ptz=supports_ptz,
        supports_webrtc_record=supports_record,
        profiles=[p.as_dict() for p in profiles],
        audios=audios,
        ice_servers_redacted=ices_redacted,
        selected_for_main=selected_main.as_dict() if selected_main else None,
        selected_for_sub=selected_sub.as_dict() if selected_sub else None,
        fallback_to_sub_on_main=fallback_to_sub,
        ai_verdict=verdict,
        ai_verdict_detail=detail,
        capabilities=caps.as_dict(),
        hevc_datachannel_supported=hevc_dc_supported,
        error=main_error if (verdict == "BLOCKED_HEVC_ONLY") else (skill_error or sub_error),
        raw_rtc_redacted=raw_redacted if isinstance(raw_redacted, dict) else {},
    )


class ProbeStudioService:
    """Async controller coordinating QR auth, discovery, RTC probe and WebRTC streams."""

    def __init__(
        self,
        *,
        session_path: Path,
        frames_dir: Path,
        vault_dir: Path | None = None,
        digest_dir: Path | None = None,
        shards_dir: Path | None = None,
        pos_store_path: Path | None = None,
        webhook_config_path: Path | None = None,
        edge_dir: Path | None = None,
        hq_dir: Path | None = None,
        detector: YoloOnnxDetector | None = None,
        freeze_reconnect_s: float = 15.0,
        max_watchdog_reconnects: int = 5,
        auto_hd_on_alert: bool = True,
        auto_hd_duration_s: float = 30.0,
        client_factory: ClientFactory | None = None,
        mqtt_factory: MqttFactory | None = None,
        session_factory: SessionFactory | None = None,
        discover_fn: DiscoverFn | None = None,
    ) -> None:
        self.session_path = session_path
        self.frames_dir = frames_dir
        self._client_factory = client_factory or (lambda **kw: EzykamClient(**kw))
        self._mqtt_factory = mqtt_factory or (lambda **kw: EzykamMqttClient(**kw))
        self._session_factory = session_factory or (lambda **kw: WebRtcSession(**kw))
        self._discover_fn = discover_fn or discover

        self._auth_lock = asyncio.Lock()
        self._mqtt_lock = asyncio.Lock()
        self._stream_locks: dict[str, asyncio.Lock] = {}
        self._ptz_stop_tasks: dict[str, asyncio.Task[None]] = {}
        self._hd_boost_tasks: dict[str, asyncio.Task[None]] = {}
        self._reconnect_tasks: dict[str, asyncio.Task[None]] = {}

        self.auth_state: str = "idle"  # idle | qr_pending | authenticated | error
        self.auth_status_text: str = "Not connected. Generate a QR code or restore saved session."
        self.last_error: str | None = None

        self._client: EzykamClient | None = None
        self._flow: QrLoginFlow | None = None
        self._qr_task: asyncio.Task[None] | None = None
        self._challenge: QrChallenge | None = None
        self._qr_mint_ms: float | None = None

        self.discovery: DiscoveryResult | None = None
        self.discovery_ms: float | None = None
        self.assessments: dict[str, CameraAssessment] = {}

        self.router = SessionRouter()
        self._mqtt: EzykamMqttClient | None = None
        self.get_msid_ms: float | None = None
        self.mqtt_connect_ms: float | None = None

        self.streams: dict[str, ActiveStreamState] = {}
        base_state_dir = frames_dir.parent
        self.vault = ChunkVault(vault_dir or (base_state_dir / "recordings"))
        self.recorder_policy = RecorderPolicy()
        self.recorders: dict[str, RecorderSession] = {}
        self.detector = detector or YoloOnnxDetector()
        self.vision_configs: dict[str, VisionConfig] = {}
        self.ai_alerts: deque[dict[str, Any]] = deque(maxlen=60)
        self.digest_engine = DigestEngine(digest_dir or (base_state_dir / "digests"))
        self.notifier = AlertNotifier(webhook_config_path or (base_state_dir / "webhook_config.json"))
        self.pos_engine = PosCorrelationEngine(pos_store_path or (base_state_dir / "pos_events.json"))
        self.edge_agent = EdgeStoreAgent(
            edge_dir or (base_state_dir / "edge"),
            hq_dir or (base_state_dir / "hq_inbox"),
        )
        self.events: deque[dict[str, Any]] = deque(maxlen=150)
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self.shard_manager = ShardManager(
            shards_dir=shards_dir or (base_state_dir / "shards"),
            client_factory=self._client_factory,
            mqtt_factory=self._mqtt_factory,
            discover_fn=self._discover_fn,
            assess_fn=lambda did, cfg, ms: evaluate_rtc_capability(did, cfg, rtc_ms=ms),
            on_log=lambda lvl, stg, msg: self._log_event(lvl, stg, msg),
            on_change=lambda: self._emit_state(),
        )
        self._freeze_reconnect_s = max(0.2, float(freeze_reconnect_s))
        self._max_watchdog_reconnects = max(0, int(max_watchdog_reconnects))
        self.auto_hd_on_alert = bool(auto_hd_on_alert)
        self.auto_hd_duration_s = max(5.0, float(auto_hd_duration_s))
        self._loop: asyncio.AbstractEventLoop | None = None
        self._auto_digest_task: asyncio.Task[None] | None = None
        self._digest_schedule: dict[str, Any] = {
            "enabled": False,
            "opening_hhmm": "09:00",
            "closing_hhmm": "23:30",
            "sample_idle": True,
            "last_opening_date": None,
            "last_closing_date": None,
        }
        self.history_cache: dict[str, dict[str, Any]] = {}
        self._telemetry_task: asyncio.Task[None] | None = None
        self.health_monitor = CameraHealthMonitor(
            config_path=base_state_dir / "health_monitor_config.json",
            cameras_provider=self._health_cameras_snapshot,
            refresh_discovery_fn=self._health_refresh_discovery,
            notify_fn=self.notifier.send_alert,
            on_log=lambda lvl, stg, msg, details=None: self._log_event(lvl, stg, msg, details),
            on_change=lambda: self._emit_state(),
        )

    # ------------------------------------------------------------------
    # SSE event bus
    # ------------------------------------------------------------------
    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=64)
        self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(queue)

    def _emit(self, event_type: str, data: dict[str, Any]) -> None:
        payload = {"type": event_type, "ts": _utcnow_iso(), "data": redact(data)}
        dead: list[asyncio.Queue[dict[str, Any]]] = []
        for queue in self._subscribers:
            try:
                if queue.full():
                    queue.get_nowait()
                queue.put_nowait(payload)
            except Exception:  # noqa: BLE001
                dead.append(queue)
        for q in dead:
            self._subscribers.discard(q)

    def _log_event(
        self, level: str, stage: str, message: str, detail: dict[str, Any] | None = None
    ) -> None:
        entry = {
            "ts": _utcnow_iso(),
            "level": level,
            "stage": stage,
            "message": message,
            "detail": redact(detail) if detail else None,
        }
        self.events.append(entry)
        self._emit("log", entry)

    def _emit_state(self) -> None:
        self._emit("state", self.snapshot())

    def _ensure_telemetry_loop(self) -> None:
        if self._telemetry_task is not None and not self._telemetry_task.done():
            return
        self._telemetry_task = asyncio.create_task(
            self._telemetry_broadcaster(), name="probe-telemetry"
        )

    async def _telemetry_broadcaster(self) -> None:
        tick = 0
        try:
            while self.streams:
                tick += 1
                if tick % 5 == 0:
                    for state in list(self.streams.values()):
                        if hasattr(state.session, "collect_webrtc_stats"):
                            try:
                                raw = await state.session.collect_webrtc_stats()
                                state.update_webrtc_stats(raw)
                            except Exception:  # noqa: BLE001
                                pass
                if tick % 3 == 0:
                    await self._poll_pos_and_expiry_tick()
                emit_heavy = tick % 6 == 1
                metrics_payload = (
                    collect_fleet_metrics(self)
                    if (tick % 3 == 1 or emit_heavy)
                    else None
                )
                vault_listing = self.vault.list_chunks() if emit_heavy else None
                chain_audit = self.vault.get_chain_status(max_age_s=60.0) if emit_heavy else None
                edge_st = (
                    self.edge_agent.status(
                        vault_total_bytes=(vault_listing or {}).get("total_bytes", 0)
                    )
                    if emit_heavy
                    else None
                )
                bakeoff_payload = (
                    build_bakeoff_report(
                        metrics=metrics_payload or {},
                        edge_status=edge_st or {},
                        chain_audit=chain_audit or {},
                    )
                    if emit_heavy
                    else None
                )
                self._emit(
                    "telemetry",
                    {
                        "streams": {
                            dev_id: state.telemetry_dict()
                            for dev_id, state in self.streams.items()
                        },
                        "mqtt": self._mqtt.describe() if self._mqtt else None,
                        "recorder": {
                            "policy": self.recorder_policy.as_dict(),
                            "active": {
                                dev_id: rec.status()
                                for dev_id, rec in self.recorders.items()
                            },
                            "vault": vault_listing,
                            "chain": chain_audit,
                        },
                        "metrics": metrics_payload,
                        "pos": self.pos_engine.summary()
                        if emit_heavy
                        else None,
                        "edge": edge_st,
                        "bakeoff": bakeoff_payload,
                    },
                )
                await asyncio.sleep(0.35)
        except asyncio.CancelledError:
            pass

    # ------------------------------------------------------------------
    # Snapshot / Reporting (always redacted)
    # ------------------------------------------------------------------
    def _environment_info(self) -> dict[str, Any]:
        return {
            "numpy_installed": importlib.util.find_spec("numpy") is not None,
            "cv2_installed": importlib.util.find_spec("cv2") is not None,
            "onnxruntime_installed": importlib.util.find_spec("onnxruntime") is not None,
            "yolo_model": self.detector.describe(),
            "saved_session_exists": self.session_path.is_file(),
            "session_path": str(self.session_path),
            "frames_dir": str(self.frames_dir),
        }

    def _auth_summary(self) -> dict[str, Any]:
        auth = self._client.auth if self._client else None
        age_days = round(auth.age_seconds / 86400.0, 2) if (auth and auth.is_complete) else None
        nearing_expiry = bool(age_days is not None and age_days >= SESSION_EXPIRY_WARN_DAYS)
        challenge_info: dict[str, Any] | None = None
        if self._challenge is not None:
            challenge_info = {
                "qr_fp": self._challenge.token_fingerprint,
                "ttl_seconds": round(self._challenge.ttl_seconds, 0),
                "expires_at": (
                    self._challenge.expires_at.isoformat()
                    if self._challenge.expires_at
                    else None
                ),
                "has_image": bool(self._challenge.image_png),
                "qr_mint_ms": round(self._qr_mint_ms, 1) if self._qr_mint_ms else None,
            }
        return {
            "state": self.auth_state,
            "status_text": self.auth_status_text,
            "last_error": self.last_error,
            "authenticated": bool(auth and auth.is_complete),
            "sid_fingerprint": auth.sid_fingerprint if auth else "<none>",
            "region": auth.region if auth else "EU",
            "dev_id_prefix": auth.dev_id_prefix if auth else "",
            "mqtt_url_cpplus": auth.mqtt_url_cpplus if auth else "",
            "session_age_days": age_days,
            "session_lifetime_days_expected": SESSION_LIFETIME_DAYS,
            "nearing_expiry": nearing_expiry,
            "challenge": challenge_info,
        }

    def list_shards_summary(self) -> list[dict[str, Any]]:
        """Unified shard list combining 'primary' + all registered regional shards."""
        p_auth = self._auth_summary()
        p_ttl = compute_session_ttl_status(
            authenticated=p_auth["authenticated"],
            auth_state=p_auth["state"],
            age_days=p_auth["session_age_days"],
        )
        primary_row = {
            "shard_id": "primary",
            "label": "Primary Flagship Shard",
            "region": p_auth["region"],
            "state": p_auth["state"],
            "status_text": p_auth["status_text"],
            "last_error": p_auth["last_error"],
            "authenticated": p_auth["authenticated"],
            "sid_fingerprint": p_auth["sid_fingerprint"],
            "dev_id_prefix": p_auth["dev_id_prefix"],
            "session_age_days": p_auth["session_age_days"],
            "ttl_remaining_hours": p_ttl["ttl_remaining_hours"],
            "ttl_status": p_ttl["ttl_status"],
            "needs_rescan": p_ttl["needs_rescan"],
            "has_qr": bool(self._challenge and self._challenge.image_png),
            "qr_url": "/api/auth/qr.png" if (self._challenge and self._challenge.image_png) else None,
            "camera_count": self.discovery.camera_count if self.discovery else 0,
            "online_count": self.discovery.online_count if self.discovery else 0,
            "mqtt_connected": bool(self._mqtt and self._mqtt.is_connected),
            "cameras": [c.as_dict() for c in self.discovery.cameras] if self.discovery else [],
        }
        rows = [primary_row]
        for sh in self.shard_manager.shards.values():
            rows.append(sh.auth_summary())
        return redact(rows)

    def all_cameras(self) -> list[Camera]:
        """Deduplicated camera list spanning primary + all regional shards."""
        seen: dict[str, Camera] = {}
        if self.discovery is not None:
            for c in self.discovery.cameras:
                seen[c.device_id] = c
        for sh in self.shard_manager.shards.values():
            if sh.discovery is not None:
                for c in sh.discovery.cameras:
                    seen.setdefault(c.device_id, c)
        return list(seen.values())

    def snapshot(self) -> dict[str, Any]:
        cameras_out: list[dict[str, Any]] = []
        homes_out: list[dict[str, Any]] = [h.as_dict() for h in self.discovery.homes] if self.discovery else []

        def _pack_cam(cam: Camera, client: EzykamClient | None, assess_map: dict[str, CameraAssessment], shard_id: str) -> dict[str, Any]:
            cam_dict = cam.as_dict()
            cam_dict["shard_id"] = shard_id
            cam_dict["cloud_type"] = client.cloud_type_for_device(cam.device_id) if client else "cpplus"
            assessment = assess_map.get(cam.device_id)
            cam_dict["assessment"] = assessment.as_dict() if assessment else None
            cam_dict["raw_rtc_redacted"] = assessment.raw_rtc_redacted if assessment else None
            return cam_dict

        seen_ids: set[str] = set()
        if self.discovery is not None:
            for cam in self.discovery.cameras:
                seen_ids.add(cam.device_id)
                cameras_out.append(_pack_cam(cam, self._client, self.assessments, "primary"))
        for sh in self.shard_manager.shards.values():
            if sh.discovery is None:
                continue
            for h in sh.discovery.homes:
                homes_out.append(h.as_dict())
            for cam in sh.discovery.cameras:
                if cam.device_id in seen_ids:
                    continue
                seen_ids.add(cam.device_id)
                cameras_out.append(_pack_cam(cam, sh.client, sh.assessments, sh.shard_id))

        metrics = collect_fleet_metrics(self)
        vault_listing = self.vault.list_chunks()
        edge_st = self.edge_agent.status(vault_total_bytes=vault_listing.get("total_bytes", 0))
        chain_audit = self.vault.verify_chain()
        return redact(
            {
                "environment": self._environment_info(),
                "auth_status": self._auth_summary(),
                "discovery": {
                    "ran": self.discovery is not None or any(sh.discovery is not None for sh in self.shard_manager.shards.values()),
                    "discovery_ms": (
                        round(self.discovery_ms, 1) if self.discovery_ms is not None else None
                    ),
                    "home_count": len(homes_out),
                    "camera_count": len(cameras_out),
                    "online_count": sum(1 for c in cameras_out if c.get("online")),
                    "homes": homes_out,
                    "cameras": cameras_out,
                },
                "shards": self.list_shards_summary(),
                "mqtt": {
                    "connected": bool(self._mqtt and self._mqtt.is_connected),
                    "get_msid_ms": (
                        round(self.get_msid_ms, 1) if self.get_msid_ms is not None else None
                    ),
                    "mqtt_connect_ms": (
                        round(self.mqtt_connect_ms, 1)
                        if self.mqtt_connect_ms is not None
                        else None
                    ),
                    "details": self._mqtt.describe() if self._mqtt else None,
                    "active_router_ids": list(self.router.session_ids),
                },
                "streams": {
                    dev_id: state.telemetry_dict()
                    for dev_id, state in self.streams.items()
                },
                "recorder": {
                    "policy": self.recorder_policy.as_dict(),
                    "active": {
                        dev_id: rec.status()
                        for dev_id, rec in self.recorders.items()
                    },
                    "vault": vault_listing,
                    "chain": chain_audit,
                },
                "edge": edge_st,
                "bakeoff": build_bakeoff_report(
                    metrics=metrics, edge_status=edge_st, chain_audit=chain_audit
                ),
                "vision": {
                    "detector": self.detector.describe(),
                    "configs": {d: c.as_dict() for d, c in self.vision_configs.items()},
                    "recent_alerts": list(self.ai_alerts),
                    "auto_hd_on_alert": self.auto_hd_on_alert,
                    "auto_hd_duration_s": self.auto_hd_duration_s,
                },
                "digests": {
                    "schedule": dict(self._digest_schedule),
                    "recent": self.digest_engine.list_digests(limit=8),
                },
                "pos": self.pos_engine.summary(),
                "notifications": self.notifier.status(),
                "health_monitor": self.health_monitor.status(),
                "metrics": metrics,
                "history": dict(self.history_cache),
                "events": list(self.events),
            }
        )

    def export_report(self) -> dict[str, Any]:
        """Produce a redacted standalone feasibility & diagnostic report."""
        snap = self.snapshot()
        snap["report_generated_at"] = _utcnow_iso()
        snap["notes"] = {
            "secret_redaction": "All s-sid, csrf-token, uid, msid, TURN credentials and signed URLs are masked/dropped.",
            "session_lifetime": "Cloud s-sid cookie expires after ~3 days; no renewal endpoint exists.",
        }
        return redact(snap)

    # ------------------------------------------------------------------
    # Authentication lifecycle
    # ------------------------------------------------------------------
    async def _cancel_qr_task(self) -> None:
        if self._flow is not None:
            self._flow.cancel()
        if self._qr_task is not None and not self._qr_task.done():
            self._qr_task.cancel()
            try:
                await self._qr_task
            except asyncio.CancelledError:
                pass
        self._qr_task = None
        self._flow = None

    async def start_qr_login(self) -> dict[str, Any]:
        """Mint a fresh QR challenge and begin background polling."""
        async with self._auth_lock:
            await self._cancel_qr_task()
            await self.stop_all_streams()
            await self._stop_mqtt()
            if self._client is not None:
                await self._client.close()
                self._client = None

            self.discovery = None
            self.discovery_ms = None
            self.assessments.clear()
            self.last_error = None

            client = self._client_factory()
            flow = QrLoginFlow(
                client,
                on_progress=lambda msg: self._log_event("info", "auth", msg),
            )
            t0 = time.perf_counter()
            try:
                challenge = await flow.start()
            except (QrLoginError, EzykamError) as exc:
                await client.close()
                self.auth_state = "error"
                self.last_error = f"{type(exc).__name__}: {exc}"
                self.auth_status_text = f"Could not generate QR: {exc}"
                self._log_event("error", "auth", self.auth_status_text)
                self._emit_state()
                raise

            self._qr_mint_ms = (time.perf_counter() - t0) * 1000.0
            self._client = client
            self._flow = flow
            self._challenge = challenge
            self.auth_state = "qr_pending"
            self.auth_status_text = (
                "Open the ezyKam+ app, tap Scan, and point it at the QR code."
            )
            self._log_event(
                "info",
                "auth",
                f"QR code minted in {self._qr_mint_ms:.0f} ms (valid {challenge.ttl_seconds:.0f}s)",
                {"qr_fp": challenge.token_fingerprint},
            )
            self._qr_task = asyncio.create_task(
                self._poll_qr_until_done(client, flow), name="probe-qr-poll"
            )
            self._emit_state()
            return self._auth_summary()

    async def _poll_qr_until_done(
        self, client: EzykamClient, flow: QrLoginFlow
    ) -> None:
        try:
            session = await flow.wait_for_approval(timeout=DEFAULT_QR_TIMEOUT)
        except asyncio.CancelledError:
            return
        except QrLoginError as exc:
            self.auth_state = "error"
            self.last_error = f"{type(exc).__name__}: {exc}"
            self.auth_status_text = str(exc)
            self._log_event("warn", "auth", f"QR login did not complete: {exc}")
            self._emit_state()
            return
        except Exception as exc:  # noqa: BLE001
            self.auth_state = "error"
            self.last_error = f"{type(exc).__name__}: {exc}"
            self.auth_status_text = "Unexpected QR login error"
            self._log_event("error", "auth", f"Unexpected QR failure: {type(exc).__name__}")
            self._emit_state()
            return

        self._save_session(session)
        self.auth_state = "authenticated"
        self.last_error = None
        self.auth_status_text = "Authenticated via QR scan. Running discovery and RTC probe..."
        self._log_event(
            "ok",
            "auth",
            f"QR scan approved! Session stored (fp={session.sid_fingerprint})",
        )
        self._emit_state()

        # Automatically populate inventory + RTC capability probe immediately after scan.
        try:
            await self.run_discovery(probe_rtc=True)
        except Exception as exc:  # noqa: BLE001
            self._log_event(
                "error",
                "discovery",
                f"Post-login discovery failed: {type(exc).__name__}: {exc}",
            )

    def _save_session(self, session: AuthSession) -> None:
        self.session_path.parent.mkdir(parents=True, exist_ok=True)
        self.session_path.write_text(
            json.dumps(session.to_dict(), indent=2, sort_keys=True),
            encoding="utf-8",
        )
        _restrict_file(self.session_path)

    async def restore_saved_session(self, *, auto_discover: bool = True) -> bool:
        """Load ``.session/ezykam_session.json`` if present and discover inventory."""
        if not self.session_path.is_file():
            return False

        async with self._auth_lock:
            await self._cancel_qr_task()
            await self.stop_all_streams()
            await self._stop_mqtt()
            if self._client is not None:
                await self._client.close()
                self._client = None

            raw = json.loads(self.session_path.read_text(encoding="utf-8"))
            auth = AuthSession.from_dict(raw)
            if not auth.is_complete:
                self._client = None
                self.auth_state = "idle"
                self.auth_status_text = "Saved session file was empty/incomplete."
                self._emit_state()
                return False

            self._client = self._client_factory(auth=auth, region=auth.region)
            self._challenge = None
            self.auth_state = "authenticated"
            self.last_error = None
            self.auth_status_text = (
                f"Restored saved session (fp={auth.sid_fingerprint}, "
                f"age={auth.age_seconds / 86400.0:.2f}d)"
            )
            self._log_event("info", "auth", self.auth_status_text)
            self._emit_state()

        await self.shard_manager.restore_all_saved(auto_discover=auto_discover)
        await self.check_session_expiry_alerts()

        if auto_discover:
            try:
                await self.run_discovery(probe_rtc=True)
            except SessionExpiredError as exc:
                self.auth_state = "error"
                self.last_error = str(exc)
                self.auth_status_text = (
                    "Saved session rejected by cloud (likely >3 days old). Scan a fresh QR code."
                )
                self._log_event("warn", "auth", self.auth_status_text)
                self._emit_state()
                return False
            except Exception as exc:  # noqa: BLE001
                self._log_event(
                    "error",
                    "discovery",
                    f"Discovery after restore failed: {type(exc).__name__}: {exc}",
                )
        return True

    async def logout(self, *, delete_saved_file: bool = False) -> None:
        async with self._auth_lock:
            await self._cancel_qr_task()
            await self.stop_all_streams()
            await self._stop_mqtt()
            if self._client is not None:
                await self._client.close()
                self._client = None
            self._challenge = None
            self.discovery = None
            self.discovery_ms = None
            self.assessments.clear()
            self.auth_state = "idle"
            self.last_error = None
            self.auth_status_text = "Session cleared."
            if delete_saved_file and self.session_path.is_file():
                self.session_path.unlink(missing_ok=True)
            self._log_event("info", "auth", "Local session and streams cleared")
            self._emit_state()

    def get_qr_png(self) -> bytes | None:
        if self._challenge is None or not self._challenge.image_png:
            return None
        return self._challenge.image_png

    # ------------------------------------------------------------------
    # Discovery & RTC Probe
    # ------------------------------------------------------------------
    def _require_client(self) -> EzykamClient:
        if self._client is None or not self._client.is_authenticated:
            raise RuntimeError("Not authenticated; scan QR or restore a session first.")
        return self._client

    async def run_discovery(self, *, probe_rtc: bool = True) -> DiscoveryResult:
        client = self._require_client()
        self._log_event("info", "discovery", "Fetching homes, rooms/devices, and shared cameras...")
        t0 = time.perf_counter()
        try:
            result = await self._discover_fn(client)
        except SessionExpiredError as exc:
            self.auth_state = "error"
            self.last_error = f"SessionExpiredError: {exc}"
            self.auth_status_text = "Cloud rejected session (USER_SESSION_LOSS). Scan new QR code."
            self._log_event("error", "discovery", self.auth_status_text)
            self._emit_state()
            raise

        self.discovery = result
        self.discovery_ms = (time.perf_counter() - t0) * 1000.0
        self.auth_status_text = (
            f"Discovered {result.camera_count} camera(s) across {len(result.homes)} home(s) "
            f"({result.online_count} online)."
        )
        self._log_event(
            "ok",
            "discovery",
            f"{self.auth_status_text} ({self.discovery_ms:.0f} ms)",
            {
                "home_count": len(result.homes),
                "camera_count": result.camera_count,
                "online_count": result.online_count,
            },
        )
        self._emit_state()

        if probe_rtc:
            await self.probe_all_rtc()
        return result

    async def probe_rtc(self, device_id: str) -> CameraAssessment:
        shard_id, _cam, client, _router, _ensure_mqtt = self._resolve_camera_owner(device_id)
        t0 = time.perf_counter()
        try:
            cfg = await client.rtc_config(device_id)
        except SessionExpiredError:
            if shard_id == "primary":
                self.auth_state = "error"
                self.last_error = "SessionExpiredError during rtc/config"
                self.auth_status_text = "Session expired during RTC probe. Scan a fresh QR code."
            else:
                sh = self.shard_manager.shards[shard_id]
                sh.auth_state = "error"
                sh.last_error = "SessionExpiredError during rtc/config"
            self._emit_state()
            raise

        rtc_ms = (time.perf_counter() - t0) * 1000.0
        assessment = evaluate_rtc_capability(device_id, cfg, rtc_ms=rtc_ms)
        if shard_id == "primary":
            self.assessments[device_id] = assessment
        else:
            self.shard_manager.shards[shard_id].assessments[device_id] = assessment
        level = "warn" if assessment.fallback_to_sub_on_main else (
            "error" if assessment.ai_verdict.startswith("BLOCKED") else "ok"
        )
        self._log_event(
            level,
            "rtc",
            f"[{device_id}] {assessment.ai_verdict}: {assessment.ai_verdict_detail}",
            {"rtc_config_ms": assessment.rtc_config_ms, "profiles": assessment.profiles},
        )
        self._emit_state()
        return assessment

    async def probe_all_rtc(self) -> list[CameraAssessment]:
        cams = self.all_cameras()
        online = [c for c in cams if c.online]
        if not online:
            self._log_event("warn", "rtc", "No online cameras to probe for RTC config")
            return []

        sem = asyncio.Semaphore(3)

        async def _probe_one(cam: Camera) -> CameraAssessment | None:
            async with sem:
                try:
                    return await self.probe_rtc(cam.device_id)
                except Exception as exc:  # noqa: BLE001
                    self._log_event(
                        "error",
                        "rtc",
                        f"[{cam.device_id}] rtc/config failed: {type(exc).__name__}: {exc}",
                    )
                    return None

        results = await asyncio.gather(*(_probe_one(c) for c in online))
        return [r for r in results if r is not None]

    # ------------------------------------------------------------------
    # MQTT + WebRTC Live Streaming
    # ------------------------------------------------------------------
    async def _ensure_mqtt(self) -> EzykamMqttClient:
        client = self._require_client()
        async with self._mqtt_lock:
            if self._mqtt is not None and self._mqtt.is_connected:
                return self._mqtt
            if self._mqtt is not None:
                await self._mqtt.stop()
                self._mqtt = None

            t_msid = time.perf_counter()
            creds = await client.get_msid()
            self.get_msid_ms = (time.perf_counter() - t_msid) * 1000.0
            if not isinstance(creds, dict) or not creds.get("msid"):
                raise EzykamProtocolError("getMsid returned no MQTT credentials")

            msid = str(creds["msid"])
            password = str(creds.get("password") or "")
            host = client.auth.mqtt_url_cpplus or "m1-cube.cppluscloud.com"
            if ":" in host:
                host = host.split(":", 1)[0]

            mqtt = self._mqtt_factory(
                host=host,
                msid=msid,
                password=password,
                on_message=self.router.dispatch,
            )
            mqtt.subscribe(user_topic(msid), qos=1)
            t_conn = time.perf_counter()
            await mqtt.start()
            await mqtt.wait_connected(timeout=25.0)
            self.mqtt_connect_ms = (time.perf_counter() - t_conn) * 1000.0
            self._mqtt = mqtt
            self._log_event(
                "ok",
                "mqtt",
                f"MQTT-over-WSS connected in {self.mqtt_connect_ms:.0f} ms",
                mqtt.describe(),
            )
            self._emit_state()
            return mqtt

    async def _stop_mqtt(self) -> None:
        async with self._mqtt_lock:
            if self._mqtt is not None:
                await self._mqtt.stop()
                self._mqtt = None
                self.mqtt_connect_ms = None
                self.get_msid_ms = None

    def _camera_by_id(self, device_id: str) -> Camera:
        _sid, cam, _cl, _rt, _mq = self._resolve_camera_owner(device_id)
        return cam

    def _resolve_camera_owner(
        self, device_id: str
    ) -> tuple[str, Camera, EzykamClient, SessionRouter, Callable[[], Awaitable[EzykamMqttClient]]]:
        if self.discovery is not None:
            cam = self.discovery.camera_by_id(device_id)
            if cam is not None:
                return (
                    "primary",
                    cam,
                    self._require_client(),
                    self.router,
                    self._ensure_mqtt,
                )
        resolved = self.shard_manager.resolve_device(device_id)
        if resolved is not None:
            shard, cam = resolved
            if shard.client is None or not shard.client.is_authenticated:
                raise RuntimeError(f"Shard {shard.shard_id!r} for camera {device_id} is not authenticated")
            return (
                shard.shard_id,
                cam,
                shard.client,
                shard.router,
                lambda s=shard: self.shard_manager.ensure_mqtt(s),
            )
        if self.discovery is None and not self.shard_manager.shards:
            raise LookupError("Discovery has not run yet")
        raise LookupError(f"Unknown camera {device_id}")

    def _instantiate_session(self, **kwargs: Any) -> WebRtcSession:
        remaining = dict(kwargs)
        for _ in range(len(kwargs) + 1):
            try:
                return self._session_factory(**remaining)
            except TypeError as exc:
                msg = str(exc)
                m = re.search(r"unexpected keyword argument '([^']+)'", msg)
                if m and m.group(1) in remaining:
                    remaining.pop(m.group(1))
                    continue
                raise
        raise TypeError("Failed to match session factory arguments")

    async def start_stream(
        self,
        device_id: str,
        *,
        profile: str = PROFILE_MAIN,
        force_relay: bool = False,
        ice_mode: str | None = None,
        target_fps: float = 0.0,
        allow_hevc: bool = True,
        auto_enforce_clarity: bool = True,
        replay: dict[str, int] | None = None,
        decode_video_frames: bool = True,
        hevc_decode_interval_s: float = 0.0,
        preserve_recorder: bool = False,
    ) -> dict[str, Any]:
        """Start (or restart) live WebRTC stream for one camera."""
        if profile not in (PROFILE_MAIN, PROFILE_SUB):
            raise ValueError(f"Invalid profile {profile!r}")

        sanitized_fps = max(0.0, min(60.0, float(target_fps)))

        lock = self._stream_locks.setdefault(device_id, asyncio.Lock())
        async with lock:
            shard_id, camera, client, router, ensure_mqtt_fn = self._resolve_camera_owner(device_id)
            if not camera.online:
                raise RuntimeError(f"Camera {device_id} is reported offline by cloud")

            if device_id in self.streams:
                await self._stop_stream_unlocked(device_id, preserve_recorder=preserve_recorder)

            mqtt = await ensure_mqtt_fn()

            self._loop = asyncio.get_running_loop()
            state_holder: dict[str, ActiveStreamState] = {}
            ring_buf = SegmentRingBuffer(window_seconds=self.recorder_policy.ring_window_seconds)

            def _handle_vision_alert(alert: dict[str, Any]) -> None:
                loop = self._loop
                if loop is None or loop.is_closed():
                    return

                async def _dispatch_alert() -> None:
                    self.ai_alerts.append(redact(alert))
                    self._log_event(
                        "warn",
                        "vision",
                        f"[{alert['device_id']}] {alert['kind']}: {alert['message']}",
                        alert,
                    )
                    st = self.streams.get(device_id)
                    if st is not None and not st.is_replay:
                        clipped_meta = None
                        if alert.get("auto_clip_requested"):
                            try:
                                clipped_meta = await self.flush_preroll_clip(
                                    device_id,
                                    trigger=f"ai_{alert['kind']}",
                                    vision_summary=alert,
                                )
                                self.pos_engine.attach_clip_to_latest(device_id, clipped_meta["filename"])
                            except Exception as exc:  # noqa: BLE001
                                _LOGGER.debug("Auto pre-roll flush skipped: %s", exc)
                        self.edge_agent.enqueue_event(
                            kind="ai_alert",
                            device_id=device_id,
                            payload=alert,
                            clip_meta=clipped_meta,
                        )
                        await self.edge_agent.flush_outbox()
                        if (
                            self.auto_hd_on_alert
                            and st.requested_profile == PROFILE_SUB
                            and not st.hd_boosted
                        ):
                            try:
                                await self.trigger_hd_boost(
                                    device_id,
                                    duration_s=self.auto_hd_duration_s,
                                    reason=f"ai_{alert['kind']}",
                                    renegotiate=False,
                                )
                            except Exception as exc:  # noqa: BLE001
                                _LOGGER.debug("Auto-HD boost skipped: %s", exc)
                        await self.notifier.send_alert(
                            category="ai_alert",
                            dedup_key=f"ai:{device_id}:{alert['kind']}",
                            title=f"{camera.name or device_id} · {alert['kind']}",
                            message=str(alert.get("message") or "Vision alert triggered"),
                            severity="warn",
                            details=alert,
                        )
                    else:
                        self._emit_state()

                def _schedule_dispatch() -> None:
                    if not loop.is_closed():
                        loop.create_task(_dispatch_alert())

                loop.call_soon_threadsafe(_schedule_dispatch)

            vis_cfg = self.vision_configs.setdefault(device_id, VisionConfig())
            vision_worker = CameraVisionWorker(
                device_id=device_id,
                camera_name=camera.name or device_id,
                detector=self.detector,
                config=vis_cfg,
                on_alert=_handle_vision_alert,
            )

            async def on_fmp4_segment(blob: bytes, is_init: bool) -> None:
                st = state_holder.get("state")
                if st is not None:
                    st.last_media_monotonic = time.monotonic()
                ring_buf.feed_segment(blob, is_init)
                rec = self.recorders.get(device_id)
                if rec is not None:
                    rec.feed_fmp4_segment(blob, is_init)

            def on_h264_au(blob: bytes, rtp_ts: int) -> None:
                st = state_holder.get("state")
                if st is not None:
                    st.last_media_monotonic = time.monotonic()
                rec = self.recorders.get(device_id)
                if rec is not None:
                    rec.feed_h264_au(blob, rtp_ts)

            async def on_frame(frame: Any) -> None:
                state = state_holder.get("state")
                if state is None:
                    return
                state.raw_frames_received += 1
                ring_buf.feed_frame(frame)
                if state.vision_worker is not None:
                    state.vision_worker.feed_frame(frame)
                rec = self.recorders.get(device_id)
                if rec is not None:
                    rec.feed_frame(frame)
                if not state.fps_limiter.allow(frame):
                    return
                now = time.monotonic()
                if state.time_to_first_frame_ms is None:
                    state.time_to_first_frame_ms = (now - state.started_at_monotonic) * 1000.0
                    state.status = "streaming"
                    self._log_event(
                        "ok",
                        "webrtc",
                        f"[{device_id}] First decoded frame in {state.time_to_first_frame_ms:.0f} ms "
                        f"({getattr(frame, 'width', '?')}x{getattr(frame, 'height', '?')})",
                    )
                state.frame_seq += 1
                state.latest_frame = frame
                if state.first_frame_monotonic <= 0:
                    state.first_frame_monotonic = now
                state.last_frame_monotonic = now
                state.frame_timestamps.append(now)
                async with state.frame_condition:
                    state.frame_condition.notify_all()

            resolved_ice_mode = (
                "relay"
                if force_relay or ice_mode == "relay"
                else (
                    "no_relay"
                    if (ice_mode in ("no_relay", "lan_only") or (ice_mode is None and self.edge_agent.config.ice_lan_only))
                    else "all"
                )
            )
            eff_force_relay = resolved_ice_mode == "relay"
            eff_allow_turn = resolved_ice_mode != "no_relay"

            session = self._instantiate_session(
                client=client,
                mqtt=mqtt,
                router=router,
                camera=camera,
                profile=profile,
                on_video_frame=on_frame,
                on_fmp4_segment=on_fmp4_segment,
                on_h264_au=on_h264_au,
                ice_transport_policy="relay" if eff_force_relay else None,
                allow_turn=eff_allow_turn,
                allow_hevc=allow_hevc,
                auto_enforce_clarity=auto_enforce_clarity,
                replay=replay,
                decode_video_frames=decode_video_frames,
                hevc_decode_interval_s=hevc_decode_interval_s,
            )

            state = ActiveStreamState(
                device_id=device_id,
                camera_name=camera.name or device_id,
                requested_profile=profile,
                force_relay=eff_force_relay,
                session=session,
                target_fps=sanitized_fps,
                allow_hevc=allow_hevc,
                is_replay=bool(replay),
                replay_window=dict(replay) if replay else None,
                decode_video_frames=bool(decode_video_frames),
                hevc_decode_interval_s=max(0.0, float(hevc_decode_interval_s)),
                fps_limiter=FpsRateLimiter(sanitized_fps if sanitized_fps > 0 else None),
                recorder_status_provider=lambda d=device_id: (
                    self.recorders[d].status() if d in self.recorders else None
                ),
                ring_buffer=ring_buf,
                vision_worker=vision_worker,
                shard_id=shard_id,
                allow_turn=eff_allow_turn,
                ice_mode=resolved_ice_mode,
            )
            state_holder["state"] = state
            self.streams[device_id] = state
            self._ensure_telemetry_loop()
            self._emit_state()

            self._log_event(
                "info",
                "webrtc",
                f"[{device_id}] Negotiating WebRTC (profile={profile}, force_relay={force_relay}, "
                f"fps={'native' if sanitized_fps <= 0 else sanitized_fps}, hevc={allow_hevc})...",
            )

            t0 = time.perf_counter()
            try:
                stats = await session.start(connect_timeout=30.0)
            except Exception as exc:  # noqa: BLE001
                state.status = "error"
                state.last_error = f"{type(exc).__name__}: {exc}"
                if session.stats.errors:
                    state.last_error += f" ({'; '.join(session.stats.errors)})"
                self._log_event("error", "webrtc", f"[{device_id}] Stream failed: {state.last_error}")
                vision_worker.stop()
                await session.stop()
                self.streams.pop(device_id, None)
                self._emit_state()
                raise

            state.negotiate_ms = (time.perf_counter() - t0) * 1000.0
            if state.status == "negotiating":
                state.status = "streaming"
            if hasattr(session, "collect_webrtc_stats"):
                try:
                    state.update_webrtc_stats(await session.collect_webrtc_stats())
                except Exception:  # noqa: BLE001
                    pass
            state.monitor_task = asyncio.create_task(
                self._watch_stream_health(state), name=f"probe-watch-{device_id}"
            )
            self._log_event(
                "ok",
                "webrtc",
                f"[{device_id}] Connected in {state.negotiate_ms:.0f} ms "
                f"(answer={stats.elapsed_to_answer_ms:.0f} ms, "
                f"profile={session.resolved_profile.as_dict() if session.resolved_profile else '?'})",
                stats.describe_ice_path(forced_relay=eff_force_relay),
            )
            self._emit_state()
            return state.telemetry_dict()

    async def _watch_stream_health(self, state: ActiveStreamState) -> None:
        healthy_reset_s = max(60.0, self._freeze_reconnect_s * 10.0)
        try:
            while state.device_id in self.streams and self.streams[state.device_id] is state:
                now = time.monotonic()
                if state.session.stats.errors and state.status != "error":
                    state.last_error = "; ".join(state.session.stats.errors)
                    if any("overflow" in e or "ended" in e for e in state.session.stats.errors):
                        state.status = "error"
                        self._log_event(
                            "warn",
                            "webrtc",
                            f"[{state.device_id}] Stream reported: {state.last_error}",
                        )
                        self._emit_state()
                        return

                pc = getattr(state.session, "_pc", None)
                pc_state = getattr(pc, "connectionState", None) if pc is not None else None
                last_activity = max(
                    state.last_frame_monotonic,
                    state.last_media_monotonic,
                    float(getattr(state.session.stats, "last_media_at", 0.0) or 0.0),
                )
                if (
                    state.watchdog_reconnects > 0
                    and last_activity > state.started_at_monotonic
                    and (now - state.started_at_monotonic) >= healthy_reset_s
                    and (now - last_activity) < self._freeze_reconnect_s
                ):
                    state.watchdog_reconnects = 0

                if (
                    self._max_watchdog_reconnects > 0
                    and state.auto_watchdog
                    and not state.is_replay
                    and state.status == "streaming"
                    and last_activity > 0
                ):
                    stalled_for = now - last_activity
                    pc_dropped = pc_state in ("failed", "closed")
                    if pc_dropped or stalled_for >= self._freeze_reconnect_s:
                        if state.watchdog_reconnects < self._max_watchdog_reconnects:
                            next_attempt = state.watchdog_reconnects + 1
                            reason = f"connectionState={pc_state}" if pc_dropped else f"Frame freeze > {self._freeze_reconnect_s:.0f}s"
                            self._log_event(
                                "warn",
                                "watchdog",
                                f"[{state.device_id}] {reason} "
                                f"(attempt {next_attempt}/{self._max_watchdog_reconnects}); reconnecting...",
                            )
                            task = asyncio.create_task(
                                self._reconnect_frozen_stream(state, attempt=next_attempt),
                                name=f"watchdog-reconnect-{state.device_id}",
                            )
                            self._reconnect_tasks[state.device_id] = task
                            return
                        state.status = "error"
                        state.last_error = f"Frozen > {self._freeze_reconnect_s:.0f}s after max watchdog retries"
                        self._emit_state()
                        return
                await asyncio.sleep(1.0)
        except asyncio.CancelledError:
            pass

    async def _reconnect_frozen_stream(self, prev_state: ActiveStreamState, *, attempt: int) -> None:
        device_id = prev_state.device_id
        prev_state.status = "reconnecting"
        self._emit_state()
        cur_attempt = attempt
        try:
            while cur_attempt <= self._max_watchdog_reconnects:
                delay_s = min(5.0, 0.8 * cur_attempt)
                await asyncio.sleep(delay_s)
                if self.streams.get(device_id) is not prev_state:
                    return
                try:
                    await self.start_stream(
                        device_id,
                        profile=prev_state.requested_profile,
                        force_relay=prev_state.force_relay,
                        ice_mode=prev_state.ice_mode,
                        target_fps=prev_state.target_fps,
                        allow_hevc=prev_state.allow_hevc,
                        decode_video_frames=prev_state.decode_video_frames,
                        hevc_decode_interval_s=prev_state.hevc_decode_interval_s,
                        preserve_recorder=True,
                    )
                    new_st = self.streams.get(device_id)
                    if new_st is not None:
                        new_st.watchdog_reconnects = cur_attempt
                        self._emit_state()
                    return
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    if self._reconnect_tasks.get(device_id) is not asyncio.current_task():
                        return
                    prev_state.status = "reconnecting"
                    prev_state.watchdog_reconnects = cur_attempt
                    prev_state.last_error = f"Reconnect {cur_attempt}/{self._max_watchdog_reconnects} failed: {exc}"
                    if device_id not in self.streams:
                        self.streams[device_id] = prev_state
                    self._log_event(
                        "warn",
                        "watchdog",
                        f"[{device_id}] Auto-reconnect attempt {cur_attempt}/{self._max_watchdog_reconnects} failed: {exc}",
                    )
                    self._emit_state()
                    cur_attempt += 1

            prev_state.status = "error"
            prev_state.last_error = f"Reconnect exhausted after {self._max_watchdog_reconnects} attempts"
            self._log_event("error", "watchdog", f"[{device_id}] {prev_state.last_error}")
            self._emit_state()
        finally:
            if self._reconnect_tasks.get(device_id) is asyncio.current_task():
                self._reconnect_tasks.pop(device_id, None)

    async def start_multi_streams(
        self,
        *,
        device_ids: list[str] | None = None,
        profile: str = PROFILE_MAIN,
        force_relay: bool = False,
        ice_mode: str | None = None,
        max_count: int = 2,
        target_fps: float = 0.0,
        allow_hevc: bool = True,
    ) -> list[dict[str, Any]]:
        """Concurrently start multiple camera streams over the shared MQTT link."""
        if self.discovery is None:
            raise RuntimeError("Run discovery first")
        targets = device_ids
        if targets is None:
            targets = [c.device_id for c in self.all_cameras() if c.online][:max_count]
        if not targets:
            raise RuntimeError("No online cameras available for multi-stream test")

        await self._ensure_mqtt()
        results = await asyncio.gather(
            *(
                self.start_stream(
                    dev_id,
                    profile=profile,
                    force_relay=force_relay,
                    ice_mode=ice_mode,
                    target_fps=target_fps,
                    allow_hevc=allow_hevc,
                )
                for dev_id in targets
            ),
            return_exceptions=True,
        )
        out: list[dict[str, Any]] = []
        for dev_id, res in zip(targets, results):
            if isinstance(res, Exception):
                out.append({"device_id": dev_id, "ok": False, "error": f"{type(res).__name__}: {res}"})
            else:
                out.append({"device_id": dev_id, "ok": True, "telemetry": res})
        return out

    async def _stop_stream_unlocked(self, device_id: str, *, preserve_recorder: bool = False) -> None:
        boost_task = self._hd_boost_tasks.pop(device_id, None)
        if boost_task is not None and not boost_task.done():
            boost_task.cancel()

        if not preserve_recorder:
            rec_task = self._reconnect_tasks.pop(device_id, None)
            if rec_task is not None and rec_task is not asyncio.current_task() and not rec_task.done():
                rec_task.cancel()

            rec = self.recorders.pop(device_id, None)
            if rec is not None:
                loop = asyncio.get_running_loop()
                try:
                    completed = await loop.run_in_executor(None, rec.stop)
                    if completed:
                        self._log_event(
                            "ok",
                            "recorder",
                            f"[{device_id}] Sealed chunk {completed['filename']} on stream stop",
                        )
                except Exception:  # noqa: BLE001
                    pass

        state = self.streams.pop(device_id, None)
        if state is None:
            return
        if state.monitor_task is not None and not state.monitor_task.done():
            state.monitor_task.cancel()
            try:
                await state.monitor_task
            except asyncio.CancelledError:
                pass
        state.status = "stopped"
        if state.vision_worker is not None:
            state.vision_worker.stop()
        async with state.frame_condition:
            state.frame_condition.notify_all()
        await state.session.stop()
        self._log_event("info", "webrtc", f"[{device_id}] Stream stopped")

    async def stop_stream(self, device_id: str) -> bool:
        lock = self._stream_locks.setdefault(device_id, asyncio.Lock())
        async with lock:
            existed = device_id in self.streams
            await self._stop_stream_unlocked(device_id)
            if existed:
                self._emit_state()
            return existed

    async def stop_all_streams(self) -> None:
        for dev_id in list(self.streams):
            await self.stop_stream(dev_id)

    def get_latest_jpeg(self, device_id: str) -> bytes | None:
        state = self.streams.get(device_id)
        if state is None:
            return None
        return state.get_or_encode_jpeg()

    def save_snapshot_png(self, device_id: str) -> dict[str, Any]:
        state = self.streams.get(device_id)
        if state is None or state.latest_frame is None:
            raise RuntimeError(f"No decoded frame available yet for {device_id}")
        png_bytes = _frame_to_png(state.latest_frame)
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out_path = self.frames_dir / f"{device_id}-{stamp}.png"
        out_path.write_bytes(png_bytes)
        _restrict_file(out_path)
        self._log_event(
            "ok",
            "snapshot",
            f"[{device_id}] Saved PNG snapshot ({len(png_bytes)} bytes) to {out_path.name}",
        )
        return {
            "device_id": device_id,
            "path": str(out_path),
            "filename": out_path.name,
            "bytes": len(png_bytes),
            "width": state.session.stats.last_width,
            "height": state.session.stats.last_height,
        }

    async def iter_mjpeg(self, device_id: str, *, max_fps: float = 15.0):
        """Yield JPEG frames as they arrive for an attached browser MJPEG view."""
        state = self.streams.get(device_id)
        if state is None:
            return
        last_seq = -1
        last_write = 0.0
        while device_id in self.streams and self.streams[device_id] is state:
            if state.frame_seq == last_seq:
                async with state.frame_condition:
                    try:
                        await asyncio.wait_for(state.frame_condition.wait(), timeout=5.0)
                    except asyncio.TimeoutError:
                        continue
            if device_id not in self.streams or self.streams[device_id] is not state:
                break
            if state.frame_seq == last_seq:
                continue
            effective_fps = (
                state.target_fps if state.target_fps and state.target_fps > 0 else max_fps
            )
            min_interval = 1.0 / max(0.1, float(effective_fps))
            now = time.monotonic()
            rem = min_interval - (now - last_write)
            if rem > 0:
                await asyncio.sleep(rem)
            jpeg = state.get_or_encode_jpeg()
            last_seq = state.frame_seq
            if jpeg is None:
                continue
            last_write = time.monotonic()
            yield jpeg

    # ------------------------------------------------------------------
    # Dynamic FPS, Clarity, Speaker, PTZ, Recorder & Past-Days History
    # ------------------------------------------------------------------
    def set_stream_fps(self, device_id: str, target_fps: float) -> dict[str, Any]:
        state = self.streams.get(device_id)
        if state is None:
            raise LookupError(f"No active stream for {device_id}")
        fps_val = max(0.0, min(60.0, float(target_fps)))
        state.target_fps = fps_val
        state.fps_limiter.set_target_fps(fps_val if fps_val > 0 else None)
        self._log_event(
            "info",
            "fps",
            f"[{device_id}] Live preview FPS set to {'native' if fps_val <= 0 else f'{fps_val:.1f} fps'}",
        )
        self._emit_state()
        return state.telemetry_dict()

    async def switch_clarity(self, device_id: str, clarity: str) -> dict[str, Any]:
        norm = PROFILE_MAIN if str(clarity).lower() in ("main", "hd", "0") else PROFILE_SUB
        state = self.streams.get(device_id)
        if state is None:
            return await self.start_stream(device_id, profile=norm)

        prev_boost = self._hd_boost_tasks.pop(device_id, None)
        if prev_boost is not None and not prev_boost.done():
            prev_boost.cancel()
        state.hd_boosted = False
        state.hd_boost_until_mono = 0.0

        caps = state.session.capabilities
        if (
            caps is not None
            and caps.support_clarity
            and caps.all_h264
            and hasattr(state.session, "set_clarity")
        ):
            ack = await state.session.set_clarity(norm == PROFILE_MAIN)
            if isinstance(ack, dict) and ack.get("resCode") == 0:
                state.requested_profile = norm
                self._log_event(
                    "ok",
                    "clarity",
                    f"[{device_id}] Live in-session switch to {norm.upper()} succeeded (resCode=0)",
                )
                self._emit_state()
                return state.telemetry_dict()

        self._log_event(
            "info",
            "clarity",
            f"[{device_id}] Switching stream to {norm.upper()} via session renegotiation",
        )
        return await self.start_stream(
            device_id,
            profile=norm,
            force_relay=state.force_relay,
            target_fps=state.target_fps,
            allow_hevc=state.allow_hevc,
        )

    async def set_speaker(self, device_id: str, enabled: bool) -> dict[str, Any]:
        state = self.streams.get(device_id)
        if state is None:
            raise LookupError(f"No active stream for {device_id}")
        ack = await state.session.set_speaker(bool(enabled))
        self._log_event(
            "info",
            "speaker",
            f"[{device_id}] Speaker {'enabled' if enabled else 'disabled'} (ack={ack})",
        )
        self._emit_state()
        return {"device_id": device_id, "enabled": bool(enabled), "ack": ack}

    async def ptz_move(
        self, device_id: str, direction: str, *, auto_stop_s: float = 0.8
    ) -> dict[str, Any]:
        _sid, _cam, client, _rt, _mq = self._resolve_camera_owner(device_id)
        prev = self._ptz_stop_tasks.pop(device_id, None)
        if prev is not None and not prev.done():
            prev.cancel()
        res = await client.ptz_control(device_id, direction)
        self._log_event("info", "ptz", f"[{device_id}] PTZ move {direction}")
        if auto_stop_s > 0:
            async def _auto_stop() -> None:
                try:
                    await asyncio.sleep(auto_stop_s)
                    await client.ptz_stop(device_id)
                except asyncio.CancelledError:
                    raise
                except Exception:  # noqa: BLE001
                    pass

            self._ptz_stop_tasks[device_id] = asyncio.create_task(_auto_stop())
        return {"device_id": device_id, "direction": str(direction).upper(), "result": redact(res)}

    async def ptz_stop(self, device_id: str) -> dict[str, Any]:
        _sid, _cam, client, _rt, _mq = self._resolve_camera_owner(device_id)
        prev = self._ptz_stop_tasks.pop(device_id, None)
        if prev is not None and not prev.done():
            prev.cancel()
        res = await client.ptz_stop(device_id)
        self._log_event("info", "ptz", f"[{device_id}] PTZ stop")
        return {"device_id": device_id, "result": redact(res)}

    async def trigger_hd_boost(
        self,
        device_id: str,
        *,
        duration_s: float = 30.0,
        reason: str = "manual",
        renegotiate: bool = True,
    ) -> dict[str, Any]:
        """Escalate a sub-stream to 1080p/2K HD cleanly and schedule auto-revert."""
        state = self.streams.get(device_id)
        if state is None:
            raise LookupError(f"No active stream for {device_id}")
        dur = max(0.5, min(600.0, float(duration_s)))
        prev = self._hd_boost_tasks.pop(device_id, None)
        if prev is not None and not prev.done():
            prev.cancel()

        caps = state.session.capabilities
        in_session_h264 = bool(
            caps is not None
            and caps.support_clarity
            and caps.all_h264
            and hasattr(state.session, "set_clarity")
        )
        if in_session_h264:
            ack = await state.session.set_clarity(True)
            if not isinstance(ack, dict) or ack.get("resCode") != 0:
                raise RuntimeError(f"MQTT 312 clarity boost rejected: {ack}")
            state.requested_profile = PROFILE_MAIN
            strategy = "mqtt_312"
        elif renegotiate and state.requested_profile != PROFILE_MAIN:
            await self.start_stream(
                device_id,
                profile=PROFILE_MAIN,
                force_relay=state.force_relay,
                target_fps=state.target_fps,
                allow_hevc=state.allow_hevc,
            )
            state = self.streams[device_id]
            strategy = "renegotiate"
        else:
            strategy = "already_main"

        state.hd_boosted = True
        state.hd_boost_strategy = strategy
        state.hd_boost_reason = reason
        state.hd_boost_until_mono = time.monotonic() + dur
        state.hd_boost_count += 1
        self._log_event(
            "ok",
            "boost",
            f"[{device_id}] Auto-HD Boost active for {dur:.0f}s (strategy={strategy}, reason={reason})",
        )

        async def _revert_later(expected_state: ActiveStreamState) -> None:
            try:
                await asyncio.sleep(dur)
                cur = self.streams.get(device_id)
                if cur is not expected_state:
                    return
                if expected_state.hd_boost_strategy == "mqtt_312" and hasattr(
                    expected_state.session, "set_clarity"
                ):
                    await expected_state.session.set_clarity(False)
                    expected_state.requested_profile = PROFILE_SUB
                    expected_state.hd_boosted = False
                    expected_state.hd_boost_until_mono = 0.0
                    self._log_event(
                        "info",
                        "boost",
                        f"[{device_id}] Auto-HD Boost expired; reverted via MQTT 312 to 360p SUB",
                    )
                    self._emit_state()
                elif expected_state.hd_boost_strategy == "renegotiate":
                    await self.start_stream(
                        device_id,
                        profile=PROFILE_SUB,
                        force_relay=expected_state.force_relay,
                        target_fps=expected_state.target_fps,
                        allow_hevc=expected_state.allow_hevc,
                    )
                    self._log_event(
                        "info",
                        "boost",
                        f"[{device_id}] Auto-HD Boost expired; reverted via renegotiation to SUB",
                    )
            except asyncio.CancelledError:
                return
            except Exception as exc:  # noqa: BLE001
                self._log_event("warn", "boost", f"[{device_id}] Auto-HD revert failed: {exc}")

        if strategy in ("mqtt_312", "renegotiate"):
            self._hd_boost_tasks[device_id] = asyncio.create_task(
                _revert_later(state), name=f"hd-revert-{device_id}"
            )
        self._emit_state()
        return state.telemetry_dict()

    async def check_session_expiry_alerts(self) -> list[dict[str, Any]]:
        """Inspect all account shards and dispatch Day-2/Critical/Expired webhooks."""
        results: list[dict[str, Any]] = []
        for sh in self.list_shards_summary():
            ttl_status = sh.get("ttl_status")
            if ttl_status in ("DAY2_WARN", "CRITICAL", "EXPIRED"):
                sent = await self.notifier.send_alert(
                    category="session_expiry",
                    dedup_key=f"ttl:{sh['shard_id']}:{ttl_status}",
                    title=f"Shard '{sh['shard_id']}' Session {ttl_status}",
                    message=(
                        f"Region={sh['region']} ({sh['label']}), "
                        f"remaining={sh.get('ttl_remaining_hours')}h — rescan QR to prevent blind spots."
                    ),
                    severity="critical" if ttl_status in ("CRITICAL", "EXPIRED") else "warn",
                    details=sh,
                )
                if sent:
                    results.append(sent)
        return results

    async def _poll_pos_and_expiry_tick(self) -> None:
        for dev_id, st in list(self.streams.items()):
            if st.is_replay or st.vision_worker is None:
                continue
            v = st.vision_worker.latest_result
            if not v or not v.get("lights_on"):
                continue
            if int(v.get("people_count") or 0) >= 1:
                self.pos_engine.record_counter_interaction(
                    device_id=dev_id,
                    camera_name=st.camera_name,
                    people_count=int(v.get("people_count") or 0),
                    counter_staff_count=int(v.get("counter_staff_count") or 0),
                    lights_on=True,
                    history_cache=self.history_cache,
                )

        exceptions = self.pos_engine.reconcile_expired()
        for exc_item in exceptions:
            dev = exc_item["device_id"]
            self._log_event(
                "warn",
                "pos",
                f"[{dev}] UNBILLED_EXCEPTION detected: {exc_item['reason']}",
                exc_item,
            )
            clip_meta = None
            if dev in self.streams and not self.streams[dev].is_replay:
                try:
                    clip_meta = await self.flush_preroll_clip(
                        dev, trigger="pos_unbilled", vision_summary=exc_item
                    )
                    self.pos_engine.attach_clip_to_latest(dev, clip_meta["filename"])
                except Exception:  # noqa: BLE001
                    pass
            self.edge_agent.enqueue_event(
                kind="pos_exception",
                device_id=dev,
                payload=exc_item,
                clip_meta=clip_meta,
            )
            await self.notifier.send_alert(
                category="pos_exception",
                dedup_key=f"pos:{dev}:{exc_item['interaction_id']}",
                title=f"Unbilled Handoff Exception · {exc_item['camera_name']}",
                message=exc_item["reason"],
                severity="warn",
                details=exc_item,
            )
        if not self.edge_agent.config.simulate_internet_down:
            await self.edge_agent.flush_outbox()
        await self.check_session_expiry_alerts()

    def verify_vault_chain(self, device_id: str | None = None) -> dict[str, Any]:
        audit = self.vault.verify_chain(device_id=device_id)
        self._log_event(
            "ok" if audit["intact"] else "error",
            "vault",
            audit["detail"],
            audit,
        )
        return audit

    def edge_status(self) -> dict[str, Any]:
        total_b = self.vault.list_chunks().get("total_bytes", 0)
        return self.edge_agent.status(vault_total_bytes=total_b)

    def update_edge_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        updated = self.edge_agent.update_config(patch)
        self._log_event("info", "edge", f"Updated Store-Edge config: {updated}")
        self._emit_state()
        return updated

    async def flush_edge_outbox(self) -> dict[str, Any]:
        res = await self.edge_agent.flush_outbox()
        self._log_event(
            "warn" if res.get("deferred_offline") or res.get("error") else "ok",
            "edge",
            f"Edge outbox sync (synced={res['synced']}, pending={res['pending']}, offline={res['deferred_offline']})",
        )
        self._emit_state()
        return res

    async def enqueue_edge_event(
        self,
        *,
        kind: str,
        device_id: str,
        payload: dict[str, Any],
        clip_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        item = self.edge_agent.enqueue_event(
            kind=kind, device_id=device_id, payload=payload, clip_meta=clip_meta
        )
        sync_res = await self.edge_agent.flush_outbox()
        self._emit_state()
        return {"item": item, "sync": sync_res, "edge": self.edge_status()}

    def get_bakeoff_report(self) -> dict[str, Any]:
        metrics = collect_fleet_metrics(self)
        vault_listing = self.vault.list_chunks()
        edge_st = self.edge_agent.status(vault_total_bytes=vault_listing.get("total_bytes", 0))
        chain_audit = self.vault.verify_chain()
        return build_bakeoff_report(
            metrics=metrics, edge_status=edge_st, chain_audit=chain_audit
        )

    def get_metrics(self) -> dict[str, Any]:
        return collect_fleet_metrics(self)

    def get_prometheus_metrics(self) -> str:
        metrics = collect_fleet_metrics(self)
        return render_prometheus(metrics, self)

    async def remove_shard_safe(self, shard_id: str) -> bool:
        sh = self.shard_manager.shards.get(shard_id)
        if sh and sh.discovery:
            for cam in sh.discovery.cameras:
                if cam.device_id in self.streams:
                    await self.stop_stream(cam.device_id)
        return await self.shard_manager.remove_shard(shard_id)

    def update_recorder_policy(self, patch: dict[str, Any]) -> dict[str, Any]:
        cur = self.recorder_policy
        merged = RecorderPolicy(
            chunk_seconds=int(patch.get("chunk_seconds", cur.chunk_seconds)),
            target_fps=float(patch.get("target_fps", cur.target_fps)),
            max_total_mb=int(patch.get("max_total_mb", cur.max_total_mb)),
            max_age_hours=int(patch.get("max_age_hours", cur.max_age_hours)),
            queue_maxsize=int(patch.get("queue_maxsize", cur.queue_maxsize)),
            prefer_passthrough=bool(patch.get("prefer_passthrough", cur.prefer_passthrough)),
            ring_window_seconds=int(patch.get("ring_window_seconds", cur.ring_window_seconds)),
            encrypt_at_rest=bool(patch.get("encrypt_at_rest", cur.encrypt_at_rest)),
        ).sanitized()
        self.recorder_policy = merged
        for rec in self.recorders.values():
            rec.update_policy(merged)
        self.vault.enforce_retention(merged)
        self._log_event("info", "recorder", f"Updated chunk policy: {merged.as_dict()}")
        self._emit_state()
        return merged.as_dict()

    def start_recording(
        self, device_id: str, *, patch: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        state = self.streams.get(device_id)
        if state is None:
            raise RuntimeError(f"Start live stream for {device_id} before recording")
        if patch:
            self.update_recorder_policy(patch)
        if device_id in self.recorders:
            return self.recorders[device_id].status()
        resolved = state.session.resolved_profile
        prof_name = resolved.name if resolved else state.requested_profile
        stats = state.session.stats
        width = stats.last_width or (resolved.width if resolved else 0)
        height = stats.last_height or (resolved.height if resolved else 0)
        rec = RecorderSession(
            vault=self.vault,
            device_id=device_id,
            camera_name=state.camera_name,
            profile=prof_name,
            policy=self.recorder_policy,
            initial_width=width,
            initial_height=height,
            fmp4_init=state.ring_buffer.init_segment,
        )
        self.recorders[device_id] = rec
        self._log_event(
            "ok",
            "recorder",
            f"[{device_id}] Started chunk recording ({self.recorder_policy.chunk_seconds}s chunks, "
            f"{'zero-copy fMP4' if state.ring_buffer.init_segment else f'@{self.recorder_policy.target_fps} fps'}, "
            f"retention {self.recorder_policy.max_total_mb} MB)",
        )
        self._emit_state()
        return rec.status()

    async def flush_preroll_clip(
        self,
        device_id: str,
        *,
        trigger: str = "manual_preroll",
        window_seconds: float | None = None,
        vision_summary: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        state = self.streams.get(device_id)
        if state is None:
            raise RuntimeError(f"Start live stream for {device_id} before flushing pre-roll")
        resolved = state.session.resolved_profile
        prof_name = resolved.name if resolved else state.requested_profile
        stats = state.session.stats
        width = stats.last_width or (resolved.width if resolved else 0)
        height = stats.last_height or (resolved.height if resolved else 0)

        loop = asyncio.get_running_loop()
        meta = await loop.run_in_executor(
            None,
            lambda: state.ring_buffer.flush_to_vault(
                vault=self.vault,
                policy=self.recorder_policy,
                device_id=device_id,
                camera_name=state.camera_name,
                profile=prof_name,
                trigger=trigger,
                width=width,
                height=height,
                window_seconds=window_seconds,
                extra_meta={"vision": vision_summary} if vision_summary else None,
            ),
        )
        if meta is None:
            raise RuntimeError(f"Ring buffer for {device_id} has not buffered any video yet")
        self._log_event(
            "ok",
            "ring_vault",
            f"[{device_id}] Flushed 30s pre-roll MP4 {meta['filename']} "
            f"({'zero-copy' if meta.get('zero_copy') else 'h264'}, {meta['bytes']} bytes, trigger={trigger})",
        )
        self._emit_state()
        return meta

    def update_vision_config(self, device_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        self._camera_by_id(device_id)
        cur = self.vision_configs.get(device_id) or VisionConfig()
        state = self.streams.get(device_id)
        if state is not None and state.vision_worker is not None:
            updated_dict = state.vision_worker.update_config(patch)
            self.vision_configs[device_id] = state.vision_worker.config
        else:
            merged = VisionConfig(
                enabled=bool(patch.get("enabled", cur.enabled)),
                target_fps=float(patch.get("target_fps", cur.target_fps)),
                confidence_threshold=float(patch.get("confidence_threshold", cur.confidence_threshold)),
                iou_threshold=float(patch.get("iou_threshold", cur.iou_threshold)),
                crowd_alert_threshold=int(patch.get("crowd_alert_threshold", cur.crowd_alert_threshold)),
                unattended_alert_seconds=float(patch.get("unattended_alert_seconds", cur.unattended_alert_seconds)),
                alert_cooldown_seconds=float(patch.get("alert_cooldown_seconds", cur.alert_cooldown_seconds)),
                auto_clip_on_alert=bool(patch.get("auto_clip_on_alert", cur.auto_clip_on_alert)),
                after_hours_mode=bool(patch.get("after_hours_mode", cur.after_hours_mode)),
                counter_zone=patch["counter_zone"] if "counter_zone" in patch else cur.counter_zone,
            ).sanitized()
            self.vision_configs[device_id] = merged
            updated_dict = merged.as_dict()
        self._log_event("info", "vision", f"[{device_id}] Updated AI Vision config: {updated_dict}")
        self._emit_state()
        return updated_dict

    def get_annotated_vision_jpeg(self, device_id: str) -> bytes | None:
        state = self.streams.get(device_id)
        if state is None or state.latest_frame is None:
            return None
        cfg = self.vision_configs.get(device_id) or VisionConfig()
        latest_vis = state.vision_worker.latest_result if state.vision_worker else None
        if latest_vis is None and state.vision_worker is not None:
            latest_vis = state.vision_worker.score_sync(state.latest_frame)
        return render_annotated_jpeg(
            state.latest_frame,
            latest_vis,
            counter_zone=cfg.counter_zone,
            quality=DEFAULT_JPEG_QUALITY,
        )

    async def generate_digest(
        self,
        *,
        kind: str = "ad_hoc",
        sample_idle: bool = False,
        max_idle_probes: int = 3,
    ) -> dict[str, Any]:
        self._log_event("info", "digest", f"Generating Nirula's HQ Digest (kind={kind}, sample_idle={sample_idle})...")
        digest = await self.digest_engine.generate_digest(
            self,
            kind=kind,
            sample_idle=sample_idle,
            max_idle_probes=max_idle_probes,
        )
        summary = digest.get("summary") or {}
        self._log_event(
            "ok",
            "digest",
            f"HQ Digest {digest['digest_id']} ready "
            f"(READY={summary.get('ready_count', 0)}, ATTENTION={summary.get('attention_count', 0)}, "
            f"OFFLINE={summary.get('offline_count', 0)})",
        )
        self._emit_state()
        return digest

    def update_digest_schedule(self, patch: dict[str, Any]) -> dict[str, Any]:
        if "enabled" in patch:
            self._digest_schedule["enabled"] = bool(patch["enabled"])
        for key in ("opening_hhmm", "closing_hhmm"):
            if key in patch and isinstance(patch[key], str) and len(patch[key]) == 5:
                self._digest_schedule[key] = patch[key]
        if "sample_idle" in patch:
            self._digest_schedule["sample_idle"] = bool(patch["sample_idle"])

        if self._digest_schedule["enabled"]:
            if self._auto_digest_task is None or self._auto_digest_task.done():
                self._auto_digest_task = asyncio.create_task(
                    self._digest_scheduler_loop(), name="probe-digest-scheduler"
                )
        elif self._auto_digest_task is not None and not self._auto_digest_task.done():
            self._auto_digest_task.cancel()
            self._auto_digest_task = None
        self._emit_state()
        return dict(self._digest_schedule)

    async def _digest_scheduler_loop(self) -> None:
        try:
            while self._digest_schedule.get("enabled"):
                now = datetime.now()
                today = now.strftime("%Y-%m-%d")
                hhmm = now.strftime("%H:%M")
                if (
                    hhmm == self._digest_schedule.get("opening_hhmm")
                    and self._digest_schedule.get("last_opening_date") != today
                ):
                    self._digest_schedule["last_opening_date"] = today
                    await self.generate_digest(
                        kind="opening",
                        sample_idle=bool(self._digest_schedule.get("sample_idle", True)),
                    )
                if (
                    hhmm == self._digest_schedule.get("closing_hhmm")
                    and self._digest_schedule.get("last_closing_date") != today
                ):
                    self._digest_schedule["last_closing_date"] = today
                    await self.generate_digest(
                        kind="closing",
                        sample_idle=bool(self._digest_schedule.get("sample_idle", True)),
                    )
                await asyncio.sleep(20.0)
        except asyncio.CancelledError:
            pass

    def pause_recording(self, device_id: str, paused: bool) -> dict[str, Any]:
        rec = self.recorders.get(device_id)
        if rec is None:
            raise LookupError(f"No active recorder for {device_id}")
        rec.set_paused(paused)
        self._log_event(
            "info",
            "recorder",
            f"[{device_id}] Recorder {'paused' if paused else 'resumed'}",
        )
        self._emit_state()
        return rec.status()

    def rotate_recording(self, device_id: str) -> dict[str, Any]:
        rec = self.recorders.get(device_id)
        if rec is None:
            raise LookupError(f"No active recorder for {device_id}")
        rec.rotate_now()
        self._log_event("info", "recorder", f"[{device_id}] Manual chunk rotation requested")
        self._emit_state()
        return rec.status()

    async def stop_recording(self, device_id: str) -> dict[str, Any] | None:
        boost_task = self._hd_boost_tasks.pop(device_id, None)
        if boost_task is not None and not boost_task.done():
            boost_task.cancel()

        rec = self.recorders.pop(device_id, None)
        if rec is None:
            raise LookupError(f"No active recorder for {device_id}")
        loop = asyncio.get_running_loop()
        completed = await loop.run_in_executor(None, rec.stop)
        self._log_event(
            "ok",
            "recorder",
            f"[{device_id}] Recording stopped"
            + (f" (sealed {completed['filename']})" if completed else ""),
        )
        self._emit_state()
        return completed

    async def query_history(
        self,
        device_id: str,
        *,
        date_str: str | None = None,
        timezone_offset: str = "+05:30",
    ) -> dict[str, Any]:
        _sid, camera, client, router, ensure_mqtt_fn = self._resolve_camera_owner(device_id)
        target_date = (
            dt.date.fromisoformat(date_str)
            if date_str
            else datetime.now().date()
        )
        day_start = datetime(
            target_date.year, target_date.month, target_date.day, tzinfo=timezone.utc
        )
        day_start_ms = int(day_start.timestamp() * 1000)
        day_end_ms = day_start_ms + 86400 * 1000 - 1

        mqtt_sd: dict[str, Any]
        try:
            mqtt = await ensure_mqtt_fn()
            mqtt_sd = await query_sd_records_mqtt(
                client,
                mqtt,
                router,
                camera,
                year=target_date.year,
                month=target_date.month,
                day=target_date.day,
                timeout=6.0,
            )
        except Exception as exc:  # noqa: BLE001
            mqtt_sd = {"supported": False, "error": str(exc), "files": []}

        async def _safe_call(coro) -> dict[str, Any]:
            try:
                res = await coro
                return {"ok": True, "data": redact(res)}
            except Exception as exc:  # noqa: BLE001
                return {"ok": False, "error": str(exc)}

        async def _query_jarvis_sd() -> dict[str, Any]:
            try:
                jres = await query_sd_records_jarvis(
                    client,
                    camera,
                    year=target_date.year,
                    month=target_date.month,
                    day=target_date.day,
                )
                return {
                    "ok": bool(jres.get("supported")),
                    "data": redact(jres),
                    "error": None if jres.get("supported") else jres.get("detail"),
                }
            except Exception as exc:  # noqa: BLE001
                return {"ok": False, "error": str(exc)}

        jarvis_sd, cloud_dates, cloud_videos, cloud_events, messages, share_res = await asyncio.gather(
            _query_jarvis_sd(),
            _safe_call(client.cloud_date_list(device_id, timezone_offset=timezone_offset)),
            _safe_call(client.cloud_video_list(device_id, day_start_ms=day_start_ms)),
            _safe_call(client.cloud_events(device_id)),
            _safe_call(
                client.message_list(
                    device_id, start_time=day_start_ms, end_time=day_end_ms
                )
            ),
            _safe_call(client.share_list()),
        )

        sd_storage: dict[str, Any] | None = None
        share_items = share_res.get("data") if share_res.get("ok") else None
        if isinstance(share_items, list):
            for entry in share_items:
                if isinstance(entry, dict) and entry.get("devId") == device_id:
                    dps = (entry.get("dataPointInfo") or {}).get("dps")
                    if isinstance(dps, dict):
                        sd_storage = _parse_sd_storage(dps)
                    break

        report = redact(
            {
                "device_id": device_id,
                "camera_name": camera.name,
                "date": target_date.isoformat(),
                "queried_at": _utcnow_iso(),
                "sd_storage": sd_storage,
                "sd_mqtt": mqtt_sd,
                "jarvis_sd": jarvis_sd,
                "cloud_dates": cloud_dates,
                "cloud_videos": cloud_videos,
                "cloud_events": cloud_events,
                "messages": messages,
                "local_chunks": self.vault.list_chunks(device_id=device_id)["chunks"],
            }
        )
        self.history_cache[device_id] = report
        jarvis_clips = len(((jarvis_sd.get("data") or {}).get("clips")) or [])
        self._log_event(
            "info",
            "history",
            f"[{device_id}] Queried {target_date.isoformat()} archives "
            f"(jarvis_clips={jarvis_clips}, mqtt_sd res={mqtt_sd.get('res_code')}, "
            f"local_chunks={len(report['local_chunks'])})",
        )
        self._emit_state()
        return report

    # ------------------------------------------------------------------
    # Randomized camera health monitor (3x/hour default)
    # ------------------------------------------------------------------
    def _health_cameras_snapshot(self) -> list[dict[str, Any]]:
        """Collect current online + active stream health records for all cameras."""
        now_mono = time.monotonic()
        records: list[dict[str, Any]] = []
        seen: set[str] = set()

        def _append_cam(dev_id: str, name: str, online: bool | None) -> None:
            if not dev_id or dev_id in seen:
                return
            seen.add(dev_id)
            st = self.streams.get(dev_id)
            last_media_age_s: float | None = None
            stream_status: str | None = None
            last_error: str | None = None
            if st is not None:
                stream_status = st.status
                last_error = st.last_error
                ref_mono = max(st.last_frame_monotonic, st.last_media_monotonic)
                if ref_mono > 0:
                    last_media_age_s = max(0.0, now_mono - ref_mono)
                elif st.started_at_monotonic > 0:
                    last_media_age_s = max(0.0, now_mono - st.started_at_monotonic)
            records.append(
                {
                    "device_id": dev_id,
                    "name": name,
                    "online": online,
                    "stream_status": stream_status,
                    "last_media_age_s": last_media_age_s,
                    "last_error": last_error,
                }
            )

        if self.discovery is not None:
            for cam in self.discovery.cameras:
                _append_cam(cam.device_id, cam.name, cam.online)
        for sh in self.shard_manager.shards.values():
            if sh.discovery is None:
                continue
            for cam in sh.discovery.cameras:
                _append_cam(cam.device_id, cam.name, cam.online)
        for dev_id, st in self.streams.items():
            if dev_id not in seen:
                _append_cam(dev_id, st.camera_name, None)
        return records

    async def _health_refresh_discovery(self) -> None:
        if self.auth_state == "authenticated" and self._client is not None:
            await self.run_discovery(probe_rtc=False)

    def start_health_monitor(self) -> dict[str, Any]:
        self.health_monitor.start()
        return self.health_monitor.status()

    def get_health_monitor_status(self) -> dict[str, Any]:
        return self.health_monitor.status()

    def update_health_monitor_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        if patch.get("enabled") is True and not self.health_monitor.is_running:
            self.health_monitor.start()
        return self.health_monitor.update_config(patch)

    async def run_health_check_now(self) -> dict[str, Any]:
        return await self.health_monitor.run_check_once(trigger="manual")

    async def shutdown(self) -> None:
        await self._cancel_qr_task()
        await self.health_monitor.stop()
        if self._auto_digest_task is not None and not self._auto_digest_task.done():
            self._auto_digest_task.cancel()
            try:
                await self._auto_digest_task
            except asyncio.CancelledError:
                pass
        for t in list(self._ptz_stop_tasks.values()):
            t.cancel()
        self._ptz_stop_tasks.clear()
        for t in list(self._hd_boost_tasks.values()):
            t.cancel()
        self._hd_boost_tasks.clear()
        for t in list(self._reconnect_tasks.values()):
            t.cancel()
        self._reconnect_tasks.clear()
        for dev_id in list(self.recorders):
            rec = self.recorders.pop(dev_id, None)
            if rec is not None:
                rec.stop()
        self.vault.shutdown()
        if self._telemetry_task is not None and not self._telemetry_task.done():
            self._telemetry_task.cancel()
            try:
                await self._telemetry_task
            except asyncio.CancelledError:
                pass
        await self.stop_all_streams()
        await self.shard_manager.shutdown()
        await self._stop_mqtt()
        if self._client is not None:
            await self._client.close()
            self._client = None
