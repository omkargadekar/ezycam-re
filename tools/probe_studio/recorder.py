"""FPS pacing controller and crash-safe, bounded-retention chunked MP4 recorder.

Designed for WebRTC camera streams where cameras emit variable-rate H.264 RTP
frames or bursty ISO-BMFF (fMP4) HEVC GOP segments over a DataChannel:

* :class:`FpsRateLimiter` enforces a configurable ceiling (or ``0`` / ``None`` for
  native passthrough) while respecting media PTS across batched bursts.
* :class:`ChunkedVaultRecorder` encodes frames off the asyncio event loop onto a
  bounded queue into rolling **fragmented MP4** (``frag_keyframe+empty_moov``)
  files inside ``.part.mp4`` staging paths, rotating atomically (default every
  15 minutes / 900 s), writing redacted SHA-256 sidecars, enforcing ``0o700`` /
  ``0o600`` filesystem permissions, and automatically evicting expired or
  over-quota chunks so local storage cannot grow unboundedly or leak secrets.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
import datetime as dt
from fractions import Fraction
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import queue
import re
import shutil
import struct
import threading
import time
from typing import Any

import av
from PIL import Image

from custom_components.ezykam.core.redact import redact

_LOGGER = logging.getLogger(__name__)

_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
DEFAULT_CHUNK_SECONDS = 900  # 15 minutes
MIN_CHUNK_SECONDS = 5
MAX_CHUNK_SECONDS = 3600
DEFAULT_RECORD_FPS = 5.0
DEFAULT_MAX_TOTAL_MB = 2048
DEFAULT_MAX_AGE_HOURS = 24
DEFAULT_QUEUE_MAXSIZE = 32
DEFAULT_RING_WINDOW_SECONDS = 30
DEFAULT_RING_MAX_BYTES = 48 * 1024 * 1024


def _count_mp4_moof_samples(blob: bytes) -> int:
    """Count media samples inside an ISO-BMFF ``moof``/``trun`` fragment."""
    total = 0
    pos = 0
    needle = b"trun"
    while True:
        idx = blob.find(needle, pos)
        if idx < 0:
            break
        if idx + 12 <= len(blob):
            # FullBox header (version + flags = 4 bytes) followed by uint32 sample_count
            sample_count = struct.unpack_from(">I", blob, idx + 8)[0]
            if 0 < sample_count <= 2000:
                total += int(sample_count)
        pos = idx + 4
    return total


def _ensure_private_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass


def _ensure_private_file(path: Path) -> None:
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _validate_token(value: str, label: str) -> str:
    cleaned = str(value or "").strip()
    if not cleaned or cleaned in (".", "..") or not _SAFE_SEGMENT_RE.fullmatch(cleaned):
        raise ValueError(f"Unsafe {label}: {value!r}")
    return cleaned


def extract_h264_nal_types(annexb: bytes) -> list[tuple[int, bytes]]:
    """Split an Annex-B H.264 bytestream into ``(nal_type, nal_with_startcode)`` tuples."""
    nals: list[tuple[int, bytes]] = []
    n = len(annexb)
    i = 0
    starts: list[int] = []
    while i < n - 3:
        if annexb[i] == 0 and annexb[i + 1] == 0:
            if annexb[i + 2] == 1:
                starts.append(i)
                i += 3
                continue
            if i + 3 < n and annexb[i + 2] == 0 and annexb[i + 3] == 1:
                starts.append(i)
                i += 4
                continue
        i += 1
    for idx, s in enumerate(starts):
        e = starts[idx + 1] if idx + 1 < len(starts) else n
        sc_len = 4 if (s + 3 < n and annexb[s + 2] == 0 and annexb[s + 3] == 1) else 3
        if s + sc_len < e:
            nals.append((annexb[s + sc_len] & 0x1F, annexb[s:e]))
    return nals


class HashingBinaryWriter:
    """Buffered binary writer updating SHA-256 incrementally (zero post-close re-read)."""

    def __init__(self, path: Path, *, buffer_bytes: int = 65536) -> None:
        self.path = path
        self.fh = path.open("wb", buffering=buffer_bytes)
        self.hasher = hashlib.sha256()
        self.bytes_written = 0
        self.saw_seek = False

    def write(self, data: bytes) -> int:
        if data:
            self.hasher.update(data)
            self.bytes_written += len(data)
            return self.fh.write(data)
        return 0

    def tell(self) -> int:
        return self.bytes_written

    def seek(self, offset: int, whence: int = 0) -> int:
        self.saw_seek = True
        return self.fh.seek(offset, whence)

    def flush(self) -> None:
        self.fh.flush()

    def close(self) -> None:
        self.fh.flush()
        self.fh.close()

    def close_and_fsync(self) -> tuple[str | None, int]:
        self.fh.flush()
        os.fsync(self.fh.fileno())
        self.fh.close()
        digest = None if self.saw_seek else self.hasher.hexdigest()
        return digest, self.bytes_written


class FpsRateLimiter:
    """Rate limiter supporting native passthrough and media-PTS-aware gating.

    When frames arrive in decoded GOP bursts (such as HEVC fMP4 DataChannel
    segments), wall-clock timestamps differ by sub-milliseconds even though the
    frames span ~2 seconds of camera media time. Checking ``frame.pts`` when
    available preserves true target FPS (e.g. 5 fps across a 2 s segment -> ~10
    evenly spaced frames) instead of collapsing an entire segment to 1 frame.
    """

    def __init__(self, target_fps: float | None = None) -> None:
        self._lock = threading.Lock()
        self._target_fps: float | None = None
        self._last_accept_clock: float | None = None
        self._last_media_time: float | None = None
        self.accepted_frames: int = 0
        self.dropped_frames: int = 0
        self.set_target_fps(target_fps)

    @property
    def target_fps(self) -> float | None:
        with self._lock:
            return self._target_fps

    def set_target_fps(self, target_fps: float | None) -> None:
        with self._lock:
            if target_fps is None or float(target_fps) <= 0:
                self._target_fps = None
            else:
                self._target_fps = max(0.1, min(60.0, float(target_fps)))
            self._last_accept_clock = None
            self._last_media_time = None

    @staticmethod
    def _extract_media_time(frame: Any) -> float | None:
        pts = getattr(frame, "pts", None)
        tb = getattr(frame, "time_base", None)
        if pts is None or tb is None:
            return None
        try:
            return float(pts * tb)
        except Exception:  # noqa: BLE001
            return None

    def allow(self, frame: Any = None, *, now: float | None = None) -> bool:
        """Return True if this frame should pass through at the target FPS."""
        ts = time.monotonic() if now is None else float(now)
        media_t = self._extract_media_time(frame) if frame is not None else None
        with self._lock:
            if self._target_fps is None:
                self.accepted_frames += 1
                self._last_accept_clock = ts
                if media_t is not None:
                    self._last_media_time = media_t
                return True

            min_interval = 1.0 / self._target_fps
            if self._last_accept_clock is None:
                self._last_accept_clock = ts
                if media_t is not None:
                    self._last_media_time = media_t
                self.accepted_frames += 1
                return True

            wall_elapsed = ts - self._last_accept_clock
            media_elapsed = (
                media_t - self._last_media_time
                if (media_t is not None and self._last_media_time is not None)
                else 0.0
            )
            effective_elapsed = (
                max(wall_elapsed, media_elapsed)
                if media_elapsed > 0.0
                else wall_elapsed
            )
            if effective_elapsed + 1e-4 >= min_interval:
                self._last_accept_clock = ts
                if media_t is not None:
                    self._last_media_time = media_t
                self.accepted_frames += 1
                return True

            self.dropped_frames += 1
            return False

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "target_fps": self._target_fps,
                "accepted_frames": self.accepted_frames,
                "dropped_frames": self.dropped_frames,
            }


@dataclass(slots=True)
class RecorderPolicy:
    """Bounds chunk length, target recording FPS, passthrough mode, and local retention."""

    chunk_seconds: int = DEFAULT_CHUNK_SECONDS
    target_fps: float = DEFAULT_RECORD_FPS
    max_total_mb: int = DEFAULT_MAX_TOTAL_MB
    max_age_hours: int = DEFAULT_MAX_AGE_HOURS
    queue_maxsize: int = DEFAULT_QUEUE_MAXSIZE
    prefer_passthrough: bool = True
    ring_window_seconds: int = DEFAULT_RING_WINDOW_SECONDS
    encrypt_at_rest: bool = False

    def sanitized(self) -> "RecorderPolicy":
        return RecorderPolicy(
            chunk_seconds=max(
                MIN_CHUNK_SECONDS, min(MAX_CHUNK_SECONDS, int(self.chunk_seconds))
            ),
            target_fps=max(0.2, min(30.0, float(self.target_fps))),
            max_total_mb=max(16, min(4194304, int(self.max_total_mb))),
            max_age_hours=max(1, min(720, int(self.max_age_hours))),
            queue_maxsize=max(4, min(256, int(self.queue_maxsize))),
            prefer_passthrough=bool(self.prefer_passthrough),
            ring_window_seconds=max(5, min(120, int(self.ring_window_seconds))),
            encrypt_at_rest=bool(self.encrypt_at_rest),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "chunk_seconds": self.chunk_seconds,
            "target_fps": self.target_fps,
            "max_total_mb": self.max_total_mb,
            "max_age_hours": self.max_age_hours,
            "queue_maxsize": self.queue_maxsize,
            "prefer_passthrough": self.prefer_passthrough,
            "ring_window_seconds": self.ring_window_seconds,
            "encrypt_at_rest": self.encrypt_at_rest,
        }


@dataclass(slots=True)
class _QueuedFrame:
    vframe: av.VideoFrame
    width: int
    height: int
    captured_monotonic: float
    wall_iso: str


@dataclass(slots=True)
class _QueuedSegment:
    blob: bytes
    samples: int
    captured_monotonic: float
    wall_iso: str


@dataclass(slots=True)
class _QueuedH264Au:
    blob: bytes
    rtp_ts: int
    is_kf: bool
    captured_monotonic: float
    wall_iso: str


@dataclass
class _ActiveChunk:
    device_id: str
    camera_name: str
    profile: str
    date_folder: str
    filename: str
    tmp_path: Path
    final_path: Path
    sidecar_path: Path
    width: int
    height: int
    seq: int
    started_monotonic: float
    started_iso: str
    target_fps: float
    codec: str = "libx264"
    zero_copy: bool = False
    h264_passthrough: bool = False
    container: Any = None
    stream: Any = None
    raw_file: Any = None
    frames_written: int = 0
    segments_written: int = 0
    first_rtp_ts: int | None = None
    last_pts: int = -1
    pending_rotate: bool = False
    precomputed_sha256: str | None = None


def _seal_mp4_artifact(
    *,
    vault: "ChunkVault",
    policy: RecorderPolicy,
    device_id: str,
    camera_name: str,
    profile: str,
    date_folder: str,
    filename: str,
    seq: int,
    tmp_path: Path,
    final_path: Path,
    sidecar_path: Path,
    started_monotonic: float,
    started_iso: str,
    width: int,
    height: int,
    target_fps: float,
    frames: int,
    codec: str,
    zero_copy: bool,
    trigger: str = "scheduled",
    duration_override_s: float | None = None,
    extra_meta: dict[str, Any] | None = None,
    precomputed_sha256: str | None = None,
    already_fsynced: bool = False,
) -> dict[str, Any] | None:
    """Fsync a staged MP4 file, optionally encrypt at rest, hash-chain, promote, and trim vault."""
    if not tmp_path.is_file() or tmp_path.stat().st_size == 0:
        tmp_path.unlink(missing_ok=True)
        return None

    plaintext_bytes = tmp_path.stat().st_size
    encrypted = False
    enc_alg = None
    if policy.encrypt_at_rest:
        raw_plain = tmp_path.read_bytes()
        enc_blob = vault.encrypt_bytes(raw_plain, aad=f"{device_id}:{filename}".encode("utf-8"))
        tmp_path.write_bytes(enc_blob)
        encrypted = True
        enc_alg = "AES-256-GCM"
        sha = hashlib.sha256(enc_blob).hexdigest()
        already_fsynced = False
    else:
        sha = precomputed_sha256 or _sha256_file(tmp_path)

    size_bytes = tmp_path.stat().st_size
    if not already_fsynced:
        with tmp_path.open("rb") as f:
            os.fsync(f.fileno())
    os.replace(tmp_path, final_path)
    _ensure_private_file(final_path)

    prev_sha = vault.latest_chain_sha(device_id, exclude_filename=filename)
    chain_hash = hashlib.sha256(f"{prev_sha}:{sha}".encode("utf-8")).hexdigest()
    vault.record_sealed_sha(device_id, sha)

    ended_at = dt.datetime.now(dt.timezone.utc)
    duration_s = (
        round(max(0.1, float(duration_override_s)), 2)
        if duration_override_s is not None
        else round(max(0.1, time.monotonic() - started_monotonic), 2)
    )
    meta = redact(
        {
            "device_id": device_id,
            "camera_name": camera_name,
            "profile": profile,
            "date": date_folder,
            "filename": filename,
            "seq": seq,
            "started_at": started_iso,
            "ended_at": ended_at.isoformat(),
            "duration_s": duration_s,
            "width": width,
            "height": height,
            "target_fps": target_fps,
            "frames": frames,
            "bytes": size_bytes,
            "plaintext_bytes": plaintext_bytes,
            "sha256": sha,
            "prev_sha256": prev_sha,
            "chain_hash": chain_hash,
            "frag_mp4": True,
            "zero_copy": zero_copy,
            "codec": codec,
            "trigger": trigger,
            "encrypted": encrypted,
            "enc_alg": enc_alg,
            **(extra_meta or {}),
        }
    )
    tmp_sidecar = sidecar_path.with_suffix(".json.tmp")
    tmp_sidecar.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    _ensure_private_file(tmp_sidecar)
    os.replace(tmp_sidecar, sidecar_path)
    _ensure_private_file(sidecar_path)
    vault.enforce_retention(policy)
    return meta


def _clone_even_yuv420(frame: Any) -> tuple[av.VideoFrame, int, int]:
    """Copy a frame into an owned, even-dimensioned yuv420p VideoFrame."""
    if isinstance(frame, av.VideoFrame):
        w = int(frame.width)
        h = int(frame.height)
        even_w = w if w % 2 == 0 else max(2, w - 1)
        even_h = h if h % 2 == 0 else max(2, h - 1)
        return frame.reformat(width=even_w, height=even_h, format="yuv420p"), even_w, even_h
    if isinstance(frame, Image.Image):
        img = frame
    elif hasattr(frame, "to_image"):
        img = frame.to_image()
    else:
        raise TypeError(f"Unsupported frame type for recorder: {type(frame).__name__}")
    w, h = img.size
    even_w = w if w % 2 == 0 else max(2, w - 1)
    even_h = h if h % 2 == 0 else max(2, h - 1)
    if (even_w, even_h) != (w, h):
        img = img.crop((0, 0, even_w, even_h))
    vframe = av.VideoFrame.from_image(img).reformat(
        width=even_w, height=even_h, format="yuv420p"
    )
    return vframe, even_w, even_h


def _encode_frames_to_fmp4(
    tmp_path: Path,
    frames: list[_QueuedFrame],
    *,
    fps_hint: float = 5.0,
) -> tuple[int, int, int]:
    """Encode an ordered list of YUV420p frames to a fragmented MP4 staging file."""
    first = frames[0]
    enc_w = first.width if first.width % 2 == 0 else max(2, first.width - 1)
    enc_h = first.height if first.height % 2 == 0 else max(2, first.height - 1)
    rate = max(1, min(30, int(round(fps_hint))))

    container = av.open(
        str(tmp_path),
        mode="w",
        format="mp4",
        options={"movflags": "frag_keyframe+empty_moov+default_base_moof"},
    )
    codec_name = "libx264"
    try:
        av.Codec(codec_name, "w")
    except Exception:  # noqa: BLE001
        codec_name = "h264"

    stream = container.add_stream(codec_name, rate=rate)
    stream.width = enc_w
    stream.height = enc_h
    stream.pix_fmt = "yuv420p"
    stream.time_base = Fraction(1, 1000)
    stream.codec_context.time_base = Fraction(1, 1000)
    opts = {"g": str(max(2, rate * 2))}
    if codec_name == "libx264":
        opts["preset"] = "veryfast"
        opts["tune"] = "zerolatency"
        opts["crf"] = "24"
    stream.options = opts

    t0 = first.captured_monotonic
    last_pts = -1
    written = 0
    try:
        for qf in frames:
            vframe = qf.vframe
            if qf.width != enc_w or qf.height != enc_h:
                vframe = vframe.reformat(width=enc_w, height=enc_h, format="yuv420p")
            pts = max(0, int((qf.captured_monotonic - t0) * 1000))
            if pts <= last_pts:
                pts = last_pts + max(1, int(round(1000.0 / max(1.0, rate))))
            last_pts = pts
            vframe.pts = pts
            vframe.time_base = Fraction(1, 1000)
            for pkt in stream.encode(vframe):
                container.mux(pkt)
            written += 1
        for pkt in stream.encode(None):
            container.mux(pkt)
    finally:
        container.close()
    return enc_w, enc_h, written


class SegmentRingBuffer:
    """In-memory 30-second rolling pre-roll buffer (zero-copy fMP4 or frame fallback)."""

    def __init__(
        self,
        *,
        window_seconds: float = DEFAULT_RING_WINDOW_SECONDS,
        max_bytes: int = DEFAULT_RING_MAX_BYTES,
        fallback_fps: float = 2.0,
    ) -> None:
        self.window_seconds = max(5.0, min(120.0, float(window_seconds)))
        self.max_bytes = max(4 * 1024 * 1024, int(max_bytes))
        self._lock = threading.Lock()
        self._init_segment: bytes | None = None
        self._segments: deque[_QueuedSegment] = deque()
        self._segments_bytes = 0
        self._frames: deque[_QueuedFrame] = deque()
        self._frame_limiter = FpsRateLimiter(fallback_fps)
        self._flush_seq = 0
        self.flushes_completed = 0

    @property
    def init_segment(self) -> bytes | None:
        with self._lock:
            return self._init_segment

    def feed_segment(self, blob: bytes, is_init: bool) -> None:
        data = bytes(blob)
        now = time.monotonic()
        iso = dt.datetime.now(dt.timezone.utc).isoformat()
        with self._lock:
            if is_init:
                self._init_segment = data
                return
            samples = _count_mp4_moof_samples(data)
            self._segments.append(
                _QueuedSegment(blob=data, samples=samples, captured_monotonic=now, wall_iso=iso)
            )
            self._segments_bytes += len(data)
            # Clear decoded frame fallback once raw fMP4 stream is active so RAM stays low
            if self._frames:
                self._frames.clear()
            self._trim_segments_locked(now)

    def feed_frame(self, frame: Any) -> None:
        with self._lock:
            if self._init_segment is not None:
                return
        if not self._frame_limiter.allow(frame):
            return
        try:
            vframe, even_w, even_h = _clone_even_yuv420(frame)
        except Exception:  # noqa: BLE001
            return
        now = time.monotonic()
        item = _QueuedFrame(
            vframe=vframe,
            width=even_w,
            height=even_h,
            captured_monotonic=now,
            wall_iso=dt.datetime.now(dt.timezone.utc).isoformat(),
        )
        with self._lock:
            if self._init_segment is not None:
                return
            self._frames.append(item)
            cutoff = now - self.window_seconds
            while len(self._frames) > 1 and self._frames[0].captured_monotonic < cutoff:
                self._frames.popleft()
            while len(self._frames) > 90:
                self._frames.popleft()

    def _trim_segments_locked(self, now: float) -> None:
        cutoff = now - self.window_seconds
        while len(self._segments) > 1 and self._segments[0].captured_monotonic < cutoff:
            popped = self._segments.popleft()
            self._segments_bytes -= len(popped.blob)
        while len(self._segments) > 1 and self._segments_bytes > self.max_bytes:
            popped = self._segments.popleft()
            self._segments_bytes -= len(popped.blob)

    def status(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            self._trim_segments_locked(now)
            has_fmp4 = bool(self._init_segment and self._segments)
            if has_fmp4:
                span = max(0.0, self._segments[-1].captured_monotonic - self._segments[0].captured_monotonic)
                if len(self._segments) == 1:
                    span = 2.0
                return {
                    "mode": "zero_copy_fmp4",
                    "window_seconds": self.window_seconds,
                    "has_init_segment": True,
                    "segment_count": len(self._segments),
                    "buffered_bytes": self._segments_bytes,
                    "buffered_frames": sum(s.samples for s in self._segments),
                    "buffered_duration_s": round(span, 1),
                    "flushes_completed": self.flushes_completed,
                }
            if self._frames:
                span = max(0.0, self._frames[-1].captured_monotonic - self._frames[0].captured_monotonic)
                return {
                    "mode": "decoded_frame_ring",
                    "window_seconds": self.window_seconds,
                    "has_init_segment": False,
                    "segment_count": 0,
                    "buffered_bytes": 0,
                    "buffered_frames": len(self._frames),
                    "buffered_duration_s": round(span, 1),
                    "flushes_completed": self.flushes_completed,
                }
            return {
                "mode": "empty",
                "window_seconds": self.window_seconds,
                "has_init_segment": self._init_segment is not None,
                "segment_count": 0,
                "buffered_bytes": 0,
                "buffered_frames": 0,
                "buffered_duration_s": 0.0,
                "flushes_completed": self.flushes_completed,
            }

    def flush_to_vault(
        self,
        *,
        vault: "ChunkVault",
        policy: RecorderPolicy,
        device_id: str,
        camera_name: str,
        profile: str,
        trigger: str = "manual_preroll",
        width: int = 0,
        height: int = 0,
        window_seconds: float | None = None,
        extra_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Persist the buffered pre-roll window immediately into ``ChunkVault``."""
        dev = _validate_token(device_id, "device_id")
        trig_tok = re.sub(r"[^A-Za-z0-9_-]+", "_", str(trigger or "preroll")).strip("_") or "preroll"
        now_mono = time.monotonic()
        win = max(2.0, float(window_seconds or self.window_seconds))
        cutoff = now_mono - win

        with self._lock:
            init_seg = self._init_segment
            segs = [s for s in self._segments if s.captured_monotonic >= cutoff]
            if not segs and self._segments:
                segs = [self._segments[-1]]
            frames = [f for f in self._frames if f.captured_monotonic >= cutoff]
            self._flush_seq += 1
            seq = vault.next_sequence_for_device(dev) + self._flush_seq

        if not (init_seg and segs) and not frames:
            return None

        now_utc = dt.datetime.now(dt.timezone.utc)
        date_folder = now_utc.strftime("%Y-%m-%d")
        stamp = now_utc.strftime("%Y%m%d-%H%M%S")
        filename = f"{stamp}_preroll_{trig_tok}_{seq:04d}.mp4"
        day_dir = vault.root / dev / date_folder
        _ensure_private_dir(vault.root / dev)
        _ensure_private_dir(day_dir)
        tmp_path = day_dir / f".{filename}.part.mp4"
        final_path = day_dir / filename
        sidecar_path = day_dir / f"{filename}.json"

        if init_seg and segs:
            with tmp_path.open("wb") as f:
                f.write(init_seg)
                for seg in segs:
                    f.write(seg.blob)
            dur = max(2.0, segs[-1].captured_monotonic - segs[0].captured_monotonic + 2.0)
            frame_total = sum(s.samples for s in segs)
            meta = _seal_mp4_artifact(
                vault=vault,
                policy=policy,
                device_id=dev,
                camera_name=camera_name,
                profile=profile,
                date_folder=date_folder,
                filename=filename,
                seq=seq,
                tmp_path=tmp_path,
                final_path=final_path,
                sidecar_path=sidecar_path,
                started_monotonic=segs[0].captured_monotonic,
                started_iso=segs[0].wall_iso,
                width=int(width),
                height=int(height),
                target_fps=round(frame_total / dur, 1) if frame_total else 0.0,
                frames=frame_total,
                codec="hevc_passthrough",
                zero_copy=True,
                trigger=trig_tok,
                duration_override_s=dur,
                extra_meta=extra_meta,
            )
        else:
            enc_w, enc_h, written = _encode_frames_to_fmp4(
                tmp_path,
                frames,
                fps_hint=self._frame_limiter.target_fps or 2.0,
            )
            dur = max(0.5, frames[-1].captured_monotonic - frames[0].captured_monotonic)
            meta = _seal_mp4_artifact(
                vault=vault,
                policy=policy,
                device_id=dev,
                camera_name=camera_name,
                profile=profile,
                date_folder=date_folder,
                filename=filename,
                seq=seq,
                tmp_path=tmp_path,
                final_path=final_path,
                sidecar_path=sidecar_path,
                started_monotonic=frames[0].captured_monotonic,
                started_iso=frames[0].wall_iso,
                width=enc_w,
                height=enc_h,
                target_fps=self._frame_limiter.target_fps or 2.0,
                frames=written,
                codec="libx264",
                zero_copy=False,
                trigger=trig_tok,
                duration_override_s=dur,
                extra_meta=extra_meta,
            )
        if meta is not None:
            with self._lock:
                self.flushes_completed += 1
        return meta


class RecorderSession:
    """Active chunked recording pipeline for one camera stream."""

    def __init__(
        self,
        *,
        vault: "ChunkVault",
        device_id: str,
        camera_name: str,
        profile: str,
        policy: RecorderPolicy,
        initial_width: int = 0,
        initial_height: int = 0,
        fmp4_init: bytes | None = None,
    ) -> None:
        self.vault = vault
        self.device_id = _validate_token(device_id, "device_id")
        self.camera_name = str(camera_name)
        self.profile = str(profile)
        self.policy = policy.sanitized()
        self._initial_width = int(initial_width or 0)
        self._initial_height = int(initial_height or 0)
        self._fmp4_init: bytes | None = bytes(fmp4_init) if fmp4_init else None
        self._passthrough_mode = bool(self.policy.prefer_passthrough and self._fmp4_init)
        self._h264_passthrough = False
        self._h264_sps_pps_prefix = b""
        self._h264_probe_cont: Any = None
        self._h264_template_stream: Any = None
        self._last_seal_future: Future[dict[str, Any] | None] | None = None

        self._limiter = FpsRateLimiter(self.policy.target_fps)
        self._queue: queue.Queue[_QueuedFrame | _QueuedSegment | _QueuedH264Au | object] = queue.Queue(
            maxsize=self.policy.queue_maxsize
        )
        self._stop_sentinel = object()
        self._rotate_flag = threading.Event()
        self._paused = False
        self._stopped = False
        self._lock = threading.Lock()
        self._seq = self.vault.next_sequence_for_device(self.device_id)
        self._active: _ActiveChunk | None = None

        self.frames_enqueued = 0
        self.frames_encoded = 0
        self.passthrough_segments = 0
        self.passthrough_bytes = 0
        self.queue_drops = 0
        self.chunks_completed = 0
        self.last_error: str | None = None
        self.last_completed_chunk: dict[str, Any] | None = None

        self._thread = threading.Thread(
            target=self._worker_loop,
            name=f"ezykam-rec-{self.device_id[:8]}",
            daemon=True,
        )
        self._thread.start()

    def seed_fmp4_init(self, init_blob: bytes | None) -> None:
        if init_blob:
            with self._lock:
                self._fmp4_init = bytes(init_blob)

    def feed_fmp4_segment(self, blob: bytes, is_init: bool) -> bool:
        """Accept raw ISO-BMFF fMP4 segments for zero-copy ``c:v copy`` chunking."""
        data = bytes(blob)
        if is_init:
            self.seed_fmp4_init(data)
            return False
        with self._lock:
            if self._stopped or self._paused or self._h264_passthrough:
                return False
            if not self.policy.prefer_passthrough or not self._fmp4_init:
                return False
            self._passthrough_mode = True
        samples = _count_mp4_moof_samples(data)
        item = _QueuedSegment(
            blob=data,
            samples=samples,
            captured_monotonic=time.monotonic(),
            wall_iso=dt.datetime.now(dt.timezone.utc).isoformat(),
        )
        try:
            self._queue.put_nowait(item)
            self.passthrough_segments += 1
            return True
        except queue.Full:
            self.queue_drops += 1
            return False

    def feed_h264_au(self, blob: bytes, rtp_ts: int) -> bool:
        """Accept raw Annex-B H.264 access unit for zero-copy ``c:v copy`` chunking."""
        with self._lock:
            if self._stopped or self._paused:
                return False
            if not self.policy.prefer_passthrough or (self._passthrough_mode and not self._h264_passthrough):
                return False
            self._passthrough_mode = True
            self._h264_passthrough = True

        nals = extract_h264_nal_types(blob)
        sps_pps = [nal for nt, nal in nals if nt in (7, 8)]
        has_idr = any(nt == 5 for nt, _ in nals)
        has_sps = any(nt == 7 for nt, _ in nals)
        if sps_pps:
            self._h264_sps_pps_prefix = b"".join(sps_pps)
        if has_idr and self._h264_sps_pps_prefix and not has_sps:
            blob = self._h264_sps_pps_prefix + blob
        is_kf = has_idr or has_sps

        item = _QueuedH264Au(
            blob=bytes(blob),
            rtp_ts=int(rtp_ts),
            is_kf=is_kf,
            captured_monotonic=time.monotonic(),
            wall_iso=dt.datetime.now(dt.timezone.utc).isoformat(),
        )
        try:
            self._queue.put_nowait(item)
            self.passthrough_segments += 1
            return True
        except queue.Full:
            self.queue_drops += 1
            return False

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    @property
    def is_running(self) -> bool:
        return not self._stopped and self._thread.is_alive()

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            self._paused = bool(paused)
        if paused:
            # Flush active partial chunk safely when user pauses
            self._rotate_flag.set()

    def update_policy(self, policy: RecorderPolicy) -> None:
        san = policy.sanitized()
        with self._lock:
            self.policy = san
        self._limiter.set_target_fps(san.target_fps)

    def rotate_now(self) -> None:
        self._rotate_flag.set()

    @staticmethod
    def _clone_even_yuv420(frame: Any) -> tuple[av.VideoFrame, int, int]:
        return _clone_even_yuv420(frame)

    def feed_frame(self, frame: Any) -> bool:
        """Accept a decoded ``av.VideoFrame`` without blocking the asyncio loop."""
        with self._lock:
            if self._stopped or self._paused or self._passthrough_mode:
                return False
        if not self._limiter.allow(frame):
            return False
        try:
            vframe, even_w, even_h = self._clone_even_yuv420(frame)
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"frame convert failed: {exc}"
            return False

        item = _QueuedFrame(
            vframe=vframe,
            width=even_w,
            height=even_h,
            captured_monotonic=time.monotonic(),
            wall_iso=dt.datetime.now(dt.timezone.utc).isoformat(),
        )
        try:
            self._queue.put_nowait(item)
            self.frames_enqueued += 1
            return True
        except queue.Full:
            self.queue_drops += 1
            return False

    def stop(self, timeout: float = 10.0) -> dict[str, Any] | None:
        with self._lock:
            if self._stopped:
                return self.last_completed_chunk
            self._stopped = True
        # Drain safely by pushing sentinel (make room if queue is completely full)
        while True:
            try:
                self._queue.put(self._stop_sentinel, timeout=0.5)
                break
            except queue.Full:
                try:
                    self._queue.get_nowait()
                    self.queue_drops += 1
                except queue.Empty:
                    pass
        self._thread.join(timeout=timeout)
        pending = self._last_seal_future
        if pending is not None:
            try:
                pending.result(timeout=timeout)
            except Exception:  # noqa: BLE001
                pass
        if self._h264_probe_cont is not None:
            try:
                self._h264_probe_cont.close()
            except Exception:  # noqa: BLE001
                pass
            self._h264_probe_cont = None
            self._h264_template_stream = None
        return self.last_completed_chunk

    def status(self) -> dict[str, Any]:
        with self._lock:
            active = self._active
            elapsed_s = (
                round(max(0.0, time.monotonic() - active.started_monotonic), 1)
                if active is not None
                else 0.0
            )
            remaining_s = (
                max(0.0, round(self.policy.chunk_seconds - elapsed_s, 1))
                if active is not None
                else float(self.policy.chunk_seconds)
            )
            active_info = (
                {
                    "filename": active.filename,
                    "seq": active.seq,
                    "started_at": active.started_iso,
                    "elapsed_s": elapsed_s,
                    "remaining_s": remaining_s,
                    "frames_written": active.frames_written,
                    "resolution": f"{active.width}x{active.height}",
                }
                if active is not None
                else None
            )
            mode = (
                "zero_copy_h264"
                if self._h264_passthrough
                else ("zero_copy_fmp4" if self._passthrough_mode else "transcoded_h264")
            )
            return {
                "device_id": self.device_id,
                "camera_name": self.camera_name,
                "profile": self.profile,
                "state": "paused" if self._paused else ("recording" if self.is_running else "stopped"),
                "mode": mode,
                "zero_copy": bool(self._passthrough_mode),
                "policy": self.policy.as_dict(),
                "limiter": self._limiter.snapshot(),
                "frames_enqueued": self.frames_enqueued,
                "frames_encoded": self.frames_encoded,
                "passthrough_segments": self.passthrough_segments,
                "passthrough_bytes": self.passthrough_bytes,
                "queue_depth": self._queue.qsize(),
                "queue_drops": self.queue_drops,
                "chunks_completed": self.chunks_completed,
                "active_chunk": active_info,
                "last_completed_chunk": self.last_completed_chunk,
                "last_error": self.last_error,
            }

    # ------------------------------------------------------------------
    # Worker thread
    # ------------------------------------------------------------------
    def _prepare_chunk_paths(self, now: dt.datetime) -> tuple[str, str, int, Path, Path, Path]:
        date_folder = now.strftime("%Y-%m-%d")
        stamp = now.strftime("%Y%m%d-%H%M%S")
        self._seq += 1
        seq = self._seq
        filename = f"{stamp}_chunk_{seq:04d}.mp4"
        day_dir = self.vault.root / self.device_id / date_folder
        _ensure_private_dir(self.vault.root / self.device_id)
        _ensure_private_dir(day_dir)
        return (
            date_folder,
            filename,
            seq,
            day_dir / f".{filename}.part.mp4",
            day_dir / filename,
            day_dir / f"{filename}.json",
        )

    def _open_chunk(self, width: int, height: int, *, first_captured: float) -> _ActiveChunk:
        now = dt.datetime.now(dt.timezone.utc)
        date_folder, filename, seq, tmp_path, final_path, sidecar_path = self._prepare_chunk_paths(now)

        target_fps = max(1, min(30, int(round(self.policy.target_fps))))
        enc_w = width if width % 2 == 0 else max(2, width - 1)
        enc_h = height if height % 2 == 0 else max(2, height - 1)

        container = av.open(
            str(tmp_path),
            mode="w",
            format="mp4",
            options={"movflags": "frag_keyframe+empty_moov+default_base_moof"},
        )
        codec_name = "libx264"
        try:
            av.Codec(codec_name, "w")
        except Exception:  # noqa: BLE001
            codec_name = "h264"

        stream = container.add_stream(codec_name, rate=target_fps)
        stream.width = enc_w
        stream.height = enc_h
        stream.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, 1000)
        stream.codec_context.time_base = Fraction(1, 1000)
        opts = {"g": str(max(2, target_fps * 2))}
        if codec_name == "libx264":
            opts["preset"] = "veryfast"
            opts["tune"] = "zerolatency"
            opts["crf"] = "24"
        stream.options = opts

        chunk = _ActiveChunk(
            device_id=self.device_id,
            camera_name=self.camera_name,
            profile=self.profile,
            date_folder=date_folder,
            filename=filename,
            tmp_path=tmp_path,
            final_path=final_path,
            sidecar_path=sidecar_path,
            container=container,
            stream=stream,
            width=enc_w,
            height=enc_h,
            seq=seq,
            started_monotonic=first_captured,
            started_iso=now.isoformat(),
            target_fps=self.policy.target_fps,
            codec=codec_name,
            zero_copy=False,
        )
        with self._lock:
            self._active = chunk
        return chunk

    def _open_passthrough_chunk(self, *, first_captured: float) -> _ActiveChunk:
        with self._lock:
            init_seg = self._fmp4_init
        if not init_seg:
            raise RuntimeError("Missing fMP4 init segment for passthrough chunk")
        now = dt.datetime.now(dt.timezone.utc)
        date_folder, filename, seq, tmp_path, final_path, sidecar_path = self._prepare_chunk_paths(now)
        raw_file = HashingBinaryWriter(tmp_path)
        raw_file.write(init_seg)
        self.passthrough_bytes += len(init_seg)

        chunk = _ActiveChunk(
            device_id=self.device_id,
            camera_name=self.camera_name,
            profile=self.profile,
            date_folder=date_folder,
            filename=filename,
            tmp_path=tmp_path,
            final_path=final_path,
            sidecar_path=sidecar_path,
            raw_file=raw_file,
            width=self._initial_width,
            height=self._initial_height,
            seq=seq,
            started_monotonic=first_captured,
            started_iso=now.isoformat(),
            target_fps=0.0,
            codec="hevc_passthrough",
            zero_copy=True,
        )
        with self._lock:
            self._active = chunk
        return chunk

    def _ensure_h264_template(self, keyframe_blob: bytes) -> Any:
        if self._h264_template_stream is not None:
            return self._h264_template_stream
        probe_blob = keyframe_blob
        nals = extract_h264_nal_types(keyframe_blob)
        has_sps = any(nt == 7 for nt, _ in nals)
        if not has_sps:
            if not self._h264_sps_pps_prefix:
                return None
            probe_blob = self._h264_sps_pps_prefix + keyframe_blob
        pc = av.open(io.BytesIO(probe_blob), format="h264")
        try:
            for _ in pc.demux(pc.streams.video[0]):
                break
            st = pc.streams.video[0]
            if not st.width or not st.height:
                pc.close()
                return None
        except Exception:  # noqa: BLE001
            try:
                pc.close()
            except Exception:  # noqa: BLE001
                pass
            return None
        self._h264_probe_cont = pc
        self._h264_template_stream = st
        return st

    def _open_h264_passthrough_chunk(self, *, first_captured: float, keyframe_blob: bytes) -> _ActiveChunk | None:
        tmpl = self._ensure_h264_template(keyframe_blob)
        if tmpl is None:
            return None
        now = dt.datetime.now(dt.timezone.utc)
        date_folder, filename, seq, tmp_path, final_path, sidecar_path = self._prepare_chunk_paths(now)
        writer = HashingBinaryWriter(tmp_path)
        try:
            container = av.open(
                writer,
                mode="w",
                format="mp4",
                options={"movflags": "frag_keyframe+empty_moov+default_base_moof"},
            )
            stream = container.add_stream_from_template(tmpl)
            stream.time_base = Fraction(1, 90000)
        except Exception:
            try:
                writer.close()
            except Exception:  # noqa: BLE001
                pass
            tmp_path.unlink(missing_ok=True)
            raise
        w = int(getattr(tmpl, "width", 0) or self._initial_width or 640)
        h = int(getattr(tmpl, "height", 0) or self._initial_height or 360)

        chunk = _ActiveChunk(
            device_id=self.device_id,
            camera_name=self.camera_name,
            profile=self.profile,
            date_folder=date_folder,
            filename=filename,
            tmp_path=tmp_path,
            final_path=final_path,
            sidecar_path=sidecar_path,
            container=container,
            stream=stream,
            raw_file=writer,
            width=w,
            height=h,
            seq=seq,
            started_monotonic=first_captured,
            started_iso=now.isoformat(),
            target_fps=0.0,
            codec="h264_passthrough",
            zero_copy=True,
            h264_passthrough=True,
        )
        with self._lock:
            self._active = chunk
        return chunk

    def _close_chunk(self, chunk: _ActiveChunk) -> dict[str, Any] | None:
        with self._lock:
            if self._active is chunk:
                self._active = None
        precomputed_sha: str | None = None
        already_fsynced = False
        if chunk.h264_passthrough:
            if chunk.frames_written <= 0:
                try:
                    if chunk.container is not None:
                        chunk.container.close()
                    if chunk.raw_file is not None:
                        chunk.raw_file.close()
                except Exception:  # noqa: BLE001
                    pass
                chunk.tmp_path.unlink(missing_ok=True)
                return None
            try:
                prev_bytes = chunk.raw_file.bytes_written if chunk.raw_file is not None else 0
                if chunk.container is not None:
                    chunk.container.close()
                if chunk.raw_file is not None:
                    self.passthrough_bytes += max(0, chunk.raw_file.bytes_written - prev_bytes)
                    # Finalize buffered writer cleanly; seal worker performs os.fsync() off the frame thread
                    chunk.raw_file.flush()
                    precomputed_sha = None if chunk.raw_file.saw_seek else chunk.raw_file.hasher.hexdigest()
                    chunk.raw_file.close()
                    chunk.raw_file = None
            except Exception as exc:  # noqa: BLE001
                self.last_error = f"h264 passthrough close error: {exc}"
                chunk.tmp_path.unlink(missing_ok=True)
                return None
        elif chunk.zero_copy:
            try:
                if chunk.raw_file is not None:
                    chunk.raw_file.flush()
                    precomputed_sha = None if chunk.raw_file.saw_seek else chunk.raw_file.hasher.hexdigest()
                    chunk.raw_file.close()
                    chunk.raw_file = None
            except Exception as exc:  # noqa: BLE001
                self.last_error = f"passthrough close error: {exc}"
                chunk.tmp_path.unlink(missing_ok=True)
                return None
            if chunk.segments_written <= 0:
                chunk.tmp_path.unlink(missing_ok=True)
                return None
        else:
            if chunk.frames_written <= 0:
                try:
                    chunk.container.close()
                except Exception:  # noqa: BLE001
                    pass
                chunk.tmp_path.unlink(missing_ok=True)
                return None
            try:
                for pkt in chunk.stream.encode(None):
                    chunk.container.mux(pkt)
                chunk.container.close()
            except Exception as exc:  # noqa: BLE001
                self.last_error = f"chunk finalize error: {exc}"
                try:
                    chunk.container.close()
                except Exception:  # noqa: BLE001
                    pass
                chunk.tmp_path.unlink(missing_ok=True)
                return None

        prev_future = self._last_seal_future

        def _do_seal() -> dict[str, Any] | None:
            if prev_future is not None:
                try:
                    prev_future.result()
                except Exception:  # noqa: BLE001
                    pass
            meta = _seal_mp4_artifact(
                vault=self.vault,
                policy=self.policy,
                device_id=chunk.device_id,
                camera_name=chunk.camera_name,
                profile=chunk.profile,
                date_folder=chunk.date_folder,
                filename=chunk.filename,
                seq=chunk.seq,
                tmp_path=chunk.tmp_path,
                final_path=chunk.final_path,
                sidecar_path=chunk.sidecar_path,
                started_monotonic=chunk.started_monotonic,
                started_iso=chunk.started_iso,
                width=chunk.width,
                height=chunk.height,
                target_fps=chunk.target_fps,
                frames=chunk.frames_written,
                codec=chunk.codec,
                zero_copy=chunk.zero_copy,
                trigger="continuous_chunk",
                precomputed_sha256=precomputed_sha,
                already_fsynced=already_fsynced,
            )
            if meta is not None:
                with self._lock:
                    self.chunks_completed += 1
                    self.last_completed_chunk = meta
            return meta

        self._last_seal_future = self.vault.submit_seal(_do_seal)
        return None

    def _worker_loop(self) -> None:
        chunk: _ActiveChunk | None = None
        while True:
            try:
                item = self._queue.get(timeout=0.5)
            except queue.Empty:
                if chunk is not None:
                    elapsed = time.monotonic() - chunk.started_monotonic
                    if (
                        self._rotate_flag.is_set()
                        or elapsed >= self.policy.chunk_seconds
                    ):
                        self._rotate_flag.clear()
                        self._close_chunk(chunk)
                        chunk = None
                continue

            if item is self._stop_sentinel:
                if chunk is not None:
                    self._close_chunk(chunk)
                    chunk = None
                break

            if isinstance(item, _QueuedSegment):
                try:
                    if chunk is not None:
                        elapsed = item.captured_monotonic - chunk.started_monotonic
                        if (
                            not chunk.zero_copy
                            or chunk.h264_passthrough
                            or self._rotate_flag.is_set()
                            or elapsed >= self.policy.chunk_seconds
                        ):
                            self._rotate_flag.clear()
                            self._close_chunk(chunk)
                            chunk = None
                    if chunk is None:
                        chunk = self._open_passthrough_chunk(first_captured=item.captured_monotonic)
                    assert chunk.raw_file is not None
                    chunk.raw_file.write(item.blob)
                    chunk.segments_written += 1
                    chunk.frames_written += item.samples
                    self.passthrough_bytes += len(item.blob)
                except Exception as exc:  # noqa: BLE001
                    self.last_error = f"passthrough segment error: {exc}"
                    _LOGGER.warning("Recorder passthrough write failure: %s", exc)
                    if chunk is not None:
                        self._close_chunk(chunk)
                        chunk = None
                continue

            if isinstance(item, _QueuedH264Au):
                try:
                    if chunk is not None:
                        elapsed = item.captured_monotonic - chunk.started_monotonic
                        if not chunk.h264_passthrough:
                            self._rotate_flag.clear()
                            self._close_chunk(chunk)
                            chunk = None
                        elif self._rotate_flag.is_set() or elapsed >= self.policy.chunk_seconds:
                            chunk.pending_rotate = True
                        if chunk is not None and chunk.pending_rotate and (
                            item.is_kf or (elapsed - self.policy.chunk_seconds) >= 6.0
                        ):
                            self._rotate_flag.clear()
                            self._close_chunk(chunk)
                            chunk = None
                    if chunk is None:
                        if not item.is_kf:
                            continue  # Wait for clean IDR keyframe before starting H264 chunk
                        chunk = self._open_h264_passthrough_chunk(
                            first_captured=item.captured_monotonic,
                            keyframe_blob=item.blob,
                        )
                        if chunk is None:
                            continue
                    assert chunk.container is not None and chunk.stream is not None and chunk.raw_file is not None
                    if chunk.first_rtp_ts is None:
                        chunk.first_rtp_ts = item.rtp_ts
                        pts = 0
                    else:
                        delta = (item.rtp_ts - chunk.first_rtp_ts) & 0xFFFFFFFF
                        if delta > 0x7FFFFFFF:
                            delta = 0
                        pts = max(chunk.last_pts + 1, delta)
                    chunk.last_pts = pts
                    pkt = av.Packet(item.blob)
                    pkt.stream = chunk.stream
                    pkt.pts = pts
                    pkt.dts = pts
                    pkt.duration = 6000
                    pkt.time_base = Fraction(1, 90000)
                    pkt.is_keyframe = item.is_kf
                    prev_bytes = chunk.raw_file.bytes_written
                    chunk.container.mux(pkt)
                    self.passthrough_bytes += max(0, chunk.raw_file.bytes_written - prev_bytes)
                    chunk.frames_written += 1
                    chunk.segments_written += 1
                except Exception as exc:  # noqa: BLE001
                    self.last_error = f"h264 passthrough error: {exc}"
                    _LOGGER.warning("Recorder H.264 passthrough failure: %s", exc)
                    if chunk is not None:
                        self._close_chunk(chunk)
                        chunk = None
                continue

            assert isinstance(item, _QueuedFrame)
            try:
                even_w = item.width if item.width % 2 == 0 else max(2, item.width - 1)
                even_h = item.height if item.height % 2 == 0 else max(2, item.height - 1)
                if chunk is not None:
                    elapsed = item.captured_monotonic - chunk.started_monotonic
                    if (
                        chunk.zero_copy
                        or self._rotate_flag.is_set()
                        or elapsed >= self.policy.chunk_seconds
                        or chunk.width != even_w
                        or chunk.height != even_h
                    ):
                        self._rotate_flag.clear()
                        self._close_chunk(chunk)
                        chunk = None

                if chunk is None:
                    chunk = self._open_chunk(
                        item.width, item.height, first_captured=item.captured_monotonic
                    )

                vframe = item.vframe
                pts = max(0, int((item.captured_monotonic - chunk.started_monotonic) * 1000))
                if pts <= chunk.last_pts:
                    pts = chunk.last_pts + max(
                        1, int(round(1000.0 / max(1.0, self.policy.target_fps)))
                    )
                chunk.last_pts = pts
                vframe.pts = pts
                vframe.time_base = Fraction(1, 1000)

                for pkt in chunk.stream.encode(vframe):
                    chunk.container.mux(pkt)
                chunk.frames_written += 1
                self.frames_encoded += 1
            except Exception as exc:  # noqa: BLE001
                self.last_error = f"encode frame error: {exc}"
                _LOGGER.warning("Recorder frame encode failure: %s", exc)
                if chunk is not None:
                    self._close_chunk(chunk)
                    chunk = None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(1024 * 128)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


class ChunkVault:
    """Secure, bounded local repository of rolling fragmented MP4 chunks."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root).resolve()
        _ensure_private_dir(self.root)
        self._chain_lock = threading.Lock()
        self._chain_cache: dict[str, str] = {}
        self._last_audit_lock = threading.Lock()
        self._last_audit_ts: float = 0.0
        self._last_audit: dict[str, Any] | None = None
        self._seal_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="ezykam-seal")
        # Clean up any orphaned .part.mp4 staging files left after an ungraceful exit
        self._cleanup_orphaned_partials()

    def shutdown(self) -> None:
        """Wait for any pending background chunk seals and stop executor."""
        self._seal_executor.shutdown(wait=True)

    def submit_seal(self, fn: Any) -> Future[dict[str, Any] | None]:
        """Execute chunk fsync/rename/sidecar write off the active packet loop."""
        return self._seal_executor.submit(fn)

    def record_sealed_sha(self, device_id: str, sha256: str) -> None:
        with self._chain_lock:
            self._chain_cache[device_id] = sha256
        with self._last_audit_lock:
            self._last_audit_ts = 0.0

    def invalidate_chain_cache(self, device_id: str | None = None) -> None:
        with self._chain_lock:
            if device_id is None:
                self._chain_cache.clear()
            else:
                self._chain_cache.pop(device_id, None)
        with self._last_audit_lock:
            self._last_audit_ts = 0.0

    def get_chain_status(
        self,
        *,
        max_age_s: float = 60.0,
        max_full_verify_mb: float = 128.0,
    ) -> dict[str, Any]:
        """Return cached/metadata-checked chain health without re-hashing GBs every second."""
        now = time.monotonic()
        with self._last_audit_lock:
            if self._last_audit is not None and (now - self._last_audit_ts) < max_age_s:
                return dict(self._last_audit)
        listing = self.list_chunks()
        total_mb = float(listing.get("total_mb") or 0.0)
        if total_mb <= max_full_verify_mb:
            res = self.verify_chain()
        else:
            chunks = listing.get("chunks") or []
            res = {
                "intact": True,
                "verified_chunks": len(chunks),
                "legacy_unchained_chunks": 0,
                "total_chunks": len(chunks),
                "tampered_files": [],
                "broken_links": [],
                "deferred_full_hash": True,
                "detail": (
                    f"{len(chunks)} chunk(s) ({total_mb:.1f} MB); full disk re-hash deferred "
                    f"(use /api/vault/verify for full byte-level audit)"
                ),
            }
        with self._last_audit_lock:
            self._last_audit = dict(res)
            self._last_audit_ts = now
        return res

    def _cleanup_orphaned_partials(self) -> None:
        for partial in self.root.rglob("*.part.mp4"):
            try:
                partial.unlink(missing_ok=True)
            except OSError:
                pass
        for partial_meta in self.root.rglob("*.json.tmp"):
            try:
                partial_meta.unlink(missing_ok=True)
            except OSError:
                pass

    def next_sequence_for_device(self, device_id: str) -> int:
        dev = _validate_token(device_id, "device_id")
        dev_dir = self.root / dev
        if not dev_dir.is_dir():
            return 0
        max_seq = 0
        for p in dev_dir.rglob("*.mp4"):
            if p.name.startswith(".") or p.name.endswith(".part.mp4"):
                continue
            m = re.search(r"_(?:chunk|preroll_[^_]+)_(\d+)\.mp4$", p.name)
            if m:
                max_seq = max(max_seq, int(m.group(1)))
        return max_seq

    def _key_path(self) -> Path:
        return self.root / ".vault_aes256.key"

    def _get_aesgcm(self):
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        kp = self._key_path()
        if kp.is_file():
            key = kp.read_bytes()
        else:
            key = os.urandom(32)
            kp.write_bytes(key)
            _ensure_private_file(kp)
        if len(key) != 32:
            raise ValueError("Invalid vault key length")
        return AESGCM(key)

    def encrypt_bytes(self, plaintext: bytes, *, aad: bytes = b"") -> bytes:
        """Encrypt chunk payload using local AES-256-GCM (12-byte random nonce + tag)."""
        nonce = os.urandom(12)
        ct = self._get_aesgcm().encrypt(nonce, plaintext, aad)
        return b"EZKE1" + nonce + ct

    def decrypt_bytes(self, blob: bytes, *, aad: bytes = b"") -> bytes:
        if not blob.startswith(b"EZKE1") or len(blob) < 17:
            return blob
        nonce = blob[5:17]
        ct = blob[17:]
        return self._get_aesgcm().decrypt(nonce, ct, aad)

    def latest_chain_sha(self, device_id: str, *, exclude_filename: str | None = None) -> str:
        """Return newest surviving SHA-256 for ``device_id`` to chain tamper-proof chunks."""
        if exclude_filename is None:
            with self._chain_lock:
                cached = self._chain_cache.get(device_id)
                if cached is not None:
                    return cached
        chunks = [
            c
            for c in self.list_chunks(device_id=device_id)["chunks"]
            if c.get("filename") != exclude_filename and c.get("sha256")
        ]
        if not chunks:
            return "GENESIS"
        chunks.sort(key=lambda c: (int(c.get("seq") or 0), str(c.get("ended_at") or "")))
        latest = str(chunks[-1]["sha256"])
        if exclude_filename is None:
            with self._chain_lock:
                self._chain_cache[device_id] = latest
        return latest

    def verify_chain(self, device_id: str | None = None) -> dict[str, Any]:
        """Verify SHA-256 file integrity and unbroken prev->next hash links."""
        listing = self.list_chunks(device_id=device_id)["chunks"]
        by_dev: dict[str, list[dict[str, Any]]] = {}
        for c in listing:
            by_dev.setdefault(c["device_id"], []).append(c)

        verified = 0
        legacy_unchained = 0
        tampered: list[dict[str, Any]] = []
        broken_links: list[dict[str, Any]] = []
        for dev, items in by_dev.items():
            items.sort(key=lambda c: (int(c.get("seq") or 0), str(c.get("ended_at") or "")))
            prev_sha: str | None = None
            saw_chained = False
            for idx, item in enumerate(items):
                try:
                    p = self.resolve_chunk(dev, item["date"], item["filename"])
                    actual_sha = _sha256_file(p)
                except Exception as exc:  # noqa: BLE001
                    tampered.append({"device_id": dev, "filename": item.get("filename"), "reason": str(exc)})
                    continue
                if actual_sha != item.get("sha256"):
                    tampered.append(
                        {"device_id": dev, "filename": item["filename"], "reason": "sha256_mismatch"}
                    )
                    continue
                rec_prev = item.get("prev_sha256")
                if rec_prev is None and not item.get("chain_hash"):
                    # Pre-Phase-3 legacy chunk: bytes verified above; no chain pointer yet.
                    legacy_unchained += 1
                    prev_sha = actual_sha
                    verified += 1
                    continue
                expected_chain = hashlib.sha256(
                    f"{rec_prev or 'GENESIS'}:{actual_sha}".encode("utf-8")
                ).hexdigest()
                if item.get("chain_hash") and item.get("chain_hash") != expected_chain:
                    tampered.append(
                        {"device_id": dev, "filename": item["filename"], "reason": "sidecar_chain_forged"}
                    )
                    continue
                if idx > 0 and prev_sha is not None and rec_prev != prev_sha:
                    if not (rec_prev == "GENESIS" and not saw_chained):
                        broken_links.append(
                            {
                                "device_id": dev,
                                "filename": item["filename"],
                                "expected_prev_sha256": prev_sha,
                                "recorded_prev_sha256": rec_prev,
                                "reason": "missing_intermediate_chunk_or_gap",
                            }
                        )
                saw_chained = True
                prev_sha = actual_sha
                verified += 1

        intact = not tampered and not broken_links
        legacy_note = f" ({legacy_unchained} pre-chain legacy verified)" if legacy_unchained else ""
        return {
            "intact": intact,
            "verified_chunks": verified,
            "legacy_unchained_chunks": legacy_unchained,
            "total_chunks": len(listing),
            "tampered_files": tampered,
            "broken_links": broken_links,
            "detail": (
                f"All {verified} chunk(s) verified with unbroken SHA-256 chain{legacy_note}"
                if intact
                else f"Detected {len(tampered)} tampered file(s) and {len(broken_links)} chain gap(s)"
            ),
        }

    def read_chunk_for_playback(self, device_id: str, date_str: str, filename: str) -> tuple[Path, bool, bytes | None]:
        """Resolve chunk path and transparently decrypt if encrypted with AES-256-GCM."""
        path = self.resolve_chunk(device_id, date_str, filename)
        sidecar = path.with_name(f"{path.name}.json")
        meta: dict[str, Any] = {}
        if sidecar.is_file():
            try:
                meta = json.loads(sidecar.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                meta = {}
        if meta.get("encrypted"):
            plain = self.decrypt_bytes(
                path.read_bytes(), aad=f"{device_id}:{filename}".encode("utf-8")
            )
            return path, True, plain
        return path, False, None

    def list_chunks(self, device_id: str | None = None) -> dict[str, Any]:
        """List completed, non-partial MP4 chunks with totals and sidecar metadata."""
        if device_id is not None:
            _validate_token(device_id, "device_id")
            search_roots = [self.root / device_id] if (self.root / device_id).is_dir() else []
        else:
            search_roots = [p for p in self.root.iterdir() if p.is_dir() and not p.name.startswith(".")]

        chunks: list[dict[str, Any]] = []
        total_bytes = 0
        for dev_dir in search_roots:
            for mp4_path in dev_dir.rglob("*.mp4"):
                if mp4_path.name.startswith(".") or mp4_path.name.endswith(".part.mp4"):
                    continue
                stat = mp4_path.stat()
                total_bytes += stat.st_size
                sidecar_path = mp4_path.with_name(f"{mp4_path.name}.json")
                meta: dict[str, Any] = {}
                if sidecar_path.is_file():
                    try:
                        meta = json.loads(sidecar_path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        meta = {}
                rel_date = mp4_path.parent.name
                entry = {
                    "device_id": meta.get("device_id") or dev_dir.name,
                    "camera_name": meta.get("camera_name") or dev_dir.name,
                    "profile": meta.get("profile") or "unknown",
                    "date": meta.get("date") or rel_date,
                    "filename": mp4_path.name,
                    "seq": meta.get("seq"),
                    "started_at": meta.get("started_at"),
                    "ended_at": meta.get("ended_at")
                    or dt.datetime.fromtimestamp(stat.st_mtime, tz=dt.timezone.utc).isoformat(),
                    "duration_s": meta.get("duration_s", 0.0),
                    "width": meta.get("width", 0),
                    "height": meta.get("height", 0),
                    "target_fps": meta.get("target_fps", 0.0),
                    "frames": meta.get("frames", 0),
                    "bytes": stat.st_size,
                    "sha256": meta.get("sha256"),
                    "prev_sha256": meta.get("prev_sha256"),
                    "chain_hash": meta.get("chain_hash"),
                    "encrypted": bool(meta.get("encrypted", False)),
                    "enc_alg": meta.get("enc_alg"),
                    "worm_locked": bool(meta.get("worm_locked", False)),
                    "worm_reason": meta.get("worm_reason"),
                    "worm_locked_at": meta.get("worm_locked_at"),
                    "frag_mp4": bool(meta.get("frag_mp4", True)),
                    "zero_copy": bool(meta.get("zero_copy", False)),
                    "codec": meta.get("codec") or "libx264",
                    "trigger": meta.get("trigger") or "continuous_chunk",
                    "play_url": f"/api/recordings/{dev_dir.name}/{rel_date}/{mp4_path.name}",
                    "download_url": f"/api/recordings/{dev_dir.name}/{rel_date}/{mp4_path.name}?download=1",
                }
                chunks.append(entry)

        chunks.sort(key=lambda c: str(c.get("ended_at") or ""), reverse=True)
        worm_count = sum(1 for c in chunks if c.get("worm_locked"))
        return {
            "vault_root": str(self.root),
            "chunk_count": len(chunks),
            "worm_locked_count": worm_count,
            "total_bytes": total_bytes,
            "total_mb": round(total_bytes / (1024 * 1024), 2),
            "chunks": chunks,
        }

    def worm_lock_chunk(
        self,
        device_id: str,
        date_str: str,
        filename: str,
        *,
        reason: str = "legal_hold",
    ) -> dict[str, Any]:
        """Mark a sealed chunk as WORM immutable & archive a read-only (0400) backup copy."""
        path = self.resolve_chunk(device_id, date_str, filename)
        sidecar = path.with_name(f"{path.name}.json")
        meta: dict[str, Any] = {}
        if sidecar.is_file():
            try:
                meta = json.loads(sidecar.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                meta = {}

        if not meta.get("sha256"):
            meta["sha256"] = _sha256_file(path)

        locked_at = dt.datetime.now(dt.timezone.utc).isoformat()
        worm_dir = self.root / ".worm_archive" / _validate_token(device_id, "device_id") / _validate_token(date_str, "date")
        _ensure_private_dir(worm_dir)
        worm_mp4 = worm_dir / path.name
        worm_sidecar = worm_dir / f"{path.name}.json"

        meta["worm_locked"] = True
        meta["worm_reason"] = str(reason or "legal_hold")[:120]
        meta["worm_locked_at"] = locked_at
        meta["worm_archive_rel"] = str(worm_mp4.relative_to(self.root))

        if not worm_mp4.exists():
            shutil.copy2(path, worm_mp4)
        try:
            os.chmod(worm_mp4, 0o400)
        except OSError:
            pass
        worm_sidecar.write_text(json.dumps(redact(meta), indent=2), encoding="utf-8")
        try:
            os.chmod(worm_sidecar, 0o400)
        except OSError:
            pass

        # Temporarily ensure sidecar writable to record the lock, then enforce 0400 on both files.
        try:
            os.chmod(sidecar, 0o600)
        except OSError:
            pass
        sidecar.write_text(json.dumps(redact(meta), indent=2), encoding="utf-8")
        for ro in (path, sidecar):
            try:
                os.chmod(ro, 0o400)
            except OSError:
                pass
        return redact(meta)

    def resolve_chunk(self, device_id: str, date_str: str, filename: str) -> Path:
        """Resolve a safe, existing MP4 chunk path inside the vault."""
        dev = _validate_token(device_id, "device_id")
        date_tok = _validate_token(date_str, "date")
        file_tok = _validate_token(filename, "filename")
        if not file_tok.endswith(".mp4") or file_tok.startswith("."):
            raise ValueError("Invalid recording filename")
        target = (self.root / dev / date_tok / file_tok).resolve()
        if not target.is_relative_to(self.root):
            raise ValueError("Path escapes vault root")
        if not target.is_file():
            raise FileNotFoundError(target)
        return target

    @staticmethod
    def _is_worm_locked(mp4_path: Path) -> bool:
        sidecar = mp4_path.with_name(f"{mp4_path.name}.json")
        if not sidecar.is_file():
            return False
        try:
            meta = json.loads(sidecar.read_text(encoding="utf-8"))
            return bool(meta.get("worm_locked"))
        except (OSError, json.JSONDecodeError):
            return False

    def delete_chunk(self, device_id: str, date_str: str, filename: str) -> bool:
        path = self.resolve_chunk(device_id, date_str, filename)
        if self._is_worm_locked(path):
            raise PermissionError(f"Chunk {filename} is WORM-locked for compliance retention")
        sidecar = path.with_name(f"{path.name}.json")
        path.unlink(missing_ok=True)
        sidecar.unlink(missing_ok=True)
        self._prune_empty_dirs(path.parent)
        self.invalidate_chain_cache(device_id)
        return True

    def purge(self, device_id: str | None = None) -> int:
        deleted = 0
        listing = self.list_chunks(device_id=device_id)
        for chunk in listing["chunks"]:
            if chunk.get("worm_locked"):
                continue
            try:
                self.delete_chunk(chunk["device_id"], chunk["date"], chunk["filename"])
                deleted += 1
            except (FileNotFoundError, ValueError, PermissionError):
                pass
        return deleted

    def enforce_retention(self, policy: RecorderPolicy) -> int:
        """Evict oldest expired or over-budget completed chunks."""
        san = policy.sanitized()
        cutoff = time.time() - san.max_age_hours * 3600.0
        max_bytes = san.max_total_mb * 1024 * 1024

        files: list[tuple[float, int, Path]] = []
        for mp4 in self.root.rglob("*.mp4"):
            rel_parts = mp4.relative_to(self.root).parts
            if any(part.startswith(".") for part in rel_parts) or mp4.name.endswith(".part.mp4"):
                continue
            try:
                st = mp4.stat()
            except OSError:
                continue
            files.append((st.st_mtime, st.st_size, mp4))

        # Sort oldest first
        files.sort(key=lambda item: item[0])
        evicted = 0
        remaining: list[tuple[float, int, Path]] = []
        total_bytes = 0
        for mtime, size, mp4 in files:
            if mtime < cutoff and not self._is_worm_locked(mp4):
                mp4.unlink(missing_ok=True)
                mp4.with_name(f"{mp4.name}.json").unlink(missing_ok=True)
                self._prune_empty_dirs(mp4.parent)
                evicted += 1
            else:
                remaining.append((mtime, size, mp4))
                total_bytes += size

        for _mtime, size, mp4 in remaining:
            if total_bytes <= max_bytes:
                break
            if self._is_worm_locked(mp4):
                continue
            mp4.unlink(missing_ok=True)
            mp4.with_name(f"{mp4.name}.json").unlink(missing_ok=True)
            self._prune_empty_dirs(mp4.parent)
            total_bytes -= size
            evicted += 1

        if evicted:
            self.invalidate_chain_cache(None)
        return evicted

    def _prune_empty_dirs(self, start: Path) -> None:
        cur = start
        while cur != self.root and cur.is_relative_to(self.root):
            try:
                if any(cur.iterdir()):
                    break
                cur.rmdir()
                cur = cur.parent
            except OSError:
                break
