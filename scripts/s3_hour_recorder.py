#!/usr/bin/env python3
"""Concurrent 1-hour multi-camera recorder -> 15-min stitched MP4 -> tar.gz -> S3.

For every online camera on the Ezykam account:
1. Creates local folder ``camera/<camera_slug>/clips/`` (and S3 prefix ``camera/<camera_slug>/``).
2. Records back-to-back ~1-minute zero-copy H.264/HEVC MP4 clips with automatic
   stall detection & reconnect (handles the ~60s camera/cloud idle cutoff!).
3. Every ``--clips-per-stitch`` clips (default 15 = 15 minutes), stitches them
   losslessly using PyAV packet copy (no re-encoding!) into a single 15-min MP4:
       ``camera/<camera_slug>/<camera_slug>_<window_utc>_15m.mp4``
4. Packages the stitched MP4 + manifest JSON (packet counts, SHA-256, frame count,
   timestamps) into a ``.tar.gz`` archive and uploads it to S3 under:
       ``s3://<bucket>/camera/<camera_slug>/<camera_slug>_<window_utc>_15m.tar.gz``
5. Verifies the uploaded S3 object with ``head_object``.

Reads AWS credentials in-memory from ``/home/solipsist/fresco_erp/.env`` (never
prints or writes secret values).

Usage:
    # Quick S3 connectivity check:
    .venv/bin/python scripts/s3_hour_recorder.py --check-s3

    # Full 1-hour run (all online cameras, 1-min clips stitched into 15-min tar.gz on S3):
    .venv/bin/python -u scripts/s3_hour_recorder.py --duration-minutes 60 --clip-seconds 60 --clips-per-stitch 15
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timedelta, timezone
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import sys
import tarfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import av  # noqa: E402
import boto3  # noqa: E402
from botocore.exceptions import BotoCoreError, ClientError  # noqa: E402

from custom_components.ezykam.core import EzykamClient, discover  # noqa: E402
from custom_components.ezykam.core.compat import use_compatible_event_loop  # noqa: E402
from custom_components.ezykam.core.models import AuthSession, Camera  # noqa: E402
from custom_components.ezykam.core.mqtt import EzykamMqttClient, user_topic  # noqa: E402
from custom_components.ezykam.core.webrtc import PROFILE_SUB, SessionRouter, WebRtcSession  # noqa: E402
from tools.probe_studio.recorder import ChunkVault, RecorderPolicy, RecorderSession  # noqa: E402

DEFAULT_FRESCO_ENV = Path("/home/solipsist/fresco_erp/.env")
IST = timezone(timedelta(hours=5, minutes=30))


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _iso_pair(when: datetime) -> tuple[str, str]:
    utc_dt = when.astimezone(timezone.utc)
    return utc_dt.isoformat(), utc_dt.astimezone(IST).isoformat()


def _parse_iso(ts: str) -> datetime:
    raw = str(ts).strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    dt_obj = datetime.fromisoformat(raw)
    if dt_obj.tzinfo is None:
        dt_obj = dt_obj.replace(tzinfo=timezone.utc)
    return dt_obj.astimezone(timezone.utc)


def map_wall_time_to_video_offset(
    timeline: list[dict[str, Any]],
    target_iso: str,
) -> dict[str, Any] | None:
    """Map a real wall-clock timestamp (UTC or IST ISO-8601) to stitched video offset.

    Returns ``{"offset_s", "clip_index", "clip_file", "exact": True}`` when the
    timestamp falls inside an included clip, or ``{"exact": False, "skipped": True,
    "nearest_clip_index", ...}`` when it falls inside a skipped clip or gap.
    """
    target_utc = _parse_iso(target_iso)
    for entry in timeline:
        ws = entry.get("wall_start_utc")
        we = entry.get("wall_end_utc")
        if not ws or not we:
            continue
        start_dt = _parse_iso(ws)
        end_dt = _parse_iso(we)
        if start_dt <= target_utc <= end_dt:
            if not entry.get("included"):
                return {
                    "exact": False,
                    "skipped": True,
                    "reason": entry.get("skip_reason") or "clip_skipped",
                    "clip_index": entry["index"],
                    "clip_file": entry["clip_file"],
                    "offset_s": None,
                }
            wall_span = max(0.001, (end_dt - start_dt).total_seconds())
            frac = max(0.0, min(1.0, (target_utc - start_dt).total_seconds() / wall_span))
            offset_s = round(
                float(entry["stitched_start_s"]) + frac * float(entry["duration_s"]), 3
            )
            return {
                "exact": True,
                "skipped": False,
                "clip_index": entry["index"],
                "clip_file": entry["clip_file"],
                "offset_s": offset_s,
            }
    return None


def _slug(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", str(text or "").strip().lower()).strip("_")
    return cleaned or "camera"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_s3_config(env_path: Path) -> dict[str, str]:
    """Read S3 settings from a dotenv file without printing secrets."""
    values: dict[str, str] = {}
    if not env_path.is_file():
        raise FileNotFoundError(f"S3 env file not found: {env_path}")
    for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        raw = line.strip()
        if not raw or raw.startswith("#") or "=" not in raw:
            continue
        k, v = raw.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k in ("AWS_REGION", "AWS_S3_BUCKET", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
            values[k] = v
    missing = [k for k in ("AWS_REGION", "AWS_S3_BUCKET", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY") if not values.get(k)]
    if missing:
        raise RuntimeError(f"Missing required S3 keys in {env_path}: {', '.join(missing)}")
    return values


def make_s3_client(cfg: dict[str, str]) -> Any:
    return boto3.client(
        "s3",
        region_name=cfg["AWS_REGION"],
        aws_access_key_id=cfg["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=cfg["AWS_SECRET_ACCESS_KEY"],
    )


def verify_s3_access(s3: Any, bucket: str, prefix: str = "camera/") -> dict[str, Any]:
    """Verify bucket access and write/read/delete a tiny probe object."""
    probe_key = f"{prefix}.probe_{int(time.time())}.txt"
    payload = b"ezykam-s3-probe-ok\n"
    s3.put_object(Bucket=bucket, Key=probe_key, Body=payload, ContentType="text/plain")
    head = s3.head_object(Bucket=bucket, Key=probe_key)
    s3.delete_object(Bucket=bucket, Key=probe_key)
    return {"bucket": bucket, "probe_key": probe_key, "size": int(head.get("ContentLength", 0)), "ok": True}


def stitch_mp4_clips_lossless(
    clip_paths: list[Path],
    out_path: Path,
    *,
    clip_records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Concatenate MP4 clips losslessly with PyAV packet copy (monotonic PTS/DTS).

    Returns stitch metadata including an exact per-clip ``timeline`` mapping
    each input clip's UTC/IST wall-clock window to its ``stitched_start_s`` and
    ``stitched_end_s`` position inside ``out_path`` (or ``skip_reason`` if omitted).
    """
    if not clip_paths:
        raise RuntimeError("No input MP4 clips to stitch")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".mp4.tmp")
    total_packets = 0
    clips_used = 0
    out_cont = None
    out_stream = None
    tb_out = Fraction(1, 90000)
    dts_cursor = 0
    pts_cursor = 0
    timeline: list[dict[str, Any]] = []
    skipped_clips: list[dict[str, Any]] = []
    prev_wall_end_dt: datetime | None = None

    try:
        for idx, clip_path in enumerate(clip_paths, start=1):
            rec = (
                clip_records[idx - 1]
                if clip_records is not None and (idx - 1) < len(clip_records)
                else {}
            )
            wall_start_utc = rec.get("media_start_utc") or rec.get("clip_start_utc")
            wall_end_utc = rec.get("media_end_utc") or rec.get("clip_end_utc")
            wall_start_ist = rec.get("media_start_ist") or rec.get("clip_start_ist")
            wall_end_ist = rec.get("media_end_ist") or rec.get("clip_end_ist")
            if wall_start_utc and not wall_start_ist:
                _, wall_start_ist = _iso_pair(_parse_iso(wall_start_utc))
            if wall_end_utc and not wall_end_ist:
                _, wall_end_ist = _iso_pair(_parse_iso(wall_end_utc))

            gap_before_s: float | None = None
            if prev_wall_end_dt is not None and wall_start_utc:
                gap_before_s = round(
                    max(0.0, (_parse_iso(wall_start_utc) - prev_wall_end_dt).total_seconds()),
                    3,
                )
            if wall_end_utc:
                prev_wall_end_dt = _parse_iso(wall_end_utc)

            base_entry: dict[str, Any] = {
                "index": idx,
                "clip_file": clip_path.name,
                "wall_start_utc": wall_start_utc,
                "wall_start_ist": wall_start_ist,
                "wall_end_utc": wall_end_utc,
                "wall_end_ist": wall_end_ist,
                "gap_before_s": gap_before_s,
            }

            if not clip_path.is_file() or clip_path.stat().st_size == 0:
                entry = {
                    **base_entry,
                    "included": False,
                    "skip_reason": "missing_or_empty_file",
                    "stitched_start_s": None,
                    "stitched_end_s": None,
                    "duration_s": 0.0,
                    "packets_muxed": 0,
                }
                timeline.append(entry)
                skipped_clips.append(
                    {
                        "index": idx,
                        "clip_file": clip_path.name,
                        "reason": entry["skip_reason"],
                        "wall_start_utc": wall_start_utc,
                        "wall_start_ist": wall_start_ist,
                    }
                )
                continue

            try:
                in_cont = av.open(str(clip_path))
            except Exception as exc:  # noqa: BLE001
                reason = f"unreadable: {exc}"
                print(f"  [stitch] skipping unreadable clip {clip_path.name}: {exc}", flush=True)
                entry = {
                    **base_entry,
                    "included": False,
                    "skip_reason": reason,
                    "stitched_start_s": None,
                    "stitched_end_s": None,
                    "duration_s": 0.0,
                    "packets_muxed": 0,
                }
                timeline.append(entry)
                skipped_clips.append(
                    {
                        "index": idx,
                        "clip_file": clip_path.name,
                        "reason": reason,
                        "wall_start_utc": wall_start_utc,
                        "wall_start_ist": wall_start_ist,
                    }
                )
                continue

            try:
                if not in_cont.streams.video:
                    entry = {
                        **base_entry,
                        "included": False,
                        "skip_reason": "no_video_stream",
                        "stitched_start_s": None,
                        "stitched_end_s": None,
                        "duration_s": 0.0,
                        "packets_muxed": 0,
                    }
                    timeline.append(entry)
                    skipped_clips.append(
                        {
                            "index": idx,
                            "clip_file": clip_path.name,
                            "reason": "no_video_stream",
                            "wall_start_utc": wall_start_utc,
                            "wall_start_ist": wall_start_ist,
                        }
                    )
                    continue

                in_stream = in_cont.streams.video[0]
                if out_cont is None:
                    out_cont = av.open(
                        str(tmp_path),
                        mode="w",
                        format="mp4",
                        options={"movflags": "frag_keyframe+empty_moov+default_base_moof"},
                    )
                    out_stream = out_cont.add_stream_from_template(in_stream)
                    out_stream.time_base = tb_out

                in_tb = in_stream.time_base or Fraction(1, 90000)
                clip_start_cursor = dts_cursor
                first_dts_in: int | None = None
                first_pts_in: int | None = None
                clip_max_dts = 0
                clip_max_pts = 0
                clip_pkts = 0
                last_dur = int(round(90000 / 20))  # ~50 ms fallback

                for pkt in in_cont.demux(in_stream):
                    if pkt.size == 0:
                        continue
                    src_dts = pkt.dts if pkt.dts is not None else pkt.pts
                    src_pts = pkt.pts if pkt.pts is not None else src_dts
                    if src_dts is None:
                        continue
                    dts_90k = int(round(float(src_dts * in_tb) * 90000))
                    pts_90k = int(round(float(src_pts * in_tb) * 90000))
                    dur_90k = int(round(float(pkt.duration * in_tb) * 90000)) if pkt.duration else last_dur
                    if dur_90k <= 0:
                        dur_90k = last_dur
                    else:
                        last_dur = dur_90k

                    if first_dts_in is None:
                        first_dts_in = dts_90k
                        first_pts_in = pts_90k

                    rel_dts = max(0, dts_90k - first_dts_in)
                    rel_pts = max(0, pts_90k - (first_pts_in or first_dts_in))
                    new_dts = dts_cursor + rel_dts
                    new_pts = pts_cursor + rel_pts
                    if new_pts < new_dts:
                        new_pts = new_dts

                    pkt.stream = out_stream
                    pkt.dts = new_dts
                    pkt.pts = new_pts
                    pkt.duration = dur_90k
                    pkt.time_base = tb_out
                    out_cont.mux(pkt)
                    clip_pkts += 1
                    total_packets += 1
                    clip_max_dts = max(clip_max_dts, rel_dts + dur_90k)
                    clip_max_pts = max(clip_max_pts, rel_pts + dur_90k)

                if clip_pkts > 0:
                    clips_used += 1
                    advance = max(clip_max_dts, clip_max_pts, last_dur)
                    dts_cursor += advance
                    pts_cursor += advance
                    stitched_start_s = round(clip_start_cursor / 90000.0, 3)
                    stitched_end_s = round(dts_cursor / 90000.0, 3)
                    timeline.append(
                        {
                            **base_entry,
                            "included": True,
                            "skip_reason": None,
                            "stitched_start_s": stitched_start_s,
                            "stitched_end_s": stitched_end_s,
                            "duration_s": round(advance / 90000.0, 3),
                            "packets_muxed": clip_pkts,
                        }
                    )
                else:
                    entry = {
                        **base_entry,
                        "included": False,
                        "skip_reason": "no_video_packets",
                        "stitched_start_s": None,
                        "stitched_end_s": None,
                        "duration_s": 0.0,
                        "packets_muxed": 0,
                    }
                    timeline.append(entry)
                    skipped_clips.append(
                        {
                            "index": idx,
                            "clip_file": clip_path.name,
                            "reason": "no_video_packets",
                            "wall_start_utc": wall_start_utc,
                            "wall_start_ist": wall_start_ist,
                        }
                    )
            finally:
                in_cont.close()

        if out_cont is None or total_packets == 0:
            raise RuntimeError("No video packets could be muxed from input clips")
    finally:
        if out_cont is not None:
            out_cont.close()

    tmp_path.replace(out_path)
    duration_s = round(dts_cursor / 90000.0, 2)
    return {
        "out_path": str(out_path),
        "clips_used": clips_used,
        "clips_input": len(clip_paths),
        "skipped_count": len(skipped_clips),
        "skipped_clips": skipped_clips,
        "timeline": timeline,
        "packets_muxed": total_packets,
        "duration_s": duration_s,
        "size_bytes": out_path.stat().st_size,
        "sha256": _sha256_file(out_path),
    }


def create_tar_gz(mp4_path: Path, metadata: dict[str, Any], tar_path: Path) -> dict[str, Any]:
    """Bundle stitched MP4 + manifest JSON into a ``.tar.gz`` archive."""
    meta_path = mp4_path.with_suffix(".json")
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    tmp_tar = tar_path.with_suffix(".tar.gz.tmp")
    with tarfile.open(tmp_tar, "w:gz") as tf:
        tf.add(mp4_path, arcname=mp4_path.name)
        tf.add(meta_path, arcname=meta_path.name)
    tmp_tar.replace(tar_path)
    return {
        "tar_path": str(tar_path),
        "tar_size_bytes": tar_path.stat().st_size,
        "tar_sha256": _sha256_file(tar_path),
    }


def upload_and_verify_s3(s3: Any, bucket: str, local_file: Path, s3_key: str) -> dict[str, Any]:
    """Upload archive to S3 and verify via ``head_object``."""
    s3.upload_file(
        str(local_file),
        bucket,
        s3_key,
        ExtraArgs={"ContentType": "application/gzip"},
    )
    head = s3.head_object(Bucket=bucket, Key=s3_key)
    remote_size = int(head.get("ContentLength", 0))
    local_size = local_file.stat().st_size
    if remote_size != local_size:
        raise RuntimeError(f"S3 size mismatch for {s3_key}: local={local_size}, remote={remote_size}")
    return {
        "s3_bucket": bucket,
        "s3_key": s3_key,
        "s3_uri": f"s3://{bucket}/{s3_key}",
        "size_bytes": remote_size,
        "etag": str(head.get("ETag", "")).strip('"'),
    }


async def _read_rtp_stats(session: WebRtcSession) -> tuple[int, int]:
    pc = getattr(session, "_pc", None)
    if pc is None:
        return 0, 0
    rx = lost = 0
    try:
        report = await pc.getStats()
        for stat in report.values():
            if getattr(stat, "type", "") == "inbound-rtp" and (getattr(stat, "kind", "") or getattr(stat, "mediaType", "")) == "video":
                rx += int(getattr(stat, "packetsReceived", 0) or 0)
                lost += max(0, int(getattr(stat, "packetsLost", 0) or 0))
    except Exception:  # noqa: BLE001
        pass
    return rx, lost


async def record_one_clip(
    *,
    client: EzykamClient,
    mqtt: EzykamMqttClient,
    router: SessionRouter,
    camera: Camera,
    vault: ChunkVault,
    clips_dir: Path,
    clip_seconds: int,
    profile: str,
    allow_turn: bool,
    stall_timeout_s: float = 8.0,
) -> dict[str, Any] | None:
    """Record a single ~1-minute zero-copy clip from one camera."""
    stamp = _utcnow().strftime("%Y%m%d-%H%M%S")
    rec_id = f"{camera.device_id}_{stamp}"
    policy = RecorderPolicy(
        chunk_seconds=max(5, clip_seconds + 15),
        prefer_passthrough=True,
        max_total_mb=8192,
        queue_maxsize=64,
    )
    rec = RecorderSession(
        vault=vault,
        device_id=rec_id,
        camera_name=camera.name,
        profile=profile,
        policy=policy,
    )
    aus = 0
    segs = 0
    last_media_mono = time.monotonic()
    clip_start_dt = _utcnow()
    clip_start_utc, clip_start_ist = _iso_pair(clip_start_dt)
    media_start_utc: str | None = None
    media_start_ist: str | None = None
    media_end_utc: str | None = None
    media_end_ist: str | None = None

    def _mark_media_time() -> None:
        nonlocal media_start_utc, media_start_ist, media_end_utc, media_end_ist
        now_utc, now_ist = _iso_pair(_utcnow())
        if media_start_utc is None:
            media_start_utc, media_start_ist = now_utc, now_ist
        media_end_utc, media_end_ist = now_utc, now_ist

    def _on_au(blob: bytes, rtp_ts: int) -> None:
        nonlocal aus, last_media_mono
        aus += 1
        last_media_mono = time.monotonic()
        _mark_media_time()
        rec.feed_h264_au(blob, rtp_ts)

    def _on_seg(blob: bytes, is_init: bool) -> None:
        nonlocal segs, last_media_mono
        if not is_init:
            segs += 1
            last_media_mono = time.monotonic()
            _mark_media_time()
        rec.feed_fmp4_segment(blob, is_init)

    session = WebRtcSession(
        client=client,
        mqtt=mqtt,
        router=router,
        camera=camera,
        profile=profile,
        allow_turn=allow_turn,
        allow_hevc=True,
        decode_video_frames=False,
        on_h264_au=_on_au,
        on_fmp4_segment=_on_seg,
    )

    pkts_rx = pkts_lost = 0
    stalled = False
    error: str | None = None
    t0 = time.monotonic()
    try:
        await session.start(connect_timeout=25.0)
        stream_start = time.monotonic()
        last_media_mono = stream_start
        deadline = stream_start + clip_seconds
        while time.monotonic() < deadline:
            await asyncio.sleep(min(2.0, max(0.2, deadline - time.monotonic())))
            rx, lost = await _read_rtp_stats(session)
            pkts_rx = max(pkts_rx, rx)
            pkts_lost = max(pkts_lost, lost)
            if (time.monotonic() - last_media_mono) >= stall_timeout_s and (aus > 0 or segs > 0):
                stalled = True
                break
        rx, lost = await _read_rtp_stats(session)
        pkts_rx = max(pkts_rx, rx)
        pkts_lost = max(pkts_lost, lost)
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            await session.stop()
        except Exception:  # noqa: BLE001
            pass
        rec_status = rec.status()
        rec.stop(timeout=20.0)

    listing = vault.list_chunks(rec_id)
    if not listing["chunks"]:
        return None
    # Move/copy the sealed chunk into camera/<slug>/clips/
    ch = listing["chunks"][-1]
    src_path = vault.resolve_chunk(ch["device_id"], ch["date"], ch["filename"])
    clips_dir.mkdir(parents=True, exist_ok=True)
    dest_path = clips_dir / f"{stamp}_{ch['filename']}"
    dest_path.write_bytes(src_path.read_bytes())
    clip_end_utc, clip_end_ist = _iso_pair(_utcnow())
    return {
        "path": str(dest_path),
        "stamp": stamp,
        "clip_start_utc": clip_start_utc,
        "clip_start_ist": clip_start_ist,
        "clip_end_utc": clip_end_utc,
        "clip_end_ist": clip_end_ist,
        "media_start_utc": media_start_utc or clip_start_utc,
        "media_start_ist": media_start_ist or clip_start_ist,
        "media_end_utc": media_end_utc or clip_end_utc,
        "media_end_ist": media_end_ist or clip_end_ist,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "mode": rec_status.get("mode"),
        "packets_received": pkts_rx,
        "packets_lost": pkts_lost,
        "aus": aus,
        "segs": segs,
        "queue_drops": int(rec_status.get("queue_drops", 0)),
        "size_bytes": dest_path.stat().st_size,
        "stalled": stalled,
        "error": error,
    }


async def run_camera_worker(
    *,
    camera: Camera,
    client: EzykamClient,
    mqtt: EzykamMqttClient,
    router: SessionRouter,
    vault: ChunkVault,
    s3: Any,
    bucket: str,
    base_dir: Path,
    duration_minutes: int,
    clip_seconds: int,
    clips_per_stitch: int,
    profile: str,
    allow_turn: bool,
) -> dict[str, Any]:
    cam_slug = _slug(camera.name)
    cam_dir = base_dir / cam_slug
    clips_dir = cam_dir / "clips"
    cam_dir.mkdir(parents=True, exist_ok=True)
    clips_dir.mkdir(parents=True, exist_ok=True)

    print(f"[{camera.name}] worker started -> {cam_dir} (s3://{bucket}/camera/{cam_slug}/)", flush=True)
    end_mono = time.monotonic() + duration_minutes * 60
    window_clips: list[dict[str, Any]] = []
    window_idx = 0
    uploaded_archives: list[dict[str, Any]] = []
    total_clips = 0

    async def _flush_window() -> None:
        nonlocal window_idx, window_clips
        if not window_clips:
            return
        window_idx += 1
        win_stamp = window_clips[0]["stamp"]
        label = f"{clips_per_stitch}m"
        stitched_mp4 = cam_dir / f"{cam_slug}_{win_stamp}_part{window_idx:02d}_{label}.mp4"
        tar_gz = cam_dir / f"{cam_slug}_{win_stamp}_part{window_idx:02d}_{label}.tar.gz"
        print(f"[{camera.name}] stitching {len(window_clips)} clips -> {stitched_mp4.name} ...", flush=True)
        clip_paths = [Path(c["path"]) for c in window_clips]
        stitch_info = await asyncio.to_thread(
            stitch_mp4_clips_lossless,
            clip_paths,
            stitched_mp4,
            clip_records=window_clips,
        )
        metadata = {
            "camera_name": camera.name,
            "device_id": camera.device_id,
            "camera_slug": cam_slug,
            "window_index": window_idx,
            "window_start_utc": win_stamp,
            "timezone_note": (
                "Filenames and *_utc fields are UTC. Camera on-screen OSD clock is "
                "IST (UTC+05:30). Use stitch.timeline[*].stitched_start_s/end_s to map "
                "real wall-clock timestamps into the stitched MP4 without drift."
            ),
            "clip_count": len(window_clips),
            "clips_used": stitch_info["clips_used"],
            "skipped_count": stitch_info["skipped_count"],
            "skipped_clips": stitch_info["skipped_clips"],
            "total_packets_received": sum(int(c["packets_received"]) for c in window_clips),
            "total_packets_lost": sum(int(c["packets_lost"]) for c in window_clips),
            "total_queue_drops": sum(int(c["queue_drops"]) for c in window_clips),
            "timeline": stitch_info["timeline"],
            "stitch": stitch_info,
            "clips": window_clips,
        }
        tar_info = await asyncio.to_thread(create_tar_gz, stitched_mp4, metadata, tar_gz)
        s3_key = f"camera/{cam_slug}/{tar_gz.name}"
        upload_info = await asyncio.to_thread(upload_and_verify_s3, s3, bucket, tar_gz, s3_key)
        entry = {"stitch": stitch_info, "tar": tar_info, "s3": upload_info}
        uploaded_archives.append(entry)
        print(
            f"[{camera.name}] UPLOADED {upload_info['s3_uri']} "
            f"(dur={stitch_info['duration_s']}s, clips={stitch_info['clips_used']}, "
            f"mp4={stitch_info['size_bytes']/1048576:.2f}MB, "
            f"tar.gz={tar_info['tar_size_bytes']/1048576:.2f}MB, "
            f"lost={metadata['total_packets_lost']}, qdrops={metadata['total_queue_drops']})",
            flush=True,
        )
        window_clips = []

    while time.monotonic() < end_mono:
        rem_s = int(end_mono - time.monotonic())
        if rem_s < 5:
            break
        this_dur = min(clip_seconds, rem_s)
        clip = await record_one_clip(
            client=client,
            mqtt=mqtt,
            router=router,
            camera=camera,
            vault=vault,
            clips_dir=clips_dir,
            clip_seconds=this_dur,
            profile=profile,
            allow_turn=allow_turn,
        )
        if clip is None:
            print(f"[{camera.name}] clip failed/empty, retrying in 3s ...", flush=True)
            await asyncio.sleep(3.0)
            continue

        total_clips += 1
        window_clips.append(clip)
        print(
            f"[{camera.name}] clip #{total_clips} saved "
            f"({clip['elapsed_s']}s, rx={clip['packets_received']}, lost={clip['packets_lost']}, "
            f"aus={clip['aus']}, qdrops={clip['queue_drops']}, "
            f"mb={clip['size_bytes']/1048576:.2f}, stalled={clip['stalled']})",
            flush=True,
        )
        if len(window_clips) >= clips_per_stitch:
            await _flush_window()

    if window_clips:
        await _flush_window()

    return {
        "camera_name": camera.name,
        "device_id": camera.device_id,
        "camera_slug": cam_slug,
        "total_clips": total_clips,
        "archives_uploaded": uploaded_archives,
    }


async def _amain(args: argparse.Namespace) -> int:
    s3_cfg = load_s3_config(args.fresco_env)
    s3 = make_s3_client(s3_cfg)
    bucket = s3_cfg["AWS_S3_BUCKET"]
    print(f"S3 configured: bucket={bucket} region={s3_cfg['AWS_REGION']} prefix=camera/", flush=True)

    probe = verify_s3_access(s3, bucket, prefix="camera/")
    print(f"S3 write/head/delete probe: OK ({probe['size']} bytes)", flush=True)
    if args.check_s3:
        return 0

    auth = AuthSession.from_dict(json.loads(args.session.read_text(encoding="utf-8")))
    async with EzykamClient(auth=auth, region=auth.region) as client:
        disc = await discover(client)
        online = [c for c in disc.cameras if c.online]
        if not online:
            print("No online cameras found.")
            return 1
        print(f"Discovered {len(disc.cameras)} camera(s), {len(online)} online:", flush=True)
        for c in online:
            print(f"  - {c.name} ({c.device_id}) -> camera/{_slug(c.name)}/", flush=True)

        msid_resp = await client.get_msid()
        msid = str(msid_resp["msid"])
        password = str(msid_resp["password"])
        router = SessionRouter()
        mqtt = EzykamMqttClient(msid=msid, password=password, on_message=router.dispatch)
        mqtt.subscribe(user_topic(msid), qos=1)
        await mqtt.start()
        await mqtt.wait_connected(timeout=25)
        print("MQTT connected & subscribed.", flush=True)

        vault = ChunkVault(REPO_ROOT / ".session" / "s3_staging_vault")
        base_dir = REPO_ROOT / "camera"
        base_dir.mkdir(parents=True, exist_ok=True)
        try:
            summaries = await asyncio.gather(
                *[
                    run_camera_worker(
                        camera=cam,
                        client=client,
                        mqtt=mqtt,
                        router=router,
                        vault=vault,
                        s3=s3,
                        bucket=bucket,
                        base_dir=base_dir,
                        duration_minutes=args.duration_minutes,
                        clip_seconds=args.clip_seconds,
                        clips_per_stitch=args.clips_per_stitch,
                        profile=args.profile,
                        allow_turn=not args.zero_turn,
                    )
                    for cam in online
                ],
                return_exceptions=False,
            )
        finally:
            vault.shutdown()
            await mqtt.stop()

    report_path = base_dir / "s3_hour_report.json"
    report_path.write_text(
        json.dumps(
            {
                "bucket": bucket,
                "region": s3_cfg["AWS_REGION"],
                "finished_at": _utcnow().isoformat(),
                "cameras": summaries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nDONE! Final report saved to {report_path}", flush=True)
    return 0


def main() -> int:
    use_compatible_event_loop()
    parser = argparse.ArgumentParser(description="1-hour multi-camera recorder -> 15m stitch -> tar.gz -> S3")
    parser.add_argument("--fresco-env", type=Path, default=DEFAULT_FRESCO_ENV)
    parser.add_argument("--session", type=Path, default=REPO_ROOT / ".session" / "ezykam_session.json")
    parser.add_argument("--check-s3", action="store_true", help="Only verify S3 write/head/delete and exit")
    parser.add_argument("--duration-minutes", type=int, default=60)
    parser.add_argument("--clip-seconds", type=int, default=60)
    parser.add_argument("--clips-per-stitch", type=int, default=15)
    parser.add_argument("--profile", type=str, default=PROFILE_SUB)
    parser.add_argument("--zero-turn", action="store_true")
    return asyncio.run(_amain(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
