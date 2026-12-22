#!/usr/bin/env python3
"""Backfill exact per-clip timeline manifests for existing camera/ archives.

Inspects every stitched ``*.json`` manifest under ``camera/<slug>/``, probes
each input clip with PyAV to determine exact inclusion/skip status and media
duration, computes exact ``stitched_start_s`` / ``stitched_end_s`` offsets and
UTC+IST wall-clock windows, measures drift vs. naive video playback time, writes
``*.timeline.json`` sidecars, and optionally uploads them to S3.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from fractions import Fraction
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import av  # noqa: E402

from scripts.s3_hour_recorder import (  # noqa: E402
    DEFAULT_FRESCO_ENV,
    IST,
    _iso_pair,
    load_s3_config,
    make_s3_client,
    map_wall_time_to_video_offset,
)


def _parse_stamp_utc(stamp: str) -> datetime:
    return datetime.strptime(stamp, "%Y%m%d-%H%M%S").replace(tzinfo=timezone.utc)


def _probe_clip(path: Path) -> tuple[bool, str | None, float, int]:
    """Return ``(readable, skip_reason, duration_s, packet_count)``."""
    if not path.is_file() or path.stat().st_size == 0:
        return False, "missing_or_empty_file", 0.0, 0
    try:
        in_cont = av.open(str(path))
    except Exception as exc:  # noqa: BLE001
        return False, f"unreadable: {exc}", 0.0, 0
    try:
        if not in_cont.streams.video:
            return False, "no_video_stream", 0.0, 0
        in_stream = in_cont.streams.video[0]
        in_tb = in_stream.time_base or Fraction(1, 90000)
        first_dts: int | None = None
        max_end = 0
        pkts = 0
        last_dur = int(round(90000 / 20))
        for pkt in in_cont.demux(in_stream):
            if pkt.size == 0:
                continue
            src_dts = pkt.dts if pkt.dts is not None else pkt.pts
            if src_dts is None:
                continue
            dts_90k = int(round(float(src_dts * in_tb) * 90000))
            dur_90k = int(round(float(pkt.duration * in_tb) * 90000)) if pkt.duration else last_dur
            if dur_90k <= 0:
                dur_90k = last_dur
            else:
                last_dur = dur_90k
            if first_dts is None:
                first_dts = dts_90k
            rel_dts = max(0, dts_90k - first_dts)
            max_end = max(max_end, rel_dts + dur_90k)
            pkts += 1
        if pkts == 0:
            return False, "no_video_packets", 0.0, 0
        return True, None, max_end / 90000.0, pkts
    finally:
        in_cont.close()


def _drift_at(timeline: list[dict[str, Any]], video_s: float) -> float | None:
    """Return (wall_elapsed_s - video_s) at ``video_s`` inside the stitched MP4."""
    origin_str = next((e["wall_start_utc"] for e in timeline if e.get("wall_start_utc")), None)
    if not origin_str:
        return None
    origin = datetime.fromisoformat(origin_str)
    for e in timeline:
        if not e.get("included"):
            continue
        s0 = float(e["stitched_start_s"])
        s1 = float(e["stitched_end_s"])
        if s0 <= video_s <= s1:
            frac = (video_s - s0) / max(0.001, s1 - s0)
            ws = datetime.fromisoformat(e["wall_start_utc"])
            we = datetime.fromisoformat(e["wall_end_utc"])
            wall_at = ws + timedelta(seconds=frac * (we - ws).total_seconds())
            return round((wall_at - origin).total_seconds() - video_s, 1)
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Backfill exact drift-free timeline sidecars for camera/ archives")
    parser.add_argument("--camera-dir", type=Path, default=REPO_ROOT / "camera")
    parser.add_argument("--upload-s3", action="store_true")
    parser.add_argument("--fresco-env", type=Path, default=DEFAULT_FRESCO_ENV)
    args = parser.parse_args()

    s3 = None
    bucket = ""
    if args.upload_s3:
        cfg = load_s3_config(args.fresco_env)
        s3 = make_s3_client(cfg)
        bucket = cfg["AWS_S3_BUCKET"]

    manifests = sorted(
        p for p in args.camera_dir.rglob("*_15m.json") if not p.name.endswith(".timeline.json")
    )
    if not manifests:
        print("No stitched *_15m.json manifests found.")
        return 1

    all_skipped: list[dict[str, Any]] = []
    uploaded_count = 0
    print(f"Backfilling {len(manifests)} stitched archive manifest(s)...\n")
    print(
        f"{'Archive':<48} | {'Clips':>5} | {'Vid(s)':>6} | {'Wall(s)':>7} | {'Cov%':>5} | {'Drift@300s':>10} | {'DriftEnd':>8}"
    )
    print("-" * 110)

    for mpath in manifests:
        meta = json.loads(mpath.read_text(encoding="utf-8"))
        clips = meta.get("clips") or []
        cam_slug = meta.get("camera_slug") or mpath.parent.name
        timeline: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        cursor_s = 0.0
        prev_end_dt: datetime | None = None

        for idx, c in enumerate(clips, start=1):
            cpath = Path(c["path"])
            ok, reason, dur_s, pkts = _probe_clip(cpath)
            stamp = str(c.get("stamp") or "")
            clip_start_dt = _parse_stamp_utc(stamp)
            elapsed_s = float(c.get("elapsed_s") or 66.0)
            # Estimate media start after negotiation overhead when not previously captured.
            neg_overhead_s = max(0.0, elapsed_s - dur_s) if ok else 6.0
            media_start_dt = clip_start_dt + timedelta(seconds=neg_overhead_s)
            media_end_dt = media_start_dt + timedelta(seconds=dur_s if ok else max(1.0, elapsed_s - neg_overhead_s))
            ws_utc, ws_ist = _iso_pair(media_start_dt)
            we_utc, we_ist = _iso_pair(media_end_dt)

            gap_before = round(max(0.0, (media_start_dt - prev_end_dt).total_seconds()), 3) if prev_end_dt else None
            prev_end_dt = media_end_dt

            if ok:
                s0 = round(cursor_s, 3)
                cursor_s += dur_s
                s1 = round(cursor_s, 3)
                timeline.append(
                    {
                        "index": idx,
                        "clip_file": cpath.name,
                        "included": True,
                        "skip_reason": None,
                        "stitched_start_s": s0,
                        "stitched_end_s": s1,
                        "duration_s": round(dur_s, 3),
                        "packets_muxed": pkts,
                        "wall_start_utc": ws_utc,
                        "wall_start_ist": ws_ist,
                        "wall_end_utc": we_utc,
                        "wall_end_ist": we_ist,
                        "gap_before_s": gap_before,
                    }
                )
            else:
                timeline.append(
                    {
                        "index": idx,
                        "clip_file": cpath.name,
                        "included": False,
                        "skip_reason": reason,
                        "stitched_start_s": None,
                        "stitched_end_s": None,
                        "duration_s": 0.0,
                        "packets_muxed": 0,
                        "wall_start_utc": ws_utc,
                        "wall_start_ist": ws_ist,
                        "wall_end_utc": we_utc,
                        "wall_end_ist": we_ist,
                        "gap_before_s": gap_before,
                    }
                )
                sk = {
                    "camera": cam_slug,
                    "archive": mpath.stem,
                    "index": idx,
                    "clip_file": cpath.name,
                    "wall_start_ist": ws_ist,
                    "reason": reason,
                }
                skipped.append(sk)
                all_skipped.append(sk)

        wall_span_s = 0.0
        if timeline:
            w0 = datetime.fromisoformat(timeline[0]["wall_start_utc"])
            w1 = datetime.fromisoformat(timeline[-1]["wall_end_utc"])
            wall_span_s = max(0.001, (w1 - w0).total_seconds())
        cov_pct = (cursor_s / wall_span_s) * 100.0
        drift_300 = _drift_at(timeline, 300.0)
        drift_end = round(wall_span_s - cursor_s, 1)

        sidecar = {
            "camera_name": meta.get("camera_name"),
            "device_id": meta.get("device_id"),
            "camera_slug": cam_slug,
            "archive_stem": mpath.stem,
            "timezone_note": (
                "Backfilled timeline: filenames and *_utc fields are UTC; camera on-screen "
                "OSD clock is IST (UTC+05:30). Media start offsets are estimated as "
                "clip_stamp + (elapsed_s - media_duration_s)."
            ),
            "clips_input": len(clips),
            "clips_used": sum(1 for e in timeline if e["included"]),
            "skipped_count": len(skipped),
            "skipped_clips": skipped,
            "video_duration_s": round(cursor_s, 2),
            "wall_span_s": round(wall_span_s, 2),
            "coverage_pct": round(cov_pct, 1),
            "drift_at_300s_s": drift_300,
            "drift_at_end_s": drift_end,
            "timeline": timeline,
        }
        out_path = mpath.with_name(f"{mpath.stem}.timeline.json")
        out_path.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")

        if s3 is not None:
            s3_key = f"camera/{cam_slug}/{out_path.name}"
            s3.upload_file(str(out_path), bucket, s3_key, ExtraArgs={"ContentType": "application/json"})
            uploaded_count += 1

        d300_str = f"+{drift_300:.1f}s" if drift_300 is not None else "n/a"
        print(
            f"{mpath.stem:<48} | {sidecar['clips_used']:>2}/{len(clips):<2} | "
            f"{cursor_s:>6.1f} | {wall_span_s:>7.1f} | {cov_pct:>4.1f}% | {d300_str:>10} | +{drift_end:>6.1f}s"
        )

    print(f"\nSkipped clips identified across entire hour: {len(all_skipped)}")
    for s in all_skipped:
        print(f"  - [{s['camera']}] {s['archive']} clip #{s['index']} ({s['clip_file']}) @ {s['wall_start_ist']} IST -> {s['reason']}")

    if s3 is not None:
        print(f"\nUploaded {uploaded_count} sidecar *.timeline.json files to s3://{bucket}/camera/<slug>/")

    # Demonstrate exact bill-time lookup on the first ho_counter archive at +5 min IST.
    hc_tl_files = sorted((args.camera_dir / "ho_counter").glob("*_part01_15m.timeline.json"))
    if hc_tl_files:
        hc = json.loads(hc_tl_files[0].read_text(encoding="utf-8"))
        t0_ist = datetime.fromisoformat(hc["timeline"][0]["wall_start_ist"])
        bill_ist = (t0_ist + timedelta(seconds=340)).isoformat()
        hit = map_wall_time_to_video_offset(hc["timeline"], bill_ist)
        print(f"\nSample POS bill lookup on {hc['archive_stem']}:")
        print(f"  Bill time (IST): {bill_ist} (+340.0s real wall time)")
        print(f"  Mapped video offset: {hit}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
