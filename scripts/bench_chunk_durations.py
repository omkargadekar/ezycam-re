#!/usr/bin/env python3
"""Step-down zero-copy chunk duration benchmark (10 min -> 1 min).

Exercises the real ``ChunkVault`` + ``RecorderSession`` zero-copy H.264 Annex-B
passthrough pipeline (``frag_keyframe+empty_moov``, incremental SHA-256 hashing,
async sealing, hash-chain verification, and PyAV decode check) for logical
stream durations from 10 minutes down to 1 minute.

Usage:
    .venv/bin/python scripts/bench_chunk_durations.py
    .venv/bin/python scripts/bench_chunk_durations.py --fps 15 --max-minutes 10 --min-minutes 1
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import resource
import sys
import tempfile
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import av  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from tools.probe_studio.recorder import ChunkVault, RecorderPolicy, RecorderSession  # noqa: E402


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _build_gop(fps: int, width: int, height: int, gop_seconds: int = 2) -> list[tuple[bytes, int]]:
    """Create one real H.264 Annex-B GOP (IDR + P-frames) matching camera cadence."""
    count = max(2, fps * gop_seconds)
    buf = io.BytesIO()
    cont = av.open(buf, mode="w", format="h264")
    st = cont.add_stream("libx264", rate=fps)
    st.width = width
    st.height = height
    st.pix_fmt = "yuv420p"
    st.options = {"g": str(count), "preset": "ultrafast", "tune": "zerolatency", "crf": "28"}
    for i in range(count):
        img = Image.new("RGB", (width, height), (20 + (i * 7) % 180, 50, 120 + (i * 5) % 100))
        draw = ImageDraw.Draw(img)
        draw.rectangle([10 + (i * 12) % (width - 80), 20, 70 + (i * 12) % (width - 80), 80], fill=(240, 220, 80))
        fr = av.VideoFrame.from_image(img).reformat(width=width, height=height, format="yuv420p")
        fr.pts = i
        for pkt in st.encode(fr):
            cont.mux(pkt)
    for pkt in st.encode(None):
        cont.mux(pkt)
    cont.close()

    in_cont = av.open(io.BytesIO(buf.getvalue()), format="h264")
    step_90k = int(90000 / fps)
    out: list[tuple[bytes, int]] = []
    for idx, pkt in enumerate(in_cont.demux(in_cont.streams.video[0])):
        if pkt.size:
            out.append((bytes(pkt), idx * step_90k))
    in_cont.close()
    return out


def _decode_check(mp4_path: Path) -> tuple[int, int]:
    """Return ``(decoded_frames, decode_errors)``."""
    decoded = 0
    errors = 0
    try:
        with av.open(str(mp4_path)) as cont:
            if not cont.streams.video:
                return 0, 1
            for frame in cont.decode(video=0):
                if frame is not None:
                    decoded += 1
    except Exception:  # noqa: BLE001
        errors += 1
    return decoded, errors


def run_step(
    *,
    minutes: int,
    gop: list[tuple[bytes, int]],
    fps: int,
    queue_maxsize: int,
    pace_fps: float = 0.0,
) -> dict[str, object]:
    total_seconds = minutes * 60
    total_aus = total_seconds * fps
    step_90k = int(90000 / fps)
    gop_len = len(gop)

    with tempfile.TemporaryDirectory(prefix=f"ezykam_bench_{minutes}m_") as td:
        vault = ChunkVault(Path(td) / "vault")
        policy = RecorderPolicy(
            chunk_seconds=max(5, total_seconds),
            prefer_passthrough=True,
            max_total_mb=4096,
            queue_maxsize=queue_maxsize,
        )
        rss_before = _rss_mb()
        rec = RecorderSession(
            vault=vault,
            device_id=f"bench_cam_{minutes}m",
            camera_name=f"Bench {minutes}m",
            profile="main",
            policy=policy,
        )
        t0 = time.perf_counter()
        accepted = 0
        try:
            for i in range(total_aus):
                blob, _ = gop[i % gop_len]
                # Give queue slight breathing room if full? Measure true raw drop behavior first.
                ok = rec.feed_h264_au(blob, i * step_90k)
                if ok:
                    accepted += 1
                if pace_fps > 0:
                    target = t0 + (i + 1) / pace_fps
                    rem = target - time.perf_counter()
                    if rem > 0:
                        time.sleep(rem)
                elif i % 200 == 0:
                    # Yield tiny slice like an asyncio event loop delivering packets across ticks.
                    time.sleep(0.0005)
            t_feed = time.perf_counter() - t0
            # Allow worker thread to drain queue before sealing.
            deadline = time.perf_counter() + 10.0
            while rec._queue.qsize() > 0 and time.perf_counter() < deadline:
                time.sleep(0.01)
            st_mid = rec.status()
            t_seal_start = time.perf_counter()
            last_meta = rec.stop(timeout=30.0)
            t_seal = time.perf_counter() - t_seal_start
            vault.shutdown()
        finally:
            if not rec._stopped:
                rec.stop(timeout=10.0)
                vault.shutdown()

        rss_after = _rss_mb()
        listing = vault.list_chunks(f"bench_cam_{minutes}m")
        audit = vault.verify_chain(f"bench_cam_{minutes}m")

        decoded_total = 0
        decode_errs = 0
        total_bytes = 0
        for ch in listing["chunks"]:
            p = vault.resolve_chunk(ch["device_id"], ch["date"], ch["filename"])
            total_bytes += p.stat().st_size if p.is_file() else 0
            dec, err = _decode_check(p)
            decoded_total += dec
            decode_errs += err

        drops = int(st_mid.get("queue_drops", 0))
        written = int(last_meta.get("frame_count", 0)) if last_meta else 0
        loss_pct = ((total_aus - decoded_total) / total_aus * 100.0) if total_aus else 0.0
        mb = total_bytes / (1024 * 1024)
        mb_per_s = (mb / t_feed) if t_feed > 0 else 0.0
        speedup = (total_seconds / t_feed) if t_feed > 0 else 0.0

        return {
            "minutes": minutes,
            "duration_s": total_seconds,
            "aus_fed": total_aus,
            "aus_accepted": accepted,
            "queue_drops": drops,
            "chunks": int(listing["chunk_count"]),
            "decoded_frames": decoded_total,
            "decode_errors": decode_errs,
            "loss_pct": round(loss_pct, 4),
            "size_mb": round(mb, 2),
            "feed_wall_s": round(t_feed, 3),
            "seal_wall_s": round(t_seal, 3),
            "throughput_mb_s": round(mb_per_s, 2),
            "realtime_speedup_x": round(speedup, 1),
            "rss_max_mb": round(rss_after, 1),
            "rss_delta_mb": round(rss_after - rss_before, 1),
            "chain_intact": bool(audit.get("intact")),
            "zero_loss": (drops == 0 and decode_errs == 0 and decoded_total == total_aus and bool(audit.get("intact"))),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark 10->1 min zero-copy chunk recording")
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--max-minutes", type=int, default=10)
    parser.add_argument("--min-minutes", type=int, default=1)
    parser.add_argument("--queue-maxsize", type=int, default=32)
    parser.add_argument("--pace-fps", type=float, default=1000.0, help="Feed rate in AUs/s (0 = unthrottled burst)")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    print(f"Building {args.width}x{args.height} H.264 Annex-B GOP @ {args.fps} fps ...")
    gop = _build_gop(args.fps, args.width, args.height, gop_seconds=2)
    gop_kb = sum(len(b) for b, _ in gop) / 1024.0
    print(f"GOP ready: {len(gop)} AUs, {gop_kb:.1f} KiB (~{gop_kb / 2.0 * 8:.0f} kbps)\n")

    header = (
        f"{'Min':>3} | {'AUs Fed':>7} | {'Drops':>5} | {'Decoded':>7} | {'Loss%':>6} | "
        f"{'MB':>6} | {'Feed(s)':>7} | {'Seal(s)':>7} | {'Speedup':>8} | {'Chain':>5} | {'Result':>9}"
    )
    print(header)
    print("-" * len(header))

    results: list[dict[str, object]] = []
    best_zero_loss: int | None = None
    for m in range(args.max_minutes, args.min_minutes - 1, -1):
        res = run_step(
            minutes=m,
            gop=gop,
            fps=args.fps,
            queue_maxsize=args.queue_maxsize,
            pace_fps=args.pace_fps,
        )
        results.append(res)
        if res["zero_loss"] and best_zero_loss is None:
            best_zero_loss = m
        tag = "ZERO-LOSS" if res["zero_loss"] else "DROP/ERR"
        chain = "OK" if res["chain_intact"] else "FAIL"
        print(
            f"{res['minutes']:>3} | {res['aus_fed']:>7} | {res['queue_drops']:>5} | "
            f"{res['decoded_frames']:>7} | {res['loss_pct']:>6.2f} | {res['size_mb']:>6.2f} | "
            f"{res['feed_wall_s']:>7.3f} | {res['seal_wall_s']:>7.3f} | "
            f"{res['realtime_speedup_x']:>7.1f}x | {chain:>5} | {tag:>9}"
        )

    print()
    if best_zero_loss is not None:
        print(f"Best zero-loss chunk duration verified: {best_zero_loss} minute(s)")
    else:
        print("No duration achieved strict zero-loss; inspect queue_drops and decode_errors above.")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps({"results": results, "best_zero_loss_minutes": best_zero_loss}, indent=2), encoding="utf-8")
        print(f"Saved JSON report to {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
