#!/usr/bin/env python3
"""Live step-down streaming & recording soak test (10 min -> 1 min).

Connects to a real CP Plus Ezykam camera using your saved session
(``.session/ezykam_session.json``), records a continuous zero-copy chunk
starting at ``--max-minutes`` (default 10), and steps down (10 -> 9 -> ... -> 1)
until it finds the longest duration with ZERO packet/frame loss, unbroken
SHA-256 chain, and clean PyAV decode.

Usage:
    # Refresh session first if expired:
    .venv/bin/python scripts/qr_login.py

    # Quick 15-second live smoke test:
    .venv/bin/python scripts/test_stream_duration_stepdown.py --seconds 15

    # Full 10 -> 1 min live step-down test:
    .venv/bin/python scripts/test_stream_duration_stepdown.py --max-minutes 10 --min-minutes 1
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import av  # noqa: E402

from custom_components.ezykam.core import EzykamClient, discover  # noqa: E402
from custom_components.ezykam.core.compat import use_compatible_event_loop  # noqa: E402
from custom_components.ezykam.core.models import AuthSession, Camera  # noqa: E402
from custom_components.ezykam.core.mqtt import EzykamMqttClient, user_topic  # noqa: E402
from custom_components.ezykam.core.webrtc import PROFILE_SUB, SessionRouter, WebRtcSession  # noqa: E402
from tools.probe_studio.recorder import ChunkVault, RecorderPolicy, RecorderSession  # noqa: E402


def _decode_check(mp4_path: Path) -> tuple[int, int]:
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


async def _read_rtp_stats(session: WebRtcSession) -> tuple[int, int, int]:
    """Return ``(packets_received, packets_lost, bytes_received)`` for inbound video."""
    pc = getattr(session, "_pc", None)
    if pc is None:
        return 0, 0, 0
    pkts_rx = 0
    pkts_lost = 0
    bytes_rx = 0
    try:
        report = await pc.getStats()
        for stat in report.values():
            stype = getattr(stat, "type", "")
            kind = getattr(stat, "kind", "") or getattr(stat, "mediaType", "")
            if stype == "inbound-rtp" and kind == "video":
                pkts_rx += int(getattr(stat, "packetsReceived", 0) or 0)
                pkts_lost += max(0, int(getattr(stat, "packetsLost", 0) or 0))
                bytes_rx += int(getattr(stat, "bytesReceived", 0) or 0)
    except Exception:  # noqa: BLE001
        pass
    return pkts_rx, pkts_lost, bytes_rx


async def run_live_step(
    *,
    client: EzykamClient,
    mqtt: EzykamMqttClient,
    router: SessionRouter,
    camera: Camera,
    duration_s: int,
    label: str,
    profile: str,
    allow_turn: bool,
    queue_maxsize: int,
    vault: ChunkVault,
) -> dict[str, Any]:
    rec_dev_id = f"{camera.device_id}_{label}"
    policy = RecorderPolicy(
        chunk_seconds=max(5, duration_s),
        prefer_passthrough=True,
        max_total_mb=4096,
        queue_maxsize=queue_maxsize,
    )
    rec = RecorderSession(
        vault=vault,
        device_id=rec_dev_id,
        camera_name=camera.name,
        profile=profile,
        policy=policy,
    )
    aus_seen = 0
    segs_seen = 0

    def _on_au(blob: bytes, rtp_ts: int) -> None:
        nonlocal aus_seen
        aus_seen += 1
        rec.feed_h264_au(blob, rtp_ts)

    def _on_seg(blob: bytes, is_init: bool) -> None:
        nonlocal segs_seen
        if not is_init:
            segs_seen += 1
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

    t0 = time.monotonic()
    pkts_rx = 0
    pkts_lost = 0
    bytes_rx = 0
    error: str | None = None
    try:
        await session.start()
        print(f"  connected in {time.monotonic() - t0:.2f}s (profile={profile}, allow_turn={allow_turn})")
        t_stream_start = time.monotonic()
        deadline = t_stream_start + duration_s
        last_log = t_stream_start
        while time.monotonic() < deadline:
            await asyncio.sleep(min(2.0, max(0.2, deadline - time.monotonic())))
            rx, lost, brx = await _read_rtp_stats(session)
            pkts_rx = max(pkts_rx, rx)
            pkts_lost = max(pkts_lost, lost)
            bytes_rx = max(bytes_rx, brx)
            now = time.monotonic()
            if now - last_log >= 30.0:
                elapsed = int(now - t_stream_start)
                print(
                    f"  [{elapsed:>4d}s/{duration_s}s] rx={pkts_rx} lost={pkts_lost} "
                    f"aus={aus_seen} segs={segs_seen} qdrops={rec.queue_drops} mb={bytes_rx / 1048576:.2f}",
                    flush=True,
                )
                last_log = now
        rx, lost, brx = await _read_rtp_stats(session)
        pkts_rx = max(pkts_rx, rx)
        pkts_lost = max(pkts_lost, lost)
        bytes_rx = max(bytes_rx, brx)
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
    finally:
        await session.stop()
        st = rec.status()
        last_meta = rec.stop(timeout=20.0)

    listing = vault.list_chunks(rec_dev_id)
    audit = vault.verify_chain(rec_dev_id)
    decoded = 0
    decode_errors = 0
    total_bytes = 0
    for ch in listing["chunks"]:
        p = vault.resolve_chunk(ch["device_id"], ch["date"], ch["filename"])
        total_bytes += p.stat().st_size if p.is_file() else 0
        d, e = _decode_check(p)
        decoded += d
        decode_errors += e

    queue_drops = int(st.get("queue_drops", 0))
    zero_loss = (
        error is None
        and pkts_lost == 0
        and queue_drops == 0
        and decode_errors == 0
        and bool(audit.get("intact"))
        and decoded > 0
    )
    loss_pct = (pkts_lost / (pkts_rx + pkts_lost) * 100.0) if (pkts_rx + pkts_lost) > 0 else 0.0
    return {
        "label": label,
        "duration_s": duration_s,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "mode": st.get("mode"),
        "packets_received": pkts_rx,
        "packets_lost": pkts_lost,
        "rtp_loss_pct": round(loss_pct, 4),
        "aus_seen": aus_seen,
        "segs_seen": segs_seen,
        "queue_drops": queue_drops,
        "chunks": int(listing["chunk_count"]),
        "decoded_frames": decoded,
        "decode_errors": decode_errors,
        "size_mb": round(total_bytes / (1024 * 1024), 2),
        "chain_intact": bool(audit.get("intact")),
        "zero_loss": zero_loss,
        "error": error,
        "last_chunk": last_meta.get("filename") if last_meta else None,
    }


async def _amain(args: argparse.Namespace) -> int:
    if not args.session.is_file():
        print(f"No session file at {args.session}. Run: .venv/bin/python scripts/qr_login.py")
        return 1
    session_data = json.loads(args.session.read_text(encoding="utf-8"))
    auth = AuthSession.from_dict(session_data)

    async with EzykamClient(auth=auth, region=auth.region) as client:
        disc = await discover(client)
        online = [c for c in disc.cameras if c.online]
        if not online:
            print("No online cameras found on this account.")
            return 1
        target = next((c for c in online if c.device_id == args.device_id), None) if args.device_id else online[0]
        if target is None:
            print(f"Camera {args.device_id!r} not found or offline.")
            return 1

        print(f"Selected camera: {target.name} ({target.device_id})")
        msid_resp = await client.get_msid()
        msid = str(msid_resp["msid"])
        password = str(msid_resp["password"])
        router = SessionRouter()
        mqtt = EzykamMqttClient(msid=msid, password=password, on_message=router.dispatch)
        mqtt.subscribe(user_topic(msid), qos=1)
        await mqtt.start()
        await mqtt.wait_connected(timeout=25)
        print(f"MQTT connected: {mqtt.describe()}")

        vault = ChunkVault(args.vault_dir)
        results: list[dict[str, Any]] = []
        best: str | None = None
        try:
            if args.seconds is not None:
                steps = [(args.seconds, f"{args.seconds}s")]
            else:
                steps = [(m * 60, f"{m}m") for m in range(args.max_minutes, args.min_minutes - 1, -1)]

            for dur_s, label in steps:
                print(f"\n--- Testing continuous save: {label} ({dur_s}s) ---", flush=True)
                res = await run_live_step(
                    client=client,
                    mqtt=mqtt,
                    router=router,
                    camera=target,
                    duration_s=dur_s,
                    label=label,
                    profile=args.profile,
                    allow_turn=not args.zero_turn,
                    queue_maxsize=args.queue_maxsize,
                    vault=vault,
                )
                results.append(res)
                print(json.dumps(res, indent=2), flush=True)
                if res["zero_loss"]:
                    best = label
                    if not args.run_all:
                        print(f"\nZERO-LOSS achieved at {label} — stopping step-down.")
                        break
        finally:
            vault.shutdown()
            await mqtt.stop()

        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {
                    "camera": target.name,
                    "device_id": target.device_id,
                    "best_zero_loss": best,
                    "results": results,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nReport written to {args.json_out}")
        if best is not None:
            print(f"Best live zero-loss streaming chunk duration: {best}")
        else:
            print("No tested duration achieved strict zero-loss; review packet loss & queue drops above.")
        return 0


def main() -> int:
    use_compatible_event_loop()
    parser = argparse.ArgumentParser(description="Live 10->1 min zero-loss camera streaming soak test")
    parser.add_argument("--session", type=Path, default=REPO_ROOT / ".session" / "ezykam_session.json")
    parser.add_argument("--vault-dir", type=Path, default=REPO_ROOT / ".session" / "live_stepdown_vault")
    parser.add_argument("--json-out", type=Path, default=REPO_ROOT / ".session" / "live_stepdown_report.json")
    parser.add_argument("--device-id", type=str, default=None)
    parser.add_argument("--profile", type=str, default=PROFILE_SUB)
    parser.add_argument("--seconds", type=int, default=None, help="Run a single smoke test of N seconds")
    parser.add_argument("--max-minutes", type=int, default=10)
    parser.add_argument("--min-minutes", type=int, default=1)
    parser.add_argument("--queue-maxsize", type=int, default=64)
    parser.add_argument("--zero-turn", action="store_true", help="Disable TURN relay (STUN/direct only)")
    parser.add_argument("--run-all", action="store_true", help="Test all durations down to min-minutes even after finding zero-loss")
    return asyncio.run(_amain(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
