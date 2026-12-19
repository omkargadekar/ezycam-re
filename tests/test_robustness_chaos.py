"""Chaos, drop, 2-3s network blackout recovery, and crash-resilience tests."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
from pathlib import Path
import time
from types import SimpleNamespace

from aiohttp import web
import av
from PIL import Image

from custom_components.ezykam.core.discovery import DiscoveryResult
from custom_components.ezykam.core.models import AuthSession, Camera
from custom_components.ezykam.core.webrtc import Fmp4SegmentAssembler, StreamProfile, StreamStats
from tests.support import make_client, ok, run, serve
from tools.probe_studio.recorder import ChunkVault, RecorderPolicy, RecorderSession
from tools.probe_studio.service import ProbeStudioService
from tools.probe_studio.vision import YoloOnnxDetector


def _h264_gops(n_frames: int = 20) -> list[tuple[bytes, int, bool]]:
    buf = io.BytesIO()
    cont = av.open(buf, mode="w", format="h264")
    st = cont.add_stream("libx264", rate=10)
    st.width, st.height, st.pix_fmt = 320, 180, "yuv420p"
    st.options = {"g": "10", "preset": "ultrafast", "tune": "zerolatency"}
    for i in range(n_frames):
        img = Image.new("RGB", (320, 180), ((i * 25) % 255, 110, 200))
        fr = av.VideoFrame.from_image(img).reformat(width=320, height=180, format="yuv420p")
        fr.pts = i
        for pkt in st.encode(fr):
            cont.mux(pkt)
    for pkt in st.encode(None):
        cont.mux(pkt)
    cont.close()
    in_c = av.open(io.BytesIO(buf.getvalue()), format="h264")
    out = [(bytes(p), idx * 9000, bool(p.is_keyframe)) for idx, p in enumerate(in_c.demux(in_c.streams.video[0])) if p.size]
    in_c.close()
    return out


def test_soft_blackout_2_5s_resumes_recording_without_drop(tmp_path: Path) -> None:
    """If packets pause for 2.5s and resume (< freeze_reconnect_s), recording stays unbroken."""
    frames = _h264_gops(20)
    vault = ChunkVault(tmp_path / "vault")
    rec = RecorderSession(
        vault=vault,
        device_id="be_soft_blackout",
        camera_name="Soft Blackout",
        profile="main",
        policy=RecorderPolicy(chunk_seconds=60, prefer_passthrough=True, max_total_mb=128),
    )
    try:
        for blob, ts, _kf in frames[:10]:
            rec.feed_h264_au(blob, ts)
        # Simulate 2.5s Wi-Fi / ISP stall (no frames arrive)
        time.sleep(2.5)
        # Network comes back -> next GOP arrives
        for blob, ts, _kf in frames[10:]:
            rec.feed_h264_au(blob, ts + 225000)
        time.sleep(0.15)
        assert rec.chunks_completed == 0  # Kept inside same chunk!
    finally:
        meta = rec.stop(timeout=10.0)
        vault.shutdown()

    assert meta is not None
    assert meta["frames"] == 20
    assert meta["zero_copy"] is True
    path = vault.resolve_chunk(meta["device_id"], meta["date"], meta["filename"])
    with av.open(str(path)) as cont:
        assert sum(1 for _ in cont.decode(video=0)) == 20


def test_hard_3s_network_outage_reconnects_and_keeps_recording(tmp_path: Path) -> None:
    """If network dies hard for ~2.5s (pc closed + failed reconnects), service retries and resumes recording."""
    frames = _h264_gops(20)
    network_up = True
    sessions: list[SimpleNamespace] = []

    class _OutageSession:
        def __init__(self, *, camera, on_video_frame, on_h264_au=None, **_kw) -> None:
            self.camera = camera
            self.on_video_frame = on_video_frame
            self.on_h264_au = on_h264_au
            self.resolved_profile = StreamProfile("main", 2, 2, 320, 180)
            self.capabilities = None
            self.stats = StreamStats(profile=self.resolved_profile.as_dict(), connection_state="connected")
            self._pc = SimpleNamespace(connectionState="connected")
            sessions.append(self)

        async def start(self, connect_timeout: float = 30.0):
            if not network_up:
                raise ConnectionError("Simulated 3s network outage")
            if self.on_h264_au is not None:
                for blob, ts, _kf in frames[:10]:
                    self.on_h264_au(blob, ts)
            return self.stats

        async def collect_webrtc_stats(self) -> dict:
            return {"video_bytes": 4096, "rtt_ms": 18.0}

        async def stop(self) -> None:
            self._pc.connectionState = "closed"

    class _FakeMqtt:
        username = "web_ms1"
        is_connected = True
        def subscribe(self, *_a, **_kw): pass
        async def start(self): pass
        async def wait_connected(self, timeout: float = 10.0): pass
        async def stop(self): pass
        def describe(self): return {"connected": True}

    async def scenario() -> None:
        nonlocal network_up
        cloud = web.Application()
        async def _cloud_ok(request):
            if request.path == "/api/hybrid/getMsid":
                return ok({"msid": "ms1", "password": "pw"})
            return ok([])
        cloud.router.add_route("*", "/{tail:.*}", _cloud_ok)
        sess_file = tmp_path / "sess.json"
        sess_file.write_text(
            json.dumps(AuthSession(sid="s", csrf_token="", uid="u", client_id="c", dev_id_prefix="be").to_dict()),
            encoding="utf-8",
        )
        async with serve(cloud) as cloud_url:
            svc = ProbeStudioService(
                session_path=sess_file,
                frames_dir=tmp_path / "frames",
                vault_dir=tmp_path / "vault",
                detector=YoloOnnxDetector(model_path=tmp_path / "missing.onnx"),
                freeze_reconnect_s=15.0,
                max_watchdog_reconnects=5,
                client_factory=lambda auth=None, **_kw: make_client(cloud_url, auth=auth),
                mqtt_factory=lambda **kw: _FakeMqtt(),
                session_factory=lambda **kw: _OutageSession(**kw),
            )
            svc._client = make_client(cloud_url, auth=AuthSession(sid="s", csrf_token="", uid="u", client_id="c", dev_id_prefix="be"))
            cam = Camera(device_id="be_outage", name="Counter", online=True, product_id="p1")
            svc.discovery = DiscoveryResult(homes=[], cameras=[cam])
            try:
                await svc.start_stream("be_outage", decode_video_frames=False)
                svc.start_recording("be_outage")
                rec_before = svc.recorders["be_outage"]

                # Drop network hard for ~2.0s while pc closes
                network_up = False
                sessions[0]._pc.connectionState = "closed"
                await asyncio.sleep(1.4)
                assert svc.streams["be_outage"].status == "reconnecting"

                # Restore network -> subsequent retry succeeds and keeps SAME recorder running!
                network_up = True
                for _ in range(40):
                    if svc.streams.get("be_outage") and svc.streams["be_outage"].status == "streaming" and len(sessions) >= 3:
                        break
                    await asyncio.sleep(0.25)

                assert svc.streams["be_outage"].status == "streaming"
                assert svc.recorders.get("be_outage") is rec_before
                # Feed post-recovery GOP into the preserved recorder
                for blob, ts, _kf in frames[10:]:
                    sessions[-1].on_h264_au(blob, ts + 180000)
                await asyncio.sleep(0.2)
                completed = await svc.stop_recording("be_outage")
                assert completed is not None
                assert completed["frames"] >= 20
                path = svc.vault.resolve_chunk(completed["device_id"], completed["date"], completed["filename"])
                with av.open(str(path)) as cont:
                    assert sum(1 for _ in cont.decode(video=0)) >= 20
            finally:
                await svc.shutdown()

    run(scenario())


def test_drop_corrupt_and_crash_recovery(tmp_path: Path) -> None:
    """Out-of-order drops, malformed NALs, and crashed .part.mp4 leftovers cannot break vault."""
    # 1. Bounded assembler under 50% missing fragments
    asm = Fmp4SegmentAssembler(max_pending=3)
    asm.feed(bytes([0, 1, 1, 1]) + b"ftypmoov")
    for seq in range(2, 30):
        # Send only frag 1 of 2 (50% loss!) -> inflight must never exceed max_pending
        asm.feed(bytes([0, seq, 2, 1]) + b"PARTIAL")
    assert len(asm._pending) <= 3
    assert asm.segments_dropped >= 20

    # 2. Recorder handles truncated/garbage H.264 packets without dying, then recovers on valid IDR
    frames = _h264_gops(12)
    vault = ChunkVault(tmp_path / "vault")
    rec = RecorderSession(
        vault=vault,
        device_id="be_corrupt_test",
        camera_name="Corrupt Test",
        profile="main",
        policy=RecorderPolicy(chunk_seconds=60, prefer_passthrough=True, max_total_mb=128),
    )
    try:
        rec.feed_h264_au(b"\x00\x00\x00\x01\x65BAD_GARBAGE_IDR", 0)
        rec.feed_h264_au(b"\xff\x00\x11", 9000)
        for blob, ts, _kf in frames:
            rec.feed_h264_au(blob, ts + 18000)
        time.sleep(0.2)
    finally:
        meta = rec.stop(timeout=10.0)
    assert meta is not None
    assert vault.verify_chain("be_corrupt_test")["intact"] is True

    # 3. Simulate dirty crash leftover .part.mp4 + .json.tmp and reboot ChunkVault
    dev_dir = vault.root / "be_corrupt_test" / meta["date"]
    leftover_part = dev_dir / ".crashed_chunk.part.mp4"
    leftover_tmp = dev_dir / "crashed_chunk.json.tmp"
    leftover_part.write_bytes(b"half_written_crash_bytes")
    leftover_tmp.write_text("{incomplete", encoding="utf-8")
    vault.shutdown()

    vault_rebooted = ChunkVault(tmp_path / "vault")
    try:
        assert not leftover_part.exists()
        assert not leftover_tmp.exists()
        assert vault_rebooted.verify_chain()["intact"] is True
        assert vault_rebooted.list_chunks()["chunk_count"] == 1
    finally:
        vault_rebooted.shutdown()
