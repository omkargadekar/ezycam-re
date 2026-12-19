"""Tests for zero-copy H.264 RTP recording, HEVC decode gating, cached vault chain, and watchdog fixes."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
from pathlib import Path
import queue
import time
from types import SimpleNamespace
from typing import Any

import av
from PIL import Image

from custom_components.ezykam.core.models import AuthSession, Camera
from custom_components.ezykam.core.webrtc import (
    Fmp4SegmentAssembler,
    SessionRouter,
    StreamProfile,
    StreamStats,
    WebRtcSession,
)
from tests.support import make_client, ok, run
from tools.probe_studio.recorder import ChunkVault, RecorderPolicy, RecorderSession
from tools.probe_studio.service import ProbeStudioService
from tools.probe_studio.vision import YoloOnnxDetector


def _make_annexb_h264_frames(count: int = 24, width: int = 320, height: int = 180) -> list[tuple[bytes, int, bool]]:
    buf = io.BytesIO()
    cont = av.open(buf, mode="w", format="h264")
    st = cont.add_stream("libx264", rate=12)
    st.width, st.height, st.pix_fmt = width, height, "yuv420p"
    st.options = {"g": "12", "preset": "ultrafast", "tune": "zerolatency"}
    for i in range(count):
        img = Image.new("RGB", (width, height), (i * 10 % 255, 80, 180))
        fr = av.VideoFrame.from_image(img).reformat(width=width, height=height, format="yuv420p")
        fr.pts = i
        for pkt in st.encode(fr):
            cont.mux(pkt)
    for pkt in st.encode(None):
        cont.mux(pkt)
    cont.close()

    in_cont = av.open(io.BytesIO(buf.getvalue()), format="h264")
    out: list[tuple[bytes, int, bool]] = []
    for idx, pkt in enumerate(in_cont.demux(in_cont.streams.video[0])):
        if pkt.size:
            out.append((bytes(pkt), idx * 7500, bool(pkt.is_keyframe)))
    in_cont.close()
    return out


def test_recorder_zero_copy_h264_passthrough_and_idr_rotation(tmp_path: Path) -> None:
    frames = _make_annexb_h264_frames(count=24)
    assert len(frames) == 24
    # First chunk intentionally starts with a non-IDR frame if we skip idx 0; recorder must wait for IDR
    vault = ChunkVault(tmp_path / "vault")
    policy = RecorderPolicy(chunk_seconds=5, prefer_passthrough=True, max_total_mb=128)
    rec = RecorderSession(
        vault=vault,
        device_id="be_h264_cam",
        camera_name="Ho Counter",
        profile="main",
        policy=policy,
    )
    try:
        # Feed P-frame first -> skipped cleanly until first IDR (idx 0 or 12)
        assert rec.feed_h264_au(frames[1][0], frames[1][1]) is True
        # Feed first GOP (0..11)
        for blob, ts, _kf in frames[:12]:
            rec.feed_h264_au(blob, ts)
        time.sleep(0.15)
        rec.rotate_now()
        # Feed second GOP (12..23) -> rotates cleanly on IDR at idx 12
        for blob, ts, _kf in frames[12:]:
            rec.feed_h264_au(blob, ts)
        time.sleep(0.15)
        st = rec.status()
        assert st["mode"] == "zero_copy_h264"
        assert st["zero_copy"] is True
    finally:
        last_meta = rec.stop(timeout=10.0)
        vault.shutdown()

    assert last_meta is not None
    listing = vault.list_chunks("be_h264_cam")
    assert listing["chunk_count"] == 2
    audit = vault.verify_chain("be_h264_cam")
    assert audit["intact"] is True
    assert audit["verified_chunks"] == 2

    total_decoded = 0
    for ch in listing["chunks"]:
        assert ch["zero_copy"] is True
        assert ch["codec"] == "h264_passthrough"
        path = vault.resolve_chunk(ch["device_id"], ch["date"], ch["filename"])
        assert ch["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        with av.open(str(path)) as cont:
            decoded = sum(1 for _ in cont.decode(video=0))
            assert decoded >= 1
            total_decoded += decoded
    assert total_decoded == 24


def test_chunk_vault_get_chain_status_defers_large_vault(tmp_path: Path) -> None:
    vault = ChunkVault(tmp_path / "vault")
    try:
        dev_dir = vault.root / "cam1" / "2026-12-19"
        dev_dir.mkdir(parents=True, exist_ok=True)
        mp4 = dev_dir / "20261219-000001_chunk_0001.mp4"
        payload = b"0" * (2 * 1024 * 1024)  # 2 MiB
        mp4.write_bytes(payload)
        sha = hashlib.sha256(payload).hexdigest()
        mp4.with_name(f"{mp4.name}.json").write_text(
            json.dumps(
                {
                    "device_id": "cam1",
                    "seq": 1,
                    "sha256": sha,
                    "prev_sha256": "GENESIS",
                    "chain_hash": hashlib.sha256(f"GENESIS:{sha}".encode()).hexdigest(),
                }
            ),
            encoding="utf-8",
        )

        # Below threshold: runs real verification
        full = vault.get_chain_status(max_age_s=0.0, max_full_verify_mb=5.0)
        assert full["intact"] is True
        assert not full.get("deferred_full_hash")

        # Above threshold: defers expensive full-disk re-hash
        deferred = vault.get_chain_status(max_age_s=0.0, max_full_verify_mb=1.0)
        assert deferred["intact"] is True
        assert deferred.get("deferred_full_hash") is True
        assert deferred["total_chunks"] == 1
    finally:
        vault.shutdown()


def test_webrtc_decode_gating_and_h264_receiver_tap(monkeypatch) -> None:
    async def scenario() -> None:
        cam = Camera(device_id="be_test", name="Test", online=True, product_id="p1")
        monkeypatch.setattr(
            "custom_components.ezykam.core.webrtc.decode_fmp4_segment",
            lambda _init, _seg: [SimpleNamespace(width=640, height=360)],
        )

        frames_out: list[Any] = []
        segs_out: list[tuple[bytes, bool]] = []
        aus_out: list[tuple[bytes, int]] = []

        sess = WebRtcSession(
            client=make_client("https://mock.local"),
            mqtt=SimpleNamespace(),  # type: ignore[arg-type]
            router=SessionRouter(),
            camera=cam,
            allow_hevc=True,
            decode_video_frames=False,
            on_video_frame=lambda f: frames_out.append(f),
            on_fmp4_segment=lambda b, init: segs_out.append((b, init)),
            on_h264_au=lambda b, ts: aus_out.append((b, ts)),
        )
        sess._fmp4_assembler = Fmp4SegmentAssembler()
        await sess._handle_fmp4_chunk(bytes([0, 1, 1, 1]) + b"ftyp" + b"moov")
        await sess._handle_fmp4_chunk(bytes([0, 2, 1, 1]) + b"moof" + b"mdat")
        assert len(segs_out) == 2
        assert len(frames_out) == 0  # Decode skipped cleanly
        assert sess.stats.last_media_at > 0

        # Toggle sparse HEVC decode via set_decode_policy
        sess.set_decode_policy(decode_video_frames=False, hevc_decode_interval_s=10.0)
        await sess._handle_fmp4_chunk(bytes([0, 3, 1, 1]) + b"moof" + b"mdat2")
        assert len(frames_out) == 1
        # Next immediate segment within 10s interval is skipped
        await sess._handle_fmp4_chunk(bytes([0, 4, 1, 1]) + b"moof" + b"mdat3")
        assert len(frames_out) == 1

        # Test H.264 receiver tap skipping decoder queue when decode_video_frames=False
        dec_q: queue.Queue = queue.Queue()
        fake_rx = SimpleNamespace(_RTCRtpReceiver__decoder_queue=dec_q)
        sess._pc = SimpleNamespace(getTransceivers=lambda: [SimpleNamespace(kind="video", receiver=fake_rx)])
        sess._use_hevc_datachannel = False
        sess._hook_h264_receiver()
        dec_q.put(("h264", SimpleNamespace(data=b"\x00\x00\x00\x01\x65abc", timestamp=9000)))
        assert len(aus_out) == 1
        assert dec_q.qsize() == 0  # Skipped decoder!
        # Shutdown None sentinel must pass through to unblock decoder_worker
        dec_q.put(None)
        assert dec_q.qsize() == 1
        await sess.client.close()

    run(scenario())


def test_watchdog_reconnects_immediately_on_closed_pc_and_resets_after_healthy_run(tmp_path: Path) -> None:
    starts: list[SimpleNamespace] = []

    class _FakeSession:
        def __init__(self, *, camera, on_video_frame, on_fmp4_segment=None, **_kw) -> None:
            self.camera = camera
            self.on_video_frame = on_video_frame
            self.on_fmp4_segment = on_fmp4_segment
            self.resolved_profile = StreamProfile("main", 2, 4, 2304, 1296)
            self.capabilities = None
            self.stats = StreamStats(profile=self.resolved_profile.as_dict(), connection_state="connected")
            self._pc = SimpleNamespace(connectionState="connected")
            starts.append(self)

        async def start(self, connect_timeout: float = 30.0):
            if self.on_fmp4_segment is not None:
                await self.on_fmp4_segment(b"\x00\x00\x00\x1cftypmsdhmoov", True)
                await self.on_fmp4_segment(b"\x00\x00\x00\x10moofmdat", False)
            return self.stats

        async def collect_webrtc_stats(self) -> dict:
            return {"dc_bytes_received": 1024, "rtt_ms": 20.0}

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
        from aiohttp import web
        from tests.support import serve

        cloud = web.Application()
        async def _cloud_ok(request):
            if request.path == "/api/hybrid/getMsid":
                return ok({"msid": "ms1", "password": "pw"})
            return ok([])
        cloud.router.add_route("*", "/{tail:.*}", _cloud_ok)
        session_file = tmp_path / "sess.json"
        session_file.write_text(
            json.dumps(AuthSession(sid="s", csrf_token="", uid="u", client_id="c", dev_id_prefix="be").to_dict()),
            encoding="utf-8",
        )
        async with serve(cloud) as cloud_url:
            svc = ProbeStudioService(
                session_path=session_file,
                frames_dir=tmp_path / "frames",
                vault_dir=tmp_path / "vault",
                detector=YoloOnnxDetector(model_path=tmp_path / "missing.onnx"),
                freeze_reconnect_s=30.0,
                max_watchdog_reconnects=1,
                client_factory=lambda auth=None, **_kw: make_client(cloud_url, auth=auth),
                mqtt_factory=lambda **kw: _FakeMqtt(),
                session_factory=lambda **kw: _FakeSession(**kw),
            )
            svc._client = make_client(cloud_url, auth=AuthSession(sid="s", csrf_token="", uid="u", client_id="c", dev_id_prefix="be"))
            cam = Camera(device_id="be_hevc", name="Outlet", online=True, product_id="p1")
            from custom_components.ezykam.core.discovery import DiscoveryResult
            svc.discovery = DiscoveryResult(homes=[], cameras=[cam])
            try:
                await svc.start_stream("be_hevc", decode_video_frames=False)
                assert len(starts) == 1
                # Simulate remote peer closing connection (like Ezykam ~10m HEVC disconnect)
                # Even though freeze_reconnect_s is 30.0s, watchdog must react immediately on pc=closed!
                starts[0]._pc.connectionState = "closed"
                await asyncio.sleep(2.6)
                assert len(starts) >= 2
                st = svc.streams["be_hevc"]
                assert st.watchdog_reconnects == 1
                # Simulate sustained healthy media past reset window (>300s) -> counter resets to 0
                st.started_at_monotonic = time.monotonic() - 350.0
                st.last_media_monotonic = time.monotonic()
                await asyncio.sleep(1.3)
                assert st.watchdog_reconnects == 0
            finally:
                await svc.shutdown()

    run(scenario())
