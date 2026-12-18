"""Phase 1 tests: Zero-copy fMP4 passthrough, 30s RAM ring buffer, 2 fps ONNX vision, Digest & Watchdog."""

from __future__ import annotations

import asyncio
import io
import json
import os
from pathlib import Path
import struct
import time

import aiohttp
from aiohttp import web
import av
import numpy as np
from PIL import Image

from custom_components.ezykam.core.models import AuthSession
from custom_components.ezykam.core.webrtc import StreamProfile, StreamStats, parse_capabilities
from tests.support import make_client, ok, run, serve
from tools.probe_studio.recorder import (
    ChunkVault,
    RecorderPolicy,
    RecorderSession,
    SegmentRingBuffer,
    _count_mp4_moof_samples,
)
from tools.probe_studio.server import create_app
from tools.probe_studio.service import ProbeStudioService
from tools.probe_studio.vision import (
    CameraVisionWorker,
    Detection,
    VisionConfig,
    YoloOnnxDetector,
    render_annotated_jpeg,
)


def _fake_moof_segment(samples: int = 30, payload_bytes: int = 1024) -> bytes:
    """Build a synthetic ISO-BMFF styp+moof+trun blob for passthrough/ring tests."""
    trun = b"trun" + b"\x00\x00\x00\x01" + struct.pack(">I", samples)
    pad = b"x" * max(16, payload_bytes)
    return b"\x00\x00\x00\x18stypmsdh\x00\x00\x00\x00msdh" + trun + pad


def _video_frame(w: int = 320, h: int = 180, rgb=(160, 160, 160)) -> av.VideoFrame:
    img = Image.new("RGB", (w, h), rgb)
    return av.VideoFrame.from_image(img).reformat(width=w, height=h, format="yuv420p")


def test_segment_ring_buffer_zero_copy_and_frame_fallback(tmp_path: Path) -> None:
    init_blob = b"\x00\x00\x00\x1cftypmsdh\x00\x00\x00\x00msdhiso2moov"
    seg1 = _fake_moof_segment(samples=60, payload_bytes=2048)
    seg2 = _fake_moof_segment(samples=45, payload_bytes=2048)
    assert _count_mp4_moof_samples(seg1) == 60

    ring = SegmentRingBuffer(window_seconds=30.0, max_bytes=16 * 1024 * 1024)
    ring.feed_segment(init_blob, is_init=True)
    ring.feed_segment(seg1, is_init=False)
    ring.feed_segment(seg2, is_init=False)

    st = ring.status()
    assert st["mode"] == "zero_copy_fmp4"
    assert st["segment_count"] == 2
    assert st["buffered_frames"] == 105

    vault = ChunkVault(tmp_path / "vault")
    policy = RecorderPolicy(chunk_seconds=60, max_total_mb=128)
    meta = ring.flush_to_vault(
        vault=vault,
        policy=policy,
        device_id="be_bangali",
        camera_name="Bangali market cp",
        profile="main",
        trigger="ai_crowd_spike",
        width=2304,
        height=1296,
    )
    assert meta is not None
    assert meta["zero_copy"] is True
    assert meta["codec"] == "hevc_passthrough"
    assert meta["frames"] == 105
    assert meta["trigger"] == "ai_crowd_spike"

    mp4_path = vault.resolve_chunk("be_bangali", meta["date"], meta["filename"])
    assert mp4_path.read_bytes() == init_blob + seg1 + seg2
    assert (mp4_path.stat().st_mode & 0o777) == 0o600

    # H.264 decoded-frame ring fallback
    frame_ring = SegmentRingBuffer(window_seconds=30.0, fallback_fps=10.0)
    for i in range(4):
        frame_ring.feed_frame(_video_frame(rgb=(40 + i * 20, 120, 200)))
        time.sleep(0.11)
    assert frame_ring.status()["mode"] == "decoded_frame_ring"
    f_meta = frame_ring.flush_to_vault(
        vault=vault,
        policy=policy,
        device_id="be_counter",
        camera_name="Ho Counter",
        profile="main",
        trigger="manual_preroll",
    )
    assert f_meta is not None
    assert f_meta["zero_copy"] is False
    assert f_meta["codec"] == "libx264"
    with av.open(str(vault.resolve_chunk("be_counter", f_meta["date"], f_meta["filename"]))) as cont:
        assert sum(1 for _ in cont.decode(video=0)) >= 2


def test_recorder_session_zero_copy_fmp4_passthrough(tmp_path: Path) -> None:
    vault = ChunkVault(tmp_path / "vault")
    policy = RecorderPolicy(chunk_seconds=60, target_fps=5.0, prefer_passthrough=True)
    init_blob = b"\x00\x00\x00\x1cftypmsdh\x00\x00\x00\x00msdhiso2moov"
    seg_a = _fake_moof_segment(samples=50, payload_bytes=1500)
    seg_b = _fake_moof_segment(samples=40, payload_bytes=1500)

    rec = RecorderSession(
        vault=vault,
        device_id="be_hevc",
        camera_name="HO Outlet-2",
        profile="main",
        policy=policy,
        initial_width=2304,
        initial_height=1296,
        fmp4_init=init_blob,
    )
    try:
        assert rec.feed_fmp4_segment(seg_a, False) is True
        assert rec.feed_fmp4_segment(seg_b, False) is True
        # Decoded frames must be ignored once zero-copy passthrough is active
        assert rec.feed_frame(_video_frame()) is False
        time.sleep(0.15)
        st = rec.status()
        assert st["mode"] == "zero_copy_fmp4"
        assert st["zero_copy"] is True
        assert st["frames_encoded"] == 0
        meta = rec.stop()
    finally:
        if rec.is_running:
            rec.stop()

    assert meta is not None
    assert meta["zero_copy"] is True
    assert meta["codec"] == "hevc_passthrough"
    assert meta["frames"] == 90
    saved = vault.resolve_chunk("be_hevc", meta["date"], meta["filename"]).read_bytes()
    assert saved == init_blob + seg_a + seg_b


def test_vision_worker_qsr_zones_alerts_and_annotated_jpeg(tmp_path: Path) -> None:
    alerts: list[dict] = []

    def fake_det(bgr: np.ndarray, _c: float, _i: float):
        h, w = bgr.shape[:2]
        luma = float(np.mean(bgr))
        dets = [
            # Inside counter_zone [0.0, 0.0, 0.5, 0.6]
            Detection("person", 0, 0.91, [20, 20, 100, 120], [0.06, 0.1, 0.31, 0.66]),
            # Outside counter_zone -> floor queue
            Detection("person", 0, 0.85, [220, 100, 290, 175], [0.68, 0.55, 0.9, 0.97]),
            Detection("person", 0, 0.82, [250, 110, 310, 178], [0.78, 0.61, 0.96, 0.99]),
        ]
        return dets, 14.5, luma

    det_inst = YoloOnnxDetector(model_path=tmp_path / "missing.onnx")
    cfg = VisionConfig(
        target_fps=5.0,
        crowd_alert_threshold=3,
        after_hours_mode=True,
        alert_cooldown_seconds=5.0,
        counter_zone=[0.0, 0.0, 0.5, 0.6],
    )
    worker = CameraVisionWorker(
        device_id="be_counter",
        camera_name="Ho Counter",
        detector=det_inst,
        config=cfg,
        on_alert=alerts.append,
        detector_fn=fake_det,
    )
    try:
        bright = np.full((180, 320, 3), 180, dtype=np.uint8)
        res = worker.score_sync(bright)
        assert res["lights_on"] is True
        assert res["people_count"] == 3
        assert res["counter_staff_count"] == 1
        assert res["counter_staffed"] is True
        assert res["queue_count"] == 2
        assert set(res["active_alerts"]) == {"after_hours_person", "crowd_spike"}
        assert len(alerts) == 2

        jpg = render_annotated_jpeg(bright, res, counter_zone=cfg.counter_zone)
        im = Image.open(io.BytesIO(jpg))
        assert im.size == (320, 180)
    finally:
        worker.stop()

    # Verify real ONNX model loads cleanly when cached on disk
    default_det = YoloOnnxDetector()
    if default_det.model_path.is_file():
        assert default_det.model_loaded is True
        dets, ms, luma = default_det.infer_bgr(np.full((360, 640, 3), 120, dtype=np.uint8))
        assert ms > 0.0
        assert isinstance(dets, list)
        assert 115.0 <= luma <= 125.0


def test_phase1_http_routes_vision_preroll_digest_and_watchdog(tmp_path: Path) -> None:
    stream_starts = 0

    class _StubSession:
        def __init__(
            self,
            *,
            client,
            mqtt,
            router,
            camera,
            profile,
            on_video_frame,
            on_fmp4_segment=None,
            ice_transport_policy=None,
        ) -> None:
            nonlocal stream_starts
            stream_starts += 1
            self._attempt = stream_starts
            self.camera = camera
            self.on_video_frame = on_video_frame
            self.on_fmp4_segment = on_fmp4_segment
            self.resolved_profile = StreamProfile("main", 2, 4, 2304, 1296)
            self.capabilities = parse_capabilities(
                {
                    "skill": json.dumps(
                        {
                            "webrtc": 115,
                            "videos": [{"streamType": 2, "codecType": 4, "width": 2304, "height": 1296}],
                        }
                    )
                }
            )
            self.stats = StreamStats(
                profile=self.resolved_profile.as_dict(),
                ice_connection_state="connected",
                connection_state="connected",
                capabilities=self.capabilities.as_dict(),
            )
            self._task = None

        async def start(self, connect_timeout: float = 30.0):
            if self.on_fmp4_segment is not None:
                await self.on_fmp4_segment(b"\x00\x00\x00\x1cftypmsdh\x00\x00\x00\x00msdhiso2moov", True)
                await self.on_fmp4_segment(_fake_moof_segment(samples=60, payload_bytes=2048), False)
            await self.on_video_frame(_video_frame(320, 180, rgb=(160, 160, 160)))
            return self.stats

        async def collect_webrtc_stats(self) -> dict:
            return {"dc_bytes_received": 4096, "rtt_ms": 25.0}

        async def stop(self) -> None:
            pass

    class _StubMqtt:
        def __init__(self, **kw) -> None:
            self.username = f"web_{kw.get('msid', 'ms1')}"
            self.is_connected = False

        def subscribe(self, *_a, **_kw) -> None:
            pass

        async def start(self) -> None:
            self.is_connected = True

        async def wait_connected(self, timeout: float = 15.0) -> None:
            pass

        async def stop(self) -> None:
            self.is_connected = False

        def describe(self) -> dict:
            return {"connected": self.is_connected}

    async def scenario() -> None:
        async def cloud_handle(request: web.Request) -> web.Response:
            p = request.path
            if p == "/api/customized/common/homeList":
                return ok([{"gid": 1, "groupId": 1, "name": "Nirulas"}])
            if p == "/api/customized/common/roomList":
                return ok([{"devId": "be_bangali", "name": "Bangali market cp", "cloudOnline": True}])
            if p == "/api/customized/playback/shareList":
                return ok(
                    [
                        {
                            "devId": "be_bangali",
                            "dataPointInfo": {
                                "dps": {"109": "124835840|124186624|649216", "110": 1, "150": True}
                            },
                        }
                    ]
                )
            if p == "/api/customized/rtc/config":
                return ok(
                    {
                        "supportsWebrtc": True,
                        "protocolVersion": "2.2",
                        "p2pConfig": {"motoId": "m1", "ices": []},
                        "skill": json.dumps(
                            {"webrtc": 115, "videos": [{"streamType": 2, "codecType": 4, "width": 2304, "height": 1296}]}
                        ),
                    }
                )
            if p == "/api/hybrid/getMsid":
                return ok({"msid": "ms1", "password": "secret_password_hidden"})
            return ok({})

        cloud = web.Application()
        cloud.router.add_route("*", "/{tail:.*}", cloud_handle)
        session_file = tmp_path / ".session" / "ezykam_session.json"
        session_file.parent.mkdir(parents=True, exist_ok=True)
        session_file.write_text(
            json.dumps(
                AuthSession(
                    sid="SECRET_SSID_NEVER_LEAK",
                    csrf_token="csrf-1",
                    uid="u1",
                    client_id="c1",
                    dev_id_prefix="be",
                ).to_dict()
            ),
            encoding="utf-8",
        )

        async with serve(cloud) as cloud_url:
            svc = ProbeStudioService(
                session_path=session_file,
                frames_dir=tmp_path / ".session" / "frames",
                vault_dir=tmp_path / ".session" / "recordings",
                digest_dir=tmp_path / ".session" / "digests",
                detector=YoloOnnxDetector(model_path=tmp_path / "missing.onnx"),
                freeze_reconnect_s=0.6,
                max_watchdog_reconnects=1,
                client_factory=lambda auth=None, **_kw: make_client(cloud_url, auth=auth),
                mqtt_factory=lambda **kw: _StubMqtt(**kw),
                session_factory=lambda **kw: _StubSession(**kw),
            )
            app = create_app(svc)
            try:
                async with serve(app) as studio_url:
                    async with aiohttp.ClientSession() as http:
                        assert (await http.post(f"{studio_url}/api/auth/restore")).status == 200
                        assert (
                            await http.post(
                                f"{studio_url}/api/cameras/be_bangali/stream/start",
                                json={"profile": "main"},
                            )
                        ).status == 200

                        # Vision config + annotated snapshot
                        async with http.post(
                            f"{studio_url}/api/cameras/be_bangali/vision/config",
                            json={"after_hours_mode": True, "crowd_alert_threshold": 3, "target_fps": 2.0},
                        ) as r:
                            assert r.status == 200
                            assert (await r.json())["vision_config"]["after_hours_mode"] is True

                        async with http.get(
                            f"{studio_url}/api/cameras/be_bangali/vision/snapshot.jpg"
                        ) as r:
                            assert r.status == 200
                            jpg = await r.read()
                            assert Image.open(io.BytesIO(jpg)).size == (320, 180)

                        # Manual 30s RAM ring buffer zero-copy pre-roll flush
                        async with http.post(
                            f"{studio_url}/api/cameras/be_bangali/preroll/flush",
                            json={"trigger": "phase1_test"},
                        ) as r:
                            assert r.status == 200
                            clip = (await r.json())["clip"]
                            assert clip["zero_copy"] is True
                            assert clip["frames"] == 60

                        # Opening Digest generation + retrieval + traversal guard
                        async with http.post(
                            f"{studio_url}/api/digest/generate",
                            json={"kind": "opening", "sample_idle": False},
                        ) as r:
                            assert r.status == 200
                            digest = (await r.json())["digest"]
                            assert digest["kind"] == "opening"
                            assert digest["summary"]["total_cameras"] == 1
                            outlet = digest["outlets"][0]
                            assert outlet["verdict"] == "READY"
                            assert outlet["sd_storage"]["total_gb"] == 119.05
                            snap_url = outlet["snapshot_url"]

                        async with http.get(f"{studio_url}{snap_url}") as r:
                            assert r.status == 200
                            assert len(await r.read()) > 100

                        async with http.get(
                            f"{studio_url}/api/digest/..%2Fetc/passwd.json"
                        ) as r:
                            assert r.status in (400, 404)

                        async with http.post(
                            f"{studio_url}/api/digest/schedule",
                            json={"enabled": True, "opening_hhmm": "09:00", "closing_hhmm": "23:30"},
                        ) as r:
                            assert r.status == 200
                            assert (await r.json())["schedule"]["enabled"] is True

                        # Wait briefly so freeze watchdog reconnect triggers once (no new frames arrived)
                        await asyncio.sleep(2.4)
                        assert stream_starts >= 2
                        assert "SECRET_SSID_NEVER_LEAK" not in (
                            await (await http.get(f"{studio_url}/api/digest")).text()
                        )
            finally:
                await svc.shutdown()

    run(scenario())
