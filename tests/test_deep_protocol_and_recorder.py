"""Comprehensive tests for extended Ezykam protocol, FPS limiter & chunked vault recorder."""

from __future__ import annotations

import asyncio
from fractions import Fraction
import json
import os
from pathlib import Path
import time
import zlib

import aiohttp
from aiohttp import web
import av
from PIL import Image
import pytest

from custom_components.ezykam.core.models import AuthSession, Camera
from custom_components.ezykam.core.mqtt import (
    PROTOCOL_COMMAND,
    SignalingChannel,
    build_envelope,
    low_power_status_topic,
    low_power_wakeup_payload,
    low_power_wakeup_topic,
)
from custom_components.ezykam.core.webrtc import (
    CODEC_HEVC,
    Fmp4SegmentAssembler,
    PROFILE_MAIN,
    PROFILE_SUB,
    SessionRouter,
    WebRtcSession,
    parse_capabilities,
    query_sd_records_jarvis,
    query_sd_records_mqtt,
    resolve_profile,
)
from tests.support import err, make_client, ok, run, serve
from tools.probe_studio.recorder import (
    ChunkVault,
    FpsRateLimiter,
    RecorderPolicy,
    RecorderSession,
)
from tools.probe_studio.server import create_app
from tools.probe_studio.service import ProbeStudioService


def _video_frame(w: int = 320, h: int = 180, *, pts: int | None = None, rgb=(40, 120, 220)) -> av.VideoFrame:
    img = Image.new("RGB", (w, h), rgb)
    vf = av.VideoFrame.from_image(img).reformat(width=w, height=h, format="yuv420p")
    if pts is not None:
        vf.pts = pts
        vf.time_base = Fraction(1, 1000)
    return vf


# ---------------------------------------------------------------------------
# 1. Core protocol extensions
# ---------------------------------------------------------------------------


def test_parse_capabilities_decodes_bitmask_and_flags() -> None:
    cfg = {
        "supportsPtz": True,
        "supportWebrtcRecord": True,
        "audioAttributes": {"callMode": [1, 2]},
        "skill": json.dumps(
            {
                "webrtc": 115,  # 0b1110011 -> bit4=1(speaker), bit5=1(clarity), bit6=1(record)
                "lowPower": 0,
                "videos": [
                    {"streamType": 2, "codecType": 4, "width": 2304, "height": 1296},
                    {"streamType": 4, "codecType": 2, "width": 640, "height": 360},
                ],
            }
        ),
    }
    caps = parse_capabilities(cfg)
    assert caps.is_speaker is True
    assert caps.support_clarity is True
    assert caps.support_webrtc_record is True
    assert caps.supports_ptz is True
    assert caps.has_hevc is True
    assert caps.all_h264 is False
    assert caps.call_modes == [1, 2]

    # Backward compatibility default vs HEVC opt-in
    assert resolve_profile(cfg, PROFILE_MAIN).name == PROFILE_SUB
    hevc_main = resolve_profile(cfg, PROFILE_MAIN, require_h264=False)
    assert hevc_main.name == PROFILE_MAIN
    assert hevc_main.codec_type == CODEC_HEVC


def test_low_power_wakeup_crc32_matches_portal_algorithm() -> None:
    key = "testLocalKey1234"
    crc = zlib.crc32(key.encode("utf-8")) & 0xFFFFFFFF
    hex_str = format(crc, "x")
    expected = bytes(int(hex_str[i : i + 2], 16) for i in range(0, len(hex_str), 2))
    assert low_power_wakeup_payload(key) == expected
    assert low_power_wakeup_topic("dev123") == "m/w/dev123"
    assert low_power_status_topic("dev123") == "smart/decrypt/in/dev123"
    assert low_power_status_topic("sub1", parent_id="gw1") == "smart/decrypt/in/gw1"


def test_fmp4_assembler_reassembles_out_of_order_and_bounds_pending() -> None:
    asm = Fmp4SegmentAssembler(max_pending=2)
    init_blob = b"ftypmsdh" + b"\x00" * 16 + b"moov" + b"payload"
    c0 = bytes([0, 1, 1, 1]) + init_blob
    res0 = asm.feed(c0)
    assert res0 == (True, init_blob)
    assert asm.init_segment == init_blob

    # Out-of-order 3-part media segment (3, 1, 2)
    assert asm.feed(bytes([0, 2, 3, 3]) + b"CCC") is None
    assert asm.feed(bytes([0, 2, 3, 1]) + b"AAA") is None
    assert asm.feed(bytes([0, 2, 3, 2]) + b"BBB") == (False, b"AAABBBCCC")

    # Dropping incomplete older segments when exceeding max_pending=2
    asm.feed(bytes([0, 10, 2, 1]) + b"x")
    asm.feed(bytes([0, 11, 2, 1]) + b"y")
    asm.feed(bytes([0, 12, 2, 1]) + b"z")
    assert asm.segments_dropped == 1


def test_client_extended_endpoints_and_ptz_validation() -> None:
    async def scenario() -> None:
        recorded: list[tuple[str, dict]] = []

        async def handle(request: web.Request) -> web.Response:
            body = await request.json() if request.can_read_body else {}
            recorded.append((request.path, body))
            if request.path == "/api/cloud/date/list":
                return err("UNKNOWN", status=501)
            if request.path == "/api/customized/video/list":
                return ok({})
            if request.path == "/api/cloud/event":
                return ok({"customConfigAIAlgorithmVOList": [], "totalConfigAIAlgorithmVOList": []})
            return ok({"echo": request.path, "body": body})

        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", handle)
        auth = AuthSession(
            sid="secret_ssid_value",
            csrf_token="csrf-1",
            uid="u1",
            client_id="c1",
            dev_id_prefix="be",
        )

        async with serve(app) as url:
            async with make_client(url, auth=auth) as client:
                with pytest.raises(ValueError):
                    await client.ptz_control("be123", "INVALID_DIR")

                await client.ptz_control("be123", "left")
                await client.ptz_stop("be123")
                await client.jarvis_sd_list("be123", year=2026, month=12, day=17)
                assert await client.cloud_video_list("be123", day_start_ms=1000) == {}
                await client.cloud_events("be123")
                await client.message_list("be123", start_time=10, end_time=20)

        assert ("/api/customized/ptz/control", {"devId": "be123", "direction": "LEFT"}) in recorded
        assert ("/api/customized/ptz/stop", {"devId": "be123"}) in recorded

    run(scenario())


def test_query_sd_records_mqtt_handles_multipage_and_res_codes() -> None:
    async def scenario() -> None:
        router = SessionRouter()
        sent: list[dict] = []

        class _FakeMqtt:
            username = "web_msid_1"

            async def publish(self, topic: str, payload: str, qos: int = 1) -> None:
                env = json.loads(payload)
                sent.append(env)
                hdr = env["data"]["header"]
                sid = hdr["sessionid"]
                tid = hdr["tid"]
                if hdr["to"] == "be_with_sd":
                    for pg, clips in [
                        (0, [{"st": 100, "ed": 200}]),
                        (1, [{"st": 300, "ed": 400}]),
                    ]:
                        resp = json.loads(
                            build_envelope(
                                protocol=PROTOCOL_COMMAND,
                                pv="2.2",
                                header={
                                    "from": "be_with_sd",
                                    "to": "msid_1",
                                    "sessionid": sid,
                                    "tid": tid,
                                },
                                msg_type="recordQueryByDay",
                                msg={"resCode": 0, "pageId": pg, "totalPageNum": 1, "files": clips},
                            )
                        )
                        await router.dispatch("/av/u/msid_1", resp)
                else:
                    resp = json.loads(
                        build_envelope(
                            protocol=PROTOCOL_COMMAND,
                            pv="2.2",
                            header={
                                "from": "be_no_sd",
                                "to": "msid_1",
                                "sessionid": sid,
                                "tid": tid,
                            },
                            msg_type="recordQueryByDay",
                            msg={"resCode": -23},
                        )
                    )
                    await router.dispatch("/av/u/msid_1", resp)

        class _FakeClient:
            async def rtc_config(self, dev_id: str) -> dict:
                return {"protocolVersion": "2.2", "p2pConfig": {"motoId": "m1"}}

        cam_ok = Camera(device_id="be_with_sd", name="Cam SD")
        cam_empty = Camera(device_id="be_no_sd", name="Cam NoSD")

        res_ok = await query_sd_records_mqtt(
            _FakeClient(), _FakeMqtt(), router, cam_ok, year=2026, month=12, day=17
        )
        assert res_ok["supported"] is True
        assert res_ok["pages"] == 2
        assert len(res_ok["files"]) == 2

        res_no_sd = await query_sd_records_mqtt(
            _FakeClient(), _FakeMqtt(), router, cam_empty, year=2026, month=12, day=17
        )
        assert res_no_sd["supported"] is False
        assert res_no_sd["res_code"] == -23

    run(scenario())


# ---------------------------------------------------------------------------
# 2. FPS Rate Limiter & Zero-Leakage Chunked Recorder
# ---------------------------------------------------------------------------


def test_fps_rate_limiter_handles_passthrough_wall_and_pts_bursts() -> None:
    # Native passthrough allows all frames
    native = FpsRateLimiter(0)
    assert all(native.allow(now=10.0 + i * 0.001) for i in range(10))

    # Wall clock throttle: 5 fps -> min interval 0.2s
    wall = FpsRateLimiter(5.0)
    accepted = [wall.allow(now=10.0 + i * 0.05) for i in range(20)]  # 1.0s at 20Hz input
    assert sum(accepted) == 5

    # Batch fMP4 burst with 2s of PTS frames delivered in 1ms wall clock -> 5 fps ~ 10 frames!
    burst = FpsRateLimiter(5.0)
    burst_hits = 0
    for i in range(50):
        vf = _video_frame(64, 64, pts=i * 40)  # 25 fps * 2s
        if burst.allow(vf, now=100.0 + i * 0.0001):
            burst_hits += 1
    assert 9 <= burst_hits <= 11


def test_active_stream_state_live_fps_handles_fmp4_bursts() -> None:
    from tools.probe_studio.service import ActiveStreamState

    state = ActiveStreamState(
        device_id="be1",
        camera_name="HEVC",
        requested_profile="main",
        force_relay=False,
        session=None,  # type: ignore[arg-type]
    )
    now = time.monotonic()
    state.first_frame_monotonic = now - 1.5
    for i in range(15):
        state.frame_timestamps.append(now + i * 0.00002)
    fps = state.live_fps
    assert 5.0 <= fps <= 60.0


def test_chunk_vault_recorder_creates_playable_fmp4_rotates_and_enforces_retention(tmp_path: Path) -> None:
    vault = ChunkVault(tmp_path / "vault")
    # Simulate crashed leftover partial file -> must be purged on init
    orphan = vault.root / "cam1" / "2026-12-17" / ".leftover.part.mp4"
    orphan.parent.mkdir(parents=True, exist_ok=True)
    orphan.write_bytes(b"corrupt")
    vault2 = ChunkVault(tmp_path / "vault")
    assert not orphan.exists()

    # Verify strict 0o700 vault root perms
    assert (vault2.root.stat().st_mode & 0o777) == 0o700

    policy = RecorderPolicy(chunk_seconds=5, target_fps=10.0, max_total_mb=16, max_age_hours=24)
    rec = RecorderSession(
        vault=vault2,
        device_id="be_cam_secret_s_sid_safe",
        camera_name="HO Counter SecretTokenCheck",
        profile="main",
        policy=policy,
    )

    # Feed chunk #1 (320x180) -> manual rotate -> chunk #2 (640x360) resolution switch!
    for i in range(8):
        rec.feed_frame(_video_frame(320, 180, pts=i * 100))
        time.sleep(0.025)
    time.sleep(0.15)
    rec.rotate_now()
    for i in range(8):
        rec.feed_frame(_video_frame(640, 360, pts=(i + 10) * 100))
        time.sleep(0.025)

    completed = rec.stop(timeout=10.0)
    assert completed is not None
    listing = vault2.list_chunks("be_cam_secret_s_sid_safe")
    assert listing["chunk_count"] == 2

    for item in listing["chunks"]:
        chunk_path = vault2.resolve_chunk(item["device_id"], item["date"], item["filename"])
        assert chunk_path.is_file()
        assert (chunk_path.stat().st_mode & 0o777) == 0o600
        assert item["sha256"] and len(item["sha256"]) == 64
        # Verify MP4 chunk actually opens & decodes cleanly with PyAV!
        with av.open(str(chunk_path)) as cont:
            decoded = sum(1 for _ in cont.decode(video=0))
            assert decoded >= 1

    # Path traversal protection
    with pytest.raises(ValueError):
        vault2.resolve_chunk("../etc", "2026-12-17", "passwd.mp4")
    with pytest.raises(ValueError):
        vault2.resolve_chunk("be_cam_secret_s_sid_safe", "2026-12-17", "../../secret.mp4")

    # Retention pruning by age
    old_chunk = listing["chunks"][-1]
    old_path = vault2.resolve_chunk(old_chunk["device_id"], old_chunk["date"], old_chunk["filename"])
    very_old = time.time() - 72 * 3600
    os.utime(old_path, (very_old, very_old))
    evicted = vault2.enforce_retention(RecorderPolicy(max_age_hours=24))
    assert evicted == 1
    assert vault2.list_chunks("be_cam_secret_s_sid_safe")["chunk_count"] == 1


# ---------------------------------------------------------------------------
# 3. Probe Studio End-to-End HTTP Verification of Upgraded Endpoints
# ---------------------------------------------------------------------------


def test_probe_studio_fps_recorder_ptz_and_history_http_flow(tmp_path: Path) -> None:
    class _StubSession:
        def __init__(self, *, client, mqtt, router, camera, profile, on_video_frame, ice_transport_policy=None) -> None:
            from custom_components.ezykam.core.webrtc import StreamProfile, StreamStats

            self.camera = camera
            self.on_video_frame = on_video_frame
            self.resolved_profile = StreamProfile(profile, 2 if profile == "main" else 4, 2, 640, 360)
            self.capabilities = parse_capabilities(
                {
                    "supportsPtz": True,
                    "skill": json.dumps(
                        {
                            "webrtc": 115,
                            "videos": [
                                {"streamType": 2, "codecType": 2, "width": 640, "height": 360},
                                {"streamType": 4, "codecType": 2, "width": 640, "height": 360},
                            ],
                        }
                    ),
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
            async def _pump():
                for i in range(40):
                    await self.on_video_frame(_video_frame(320, 180, pts=i * 50))
                    await asyncio.sleep(0.03)

            self._task = asyncio.create_task(_pump())
            return self.stats

        async def set_clarity(self, hd: bool) -> dict:
            return {"resCode": 0}

        async def set_speaker(self, enabled: bool) -> dict:
            return {"resCode": 0}

        async def collect_webrtc_stats(self) -> dict:
            return {"video_packets": 100, "video_bytes": 50000, "rtt_ms": 22.5}

        async def stop(self) -> None:
            if self._task:
                self._task.cancel()
                try:
                    await self._task
                except asyncio.CancelledError:
                    pass

    class _StubMqtt:
        def __init__(self, **kw) -> None:
            self.username = f"web_{kw.get('msid', 'ms1')}"
            self.is_connected = False
            self._on_message = kw.get("on_message")

        def subscribe(self, topic: str, qos: int = 1) -> None:
            pass

        async def start(self) -> None:
            self.is_connected = True

        async def wait_connected(self, timeout: float = 15.0) -> None:
            pass

        async def stop(self) -> None:
            self.is_connected = False

        def describe(self) -> dict:
            return {"connected": self.is_connected}

        async def publish(self, topic: str, payload: str, qos: int = 1) -> None:
            env = json.loads(payload)
            hdr = env["data"]["header"]
            if hdr.get("type") == "recordQueryByDay" and self._on_message:
                resp = json.loads(
                    build_envelope(
                        protocol=PROTOCOL_COMMAND,
                        pv="2.2",
                        header={
                            "from": hdr["to"],
                            "to": hdr["from"],
                            "sessionid": hdr["sessionid"],
                            "tid": hdr["tid"],
                        },
                        msg_type="recordQueryByDay",
                        msg={"resCode": -23},
                    )
                )
                await self._on_message("/av/u/ms1", resp)

    async def scenario() -> None:
        async def cloud_handle(request: web.Request) -> web.Response:
            p = request.path
            if p == "/api/customized/common/homeList":
                return ok([{"gid": 100000001, "groupId": 100000001, "name": "HQ"}])
            if p == "/api/customized/common/roomList":
                return ok([{"devId": "be_cam1", "name": "Counter PTZ", "cloudOnline": True}])
            if p == "/api/customized/playback/shareList":
                return ok(
                    [
                        {
                            "devId": "be_cam1",
                            "dataPointInfo": {
                                "dps": {
                                    "109": "124835840|124186624|649216",
                                    "110": 1,
                                    "150": True,
                                    "151": "2",
                                }
                            },
                        }
                    ]
                )
            if p == "/api/customized/rtc/config":
                return ok(
                    {
                        "supportsWebrtc": True,
                        "supportsPtz": True,
                        "supportWebrtcRecord": True,
                        "protocolVersion": "2.2",
                        "p2pConfig": {"motoId": "m1", "ices": []},
                        "skill": json.dumps(
                            {
                                "webrtc": 115,
                                "videos": [
                                    {"streamType": 2, "codecType": 2, "width": 640, "height": 360},
                                    {"streamType": 4, "codecType": 2, "width": 640, "height": 360},
                                ],
                            }
                        ),
                    }
                )
            if p == "/api/hybrid/getMsid":
                return ok({"msid": "ms1", "password": "secret_mqtt_password"})
            if p == "/api/cloud/date/list":
                return err("UNKNOWN", status=501)
            return ok({})

        cloud = web.Application()
        cloud.router.add_route("*", "/{tail:.*}", cloud_handle)
        session_file = tmp_path / ".session" / "ezykam_session.json"
        session_file.parent.mkdir(parents=True, exist_ok=True)
        session_file.write_text(
            json.dumps(
                AuthSession(
                    sid="SECRET_SSID_SHOULD_NOT_LEAK",
                    csrf_token="csrf-secret",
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
                client_factory=lambda auth=None, **_kw: make_client(cloud_url, auth=auth),
                mqtt_factory=lambda **kw: _StubMqtt(**kw),
                session_factory=lambda **kw: _StubSession(**kw),
            )
            app = create_app(svc)
            try:
                async with serve(app) as studio_url:
                    async with aiohttp.ClientSession() as http:
                        async with http.post(f"{studio_url}/api/auth/restore") as r:
                            assert r.status == 200

                        async with http.post(
                            f"{studio_url}/api/cameras/be_cam1/stream/start",
                            json={"profile": "main", "target_fps": 10},
                        ) as r:
                            assert r.status == 200

                        async with http.post(
                            f"{studio_url}/api/cameras/be_cam1/fps",
                            json={"target_fps": 5},
                        ) as r:
                            assert r.status == 200
                            assert (await r.json())["telemetry"]["target_fps"] == 5.0

                        async with http.post(
                            f"{studio_url}/api/cameras/be_cam1/clarity",
                            json={"clarity": "sub"},
                        ) as r:
                            assert r.status == 200

                        async with http.post(
                            f"{studio_url}/api/cameras/be_cam1/ptz/move",
                            json={"direction": "UP", "auto_stop_s": 0},
                        ) as r:
                            assert r.status == 200
                        async with http.post(
                            f"{studio_url}/api/cameras/be_cam1/ptz/move",
                            json={"direction": "BOGUS"},
                        ) as r:
                            assert r.status == 400
                        async with http.post(f"{studio_url}/api/cameras/be_cam1/ptz/stop") as r:
                            assert r.status == 200

                        # Policy & Chunk Recorder round-trip
                        async with http.post(
                            f"{studio_url}/api/recorder/policy",
                            json={"chunk_seconds": 15, "target_fps": 10, "max_total_mb": 256, "max_age_hours": 12},
                        ) as r:
                            assert r.status == 200
                        async with http.post(f"{studio_url}/api/cameras/be_cam1/record/start") as r:
                            assert r.status == 200
                        await asyncio.sleep(0.35)
                        async with http.post(f"{studio_url}/api/cameras/be_cam1/record/stop") as r:
                            assert r.status == 200
                            comp = (await r.json())["completed"]
                            assert comp and comp["filename"].endswith(".mp4")

                        async with http.get(f"{studio_url}/api/recordings") as r:
                            assert r.status == 200
                            vault_data = await r.json()
                            assert vault_data["vault"]["chunk_count"] == 1
                            play_url = vault_data["vault"]["chunks"][0]["play_url"]

                        async with http.get(f"{studio_url}{play_url}") as r:
                            assert r.status == 200
                            mp4_bytes = await r.read()
                            assert b"ftyp" in mp4_bytes[:64]

                        # Path traversal guard returns 400/404, never leaks
                        async with http.get(
                            f"{studio_url}/api/recordings/..%2Fetc/2026-12-17/passwd.mp4"
                        ) as r:
                            assert r.status in (400, 404)

                        async with http.post(f"{studio_url}/api/recordings/purge", json={}) as r:
                            assert r.status == 200
                            assert (await r.json())["deleted"] == 1

                        async with http.post(
                            f"{studio_url}/api/cameras/be_cam1/history",
                            json={"date": "2026-12-17"},
                        ) as r:
                            assert r.status == 200
                            hist = (await r.json())["history"]
                            assert hist["sd_mqtt"]["res_code"] == -23
                            assert hist["cloud_dates"]["ok"] is False
                            assert hist["sd_storage"]["total_kb"] == 124835840
                            assert hist["sd_storage"]["total_gb"] == 119.05
                            assert hist["sd_storage"]["status_code"] == 1
                            assert hist["sd_storage"]["record_enabled"] is True
                            assert hist["jarvis_sd"]["ok"] is False

                        async with http.get(f"{studio_url}/api/report.json") as r:
                            report_text = await r.text()
                            assert "SECRET_SSID_SHOULD_NOT_LEAK" not in report_text
                            assert "secret_mqtt_password" not in report_text
            finally:
                await svc.shutdown()

    run(scenario())


def test_client_forwards_unquoted_raw_cookie_for_rfc6265_quoted_sid() -> None:
    async def scenario() -> None:
        captured: list[tuple[str | None, str | None]] = []

        async def handle(request: web.Request) -> web.Response:
            captured.append((request.headers.get("cookie"), request.headers.get("s-sid")))
            return ok([])

        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", handle)
        auth = AuthSession(
            sid="token/with+reserved=chars==",
            csrf_token="csrf/token=1",
            uid="u1",
            client_id="c1",
            dev_id_prefix="be",
        )
        async with serve(app) as url:
            async with make_client(url, auth=auth) as client:
                await client.homes()

        assert captured
        cookie_hdr, sid_hdr = captured[0]
        assert sid_hdr == "token/with+reserved=chars=="
        assert cookie_hdr is not None
        assert "s-sid=token/with+reserved=chars==" in cookie_hdr
        assert '"token/with+reserved=chars=="' not in cookie_hdr

    run(scenario())


def test_query_sd_records_jarvis_allocate_list_close_and_replay_session() -> None:
    from aiortc import RTCPeerConnection, RTCSessionDescription

    async def scenario() -> None:
        calls: list[tuple[str, dict]] = []
        answerer_pcs: list[RTCPeerConnection] = []

        async def handle(request: web.Request) -> web.Response:
            body = await request.json() if request.can_read_body else {}
            p = request.path
            calls.append((p, body))
            if p == "/api/customized/rtc/config":
                return ok(
                    {
                        "supportsWebrtc": True,
                        "supportWebrtcRecord": True,
                        "protocolVersion": "2.2",
                        "p2pConfig": {"motoId": "m1", "auth": "a1", "ices": []},
                        "skill": json.dumps(
                            {
                                "webrtc": 115,
                                "videos": [
                                    {"streamType": 2, "codecType": 4, "width": 2304, "height": 1296},
                                    {"streamType": 4, "codecType": 2, "width": 640, "height": 360},
                                ],
                            }
                        ),
                    }
                )
            if p == "/api/jarvis/sd/allocate":
                pc = RTCPeerConnection()
                answerer_pcs.append(pc)
                offer = RTCSessionDescription(sdp=body["value"], type="offer")
                await pc.setRemoteDescription(offer)
                answer = await pc.createAnswer()
                await pc.setLocalDescription(answer)
                return ok({"answer": {"type": "answer", "value": pc.localDescription.sdp}})
            if p == "/api/jarvis/sd/list":
                return ok(
                    [
                        {"st": 1797572439, "ed": 1797572736},
                        {"st": 1797570000, "ed": 1797570300},
                    ]
                )
            if p in ("/api/jarvis/sd/play", "/api/jarvis/sd/close"):
                return ok(True)
            return ok({})

        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", handle)
        cam = Camera(device_id="be_sd_cam", name="Bangali SD")
        auth = AuthSession(sid="s1", csrf_token="c1", uid="u1", client_id="c1", dev_id_prefix="be")

        try:
            async with serve(app) as url:
                async with make_client(url, auth=auth) as client:
                    res = await query_sd_records_jarvis(
                        client, cam, year=2026, month=12, day=18, connect_timeout=4.0
                    )
                    assert res["supported"] is True
                    assert res["clip_count"] == 2
                    assert [c["st"] for c in res["clips"]] == [1797570000, 1797572439]

                    alloc_sid = next(b["sessionId"] for p, b in calls if p == "/api/jarvis/sd/allocate")
                    list_sid = next(b["sessionId"] for p, b in calls if p == "/api/jarvis/sd/list")
                    close_sid = next(b["sessionId"] for p, b in calls if p == "/api/jarvis/sd/close")
                    assert alloc_sid == list_sid == close_sid

                    calls.clear()

                    class _NoopMqtt:
                        username = "web_ms1"

                        async def publish(self, *_a, **_kw) -> None:
                            pass

                    router = SessionRouter()
                    session = WebRtcSession(
                        client=client,
                        mqtt=_NoopMqtt(),
                        router=router,
                        camera=cam,
                        profile=PROFILE_MAIN,
                        allow_hevc=True,
                        replay={"start_time": 1797572439, "end_time": 1797572736},
                    )
                    await session.start(connect_timeout=5.0)
                    play_reqs = [b for p, b in calls if p == "/api/jarvis/sd/play"]
                    assert len(play_reqs) == 1
                    assert play_reqs[0]["startTime"] == 1797572439
                    assert play_reqs[0]["endTime"] == 1797572736
                    assert play_reqs[0]["sessionId"] == session.session_id
                    await session.stop()
                    close_reqs = [b for p, b in calls if p == "/api/jarvis/sd/close"]
                    assert len(close_reqs) == 1
                    assert close_reqs[0]["sessionId"] == session.session_id
        finally:
            for pc in answerer_pcs:
                await pc.close()

    run(scenario())
