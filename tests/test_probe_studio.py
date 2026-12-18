"""Unit and HTTP integration tests for Ezykam Probe Studio."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from typing import Any

import aiohttp
import av
from aiohttp import web

from custom_components.ezykam.core.webrtc import StreamStats
from tests.support import make_client, make_token, ok, run, serve
from tools.probe_studio.server import create_app
from tools.probe_studio.service import ProbeStudioService, evaluate_rtc_capability

#: Tiny valid 1x1 PNG so PIL/browser checks succeed without generating one dynamically.
TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)

SECRET_SID = "SECRET_S_SID_SHOULD_NEVER_APPEAR_82CHARS_XYZ"
SECRET_UID = "SECRET_UID_XYZ"
SECRET_TURN_PASS = "SECRET_TURN_CREDENTIAL_999"
SECRET_TURN_USER = "SECRET_TURN_USER_888"
SECRET_MQTT_PASS = "SECRET_MQTT_PASSWORD_777"
SECRET_MSID = "SECRET_MSID_HANDLE_666"
SECRET_LOCAL_KEY = "SECRET_LOCALKEY16"


def test_evaluate_rtc_capability_statuses_and_redaction() -> None:
    cfg_main_h264 = {
        "supportsWebrtc": True,
        "protocolVersion": "2.2",
        "supportsPtz": True,
        "supportWebrtcRecord": True,
        "auth": "SECRET_RTC_AUTH_TOKEN",
        "localKey": SECRET_LOCAL_KEY,
        "p2pConfig": {
            "motoId": "signaling123",
            "auth": "SECRET_P2P_AUTH",
            "ices": [
                {"urls": "stun:192.0.2.1:3478"},
                {
                    "urls": "turn:192.0.2.1:3478",
                    "username": SECRET_TURN_USER,
                    "credential": SECRET_TURN_PASS,
                },
            ],
        },
        "skill": json.dumps(
            {
                "videos": [
                    {"streamType": 2, "width": 1920, "height": 1080, "codecType": 2},
                    {"streamType": 4, "width": 640, "height": 360, "codecType": 2},
                ],
                "audios": [{"codecType": 101, "channels": 1, "sampleRate": 8000}],
            }
        ),
    }
    res_main = evaluate_rtc_capability("be_cam_1", cfg_main_h264, rtc_ms=42.5)
    assert res_main.ai_verdict == "READY_MAIN"
    assert res_main.fallback_to_sub_on_main is False
    assert res_main.selected_for_main == {
        "name": "main",
        "width": 1920,
        "height": 1080,
        "codec": "H264",
    }
    dumped = json.dumps({"a": res_main.as_dict(), "raw": res_main.raw_rtc_redacted})
    for secret in (SECRET_TURN_USER, SECRET_TURN_PASS, SECRET_LOCAL_KEY, "SECRET_RTC_AUTH_TOKEN"):
        assert secret not in dumped

    cfg_hevc_fallback = {
        "supportsWebrtc": True,
        "protocolVersion": "2.3",
        "skill": json.dumps(
            {
                "videos": [
                    {"streamType": 2, "width": 2304, "height": 1296, "codecType": 4},
                    {"streamType": 4, "width": 640, "height": 360, "codecType": 2},
                ]
            }
        ),
    }
    res_fb = evaluate_rtc_capability("be_cam_2", cfg_hevc_fallback, rtc_ms=33.0)
    assert res_fb.ai_verdict == "FALLBACK_SUB"
    assert res_fb.fallback_to_sub_on_main is True
    assert res_fb.selected_for_main["name"] == "sub"

    cfg_hevc_only = {
        "supportsWebrtc": True,
        "protocolVersion": "2.3",
        "skill": json.dumps(
            {"videos": [{"streamType": 2, "width": 2304, "height": 1296, "codecType": 4}]}
        ),
    }
    res_blocked = evaluate_rtc_capability("be_cam_3", cfg_hevc_only, rtc_ms=10.0)
    assert res_blocked.ai_verdict == "BLOCKED_HEVC_ONLY"

    res_no_rtc = evaluate_rtc_capability("be_cam_4", {"supportsWebrtc": False}, rtc_ms=5.0)
    assert res_no_rtc.ai_verdict == "BLOCKED_NO_WEBRTC"


class _FakeMqtt:
    def __init__(self, *, host: str, msid: str, password: str, on_message: Any) -> None:
        self.host = host
        self._msid = msid
        self._password = password
        self.on_message = on_message
        self.username = f"web_{msid}"
        self.is_connected = False

    def subscribe(self, topic: str, qos: int = 1) -> None:
        _ = (topic, qos)

    async def start(self) -> None:
        self.is_connected = True

    async def wait_connected(self, timeout: float = 30.0) -> None:
        _ = timeout

    async def stop(self) -> None:
        self.is_connected = False

    def describe(self) -> dict[str, Any]:
        return {
            "host": self.host,
            "port": 443,
            "connected": self.is_connected,
            "subscriptions": ["/av/u/<msid>"],
        }


class _FakeSession:
    def __init__(
        self,
        *,
        client: Any,
        mqtt: Any,
        router: Any,
        camera: Any,
        profile: str,
        on_video_frame: Any,
        ice_transport_policy: str | None = None,
    ) -> None:
        _ = (client, mqtt, router, ice_transport_policy)
        self.camera = camera
        self.profile = profile
        self.on_video_frame = on_video_frame
        self.resolved_profile = type(
            "Prof",
            (),
            {
                "name": profile,
                "width": 640,
                "height": 360,
                "codec": "H264",
                "as_dict": lambda self: {
                    "name": self.name,
                    "width": self.width,
                    "height": self.height,
                    "codec": self.codec,
                },
            },
        )()
        self.stats = StreamStats(
            profile=self.resolved_profile.as_dict(),
            ice_connection_state="completed",
            connection_state="connected",
            video_frames=2,
            last_width=640,
            last_height=360,
            offer_sent_at=1.0,
            answer_received_at=1.05,
            local_candidates=["a=candidate:1 1 udp 1 192.0.2.2 3478 typ relay"],
            remote_candidates=["candidate:2 1 udp 1 192.0.2.3 3478 typ relay"],
        )

    async def start(self, *, connect_timeout: float = 30.0) -> StreamStats:
        _ = connect_timeout
        frame = av.VideoFrame(64, 48, "rgb24")
        await self.on_video_frame(frame)
        await asyncio.sleep(0.01)
        await self.on_video_frame(frame)
        return self.stats

    async def stop(self) -> None:
        return None


def _make_fake_cloud() -> web.Application:
    poll_count = 0
    token = make_token()

    async def qrcode(_req: web.Request) -> web.Response:
        return ok({"token": token})

    async def exchange(_req: web.Request) -> web.Response:
        b64 = base64.b64encode(TINY_PNG).decode("ascii")
        return ok(f"data:image/png;base64,{b64}")

    async def poll(_req: web.Request) -> web.Response:
        nonlocal poll_count
        poll_count += 1
        if poll_count == 1:
            resp = ok(
                {
                    "sid": "PAYLOAD_SIGNAL_SID",
                    "uid": SECRET_UID,
                    "domain": {
                        "mobileMqttsUrl": "m1-cube.cppluscloud.com",
                        "regionCode": "EU",
                    },
                }
            )
            resp.set_cookie("s-sid", SECRET_SID)
            return resp
        return ok({"domain": {}})

    async def app_info(_req: web.Request) -> web.Response:
        return ok({"devIdPrefix": "be"})

    async def home_list(_req: web.Request) -> web.Response:
        return ok([{"gid": "9001", "name": "Office HQ", "admin": True}])

    async def room_list(_req: web.Request) -> web.Response:
        return ok(
            [
                {
                    "devId": "be_cpv41a_01",
                    "name": "CP-V41A Entrance",
                    "cloudOnline": True,
                    "productId": "cpv41a_pid",
                    "localKey": SECRET_LOCAL_KEY,
                }
            ]
        )

    async def share_list(_req: web.Request) -> web.Response:
        return ok([])

    async def rtc_config(_req: web.Request) -> web.Response:
        return ok(
            {
                "supportsWebrtc": True,
                "protocolVersion": "2.3",
                "supportsPtz": True,
                "supportWebrtcRecord": True,
                "auth": "RTC_AUTH_SECRET",
                "p2pConfig": {
                    "motoId": "signaling_v41a",
                    "auth": "P2P_AUTH_SECRET",
                    "ices": [
                        {
                            "urls": "turn:192.0.2.1:3478",
                            "username": SECRET_TURN_USER,
                            "credential": SECRET_TURN_PASS,
                        }
                    ],
                },
                "skill": json.dumps(
                    {
                        "videos": [
                            {"streamType": 2, "width": 2304, "height": 1296, "codecType": 4},
                            {"streamType": 4, "width": 640, "height": 360, "codecType": 2},
                        ]
                    }
                ),
            }
        )

    async def get_msid(_req: web.Request) -> web.Response:
        return ok({"msid": SECRET_MSID, "password": SECRET_MQTT_PASS})

    app = web.Application()
    app.router.add_post("/api/customized/qrcode", qrcode)
    app.router.add_post("/api/login/exchange", exchange)
    app.router.add_post("/api/customized/login/poll", poll)
    app.router.add_post("/api/customized/app/info", app_info)
    app.router.add_post("/api/customized/common/homeList", home_list)
    app.router.add_post("/api/customized/common/roomList", room_list)
    app.router.add_post("/api/customized/playback/shareList", share_list)
    app.router.add_post("/api/customized/rtc/config", rtc_config)
    app.router.add_post("/api/hybrid/getMsid", get_msid)
    return app


def test_probe_studio_end_to_end_flow_and_redaction(tmp_path: Path) -> None:
    async def scenario() -> None:
        cloud = _make_fake_cloud()
        async with serve(cloud) as cloud_url:
            session_file = tmp_path / ".session" / "ezykam_session.json"
            frames_dir = tmp_path / ".session" / "frames"

            service = ProbeStudioService(
                session_path=session_file,
                frames_dir=frames_dir,
                client_factory=lambda auth=None, **_kw: make_client(cloud_url, auth=auth),
                mqtt_factory=lambda **kw: _FakeMqtt(**kw),
                session_factory=lambda **kw: _FakeSession(**kw),
            )
            studio_app = create_app(service)

            async with serve(studio_app) as studio_url:
                async with aiohttp.ClientSession() as http:
                    # 1. Index & static assets load cleanly
                    async with http.get(f"{studio_url}/") as r:
                        assert r.status == 200
                        assert "Ezykam Probe Studio" in await r.text()
                    async with http.get(f"{studio_url}/static/styles.css") as r:
                        assert r.status == 200
                    async with http.get(f"{studio_url}/static/app.js") as r:
                        assert r.status == 200

                    # 2. Start QR flow -> PNG served -> auto-polls -> discovers + probes RTC
                    async with http.post(f"{studio_url}/api/auth/qr") as r:
                        assert r.status == 200
                    async with http.get(f"{studio_url}/api/auth/qr.png") as r:
                        assert r.status == 200
                        assert await r.read() == TINY_PNG

                    # Wait for background poll + discovery + RTC probe
                    for _ in range(40):
                        async with http.get(f"{studio_url}/api/state") as r:
                            st = await r.json()
                        cams = st["discovery"]["cameras"]
                        if st["auth_status"]["authenticated"] and cams and cams[0]["assessment"]:
                            break
                        await asyncio.sleep(0.1)

                    assert st["auth_status"]["authenticated"] is True
                    assert session_file.is_file()
                    assert cams[0]["device_id"] == "be_cpv41a_01"
                    assert cams[0]["assessment"]["ai_verdict"] == "FALLBACK_SUB"

                    # 3. Start WebRTC stream + check JPEG snapshot + MJPEG stream + PNG save
                    async with http.post(
                        f"{studio_url}/api/cameras/be_cpv41a_01/stream/start",
                        json={"profile": "main", "force_relay": True},
                    ) as r:
                        assert r.status == 200
                        started = await r.json()
                        assert started["telemetry"]["ice_path"]["path"] == "turn-relay (forced)"

                    async with http.get(
                        f"{studio_url}/api/cameras/be_cpv41a_01/snapshot.jpg"
                    ) as r:
                        assert r.status == 200
                        jpg = await r.read()
                        assert jpg.startswith(b"\xff\xd8\xff")

                    async with http.post(
                        f"{studio_url}/api/cameras/be_cpv41a_01/snapshot"
                    ) as r:
                        assert r.status == 200
                        snap_meta = await r.json()
                        assert Path(snap_meta["snapshot"]["path"]).is_file()

                    async with http.get(
                        f"{studio_url}/api/cameras/be_cpv41a_01/stream.mjpg"
                    ) as r:
                        assert r.status == 200
                        chunk = await r.content.read(1024)
                        assert b"--frame\r\nContent-Type: image/jpeg" in chunk

                    # 4. Redacted JSON report must leak ZERO credentials
                    async with http.get(f"{studio_url}/api/report.json") as r:
                        assert r.status == 200
                        report_text = await r.text()

                    for secret in (
                        SECRET_SID,
                        SECRET_UID,
                        SECRET_TURN_PASS,
                        SECRET_TURN_USER,
                        SECRET_MQTT_PASS,
                        SECRET_MSID,
                        SECRET_LOCAL_KEY,
                    ):
                        assert secret not in report_text

                    # 5. Stop stream + logout + restore saved session
                    async with http.post(
                        f"{studio_url}/api/cameras/be_cpv41a_01/stream/stop"
                    ) as r:
                        assert r.status == 200
                    async with http.post(
                        f"{studio_url}/api/auth/logout",
                        json={"delete_saved_file": False},
                    ) as r:
                        assert r.status == 200
                    async with http.post(f"{studio_url}/api/auth/restore") as r:
                        assert r.status == 200
                        restored = await r.json()
                        assert restored["state"]["auth_status"]["authenticated"] is True
                        assert restored["state"]["discovery"]["camera_count"] == 1

    run(scenario())
