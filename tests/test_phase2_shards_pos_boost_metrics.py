"""Phase 2 tests: Regional account shards, Day-2 HMAC webhooks, POS correlation, Auto-HD Boost & Prometheus."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import time
from pathlib import Path

import aiohttp
from aiohttp import web
import av
from PIL import Image

from custom_components.ezykam.core.models import AuthSession
from custom_components.ezykam.core.webrtc import StreamProfile, StreamStats, parse_capabilities
from tests.support import make_client, ok, run, serve
from tools.probe_studio.notifier import WebhookConfig
from tools.probe_studio.pos import PosCorrelationEngine
from tools.probe_studio.server import create_app
from tools.probe_studio.service import ProbeStudioService
from tools.probe_studio.vision import YoloOnnxDetector


def _video_frame(w: int = 320, h: int = 180) -> av.VideoFrame:
    return av.VideoFrame.from_image(Image.new("RGB", (w, h), (150, 150, 150))).reformat(
        width=w, height=h, format="yuv420p"
    )


def test_pos_correlation_matching_clock_skew_exception_and_csv() -> None:
    pos = PosCorrelationEngine()
    pos.update_settings(window_before_s=15.0, window_after_s=45.0, clock_offsets_s={"be_cam1": 5.0})

    hist = {
        "be_cam1": {
            "jarvis_sd": {
                "ok": True,
                "data": {"clips": [{"st": 1797500000, "ed": 1797500300}]},
            }
        }
    }

    # Counter handoff at t=1797500100; POS bill raw timestamp at t=1797500110 (+5s clock offset => 1797500115)
    inter = pos.record_counter_interaction(
        device_id="be_cam1",
        camera_name="Ho Counter",
        people_count=2,
        counter_staff_count=1,
        lights_on=True,
        detected_ts=1797500100.0,
        force=True,
        history_cache=hist,
    )
    assert inter is not None
    assert inter["status"] == "PENDING"
    assert inter["sd_clip_hint"] == {"st": 1797500000, "ed": 1797500300}

    ingested = pos.ingest_pos_orders(
        [
            {
                "store_name": "Ho Counter",
                "order_id": "=SUM(1+1)",  # also verifies CSV formula neutralization
                "pos_ts": 1797500110.0,
                "amount_inr": 340.0,
                "payment_mode": "UPI",
            }
        ],
        camera_lookup={"be_cam1": "Ho Counter"},
        history_cache=hist,
    )
    assert len(ingested) == 1
    assert ingested[0]["status"] == "MATCHED"
    assert ingested[0]["delta_s"] == 15.0

    # Second handoff with NO matching POS receipt ages out into UNBILLED_EXCEPTION
    pos.record_counter_interaction(
        device_id="be_cam1",
        camera_name="Ho Counter",
        people_count=3,
        counter_staff_count=1,
        lights_on=True,
        detected_ts=1797500200.0,
        force=True,
        history_cache=hist,
    )
    flagged = pos.reconcile_expired(now_epoch=1797500260.0)
    assert len(flagged) == 1
    assert flagged[0]["status"] == "UNBILLED_EXCEPTION"

    summary = pos.summary()
    assert summary["stats"]["matched_interactions"] == 1
    assert summary["stats"]["unbilled_exceptions"] == 1
    assert summary["stats"]["verified_sales_inr"] == 340.0

    csv_out = pos.export_csv()
    assert "UNBILLED_EXCEPTION" in csv_out
    assert "'=SUM(1+1)" in csv_out  # formula injection neutralized!


def test_phase2_shards_webhooks_boost_pos_and_prometheus(tmp_path: Path) -> None:
    clarity_calls: list[tuple[str, bool]] = []
    webhook_hits: list[tuple[dict[str, str], dict]] = []

    class _H264StubSession:
        def __init__(self, *, client, mqtt, router, camera, profile, on_video_frame, ice_transport_policy=None, **_kw) -> None:
            self.camera = camera
            self.on_video_frame = on_video_frame
            self.resolved_profile = StreamProfile(profile, 2 if profile == "main" else 4, 2, 1920 if profile == "main" else 640, 1080 if profile == "main" else 360)
            self.capabilities = parse_capabilities(
                {
                    "supportsWebrtc": True,
                    "skill": json.dumps(
                        {
                            "webrtc": 115,
                            "videos": [
                                {"streamType": 2, "codecType": 2, "width": 1920, "height": 1080},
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
                remote_candidates=["candidate:1 1 udp 100 10.0.0.2 50000 typ relay"],
            )

        async def start(self, connect_timeout: float = 30.0):
            await self.on_video_frame(_video_frame(640, 360))
            return self.stats

        async def set_clarity(self, hd: bool) -> dict:
            clarity_calls.append((self.camera.device_id, hd))
            self.resolved_profile = StreamProfile(
                "main" if hd else "sub",
                2 if hd else 4,
                2,
                1920 if hd else 640,
                1080 if hd else 360,
            )
            self.stats.profile = self.resolved_profile.as_dict()
            return {"resCode": 0}

        async def collect_webrtc_stats(self) -> dict:
            return {"video_bytes": 128000, "rtt_ms": 28.0}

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
            sid_hdr = request.headers.get("s-sid") or ""
            is_south = sid_hdr == "SOUTH_SHARD_SID_SECRET"
            p = request.path
            if p == "/api/customized/common/homeList":
                return ok([{"gid": 2 if is_south else 1, "groupId": 2 if is_south else 1, "name": "South" if is_south else "HQ"}])
            if p == "/api/customized/common/roomList":
                if is_south:
                    return ok([{"devId": "be_south_1", "name": "GK-2 Counter", "cloudOnline": True}])
                return ok([{"devId": "be_hq_counter", "name": "Ho Counter", "cloudOnline": True}])
            if p == "/api/customized/rtc/config":
                return ok(
                    {
                        "supportsWebrtc": True,
                        "supportsPtz": True,
                        "protocolVersion": "2.2",
                        "p2pConfig": {"motoId": "m1", "ices": []},
                        "skill": json.dumps(
                            {
                                "webrtc": 115,
                                "videos": [
                                    {"streamType": 2, "codecType": 2, "width": 1920, "height": 1080},
                                    {"streamType": 4, "codecType": 2, "width": 640, "height": 360},
                                ],
                            }
                        ),
                    }
                )
            if p == "/api/hybrid/getMsid":
                return ok({"msid": "ms_south" if is_south else "ms_hq", "password": "secret_mqtt_pass_hidden"})
            return ok({})

        async def webhook_handle(request: web.Request) -> web.Response:
            raw = await request.read()
            webhook_hits.append((dict(request.headers), json.loads(raw.decode("utf-8"))))
            return web.Response(text="ok")

        cloud = web.Application()
        cloud.router.add_route("*", "/{tail:.*}", cloud_handle)

        wh_app = web.Application()
        wh_app.router.add_post("/hook", webhook_handle)

        session_file = tmp_path / ".session" / "ezykam_session.json"
        session_file.parent.mkdir(parents=True, exist_ok=True)
        session_file.write_text(
            json.dumps(
                AuthSession(
                    sid="PRIMARY_SID_SECRET_DO_NOT_LEAK",
                    csrf_token="csrf-1",
                    uid="u1",
                    client_id="c1",
                    dev_id_prefix="be",
                    acquired_at=datetime.now(timezone.utc) - timedelta(days=0.1),
                ).to_dict()
            ),
            encoding="utf-8",
        )

        # Pre-seed an aging regional shard (2.35 days old => DAY2_WARN)
        shards_dir = tmp_path / ".session" / "shards"
        shards_dir.mkdir(parents=True, exist_ok=True)
        (shards_dir / "_registry.json").write_text(
            json.dumps({"delhi-south": {"label": "South Delhi 10 Outlets", "region": "EU"}}),
            encoding="utf-8",
        )
        (shards_dir / "delhi-south.json").write_text(
            json.dumps(
                AuthSession(
                    sid="SOUTH_SHARD_SID_SECRET",
                    csrf_token="csrf-2",
                    uid="u2",
                    client_id="c2",
                    dev_id_prefix="be",
                    acquired_at=datetime.now(timezone.utc) - timedelta(days=2.35),
                ).to_dict()
            ),
            encoding="utf-8",
        )

        async with serve(cloud) as cloud_url, serve(wh_app) as wh_url:
            svc = ProbeStudioService(
                session_path=session_file,
                frames_dir=tmp_path / ".session" / "frames",
                vault_dir=tmp_path / ".session" / "recordings",
                digest_dir=tmp_path / ".session" / "digests",
                shards_dir=shards_dir,
                pos_store_path=tmp_path / ".session" / "pos_events.json",
                webhook_config_path=tmp_path / ".session" / "webhook.json",
                detector=YoloOnnxDetector(model_path=tmp_path / "missing.onnx"),
                client_factory=lambda auth=None, **_kw: make_client(cloud_url, auth=auth),
                mqtt_factory=lambda **kw: _StubMqtt(**kw),
                session_factory=lambda **kw: _H264StubSession(**kw),
            )
            app = create_app(svc)
            try:
                async with serve(app) as studio_url:
                    async with aiohttp.ClientSession() as http:
                        # Reject unsafe webhook scheme
                        bad_wh = await http.post(
                            f"{studio_url}/api/notifications/config",
                            json={"enabled": True, "webhook_url": "file:///etc/passwd"},
                        )
                        assert bad_wh.status == 400

                        # Configure HMAC-signed Slack-compatible webhook
                        wh_secret = "nirula_hmac_secret_123"
                        assert (
                            await http.post(
                                f"{studio_url}/api/notifications/config",
                                json={"enabled": True, "webhook_url": f"{wh_url}/hook", "signing_secret": wh_secret},
                            )
                        ).status == 200

                        # Restore primary + auto-restore aging 'delhi-south' shard => fires Day-2 alert!
                        assert (await http.post(f"{studio_url}/api/auth/restore")).status == 200
                        assert any(
                            h[1].get("category") == "session_expiry"
                            and "delhi-south" in h[1].get("title", "")
                            for h in webhook_hits
                        )
                        # Verify valid HMAC signature header on delivered webhook
                        hdrs, payload = webhook_hits[0]
                        raw_check = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                        expected_sig = "sha256=" + hmac.new(
                            wh_secret.encode("utf-8"), raw_check, hashlib.sha256
                        ).hexdigest()
                        assert hdrs.get("X-Ezykam-Signature") == expected_sig

                        # Test explicit webhook button + verify multi-shard discovery merged cleanly
                        assert (await http.post(f"{studio_url}/api/notifications/test")).status == 200
                        async with http.get(f"{studio_url}/api/shards") as r:
                            shards = (await r.json())["shards"]
                            ids = {s["shard_id"]: s for s in shards}
                            assert ids["primary"]["ttl_status"] == "HEALTHY"
                            assert ids["delhi-south"]["ttl_status"] == "DAY2_WARN"
                            assert ids["delhi-south"]["camera_count"] == 1

                        # Start stream transparently on regional shard camera 'be_south_1' + test Auto-HD Boost!
                        assert (
                            await http.post(
                                f"{studio_url}/api/cameras/be_south_1/stream/start",
                                json={"profile": "sub"},
                            )
                        ).status == 200

                        async with http.post(
                            f"{studio_url}/api/cameras/be_south_1/boost-hd",
                            json={"duration_s": 0.6, "reason": "test_alert"},
                        ) as r:
                            assert r.status == 200
                            tel = (await r.json())["telemetry"]
                            assert tel["hd_boost"]["active"] is True
                            assert tel["hd_boost"]["strategy"] == "mqtt_312"

                        await asyncio.sleep(0.85)
                        assert ("be_south_1", True) in clarity_calls
                        assert ("be_south_1", False) in clarity_calls

                        # POS HTTP workflow: fresh interaction -> aged unbilled exception -> webhook + CSV export
                        now_ep = time.time()
                        assert (
                            await http.post(
                                f"{studio_url}/api/pos/interactions",
                                json={"device_id": "be_south_1", "detected_ts": now_ep},
                            )
                        ).status == 200
                        async with http.post(
                            f"{studio_url}/api/pos/reconcile",
                            json={"now_epoch": now_ep + 60.0},
                        ) as r:
                            assert r.status == 200
                            assert len((await r.json())["newly_flagged"]) == 1

                        async with http.get(f"{studio_url}/api/pos/exceptions.csv") as r:
                            assert r.status == 200
                            assert "UNBILLED_EXCEPTION" in await r.text()

                        # Prometheus OpenMetrics & JSON Fleet Telemetry
                        async with http.get(f"{studio_url}/api/metrics") as r:
                            assert r.status == 200
                            m = (await r.json())["metrics"]
                            assert m["fleet"]["shard_count"] == 2
                            assert m["fleet"]["active_streams"] == 1
                            assert m["network_ice"]["turn_relay_pct"] == 100.0
                            assert m["rollout_projection"]["ten_outlets_30_cams_smart_mbps"] == 13.2

                        async with http.get(f"{studio_url}/metrics") as r:
                            assert r.status == 200
                            prom = await r.text()
                            assert "ezykam_shards_total 2" in prom
                            assert "ezykam_pos_unbilled_exceptions_total 1" in prom
                            assert 'ezykam_shard_ttl_remaining_hours{shard_id="delhi-south"' in prom

                        # Verify secret redaction across ALL JSON/Prometheus/Snapshot surfaces
                        for endpoint in ("/api/state", "/api/report.json", "/api/shards", "/api/notifications", "/metrics"):
                            txt = await (await http.get(f"{studio_url}{endpoint}")).text()
                            assert "PRIMARY_SID_SECRET_DO_NOT_LEAK" not in txt
                            assert "SOUTH_SHARD_SID_SECRET" not in txt
                            assert "secret_mqtt_pass_hidden" not in txt
                            assert "nirula_hmac_secret_123" not in txt
            finally:
                await svc.shutdown()

    run(scenario())
