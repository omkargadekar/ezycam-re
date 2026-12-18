"""Phase 3 tests: ICE Pair Telemetry & Zero-TURN, Vault Chain & AES-256-GCM, Edge Agent, Bake-Off."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import stat
from types import SimpleNamespace
import time

import aiohttp
from aiohttp import web

from custom_components.ezykam.core.models import AuthSession, Camera
from custom_components.ezykam.core.webrtc import (
    StreamProfile,
    StreamStats,
    WebRtcSession,
    build_ice_servers,
)
from tests.support import make_client, ok, run, serve
from tools.probe_studio.bakeoff import build_bakeoff_report
from tools.probe_studio.edge import EdgeStoreAgent
from tools.probe_studio.recorder import ChunkVault, RecorderPolicy, _seal_mp4_artifact
from tools.probe_studio.server import create_app
from tools.probe_studio.service import ProbeStudioService
from tools.probe_studio.vision import YoloOnnxDetector


def test_build_ice_servers_filters_turn_when_no_relay() -> None:
    p2p_cfg = {
        "motoId": "m1",
        "ices": [
            {"urls": "stun:stun.tuya.com:3478"},
            {
                "urls": "turn:turn.tuya.com:3478?transport=udp",
                "username": "u1",
                "credential": "SECRET_TURN_PASS",
            },
            {
                "urls": ["turns:backup.tuya.com:443", "turn:backup2.tuya.com:3478"],
                "username": "u2",
                "credential": "SECRET_BACKUP_PASS",
            },
        ],
    }

    all_servers = build_ice_servers(p2p_cfg, allow_turn=True)
    assert len(all_servers) == 3

    no_relay = build_ice_servers(p2p_cfg, allow_turn=False)
    assert len(no_relay) == 1
    urls = no_relay[0].urls if isinstance(no_relay[0].urls, list) else [no_relay[0].urls]
    assert urls == ["stun:stun.tuya.com:3478"]

    turn_only = {"ices": [{"urls": "turn:only.tuya.com:3478", "username": "x", "credential": "y"}]}
    assert build_ice_servers(turn_only, allow_turn=False) == []


def test_collect_webrtc_stats_selected_pair_and_ice_description() -> None:
    async def scenario() -> None:
        cam = Camera(device_id="be_ho_1", name="Ho Counter", online=True, product_id="p1")

        class _FakePC:
            def __init__(self, l_type: str, r_type: str) -> None:
                self.l_type = l_type
                self.r_type = r_type

            async def getStats(self) -> dict[str, SimpleNamespace]:
                return {
                    "t1": SimpleNamespace(type="transport", bytesReceived=4096, selectedCandidatePairId="cp1"),
                    "lc1": SimpleNamespace(type="local-candidate", candidateType=self.l_type, protocol="UDP"),
                    "rc1": SimpleNamespace(type="remote-candidate", candidateType=self.r_type, protocol="udp"),
                    "cp1": SimpleNamespace(
                        type="candidate-pair",
                        state="succeeded",
                        nominated=True,
                        packetsReceived=120,
                        currentRoundTripTime=0.145,
                        localCandidateId="lc1",
                        remoteCandidateId="rc1",
                    ),
                    "rtp_v": SimpleNamespace(
                        type="inbound-rtp",
                        kind="video",
                        packetsReceived=120,
                        packetsLost=1,
                        bytesReceived=39000,
                        jitter=0.012,
                    ),
                }

        sess = WebRtcSession(
            client=make_client("https://mock.local"),
            mqtt=SimpleNamespace(),  # type: ignore[arg-type]
            router=SimpleNamespace(),  # type: ignore[arg-type]
            camera=cam,
            allow_turn=False,
        )
        sess.stats.remote_candidates = ["candidate:1 1 udp 100 203.0.113.5 50000 typ srflx"]

        # Case 1: host <-> srflx (direct STUN NAT hole-punching, ZERO TURN relay!)
        sess._pc = _FakePC("host", "srflx")  # type: ignore[assignment]
        st_stun = await sess.collect_webrtc_stats()
        assert st_stun["selected_pair"]["local_type"] == "host"
        assert st_stun["selected_pair"]["remote_type"] == "srflx"
        assert st_stun["selected_pair"]["uses_relay"] is False
        assert sess.stats.describe_ice_path()["path"] == "direct-stun (srflx/prflx)"

        # Case 2: host <-> host (pure Store-LAN P2P)
        sess._pc = _FakePC("host", "host")  # type: ignore[assignment]
        st_lan = await sess.collect_webrtc_stats()
        assert st_lan["selected_pair"]["is_direct_lan"] is True
        assert sess.stats.describe_ice_path()["path"] == "direct-lan (host)"

        # Case 3: relay <-> prflx (actual TURN relay usage)
        sess._pc = _FakePC("relay", "prflx")  # type: ignore[assignment]
        st_rel = await sess.collect_webrtc_stats()
        assert st_rel["selected_pair"]["uses_relay"] is True
        assert sess.stats.describe_ice_path()["path"] == "turn-relay (selected)"
        await sess.client.close()

    run(scenario())


def _seal_synthetic_chunk(
    vault: ChunkVault,
    policy: RecorderPolicy,
    device_id: str,
    date_folder: str,
    seq: int,
    payload_bytes: bytes,
) -> dict:
    dev_dir = vault.root / device_id / date_folder
    dev_dir.mkdir(parents=True, exist_ok=True)
    fn = f"{device_id}_{seq:04d}_{seq:06d}.mp4"
    tmp_path = dev_dir / f".tmp_{fn}.part"
    tmp_path.write_bytes(payload_bytes)
    final_path = dev_dir / fn
    sidecar_path = dev_dir / f"{fn}.json"
    res = _seal_mp4_artifact(
        vault=vault,
        policy=policy,
        device_id=device_id,
        camera_name="Ho Counter",
        profile="sub",
        date_folder=date_folder,
        filename=fn,
        seq=seq,
        tmp_path=tmp_path,
        final_path=final_path,
        sidecar_path=sidecar_path,
        started_monotonic=time.monotonic() - 2.0,
        started_iso="2026-12-18T10:00:00+00:00",
        width=640,
        height=360,
        target_fps=5.0,
        frames=10,
        codec="h264",
        zero_copy=True,
    )
    assert res is not None
    return res


def test_vault_sha256_chain_eviction_and_tamper_detection(tmp_path: Path) -> None:
    vault = ChunkVault(tmp_path / "vault")
    policy = RecorderPolicy(encrypt_at_rest=False).sanitized()
    dev = "be_ho_counter"
    date_str = "2026-12-18"

    c1 = _seal_synthetic_chunk(vault, policy, dev, date_str, 1, b"\x00\x00\x00\x18ftypisom_chunk1")
    c2 = _seal_synthetic_chunk(vault, policy, dev, date_str, 2, b"\x00\x00\x00\x18ftypisom_chunk2")
    c3 = _seal_synthetic_chunk(vault, policy, dev, date_str, 3, b"\x00\x00\x00\x18ftypisom_chunk3")

    assert c1["prev_sha256"] == "GENESIS"
    assert c2["prev_sha256"] == c1["sha256"]
    assert c3["prev_sha256"] == c2["sha256"]

    audit = vault.verify_chain()
    assert audit["intact"] is True
    assert audit["verified_chunks"] == 3
    assert audit["tampered_files"] == []
    assert audit["broken_links"] == []

    # Case A: Middle-chunk deletion MUST break chain integrity!
    p2 = vault.resolve_chunk(dev, date_str, c2["filename"])
    p2_side = p2.with_name(f"{p2.name}.json")
    p2_bak = p2.read_bytes()
    p2_side_bak = p2_side.read_text(encoding="utf-8")
    p2.unlink()
    p2_side.unlink()

    gap_audit = vault.verify_chain()
    assert gap_audit["intact"] is False
    assert len(gap_audit["broken_links"]) == 1
    assert gap_audit["broken_links"][0]["filename"] == c3["filename"]

    # Restore chunk 2 and verify intact again, then test FIFO oldest eviction (chunk 1 deleted)
    p2.write_bytes(p2_bak)
    p2_side.write_text(p2_side_bak, encoding="utf-8")
    p1 = vault.resolve_chunk(dev, date_str, c1["filename"])
    p1.unlink()
    p1.with_name(f"{p1.name}.json").unlink()

    evict_audit = vault.verify_chain()
    assert evict_audit["intact"] is True
    assert evict_audit["verified_chunks"] == 2

    # Case B: Silent byte tampering on chunk 3 MUST fail SHA-256 verification!
    p3 = vault.resolve_chunk(dev, date_str, c3["filename"])
    p3.write_bytes(b"TAMPERED_BYTES_000")
    tamper_audit = vault.verify_chain()
    assert tamper_audit["intact"] is False
    assert any(t["filename"] == c3["filename"] for t in tamper_audit["tampered_files"])


def test_vault_verify_chain_supports_pre_phase3_legacy_chunks(tmp_path: Path) -> None:
    vault = ChunkVault(tmp_path / "legacy_vault")
    policy = RecorderPolicy(encrypt_at_rest=False).sanitized()
    dev = "be_legacy_cam"
    date_str = "2026-12-18"

    # Seal 2 chunks and strip prev_sha256/chain_hash to simulate Phase 1/2 legacy sidecars
    for seq in (1, 2):
        meta = _seal_synthetic_chunk(vault, policy, dev, date_str, seq, f"legacy_{seq}".encode())
        sc = vault.resolve_chunk(dev, date_str, meta["filename"]).with_name(f"{meta['filename']}.json")
        raw = json.loads(sc.read_text(encoding="utf-8"))
        raw.pop("prev_sha256", None)
        raw.pop("chain_hash", None)
        sc.write_text(json.dumps(raw), encoding="utf-8")

    # Seal a new Phase 3 chained chunk afterwards
    c3 = _seal_synthetic_chunk(vault, policy, dev, date_str, 3, b"chained_3")
    assert c3["prev_sha256"] != "GENESIS"

    audit = vault.verify_chain()
    assert audit["intact"] is True
    assert audit["legacy_unchained_chunks"] == 2
    assert audit["verified_chunks"] == 3


def test_vault_aes256_gcm_encrypt_at_rest_and_http_playback(tmp_path: Path) -> None:
    async def scenario() -> None:
        vault = ChunkVault(tmp_path / "enc_vault")
        policy = RecorderPolicy(encrypt_at_rest=True).sanitized()
        plain_mp4 = b"\x00\x00\x00\x18ftypiso5\x00\x00\x00\x01iso5" + (b"VIDEO_PAYLOAD" * 20)
        chunk = _seal_synthetic_chunk(vault, policy, "be_bangali", "2026-12-18", 1, plain_mp4)

        assert chunk["encrypted"] is True
        assert chunk["enc_alg"] == "AES-256-GCM"
        disk_path = vault.resolve_chunk("be_bangali", "2026-12-18", chunk["filename"])
        raw_disk = disk_path.read_bytes()
        assert raw_disk.startswith(b"EZKE1")
        assert b"VIDEO_PAYLOAD" not in raw_disk

        key_path = vault.root / ".vault_aes256.key"
        assert key_path.is_file()
        assert stat.S_IMODE(key_path.stat().st_mode) == 0o600

        # Direct vault verify + decrypt
        audit = vault.verify_chain()
        assert audit["intact"] is True
        _, is_enc, dec_bytes = vault.read_chunk_for_playback("be_bangali", "2026-12-18", chunk["filename"])
        assert is_enc is True
        assert dec_bytes == plain_mp4

        listed = vault.list_chunks()["chunks"]
        assert len(listed) == 1
        play_url = listed[0]["play_url"]

        # Verify transparent HTTP playback over ProbeStudio server
        svc = ProbeStudioService(
            session_path=tmp_path / "session.json",
            frames_dir=tmp_path / "frames",
            vault_dir=vault.root,
            digest_dir=tmp_path / "digests",
            shards_dir=tmp_path / "shards",
            pos_store_path=tmp_path / "pos.json",
            webhook_config_path=tmp_path / "wh.json",
            edge_dir=tmp_path / "edge",
            hq_dir=tmp_path / "hq",
            detector=YoloOnnxDetector(model_path=tmp_path / "none.onnx"),
        )
        svc.vault = vault
        app = create_app(svc)
        try:
            async with serve(app) as studio_url:
                async with aiohttp.ClientSession() as http:
                    async with http.get(f"{studio_url}{play_url}") as r:
                        assert r.status == 200
                        assert await r.read() == plain_mp4
                        assert ".vault_aes256.key" not in str(r.headers)

                    async with http.get(f"{studio_url}/api/vault/verify") as r:
                        assert r.status == 200
                        body = await r.json()
                        assert body["audit"]["intact"] is True

                    raw_key = key_path.read_bytes()
                    assert len(raw_key) == 32
                    state_txt = await (await http.get(f"{studio_url}/api/state")).text()
                    assert ".vault_aes256.key" not in state_txt
                    assert raw_key.hex() not in state_txt
        finally:
            await svc.shutdown()

    run(scenario())


def test_edge_agent_offline_outbox_recovery_and_bakeoff_http_e2e(tmp_path: Path) -> None:
    seen_allow_turn: list[bool] = []
    external_hq_hits: list[dict] = []

    class _FakeMqtt:
        def __init__(self, *_a: object, **_kw: object) -> None:
            self.is_connected = False

        def subscribe(self, *_a: object, **_kw: object) -> None:
            pass

        async def start(self) -> None:
            self.is_connected = True

        async def wait_connected(self, timeout: float = 15.0) -> None:
            pass

        async def stop(self) -> None:
            self.is_connected = False

        def describe(self) -> dict:
            return {"connected": self.is_connected}

    class _FakeSession:
        def __init__(self, *, allow_turn: bool = True, **_kwargs: object) -> None:
            seen_allow_turn.append(allow_turn)
            self.resolved_profile = StreamProfile("sub", 4, 2, 640, 360)
            self.stats = StreamStats(
                profile=self.resolved_profile.as_dict(),
                ice_connection_state="connected",
                connection_state="connected",
                remote_candidates=(
                    ["candidate:1 1 udp 100 203.0.113.5 50000 typ srflx"]
                    if not allow_turn
                    else ["candidate:1 1 udp 100 10.0.0.2 50000 typ relay"]
                ),
                selected_pair={
                    "local_type": "host",
                    "remote_type": "srflx" if not allow_turn else "relay",
                    "protocol": "udp",
                    "uses_relay": allow_turn,
                    "is_direct_lan": False,
                    "rtt_ms": 48.0,
                },
            )

        async def start(self, connect_timeout: float = 30.0) -> StreamStats:
            return self.stats

        async def collect_webrtc_stats(self) -> dict:
            return {
                "video_packets": 50,
                "rtt_ms": 48.0,
                "transport_bytes": 120000,
                "selected_pair": self.stats.selected_pair,
            }

        async def stop(self) -> None:
            return None

    async def scenario() -> None:
        async def cloud_handle(request: web.Request) -> web.Response:
            p = request.path
            if p == "/api/customized/common/homeList":
                return ok([{"gid": 1, "groupId": 1, "name": "Delhi CP"}])
            if p == "/api/customized/common/roomList":
                return ok([{"devId": "be_ho_counter", "name": "Ho Counter", "cloudOnline": True}])
            if p == "/api/customized/rtc/config":
                return ok(
                    {
                        "supportsWebrtc": True,
                        "supportsPtz": True,
                        "protocolVersion": "2.2",
                        "p2pConfig": {
                            "motoId": "m1",
                            "ices": [
                                {"urls": "stun:stun.tuya.com:3478"},
                                {"urls": "turn:turn.tuya.com:3478", "username": "u", "credential": "TURN_CRED_SECRET"},
                            ],
                        },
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
                return ok({"msid": "ms_hq", "password": "secret_mqtt_pass_hidden"})
            return ok({})

        async def ext_hq_handler(req: web.Request) -> web.Response:
            external_hq_hits.append(await req.json())
            return web.json_response({"ok": True})

        cloud = web.Application()
        cloud.router.add_route("*", "/{tail:.*}", cloud_handle)
        hq_app = web.Application()
        hq_app.router.add_post("/hq/ingest", ext_hq_handler)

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

        async with serve(cloud) as cloud_url, serve(hq_app) as ext_hq_url:
            svc = ProbeStudioService(
                session_path=session_file,
                frames_dir=tmp_path / "frames",
                vault_dir=tmp_path / "vault",
                digest_dir=tmp_path / "digests",
                shards_dir=tmp_path / "shards",
                pos_store_path=tmp_path / "pos.json",
                webhook_config_path=tmp_path / "wh.json",
                edge_dir=tmp_path / "edge",
                hq_dir=tmp_path / "hq",
                detector=YoloOnnxDetector(model_path=tmp_path / "none.onnx"),
                client_factory=lambda auth=None, **_kw: make_client(cloud_url, auth=auth),
                mqtt_factory=lambda **kw: _FakeMqtt(**kw),
                session_factory=lambda **kw: _FakeSession(**kw),
            )
            app = create_app(svc)
            try:
                async with serve(app) as studio_url:
                    async with aiohttp.ClientSession() as http:
                        assert (await http.post(f"{studio_url}/api/auth/restore")).status == 200

                        # 1) Simulate store ISP outage + enable LAN/Zero-TURN mode
                        async with http.post(
                            f"{studio_url}/api/edge/config",
                            json={
                                "store_id": "nirulas-cp-01",
                                "ice_lan_only": True,
                                "simulate_internet_down": True,
                                "edge_box_capex_inr": 16500,
                            },
                        ) as r:
                            assert r.status == 200
                            cfg = (await r.json())["edge"]["config"]
                            assert cfg["ice_lan_only"] is True
                            assert cfg["simulate_internet_down"] is True

                        # 2) Queue two events during outage -> MUST stay in persistent outbox, 0 in HQ inbox!
                        for _ in range(2):
                            async with http.post(f"{studio_url}/api/edge/outbox/enqueue-test", json={}) as r:
                                assert r.status == 200
                                d = await r.json()
                                assert d["sync"]["deferred_offline"] is True

                        async with http.get(f"{studio_url}/api/hq/inbox") as r:
                            assert (await r.json())["hq_inbox"]["count"] == 0

                        # Reload EdgeStoreAgent directly from disk to verify persistence across process restarts!
                        reloaded = EdgeStoreAgent(svc.edge_agent.edge_dir, svc.edge_agent.hq_dir)
                        assert reloaded.status()["outbox"]["pending_count"] == 2

                        # 3) Start stream with ice_lan_only=True -> allow_turn MUST be False (zero-TURN!)
                        async with http.post(
                            f"{studio_url}/api/cameras/be_ho_counter/stream/start",
                            json={"profile": "sub"},
                        ) as r:
                            assert r.status == 200
                            tel = (await r.json())["telemetry"]
                            assert tel["ice_mode"] == "no_relay"
                            assert tel["ice_path"]["path"] == "direct-stun (srflx/prflx)"
                        assert seen_allow_turn == [False]

                        # 4) Bring internet back online -> flush drains FIFO outbox cleanly into loopback HQ inbox
                        assert (
                            await http.post(
                                f"{studio_url}/api/edge/config",
                                json={"simulate_internet_down": False},
                            )
                        ).status == 200

                        async with http.post(f"{studio_url}/api/edge/outbox/flush", json={}) as r:
                            assert r.status == 200
                            d = await r.json()
                            assert d["sync"]["synced"] == 2
                            assert d["sync"]["pending"] == 0

                        async with http.get(f"{studio_url}/api/hq/inbox") as r:
                            inbox = (await r.json())["hq_inbox"]
                            assert inbox["count"] == 2

                        # 5) Also test external HTTP HQ URL endpoint delivery!
                        assert (
                            await http.post(
                                f"{studio_url}/api/edge/config",
                                json={"hq_endpoint_url": f"{ext_hq_url}/hq/ingest"},
                            )
                        ).status == 200
                        assert (await http.post(f"{studio_url}/api/edge/outbox/enqueue-test", json={})).status == 200
                        assert len(external_hq_hits) == 1
                        assert external_hq_hits[0]["store_id"] == "nirulas-cp-01"

                        # 6) Check /api/bakeoff & /metrics OpenMetrics export + redaction
                        async with http.get(f"{studio_url}/api/bakeoff") as r:
                            assert r.status == 200
                            bake = (await r.json())["bakeoff"]
                            assert bake["scale_10_outlets"]["outlets"] == 10
                            assert bake["scale_130_outlets"]["outlets"] == 130
                            assert bake["unit_economics_inr"]["capex_breakeven_months"] > 0
                            assert bake["measured_inputs"]["vault_chain_intact"] is True

                        prom = await (await http.get(f"{studio_url}/metrics")).text()
                        assert "ezykam_vault_chain_intact 1" in prom
                        assert "ezykam_edge_outbox_pending 0" in prom
                        assert "ezykam_edge_synced_total 3" in prom

                        for ep in ("/api/state", "/api/bakeoff", "/api/edge/status", "/metrics"):
                            txt = await (await http.get(f"{studio_url}{ep}")).text()
                            assert "PRIMARY_SID_SECRET_DO_NOT_LEAK" not in txt
                            assert "TURN_CRED_SECRET" not in txt
                            assert "secret_mqtt_pass_hidden" not in txt
            finally:
                await svc.shutdown()

    run(scenario())


def test_bakeoff_verdict_switches_between_low_turn_and_high_turn() -> None:
    high_turn = build_bakeoff_report(
        metrics={
            "network_ice": {"turn_relay_pct": 65.0},
            "vision_perf": {"inference_p50_ms": 140.0},
            "process": {"rss_mb": 210.0, "zero_copy_pct": 100.0},
            "rollout_projection": {"smart_sub_plus_boost_per_cam_kbps": 440.0, "measured_per_cam_kbps": 450.0},
        },
        edge_status={"config": {"edge_box_capex_inr": 16500}, "outbox": {"broadband_offload_pct": 92.0}},
        chain_audit={"intact": True},
    )
    assert high_turn["verdict"]["code"] == "RECOMMEND_HYBRID_EDGE"
    assert high_turn["scale_130_outlets"]["tco_delta_36m_inr"] > 0
    assert high_turn["scale_130_outlets"]["hybrid_edge_n100"]["wan_upload_saved_pct"] >= 90.0

    low_turn_small = build_bakeoff_report(
        metrics={
            "network_ice": {"turn_relay_pct": 0.0},
            "vision_perf": {"inference_p50_ms": 120.0},
            "process": {"rss_mb": 190.0, "zero_copy_pct": 100.0},
            "rollout_projection": {"smart_sub_plus_boost_per_cam_kbps": 200.0, "measured_per_cam_kbps": 200.0},
        },
        edge_status={"config": {"edge_box_capex_inr": 16500}, "outbox": {"broadband_offload_pct": 92.0}},
        chain_audit={"intact": True},
        cams_per_outlet=2,
    )
    # 130 * 2 * 200 / 1000 = 52 Mbps (< 100 Mbps threshold) + 0% TURN -> CLOUD_OR_HYBRID_VIABLE
    assert low_turn_small["verdict"]["code"] == "CLOUD_OR_HYBRID_VIABLE"
