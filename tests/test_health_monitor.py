"""Tests for the randomized 3x/hour camera health monitor."""

from __future__ import annotations

import asyncio
from pathlib import Path
import random
from typing import Any

from aiohttp.test_utils import TestClient, TestServer
import pytest

from tools.probe_studio.health_monitor import (
    CameraHealthConfig,
    CameraHealthMonitor,
    generate_random_check_offsets,
)
from tools.probe_studio.notifier import AlertNotifier
from tools.probe_studio.server import create_app
from tools.probe_studio.service import ProbeStudioService


def test_random_check_offsets_stratified_and_varied() -> None:
    rng = random.Random(42)
    seen_tuples: set[tuple[float, ...]] = set()
    for _ in range(50):
        offsets = generate_random_check_offsets(
            checks_per_hour=3, window_seconds=3600.0, min_gap_seconds=180.0, rng=rng
        )
        assert len(offsets) == 3
        assert offsets == sorted(offsets)
        assert 0.0 <= offsets[0]
        assert offsets[-1] < 3600.0
        assert (offsets[1] - offsets[0]) >= 180.0
        assert (offsets[2] - offsets[1]) >= 180.0
        seen_tuples.add(tuple(offsets))
    assert len(seen_tuples) > 40


def test_notifier_respects_camera_health_toggle(tmp_path: Path) -> None:
    notifier = AlertNotifier(tmp_path / "webhook.json")
    cfg = notifier.update_config(
        {
            "enabled": True,
            "webhook_url": "http://127.0.0.1:9999/hook",
            "notify_camera_health": False,
        }
    )
    assert cfg["notify_camera_health"] is False
    assert notifier._category_enabled("camera_health") is False

    notifier.update_config({"notify_camera_health": True})
    assert notifier._category_enabled("camera_health") is True


def test_health_monitor_detects_offline_stall_error_and_recovery(tmp_path: Path) -> None:
    notifications: list[dict[str, Any]] = []
    state = {
        "cameras": [
            {"device_id": "cam1", "name": "Front", "online": True, "stream_status": "streaming", "last_media_age_s": 2.0},
            {"device_id": "cam2", "name": "Counter", "online": False, "stream_status": None, "last_media_age_s": None},
            {"device_id": "cam3", "name": "Store", "online": True, "stream_status": "streaming", "last_media_age_s": 45.0},
            {"device_id": "cam4", "name": "Back", "online": True, "stream_status": "error", "last_error": "ICE failed"},
        ]
    }

    async def fake_notify(**kwargs: Any) -> dict[str, Any]:
        notifications.append(kwargs)
        return {"ok": True, **kwargs}

    async def _run() -> None:
        monitor = CameraHealthMonitor(
            config_path=tmp_path / "health_cfg.json",
            cameras_provider=lambda: list(state["cameras"]),
            notify_fn=fake_notify,
        )
        monitor.update_config({"refresh_discovery": False, "max_stall_seconds": 30.0})
        res1 = await monitor.run_check_once(trigger="manual")
        assert res1["total_cameras"] == 4
        assert res1["healthy_count"] == 1
        assert res1["unhealthy_count"] == 3
        assert res1["notifications_sent"] == 3
        reasons = {c["device_id"]: c["reason"] for c in res1["unhealthy"]}
        assert reasons == {
            "cam2": "camera_offline",
            "cam3": "stream_stalled",
            "cam4": "stream_error",
        }
        assert len(notifications) == 3

        # Now bring cam2 back online and ensure recovery notification fires.
        state["cameras"][1] = {
            "device_id": "cam2",
            "name": "Counter",
            "online": True,
            "stream_status": "streaming",
            "last_media_age_s": 1.0,
        }
        res2 = await monitor.run_check_once(trigger="manual")
        assert res2["healthy_count"] == 2
        assert res2["unhealthy_count"] == 2
        recovery_notes = [n for n in notifications if "recovered" in n["title"].lower()]
        assert len(recovery_notes) == 1
        assert recovery_notes[0]["category"] == "camera_health"
        assert recovery_notes[0]["severity"] == "info"

    asyncio.run(_run())


def test_health_monitor_handles_refresh_error_and_schedules_3_per_window(tmp_path: Path) -> None:
    calls = 0

    async def broken_refresh() -> None:
        nonlocal calls
        calls += 1
        raise RuntimeError("cloud timeout")

    async def _run() -> None:
        monitor = CameraHealthMonitor(
            config_path=tmp_path / "health_cfg.json",
            cameras_provider=lambda: [{"device_id": "cam1", "name": "Front", "online": True}],
            refresh_discovery_fn=broken_refresh,
            rng=random.Random(7),
        )
        monitor.config = CameraHealthConfig(
            enabled=True,
            checks_per_hour=3,
            window_seconds=0.35,
            min_gap_seconds=0.02,
            refresh_discovery=True,
        ).sanitized()
        monitor.start()
        try:
            await asyncio.sleep(0.45)
        finally:
            await monitor.stop()
        assert monitor.total_checks_run >= 3
        assert calls >= 3
        assert monitor.last_check_summary is not None
        assert "cloud timeout" in (monitor.last_check_summary.get("refresh_error") or "")

    asyncio.run(_run())


def test_health_monitor_api_routes(tmp_path: Path) -> None:
    async def _run() -> None:
        svc = ProbeStudioService(
            session_path=tmp_path / "session.json",
            frames_dir=tmp_path / "frames",
            vault_dir=tmp_path / "vault",
            digest_dir=tmp_path / "digests",
            shards_dir=tmp_path / "shards",
            pos_store_path=tmp_path / "pos.json",
            webhook_config_path=tmp_path / "webhook.json",
            edge_dir=tmp_path / "edge",
            hq_dir=tmp_path / "hq",
        )
        app = create_app(svc)
        async with TestClient(TestServer(app)) as client:
            r_get = await client.get("/api/health-monitor")
            assert r_get.status == 200
            data = await r_get.json()
            assert data["ok"] is True
            assert data["health_monitor"]["config"]["checks_per_hour"] == 3

            r_cfg = await client.post(
                "/api/health-monitor/config",
                json={"checks_per_hour": 3, "max_stall_seconds": 25.0, "refresh_discovery": False},
            )
            assert r_cfg.status == 200
            cfg_data = await r_cfg.json()
            assert cfg_data["health_monitor"]["config"]["max_stall_seconds"] == 25.0

            r_run = await client.post("/api/health-monitor/run-now", json={})
            assert r_run.status == 200
            run_data = await r_run.json()
            assert run_data["ok"] is True
            assert run_data["result"]["trigger"] == "manual"

    asyncio.run(_run())
