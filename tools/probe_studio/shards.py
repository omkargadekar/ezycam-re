"""Regional Ezykam account sharding and Day-2 session expiry monitor."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import datetime as dt
import json
import logging
from pathlib import Path
import time
from typing import Any, Awaitable, Callable

from custom_components.ezykam.core import (
    EzykamClient,
    EzykamError,
    QrLoginError,
    QrLoginFlow,
    SessionExpiredError,
    discover,
)
from custom_components.ezykam.core.discovery import DiscoveryResult
from custom_components.ezykam.core.errors import EzykamProtocolError
from custom_components.ezykam.core.models import AuthSession, Camera, QrChallenge
from custom_components.ezykam.core.mqtt import EzykamMqttClient, user_topic
from custom_components.ezykam.core.redact import redact
from custom_components.ezykam.core.webrtc import SessionRouter
from tools.probe_studio.recorder import _ensure_private_dir, _ensure_private_file, _validate_token

_LOGGER = logging.getLogger(__name__)

SESSION_LIFETIME_DAYS = 3.0
DAY2_WARN_DAYS = 2.0
CRITICAL_WARN_DAYS = 2.6


def _utcnow_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def compute_session_ttl_status(
    *,
    authenticated: bool,
    auth_state: str,
    age_days: float | None,
) -> dict[str, Any]:
    """Classify Ezykam's ~3-day session health cleanly for fleet monitoring."""
    if auth_state == "error":
        return {"ttl_status": "EXPIRED", "ttl_remaining_hours": 0.0, "needs_rescan": True}
    if not authenticated or age_days is None:
        return {"ttl_status": "UNAUTHENTICATED", "ttl_remaining_hours": None, "needs_rescan": True}
    rem_h = max(0.0, round((SESSION_LIFETIME_DAYS - age_days) * 24.0, 1))
    if age_days >= SESSION_LIFETIME_DAYS:
        status = "EXPIRED"
        rescan = True
    elif age_days >= CRITICAL_WARN_DAYS:
        status = "CRITICAL"
        rescan = True
    elif age_days >= DAY2_WARN_DAYS:
        status = "DAY2_WARN"
        rescan = True
    else:
        status = "HEALTHY"
        rescan = False
    return {"ttl_status": status, "ttl_remaining_hours": rem_h, "needs_rescan": rescan}


@dataclass
class RegionalShard:
    """Isolated credential, MQTT, and inventory domain for one Ezykam account region."""

    shard_id: str
    label: str
    region: str
    session_path: Path
    router: SessionRouter = field(default_factory=SessionRouter)
    auth_state: str = "idle"
    auth_status_text: str = "Not authenticated yet."
    last_error: str | None = None
    client: EzykamClient | None = None
    mqtt: EzykamMqttClient | None = None
    flow: QrLoginFlow | None = None
    qr_task: asyncio.Task[None] | None = None
    challenge: QrChallenge | None = None
    qr_mint_ms: float | None = None
    discovery: DiscoveryResult | None = None
    discovery_ms: float | None = None
    assessments: dict[str, Any] = field(default_factory=dict)
    get_msid_ms: float | None = None
    mqtt_connect_ms: float | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    mqtt_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def auth_summary(self) -> dict[str, Any]:
        auth = self.client.auth if self.client else None
        is_auth = bool(auth and auth.is_complete)
        age_days = round(auth.age_seconds / 86400.0, 2) if is_auth else None
        ttl = compute_session_ttl_status(
            authenticated=is_auth, auth_state=self.auth_state, age_days=age_days
        )
        cam_count = self.discovery.camera_count if self.discovery else 0
        online_count = self.discovery.online_count if self.discovery else 0
        return redact(
            {
                "shard_id": self.shard_id,
                "label": self.label,
                "region": auth.region if auth else self.region,
                "state": self.auth_state,
                "status_text": self.auth_status_text,
                "last_error": self.last_error,
                "authenticated": is_auth,
                "sid_fingerprint": auth.sid_fingerprint if auth else "<none>",
                "dev_id_prefix": auth.dev_id_prefix if auth else "",
                "session_age_days": age_days,
                "ttl_remaining_hours": ttl["ttl_remaining_hours"],
                "ttl_status": ttl["ttl_status"],
                "needs_rescan": ttl["needs_rescan"],
                "has_qr": bool(self.challenge and self.challenge.image_png),
                "qr_url": f"/api/shards/{self.shard_id}/qr.png"
                if (self.challenge and self.challenge.image_png)
                else None,
                "camera_count": cam_count,
                "online_count": online_count,
                "mqtt_connected": bool(self.mqtt and self.mqtt.is_connected),
                "cameras": [c.as_dict() for c in self.discovery.cameras] if self.discovery else [],
            }
        )


class ShardManager:
    """Manages isolated regional Ezykam accounts so 1 expired cookie never blinds all stores."""

    def __init__(
        self,
        *,
        shards_dir: Path,
        client_factory: Callable[..., EzykamClient],
        mqtt_factory: Callable[..., EzykamMqttClient],
        discover_fn: Callable[[EzykamClient], Awaitable[DiscoveryResult]],
        assess_fn: Callable[[str, Any, float], Any],
        on_log: Callable[[str, str, str], None],
        on_change: Callable[[], None],
    ) -> None:
        self.shards_dir = Path(shards_dir).resolve()
        _ensure_private_dir(self.shards_dir)
        self._client_factory = client_factory
        self._mqtt_factory = mqtt_factory
        self._discover_fn = discover_fn
        self._assess_fn = assess_fn
        self._log = on_log
        self._on_change = on_change
        self.shards: dict[str, RegionalShard] = {}
        self._load_existing_shards()

    def _load_existing_shards(self) -> None:
        meta_path = self.shards_dir / "_registry.json"
        registry: dict[str, dict[str, str]] = {}
        if meta_path.is_file():
            try:
                registry = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                registry = {}

        for shard_id, info in registry.items():
            try:
                sid = _validate_token(shard_id, "shard_id")
            except ValueError:
                continue
            if sid == "primary":
                continue
            self.shards[sid] = RegionalShard(
                shard_id=sid,
                label=str(info.get("label") or sid),
                region=str(info.get("region") or "EU"),
                session_path=self.shards_dir / f"{sid}.json",
            )

    def _persist_registry(self) -> None:
        _ensure_private_dir(self.shards_dir)
        reg = {
            sid: {"label": sh.label, "region": sh.region}
            for sid, sh in self.shards.items()
        }
        tmp = self.shards_dir / "._registry.json.tmp"
        final = self.shards_dir / "_registry.json"
        tmp.write_text(json.dumps(reg, indent=2), encoding="utf-8")
        _ensure_private_file(tmp)
        tmp.replace(final)
        _ensure_private_file(final)

    def ensure_shard(
        self, shard_id: str, *, label: str | None = None, region: str = "EU"
    ) -> RegionalShard:
        sid = _validate_token(shard_id, "shard_id")
        if sid == "primary":
            raise ValueError("'primary' is reserved for the root account session")
        existing = self.shards.get(sid)
        if existing is not None:
            if label:
                existing.label = str(label)
            if region:
                existing.region = str(region)
            self._persist_registry()
            return existing
        shard = RegionalShard(
            shard_id=sid,
            label=str(label or sid),
            region=str(region or "EU"),
            session_path=self.shards_dir / f"{sid}.json",
        )
        self.shards[sid] = shard
        self._persist_registry()
        self._log("info", "shards", f"Registered regional shard '{sid}' ({shard.label}, {shard.region})")
        self._on_change()
        return shard

    async def start_qr_login(
        self, shard_id: str, *, label: str | None = None, region: str = "EU"
    ) -> dict[str, Any]:
        shard = self.ensure_shard(shard_id, label=label, region=region)
        async with shard.lock:
            await self._cancel_qr(shard)
            await self._stop_mqtt(shard)
            if shard.client is not None:
                await shard.client.close()
                shard.client = None
            shard.discovery = None
            shard.assessments.clear()
            shard.last_error = None

            client = self._client_factory(region=shard.region)
            flow = QrLoginFlow(
                client,
                on_progress=lambda m: self._log("info", "shards", f"[{shard.shard_id}] {m}"),
            )
            t0 = time.perf_counter()
            try:
                challenge = await flow.start()
            except (QrLoginError, EzykamError) as exc:
                await client.close()
                shard.auth_state = "error"
                shard.last_error = f"{type(exc).__name__}: {exc}"
                shard.auth_status_text = f"QR start failed: {exc}"
                self._on_change()
                raise

            shard.qr_mint_ms = (time.perf_counter() - t0) * 1000.0
            shard.client = client
            shard.flow = flow
            shard.challenge = challenge
            shard.auth_state = "qr_pending"
            shard.auth_status_text = f"Scan QR in ezyKam+ app to connect regional shard '{shard.label}'."
            shard.qr_task = asyncio.create_task(
                self._poll_qr(shard, client, flow), name=f"shard-qr-{shard.shard_id}"
            )
            self._on_change()
            return shard.auth_summary()

    async def _poll_qr(
        self, shard: RegionalShard, client: EzykamClient, flow: QrLoginFlow
    ) -> None:
        try:
            session = await flow.wait_for_approval(timeout=300.0)
        except asyncio.CancelledError:
            return
        except Exception as exc:  # noqa: BLE001
            shard.auth_state = "error"
            shard.last_error = f"{type(exc).__name__}: {exc}"
            shard.auth_status_text = str(exc)
            self._on_change()
            return

        _ensure_private_dir(shard.session_path.parent)
        shard.session_path.write_text(
            json.dumps(session.to_dict(), indent=2, sort_keys=True), encoding="utf-8"
        )
        _ensure_private_file(shard.session_path)
        shard.auth_state = "authenticated"
        shard.last_error = None
        shard.auth_status_text = f"Authenticated ({session.sid_fingerprint}); running discovery..."
        self._log("ok", "shards", f"[{shard.shard_id}] QR scan approved (fp={session.sid_fingerprint})")
        self._on_change()
        try:
            await self.discover_shard(shard.shard_id, probe_rtc=True)
        except Exception as exc:  # noqa: BLE001
            self._log("warn", "shards", f"[{shard.shard_id}] Post-login discovery failed: {exc}")

    async def restore_shard(self, shard_id: str, *, auto_discover: bool = True) -> bool:
        sid = _validate_token(shard_id, "shard_id")
        shard = self.shards.get(sid)
        if shard is None or not shard.session_path.is_file():
            return False
        async with shard.lock:
            await self._cancel_qr(shard)
            await self._stop_mqtt(shard)
            if shard.client is not None:
                await shard.client.close()
                shard.client = None
            raw = json.loads(shard.session_path.read_text(encoding="utf-8"))
            auth = AuthSession.from_dict(raw)
            if not auth.is_complete:
                shard.auth_state = "idle"
                return False
            shard.client = self._client_factory(auth=auth, region=auth.region)
            shard.auth_state = "authenticated"
            shard.last_error = None
            shard.auth_status_text = f"Restored shard (fp={auth.sid_fingerprint})"
            self._on_change()
        if auto_discover:
            try:
                await self.discover_shard(sid, probe_rtc=True)
            except SessionExpiredError as exc:
                shard.auth_state = "error"
                shard.last_error = str(exc)
                shard.auth_status_text = "Shard session expired; re-scan QR."
                self._on_change()
                return False
            except Exception as exc:  # noqa: BLE001
                self._log("warn", "shards", f"[{sid}] Discovery failed: {exc}")
        return True

    async def restore_all_saved(self, *, auto_discover: bool = True) -> int:
        restored = 0
        for sid in list(self.shards):
            if self.shards[sid].session_path.is_file():
                if await self.restore_shard(sid, auto_discover=auto_discover):
                    restored += 1
        return restored

    async def discover_shard(self, shard_id: str, *, probe_rtc: bool = True) -> DiscoveryResult:
        sid = _validate_token(shard_id, "shard_id")
        shard = self.shards.get(sid)
        if shard is None or shard.client is None or not shard.client.is_authenticated:
            raise RuntimeError(f"Shard {shard_id!r} is not authenticated")
        t0 = time.perf_counter()
        res = await self._discover_fn(shard.client)
        shard.discovery = res
        shard.discovery_ms = (time.perf_counter() - t0) * 1000.0
        if probe_rtc:
            for cam in res.cameras:
                if cam.online:
                    try:
                        t_rtc = time.perf_counter()
                        cfg = await shard.client.rtc_config(cam.device_id)
                        shard.assessments[cam.device_id] = self._assess_fn(
                            cam.device_id, cfg, (time.perf_counter() - t_rtc) * 1000.0
                        )
                    except Exception:  # noqa: BLE001
                        pass
        self._log("ok", "shards", f"[{sid}] Discovered {res.camera_count} camera(s)")
        self._on_change()
        return res

    async def ensure_mqtt(self, shard: RegionalShard) -> EzykamMqttClient:
        if shard.client is None or not shard.client.is_authenticated:
            raise RuntimeError(f"Shard {shard.shard_id!r} is not authenticated")
        async with shard.mqtt_lock:
            if shard.mqtt is not None and shard.mqtt.is_connected:
                return shard.mqtt
            if shard.mqtt is not None:
                await shard.mqtt.stop()
                shard.mqtt = None
            t0 = time.perf_counter()
            creds = await shard.client.get_msid()
            shard.get_msid_ms = (time.perf_counter() - t0) * 1000.0
            if not isinstance(creds, dict) or not creds.get("msid"):
                raise EzykamProtocolError(f"[{shard.shard_id}] getMsid returned no credentials")
            msid = str(creds["msid"])
            host = shard.client.auth.mqtt_url_cpplus or "m1-cube.cppluscloud.com"
            if ":" in host:
                host = host.split(":", 1)[0]
            mqtt = self._mqtt_factory(
                host=host,
                msid=msid,
                password=str(creds.get("password") or ""),
                on_message=shard.router.dispatch,
            )
            mqtt.subscribe(user_topic(msid), qos=1)
            t_conn = time.perf_counter()
            await mqtt.start()
            await mqtt.wait_connected(timeout=25.0)
            shard.mqtt_connect_ms = (time.perf_counter() - t_conn) * 1000.0
            shard.mqtt = mqtt
            self._on_change()
            return mqtt

    async def remove_shard(self, shard_id: str) -> bool:
        sid = _validate_token(shard_id, "shard_id")
        shard = self.shards.pop(sid, None)
        if shard is None:
            return False
        await self._cancel_qr(shard)
        await self._stop_mqtt(shard)
        if shard.client is not None:
            await shard.client.close()
        shard.session_path.unlink(missing_ok=True)
        self._persist_registry()
        self._on_change()
        return True

    def resolve_device(self, device_id: str) -> tuple[RegionalShard, Camera] | None:
        for shard in self.shards.values():
            if shard.discovery is None:
                continue
            for cam in shard.discovery.cameras:
                if cam.device_id == device_id:
                    return shard, cam
        return None

    async def _cancel_qr(self, shard: RegionalShard) -> None:
        if shard.flow is not None:
            shard.flow.cancel()
        if shard.qr_task is not None and not shard.qr_task.done():
            shard.qr_task.cancel()
            try:
                await shard.qr_task
            except asyncio.CancelledError:
                pass
        shard.qr_task = None
        shard.flow = None

    async def _stop_mqtt(self, shard: RegionalShard) -> None:
        if shard.mqtt is not None:
            try:
                await shard.mqtt.stop()
            except Exception:  # noqa: BLE001
                pass
            shard.mqtt = None

    async def shutdown(self) -> None:
        for shard in list(self.shards.values()):
            await self._cancel_qr(shard)
            await self._stop_mqtt(shard)
            if shard.client is not None:
                await shard.client.close()
                shard.client = None
