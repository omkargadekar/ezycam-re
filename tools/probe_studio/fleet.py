"""130-Outlet Fleet Control Plane: store enrollment, signed heartbeats, SLA & rollout KPIs."""

from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import json
from pathlib import Path
import re
import secrets
import threading
import time
from typing import Any
import uuid

from custom_components.ezykam.core.redact import redact
from tools.probe_studio.recorder import _ensure_private_dir, _ensure_private_file

TARGET_FLEET_OUTLETS = 130
PILOT_TARGET_OUTLETS = 10
DEFAULT_HEARTBEAT_TTL_S = 120.0
STORE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{1,62}$")

ALLOWED_REMOTE_COMMANDS = {
    "flush_outbox",
    "enable_lan_only",
    "disable_lan_only",
    "verify_chain",
    "trigger_digest",
    "enable_privacy_blur",
    "disable_privacy_blur",
}

NIRULAS_PILOT_TEMPLATES: list[dict[str, Any]] = [
    {"store_id": "nirulas-cp-01", "store_name": "Connaught Place Flagship", "city": "New Delhi", "region": "NCR-Central", "target_cameras": 3},
    {"store_id": "nirulas-bm-02", "store_name": "Bengali Market CP", "city": "New Delhi", "region": "NCR-Central", "target_cameras": 3},
    {"store_id": "nirulas-hkv-03", "store_name": "Hauz Khas Village", "city": "New Delhi", "region": "NCR-South", "target_cameras": 3},
    {"store_id": "nirulas-gk2-04", "store_name": "Greater Kailash II", "city": "New Delhi", "region": "NCR-South", "target_cameras": 3},
    {"store_id": "nirulas-km-05", "store_name": "Khan Market Express", "city": "New Delhi", "region": "NCR-Central", "target_cameras": 2},
    {"store_id": "nirulas-n18-06", "store_name": "Noida Sector 18", "city": "Noida", "region": "NCR-East", "target_cameras": 3},
    {"store_id": "nirulas-ch-07", "store_name": "DLF CyberHub", "city": "Gurugram", "region": "NCR-West", "target_cameras": 4},
    {"store_id": "nirulas-ind-08", "store_name": "Indirapuram Habitat", "city": "Ghaziabad", "region": "NCR-East", "target_cameras": 3},
    {"store_id": "nirulas-vk-09", "store_name": "Vasant Kunj Ambience", "city": "New Delhi", "region": "NCR-South", "target_cameras": 3},
    {"store_id": "nirulas-kb-10", "store_name": "Karol Bagh Ajmal Khan", "city": "New Delhi", "region": "NCR-North", "target_cameras": 3},
]


def _utcnow_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _canonical_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def compute_heartbeat_signature(secret: str, payload: dict[str, Any]) -> str:
    msg = _canonical_json(payload).encode("utf-8")
    return "sha256=" + hmac.new(secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()


class FleetControlPlane:
    """Manages 10-store pilot & 130-outlet store nodes, heartbeats, SLA & remote commands."""

    def __init__(self, fleet_dir: Path, *, target_fleet_size: int = TARGET_FLEET_OUTLETS) -> None:
        self.fleet_dir = Path(fleet_dir).resolve()
        self.target_fleet_size = max(1, int(target_fleet_size))
        _ensure_private_dir(self.fleet_dir)
        self._lock = threading.Lock()
        self._stores: dict[str, dict[str, Any]] = {}
        self._secrets: dict[str, str] = {}
        self._load()

    def _state_path(self) -> Path:
        return self.fleet_dir / "fleet_state.json"

    def _secrets_path(self) -> Path:
        return self.fleet_dir / "fleet_tokens.json"

    def _load(self) -> None:
        if self._state_path().is_file():
            try:
                raw = json.loads(self._state_path().read_text(encoding="utf-8"))
                self._stores = dict(raw.get("stores") or {})
            except Exception:  # noqa: BLE001
                pass
        if self._secrets_path().is_file():
            try:
                raw_sec = json.loads(self._secrets_path().read_text(encoding="utf-8"))
                self._secrets = {str(k): str(v) for k, v in (raw_sec or {}).items()}
            except Exception:  # noqa: BLE001
                pass

    def _persist_locked(self) -> None:
        _ensure_private_dir(self.fleet_dir)
        tmp_st = self._state_path().with_suffix(".json.tmp")
        tmp_st.write_text(json.dumps(redact({"stores": self._stores}), indent=2), encoding="utf-8")
        _ensure_private_file(tmp_st)
        tmp_st.replace(self._state_path())
        _ensure_private_file(self._state_path())

        # Keep HMAC tokens strictly isolated in 0600 file; never pass to snapshot/public JSON.
        tmp_sec = self._secrets_path().with_suffix(".json.tmp")
        tmp_sec.write_text(json.dumps(self._secrets, indent=2), encoding="utf-8")
        _ensure_private_file(tmp_sec)
        tmp_sec.replace(self._secrets_path())
        _ensure_private_file(self._secrets_path())

    @staticmethod
    def _validate_store_id(store_id: str) -> str:
        sid = str(store_id or "").strip()
        if not STORE_ID_RE.match(sid):
            raise ValueError("store_id must match [A-Za-z0-9][A-Za-z0-9_.-]{1,62}")
        return sid

    def enroll_store(
        self,
        store_id: str,
        *,
        store_name: str = "",
        city: str = "New Delhi",
        region: str = "NCR",
        tier: str = "pilot_10",
        target_cameras: int = 3,
        edge_capex_inr: float = 16500.0,
        rotate_token: bool = False,
    ) -> dict[str, Any]:
        """Enroll or update a store N100 node; returns one-time plaintext HMAC token only on mint/rotate."""
        sid = self._validate_store_id(store_id)
        with self._lock:
            existing = self._stores.get(sid)
            minted_token: str | None = None
            if sid not in self._secrets or rotate_token:
                minted_token = secrets.token_urlsafe(24)
                self._secrets[sid] = minted_token
            tok_fp = hashlib.sha256(self._secrets[sid].encode("utf-8")).hexdigest()[:12]

            rec = existing or {
                "store_id": sid,
                "enrolled_at": _utcnow_iso(),
                "last_heartbeat_at": None,
                "last_heartbeat_epoch": 0.0,
                "heartbeat_count": 0,
                "telemetry": {},
                "pending_commands": [],
                "command_history": [],
            }
            rec["store_name"] = str(store_name or rec.get("store_name") or sid)[:120]
            rec["city"] = str(city or rec.get("city") or "New Delhi")[:60]
            rec["region"] = str(region or rec.get("region") or "NCR")[:40]
            rec["tier"] = "rollout_130" if tier == "rollout_130" else "pilot_10"
            rec["target_cameras"] = max(1, min(32, int(target_cameras)))
            rec["edge_capex_inr"] = max(1000.0, float(edge_capex_inr))
            rec["token_fingerprint"] = tok_fp
            self._stores[sid] = rec
            self._persist_locked()

            out = self._compute_store_view_locked(rec, now_epoch=time.time())
            if minted_token is not None:
                out["enrollment_token_once"] = minted_token
            return out

    def seed_pilot_10(self) -> list[dict[str, Any]]:
        """Pre-provision Nirula's 10 flagship pilot outlets cleanly as PENDING_INSTALL."""
        seeded: list[dict[str, Any]] = []
        for tpl in NIRULAS_PILOT_TEMPLATES:
            seeded.append(
                self.enroll_store(
                    tpl["store_id"],
                    store_name=tpl["store_name"],
                    city=tpl["city"],
                    region=tpl["region"],
                    tier="pilot_10",
                    target_cameras=tpl["target_cameras"],
                )
            )
        return seeded

    def remove_store(self, store_id: str) -> bool:
        sid = self._validate_store_id(store_id)
        with self._lock:
            removed = sid in self._stores
            self._stores.pop(sid, None)
            self._secrets.pop(sid, None)
            self._persist_locked()
            return removed

    def queue_command(
        self,
        store_id: str,
        *,
        command: str,
        args: dict[str, Any] | None = None,
        actor: str = "operator",
    ) -> dict[str, Any]:
        sid = self._validate_store_id(store_id)
        cmd = str(command or "").strip()
        if cmd not in ALLOWED_REMOTE_COMMANDS:
            raise ValueError(f"Unsupported remote command '{cmd}'; allowed={sorted(ALLOWED_REMOTE_COMMANDS)}")
        with self._lock:
            rec = self._stores.get(sid)
            if rec is None:
                raise KeyError(f"Store {sid} is not enrolled")
            item = redact(
                {
                    "cmd_id": uuid.uuid4().hex[:10],
                    "command": cmd,
                    "args": args or {},
                    "actor": actor,
                    "queued_at": _utcnow_iso(),
                    "status": "QUEUED",
                }
            )
            pending = list(rec.get("pending_commands") or [])
            pending.append(item)
            rec["pending_commands"] = pending[-20:]
            self._persist_locked()
            return dict(item)

    def record_heartbeat(
        self,
        payload: dict[str, Any],
        *,
        signature_header: str | None = None,
        require_signature_if_enrolled: bool = True,
        now_epoch: float | None = None,
    ) -> dict[str, Any]:
        """Ingest telemetry heartbeat from a Store-Edge N100 node (or local Edge node)."""
        sid = self._validate_store_id(str(payload.get("store_id") or ""))
        now_ep = float(now_epoch if now_epoch is not None else time.time())

        with self._lock:
            secret = self._secrets.get(sid)
            if secret is not None and require_signature_if_enrolled:
                expected = compute_heartbeat_signature(secret, payload)
                supplied = str(signature_header or "").strip()
                if not supplied or not hmac.compare_digest(expected, supplied):
                    raise PermissionError(f"Invalid or missing HMAC heartbeat signature for store {sid}")

            rec = self._stores.get(sid)
            if rec is None:
                # Auto-enroll trusted/local self-node if not yet in registry
                tok = secrets.token_urlsafe(24)
                self._secrets[sid] = tok
                rec = {
                    "store_id": sid,
                    "store_name": str(payload.get("store_name") or sid)[:120],
                    "city": str(payload.get("city") or "New Delhi")[:60],
                    "region": str(payload.get("region") or "NCR")[:40],
                    "tier": "rollout_130" if payload.get("tier") == "rollout_130" else "pilot_10",
                    "target_cameras": int(payload.get("camera_count") or 3),
                    "edge_capex_inr": float(payload.get("edge_box_capex_inr") or 16500.0),
                    "token_fingerprint": hashlib.sha256(tok.encode("utf-8")).hexdigest()[:12],
                    "enrolled_at": _utcnow_iso(),
                    "pending_commands": [],
                    "command_history": [],
                }
                self._stores[sid] = rec

            if payload.get("store_name"):
                rec["store_name"] = str(payload["store_name"])[:120]
            rec["last_heartbeat_at"] = _utcnow_iso()
            rec["last_heartbeat_epoch"] = now_ep
            rec["heartbeat_count"] = int(rec.get("heartbeat_count") or 0) + 1
            rec["telemetry"] = redact(
                {
                    "camera_count": int(payload.get("camera_count") or rec.get("target_cameras") or 0),
                    "active_streams": int(payload.get("active_streams") or 0),
                    "turn_relay_pct": float(payload.get("turn_relay_pct") or 0.0),
                    "ice_mode": str(payload.get("ice_mode") or "all"),
                    "avg_queue_count": float(payload.get("avg_queue_count") or 0.0),
                    "avg_wait_s": float(payload.get("avg_wait_s") or 0.0),
                    "unbilled_exceptions": int(payload.get("unbilled_exceptions") or 0),
                    "outbox_pending": int(payload.get("outbox_pending") or 0),
                    "outbox_synced_total": int(payload.get("outbox_synced_total") or 0),
                    "vault_chain_intact": bool(payload.get("vault_chain_intact", True)),
                    "worm_locked_chunks": int(payload.get("worm_locked_chunks") or 0),
                    "rss_mb": float(payload.get("rss_mb") or 0.0),
                    "cpu_temp_c": float(payload["cpu_temp_c"]) if payload.get("cpu_temp_c") is not None else None,
                    "disk_used_pct": float(payload.get("disk_used_pct") or 0.0),
                    "app_version": str(payload.get("app_version") or "4.0-edge")[:32],
                }
            )

            dispatched: list[dict[str, Any]] = []
            for cmd in list(rec.get("pending_commands") or []):
                cmd["status"] = "DISPATCHED"
                cmd["dispatched_at"] = _utcnow_iso()
                dispatched.append(cmd)
            if dispatched:
                hist = list(rec.get("command_history") or []) + dispatched
                rec["command_history"] = hist[-30:]
                rec["pending_commands"] = []

            self._persist_locked()
            store_view = self._compute_store_view_locked(rec, now_epoch=now_ep)
            return {
                "store": store_view,
                "commands": dispatched,
            }

    @staticmethod
    def _compute_store_view_locked(
        rec: dict[str, Any], *, now_epoch: float, ttl_s: float = DEFAULT_HEARTBEAT_TTL_S
    ) -> dict[str, Any]:
        last_ep = float(rec.get("last_heartbeat_epoch") or 0.0)
        tel = rec.get("telemetry") or {}
        if last_ep <= 0:
            sla = "PENDING_INSTALL"
            age_s = None
        else:
            age_s = round(max(0.0, now_epoch - last_ep), 1)
            if age_s > ttl_s:
                sla = "OFFLINE"
            elif (
                not tel.get("vault_chain_intact", True)
                or float(tel.get("turn_relay_pct") or 0.0) >= 50.0
                or int(tel.get("unbilled_exceptions") or 0) >= 3
                or float(tel.get("avg_wait_s") or 0.0) >= 180.0
                or float(tel.get("disk_used_pct") or 0.0) >= 90.0
            ):
                sla = "DEGRADED"
            else:
                sla = "HEALTHY"

        return redact(
            {
                "store_id": rec["store_id"],
                "store_name": rec.get("store_name") or rec["store_id"],
                "city": rec.get("city") or "New Delhi",
                "region": rec.get("region") or "NCR",
                "tier": rec.get("tier") or "pilot_10",
                "target_cameras": rec.get("target_cameras", 3),
                "edge_capex_inr": rec.get("edge_capex_inr", 16500.0),
                "token_fingerprint": rec.get("token_fingerprint"),
                "enrolled_at": rec.get("enrolled_at"),
                "last_heartbeat_at": rec.get("last_heartbeat_at"),
                "heartbeat_age_s": age_s,
                "heartbeat_count": rec.get("heartbeat_count", 0),
                "sla_status": sla,
                "telemetry": tel,
                "pending_commands_count": len(rec.get("pending_commands") or []),
                "recent_commands": list(reversed((rec.get("command_history") or [])[-5:])),
            }
        )

    def provision_bundle(self, store_id: str, *, hq_base_url: str = "http://127.0.0.1:8765") -> dict[str, Any]:
        sid = self._validate_store_id(store_id)
        with self._lock:
            rec = self._stores.get(sid)
            if rec is None:
                raise KeyError(f"Store {sid} is not enrolled")
            env_text = (
                f"EZYKAM_STORE_ID={sid}\n"
                f"EZYKAM_STORE_NAME={rec.get('store_name', sid)}\n"
                f"EZYKAM_HQ_URL={hq_base_url.rstrip('/')}/api/hq/ingest\n"
                f"EZYKAM_HEARTBEAT_URL={hq_base_url.rstrip('/')}/api/fleet/heartbeat\n"
                "EZYKAM_STORE_HMAC_TOKEN=<REPLACE_WITH_MINTED_ENROLLMENT_TOKEN>\n"
                "EZYKAM_ICE_LAN_ONLY=1\n"
                "EZYKAM_ENCRYPT_VAULT=1\n"
            )
            compose_cmd = (
                f"EZYKAM_STORE_ID={sid} docker compose -f deploy/docker-compose.edge.yml up -d"
            )
            return {
                "store_id": sid,
                "token_fingerprint": rec.get("token_fingerprint"),
                "env_template": env_text,
                "docker_command": compose_cmd,
                "systemd_unit": "sudo systemctl enable --now nirulas-edge.service",
            }

    def get_store_secret(self, store_id: str) -> str | None:
        with self._lock:
            return self._secrets.get(store_id)

    def summary(self, *, now_epoch: float | None = None) -> dict[str, Any]:
        ep = float(now_epoch if now_epoch is not None else time.time())
        with self._lock:
            views = [self._compute_store_view_locked(r, now_epoch=ep) for r in self._stores.values()]

        views.sort(key=lambda v: (v["tier"] != "pilot_10", v["sla_status"] == "PENDING_INSTALL", v["store_id"]))
        healthy = sum(1 for v in views if v["sla_status"] == "HEALTHY")
        degraded = sum(1 for v in views if v["sla_status"] == "DEGRADED")
        offline = sum(1 for v in views if v["sla_status"] == "OFFLINE")
        pending_install = sum(1 for v in views if v["sla_status"] == "PENDING_INSTALL")
        online = healthy + degraded

        online_tels = [v["telemetry"] for v in views if v["sla_status"] in ("HEALTHY", "DEGRADED")]
        avg_turn = (
            round(sum(float(t.get("turn_relay_pct") or 0.0) for t in online_tels) / len(online_tels), 1)
            if online_tels
            else 0.0
        )
        avg_queue = (
            round(sum(float(t.get("avg_queue_count") or 0.0) for t in online_tels) / len(online_tels), 2)
            if online_tels
            else 0.0
        )
        avg_wait = (
            round(sum(float(t.get("avg_wait_s") or 0.0) for t in online_tels) / len(online_tels), 1)
            if online_tels
            else 0.0
        )
        total_unbilled = sum(int(t.get("unbilled_exceptions") or 0) for t in online_tels)
        pilot_views = [v for v in views if v["tier"] == "pilot_10"]
        pilot_online = sum(1 for v in pilot_views if v["sla_status"] in ("HEALTHY", "DEGRADED"))

        return redact(
            {
                "kpis": {
                    "target_fleet_size": self.target_fleet_size,
                    "pilot_target": PILOT_TARGET_OUTLETS,
                    "enrolled_stores": len(views),
                    "online_stores": online,
                    "healthy_stores": healthy,
                    "degraded_stores": degraded,
                    "offline_stores": offline,
                    "pending_install_stores": pending_install,
                    "pilot_enrolled": len(pilot_views),
                    "pilot_online": pilot_online,
                    "rollout_pct": round((online / self.target_fleet_size) * 100.0, 1),
                    "avg_turn_relay_pct": avg_turn,
                    "fleet_avg_queue": avg_queue,
                    "fleet_avg_wait_s": avg_wait,
                    "total_unbilled_exceptions": total_unbilled,
                },
                "allowed_commands": sorted(ALLOWED_REMOTE_COMMANDS),
                "stores": views,
            }
        )
