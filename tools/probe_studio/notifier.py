"""Async Slack/HMAC webhook alert dispatcher with cooldown deduplication & audit log."""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
import datetime as dt
import hashlib
import hmac
import json
import logging
from pathlib import Path
import time
from typing import Any
from urllib.parse import urlparse

import aiohttp

from custom_components.ezykam.core.redact import redact
from tools.probe_studio.recorder import _ensure_private_dir, _ensure_private_file

_LOGGER = logging.getLogger(__name__)


def _utcnow_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _validate_webhook_url(url: str) -> str:
    cleaned = str(url or "").strip()
    if not cleaned:
        return ""
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Webhook URL must use http:// or https:// with a valid host")
    return cleaned


@dataclass(slots=True)
class WebhookConfig:
    """Configuration for outbound Slack/Discord/HMAC alert notifications."""

    enabled: bool = False
    webhook_url: str = ""
    signing_secret: str = ""
    cooldown_seconds: float = 120.0
    timeout_seconds: float = 5.0
    notify_day2_expiry: bool = True
    notify_ai_alerts: bool = True
    notify_pos_exceptions: bool = True
    notify_camera_health: bool = True
    studio_base_url: str = "http://127.0.0.1:8765"

    def sanitized(self) -> "WebhookConfig":
        return WebhookConfig(
            enabled=bool(self.enabled),
            webhook_url=_validate_webhook_url(self.webhook_url),
            signing_secret=str(self.signing_secret or "")[:256],
            cooldown_seconds=max(5.0, min(86400.0, float(self.cooldown_seconds))),
            timeout_seconds=max(1.0, min(15.0, float(self.timeout_seconds))),
            notify_day2_expiry=bool(self.notify_day2_expiry),
            notify_ai_alerts=bool(self.notify_ai_alerts),
            notify_pos_exceptions=bool(self.notify_pos_exceptions),
            notify_camera_health=bool(self.notify_camera_health),
            studio_base_url=str(self.studio_base_url or "http://127.0.0.1:8765").strip()[:256],
        )

    def public_dict(self) -> dict[str, Any]:
        """Serialize configuration with secrets strictly masked."""
        return {
            "enabled": self.enabled,
            "webhook_url": self.webhook_url,
            "has_signing_secret": bool(self.signing_secret),
            "cooldown_seconds": self.cooldown_seconds,
            "timeout_seconds": self.timeout_seconds,
            "notify_day2_expiry": self.notify_day2_expiry,
            "notify_ai_alerts": self.notify_ai_alerts,
            "notify_pos_exceptions": self.notify_pos_exceptions,
            "notify_camera_health": self.notify_camera_health,
            "studio_base_url": self.studio_base_url,
        }


class AlertNotifier:
    """Delivers Slack-compatible + HMAC-SHA256 signed alerts with bounded retries."""

    def __init__(self, config_path: Path | None = None) -> None:
        self._config_path = config_path
        self.config = WebhookConfig()
        self._last_sent_mono: dict[str, float] = {}
        self.deliveries: deque[dict[str, Any]] = deque(maxlen=50)
        self.sent_count = 0
        self.failed_count = 0
        self._load_config()

    def _load_config(self) -> None:
        if self._config_path is None or not self._config_path.is_file():
            return
        try:
            raw = json.loads(self._config_path.read_text(encoding="utf-8"))
            self.config = WebhookConfig(
                enabled=bool(raw.get("enabled", False)),
                webhook_url=str(raw.get("webhook_url") or ""),
                signing_secret=str(raw.get("signing_secret") or ""),
                cooldown_seconds=float(raw.get("cooldown_seconds", 120.0)),
                timeout_seconds=float(raw.get("timeout_seconds", 5.0)),
                notify_day2_expiry=bool(raw.get("notify_day2_expiry", True)),
                notify_ai_alerts=bool(raw.get("notify_ai_alerts", True)),
                notify_pos_exceptions=bool(raw.get("notify_pos_exceptions", True)),
                notify_camera_health=bool(raw.get("notify_camera_health", True)),
                studio_base_url=str(raw.get("studio_base_url") or "http://127.0.0.1:8765"),
            ).sanitized()
        except Exception:  # noqa: BLE001
            pass

    def _persist_config(self) -> None:
        if self._config_path is None:
            return
        _ensure_private_dir(self._config_path.parent)
        raw = {
            "enabled": self.config.enabled,
            "webhook_url": self.config.webhook_url,
            "signing_secret": self.config.signing_secret,
            "cooldown_seconds": self.config.cooldown_seconds,
            "timeout_seconds": self.config.timeout_seconds,
            "notify_day2_expiry": self.config.notify_day2_expiry,
            "notify_ai_alerts": self.config.notify_ai_alerts,
            "notify_pos_exceptions": self.config.notify_pos_exceptions,
            "notify_camera_health": self.config.notify_camera_health,
            "studio_base_url": self.config.studio_base_url,
        }
        tmp = self._config_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(raw, indent=2), encoding="utf-8")
        _ensure_private_file(tmp)
        tmp.replace(self._config_path)
        _ensure_private_file(self._config_path)

    def update_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        cur = self.config
        merged = WebhookConfig(
            enabled=bool(patch.get("enabled", cur.enabled)),
            webhook_url=str(patch.get("webhook_url", cur.webhook_url)),
            signing_secret=(
                str(patch["signing_secret"])
                if "signing_secret" in patch and patch["signing_secret"] is not None
                else cur.signing_secret
            ),
            cooldown_seconds=float(patch.get("cooldown_seconds", cur.cooldown_seconds)),
            timeout_seconds=float(patch.get("timeout_seconds", cur.timeout_seconds)),
            notify_day2_expiry=bool(patch.get("notify_day2_expiry", cur.notify_day2_expiry)),
            notify_ai_alerts=bool(patch.get("notify_ai_alerts", cur.notify_ai_alerts)),
            notify_pos_exceptions=bool(patch.get("notify_pos_exceptions", cur.notify_pos_exceptions)),
            notify_camera_health=bool(patch.get("notify_camera_health", cur.notify_camera_health)),
            studio_base_url=str(patch.get("studio_base_url", cur.studio_base_url)),
        ).sanitized()
        self.config = merged
        self._persist_config()
        return merged.public_dict()

    def status(self) -> dict[str, Any]:
        return redact(
            {
                "config": self.config.public_dict(),
                "sent_count": self.sent_count,
                "failed_count": self.failed_count,
                "deliveries": list(self.deliveries),
            }
        )

    def _category_enabled(self, category: str) -> bool:
        if category == "session_expiry":
            return self.config.notify_day2_expiry
        if category == "ai_alert":
            return self.config.notify_ai_alerts
        if category == "pos_exception":
            return self.config.notify_pos_exceptions
        if category == "camera_health":
            return self.config.notify_camera_health
        return True

    async def send_alert(
        self,
        *,
        category: str,
        dedup_key: str,
        title: str,
        message: str,
        severity: str = "warn",
        details: dict[str, Any] | None = None,
        bypass_cooldown: bool = False,
    ) -> dict[str, Any] | None:
        """Dispatch an alert payload if configured, enabled, and outside cooldown."""
        cfg = self.config
        if not bypass_cooldown:
            if not cfg.enabled or not cfg.webhook_url or not self._category_enabled(category):
                return None
            now_mono = time.monotonic()
            last_at = self._last_sent_mono.get(dedup_key, 0.0)
            if (now_mono - last_at) < cfg.cooldown_seconds:
                return None
            self._last_sent_mono[dedup_key] = now_mono
        elif not cfg.webhook_url:
            raise RuntimeError("Configure a webhook_url before sending a test notification")

        body_obj = redact(
            {
                "text": f"[{severity.upper()}] {title} — {message} ({cfg.studio_base_url})",
                "source": "ezykam-probe-studio",
                "category": category,
                "severity": severity,
                "title": title,
                "message": message,
                "ts": _utcnow_iso(),
                "studio_url": cfg.studio_base_url,
                "details": details or {},
            }
        )
        raw_bytes = json.dumps(body_obj, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json; charset=utf-8"}
        if cfg.signing_secret:
            sig = hmac.new(
                cfg.signing_secret.encode("utf-8"), raw_bytes, hashlib.sha256
            ).hexdigest()
            headers["X-Ezykam-Signature"] = f"sha256={sig}"

        timeout = aiohttp.ClientTimeout(total=cfg.timeout_seconds)
        http_status: int | None = None
        err_msg: str | None = None
        ok_sent = False
        async with aiohttp.ClientSession(timeout=timeout) as session:
            for attempt in range(2):
                try:
                    async with session.post(cfg.webhook_url, data=raw_bytes, headers=headers) as resp:
                        http_status = resp.status
                        if 200 <= resp.status < 300:
                            ok_sent = True
                            err_msg = None
                            break
                        err_msg = f"HTTP {resp.status}"
                except Exception as exc:  # noqa: BLE001
                    err_msg = f"{type(exc).__name__}: {exc}"
                if attempt == 0:
                    await asyncio.sleep(0.35)

        if ok_sent:
            self.sent_count += 1
        else:
            self.failed_count += 1
        record = redact(
            {
                "ts": _utcnow_iso(),
                "category": category,
                "dedup_key": dedup_key,
                "title": title,
                "ok": ok_sent,
                "http_status": http_status,
                "error": err_msg,
            }
        )
        self.deliveries.append(record)
        return record
