"""Randomized periodic camera health monitor (default: 3 checks/hour).

Schedules ``checks_per_hour`` stratified-random check times inside every
rolling ``window_seconds`` interval (default 3 checks per 3600 s hour), verifies
each camera's cloud online status and active stream freshness, records a
bounded check history, and dispatches alerts on failures and recoveries.
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
import datetime as dt
import json
import logging
from pathlib import Path
import random
import time
from typing import Any, Awaitable, Callable

from custom_components.ezykam.core.redact import redact
from tools.probe_studio.recorder import _ensure_private_dir, _ensure_private_file

_LOGGER = logging.getLogger(__name__)


def _utcnow_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _future_iso(seconds_from_now: float) -> str:
    when = dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=max(0.0, seconds_from_now))
    return when.isoformat()


def generate_random_check_offsets(
    *,
    checks_per_hour: int = 3,
    window_seconds: float = 3600.0,
    min_gap_seconds: float = 180.0,
    rng: random.Random | None = None,
) -> list[float]:
    """Return ``checks_per_hour`` sorted random offsets inside ``[0, window_seconds)``.

    Uses stratified random sampling across equal sub-windows while enforcing a
    bounded ``min_gap_seconds`` between consecutive checks so checks stay
    unpredictable yet well-distributed across the full hour.
    """
    n = max(1, int(checks_per_hour))
    window = max(0.05, float(window_seconds))
    generator = rng or random.SystemRandom()

    stratum = window / n
    effective_gap = min(max(0.0, float(min_gap_seconds)), stratum * 0.5)
    # Leave a small margin inside each stratum so adjacent slots respect effective_gap.
    pad = effective_gap * 0.5
    low_pad = pad if n > 1 else 0.0
    high_pad = pad if n > 1 else 0.0

    offsets: list[float] = []
    for i in range(n):
        start = i * stratum + (low_pad if i > 0 else 0.0)
        end = (i + 1) * stratum - (high_pad if i < n - 1 else 0.0)
        if end <= start:
            val = i * stratum + stratum * 0.5
        else:
            val = generator.uniform(start, end)
        if offsets and val - offsets[-1] < effective_gap:
            val = min(window - 1e-6, offsets[-1] + effective_gap)
        offsets.append(round(max(0.0, min(window - 1e-6, val)), 3))
    return sorted(offsets)


@dataclass(slots=True)
class CameraHealthConfig:
    """Configuration for randomized camera availability monitoring."""

    enabled: bool = True
    checks_per_hour: int = 3
    window_seconds: float = 3600.0
    min_gap_seconds: float = 180.0
    max_stall_seconds: float = 30.0
    refresh_discovery: bool = True
    notify_on_failure: bool = True
    notify_on_recovery: bool = True

    def sanitized(self) -> "CameraHealthConfig":
        return CameraHealthConfig(
            enabled=bool(self.enabled),
            checks_per_hour=max(1, min(12, int(self.checks_per_hour))),
            window_seconds=max(0.1, min(86400.0, float(self.window_seconds))),
            min_gap_seconds=max(0.0, min(3600.0, float(self.min_gap_seconds))),
            max_stall_seconds=max(1.0, min(600.0, float(self.max_stall_seconds))),
            refresh_discovery=bool(self.refresh_discovery),
            notify_on_failure=bool(self.notify_on_failure),
            notify_on_recovery=bool(self.notify_on_recovery),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "checks_per_hour": self.checks_per_hour,
            "window_seconds": self.window_seconds,
            "min_gap_seconds": self.min_gap_seconds,
            "max_stall_seconds": self.max_stall_seconds,
            "refresh_discovery": self.refresh_discovery,
            "notify_on_failure": self.notify_on_failure,
            "notify_on_recovery": self.notify_on_recovery,
        }


CamerasProvider = Callable[[], list[dict[str, Any]]]
RefreshDiscoveryFn = Callable[[], Awaitable[None]]
NotifyAlertFn = Callable[..., Awaitable[dict[str, Any] | None]]
LogEventFn = Callable[[str, str, str, dict[str, Any] | None], None]


class CameraHealthMonitor:
    """Periodically checks camera online/stream health at random intervals."""

    def __init__(
        self,
        *,
        config_path: Path | None = None,
        cameras_provider: CamerasProvider,
        refresh_discovery_fn: RefreshDiscoveryFn | None = None,
        notify_fn: NotifyAlertFn | None = None,
        on_log: LogEventFn | None = None,
        on_change: Callable[[], None] | None = None,
        rng: random.Random | None = None,
    ) -> None:
        self._config_path = config_path
        self._cameras_provider = cameras_provider
        self._refresh_discovery_fn = refresh_discovery_fn
        self._notify_fn = notify_fn
        self._on_log = on_log
        self._on_change = on_change
        self._rng = rng

        self.config = CameraHealthConfig()
        self._load_config()

        self._task: asyncio.Task[None] | None = None
        self._wake_event = asyncio.Event()
        self._stop_event = asyncio.Event()
        self._check_lock = asyncio.Lock()

        self._camera_states: dict[str, dict[str, Any]] = {}
        self.history: deque[dict[str, Any]] = deque(maxlen=60)
        self.next_scheduled_iso: list[str] = []
        self.next_scheduled_offsets_s: list[float] = []
        self.last_check_at: str | None = None
        self.last_check_summary: dict[str, Any] | None = None
        self.total_checks_run = 0
        self.total_failures_detected = 0
        self.total_notifications_triggered = 0

    def _load_config(self) -> None:
        if self._config_path is None or not self._config_path.is_file():
            return
        try:
            raw = json.loads(self._config_path.read_text(encoding="utf-8"))
            self.config = CameraHealthConfig(
                enabled=bool(raw.get("enabled", True)),
                checks_per_hour=int(raw.get("checks_per_hour", 3)),
                window_seconds=float(raw.get("window_seconds", 3600.0)),
                min_gap_seconds=float(raw.get("min_gap_seconds", 180.0)),
                max_stall_seconds=float(raw.get("max_stall_seconds", 30.0)),
                refresh_discovery=bool(raw.get("refresh_discovery", True)),
                notify_on_failure=bool(raw.get("notify_on_failure", True)),
                notify_on_recovery=bool(raw.get("notify_on_recovery", True)),
            ).sanitized()
        except Exception:  # noqa: BLE001
            pass

    def _persist_config(self) -> None:
        if self._config_path is None:
            return
        _ensure_private_dir(self._config_path.parent)
        tmp = self._config_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.config.as_dict(), indent=2), encoding="utf-8")
        _ensure_private_file(tmp)
        tmp.replace(self._config_path)
        _ensure_private_file(self._config_path)

    def _log(
        self, level: str, message: str, details: dict[str, Any] | None = None
    ) -> None:
        if self._on_log is not None:
            try:
                self._on_log(level, "health_monitor", message, details)
            except Exception:  # noqa: BLE001
                pass

    def _emit_change(self) -> None:
        if self._on_change is not None:
            try:
                self._on_change()
            except Exception:  # noqa: BLE001
                pass

    @property
    def is_running(self) -> bool:
        return self._task is not None and not self._task.done()

    def update_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        cur = self.config
        merged = CameraHealthConfig(
            enabled=bool(patch.get("enabled", cur.enabled)),
            checks_per_hour=int(patch.get("checks_per_hour", cur.checks_per_hour)),
            window_seconds=float(patch.get("window_seconds", cur.window_seconds)),
            min_gap_seconds=float(patch.get("min_gap_seconds", cur.min_gap_seconds)),
            max_stall_seconds=float(patch.get("max_stall_seconds", cur.max_stall_seconds)),
            refresh_discovery=bool(patch.get("refresh_discovery", cur.refresh_discovery)),
            notify_on_failure=bool(patch.get("notify_on_failure", cur.notify_on_failure)),
            notify_on_recovery=bool(patch.get("notify_on_recovery", cur.notify_on_recovery)),
        ).sanitized()
        self.config = merged
        self._persist_config()
        if not merged.enabled:
            self.next_scheduled_iso = []
            self.next_scheduled_offsets_s = []
        self._wake_event.set()
        self._emit_change()
        return self.status()

    def start(self) -> None:
        if self.is_running:
            return
        self._stop_event.clear()
        self._wake_event.clear()
        self._task = asyncio.create_task(self._run_loop(), name="ezykam-health-monitor")

    async def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None
        self.next_scheduled_iso = []
        self.next_scheduled_offsets_s = []

    def _plan_window(self) -> list[float]:
        cfg = self.config
        offsets = generate_random_check_offsets(
            checks_per_hour=cfg.checks_per_hour,
            window_seconds=cfg.window_seconds,
            min_gap_seconds=cfg.min_gap_seconds,
            rng=self._rng,
        )
        self.next_scheduled_offsets_s = list(offsets)
        self.next_scheduled_iso = [_future_iso(off) for off in offsets]
        self._emit_change()
        return offsets

    async def _sleep_until(self, deadline_mono: float) -> str:
        """Sleep until ``deadline_mono``; return 'due' | 'reschedule' | 'stop'."""
        while True:
            if self._stop_event.is_set():
                return "stop"
            remaining = deadline_mono - time.monotonic()
            if remaining <= 0:
                return "due"
            try:
                await asyncio.wait_for(self._wake_event.wait(), timeout=remaining)
            except asyncio.TimeoutError:
                return "due"
            self._wake_event.clear()
            if self._stop_event.is_set():
                return "stop"
            return "reschedule"

    async def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            if not self.config.enabled:
                self.next_scheduled_iso = []
                self.next_scheduled_offsets_s = []
                self._wake_event.clear()
                try:
                    await self._wake_event.wait()
                except asyncio.CancelledError:
                    raise
                self._wake_event.clear()
                continue

            window_start = time.monotonic()
            window_len = self.config.window_seconds
            offsets = self._plan_window()
            rescheduled = False

            for idx, offset in enumerate(offsets):
                deadline = window_start + offset
                outcome = await self._sleep_until(deadline)
                if outcome == "stop":
                    return
                if outcome == "reschedule":
                    rescheduled = True
                    break

                await self.run_check_once(trigger="scheduled")
                remaining_offsets = offsets[idx + 1 :]
                now_off = time.monotonic() - window_start
                self.next_scheduled_offsets_s = [
                    round(max(0.0, o - now_off), 3) for o in remaining_offsets
                ]
                self.next_scheduled_iso = [
                    _future_iso(max(0.0, o - now_off)) for o in remaining_offsets
                ]
                self._emit_change()

            if rescheduled or self._stop_event.is_set():
                continue

            # Wait out the remainder of the current hour before planning the next 3 random checks.
            window_end = window_start + window_len
            outcome = await self._sleep_until(window_end)
            if outcome == "stop":
                return

    def _evaluate_camera(self, cam: dict[str, Any]) -> tuple[bool, str, str]:
        """Return ``(healthy, reason_code, detail)`` for a single camera record."""
        online = cam.get("online")
        if online is False:
            return False, "camera_offline", "Camera is reported offline by cloud discovery"

        stream_status = str(cam.get("stream_status") or "").lower()
        if stream_status == "error":
            err = str(cam.get("last_error") or "stream error")
            return False, "stream_error", f"Active stream entered error state: {err}"

        last_media_age_s = cam.get("last_media_age_s")
        if (
            stream_status == "streaming"
            and isinstance(last_media_age_s, (int, float))
            and float(last_media_age_s) > self.config.max_stall_seconds
        ):
            return (
                False,
                "stream_stalled",
                f"Active stream stalled ({float(last_media_age_s):.1f}s since last media, "
                f"limit {self.config.max_stall_seconds:.1f}s)",
            )

        return True, "ok", "Camera is online and healthy"

    async def run_check_once(self, *, trigger: str = "manual") -> dict[str, Any]:
        """Run one immediate health verification pass across all known cameras."""
        async with self._check_lock:
            checked_at = _utcnow_iso()
            refresh_error: str | None = None

            if self.config.refresh_discovery and self._refresh_discovery_fn is not None:
                try:
                    await self._refresh_discovery_fn()
                except Exception as exc:  # noqa: BLE001
                    refresh_error = f"{type(exc).__name__}: {exc}"
                    self._log(
                        "warn",
                        f"Health check discovery refresh failed: {refresh_error}",
                        {"trigger": trigger},
                    )

            cameras = self._cameras_provider()
            results: list[dict[str, Any]] = []
            unhealthy: list[dict[str, Any]] = []
            notified_count = 0

            for cam in cameras:
                dev_id = str(cam.get("device_id") or "")
                if not dev_id:
                    continue
                name = str(cam.get("name") or dev_id)
                healthy, reason, detail = self._evaluate_camera(cam)
                prev = self._camera_states.get(dev_id)
                prev_healthy = prev.get("healthy") if isinstance(prev, dict) else None

                entry = {
                    "device_id": dev_id,
                    "name": name,
                    "online": cam.get("online"),
                    "stream_status": cam.get("stream_status"),
                    "healthy": healthy,
                    "reason": reason,
                    "detail": detail,
                    "checked_at": checked_at,
                }
                self._camera_states[dev_id] = entry
                results.append(entry)

                if not healthy:
                    unhealthy.append(entry)
                    self.total_failures_detected += 1
                    self._log(
                        "warn",
                        f"Camera health FAIL [{name}]: {detail}",
                        {"device_id": dev_id, "reason": reason, "trigger": trigger},
                    )
                    if self.config.notify_on_failure and self._notify_fn is not None:
                        try:
                            sent = await self._notify_fn(
                                category="camera_health",
                                dedup_key=f"camera_health:{dev_id}:{reason}",
                                title=f"Camera unavailable: {name}",
                                message=detail,
                                severity="warn" if reason == "camera_offline" else "error",
                                details={
                                    "device_id": dev_id,
                                    "camera_name": name,
                                    "reason": reason,
                                    "online": cam.get("online"),
                                    "stream_status": cam.get("stream_status"),
                                    "trigger": trigger,
                                },
                            )
                            if sent is not None:
                                notified_count += 1
                                self.total_notifications_triggered += 1
                        except Exception as exc:  # noqa: BLE001
                            _LOGGER.warning("Health failure notify failed: %s", exc)
                elif prev_healthy is False:
                    self._log(
                        "ok",
                        f"Camera health RECOVERED [{name}]: back online",
                        {"device_id": dev_id, "trigger": trigger},
                    )
                    if self.config.notify_on_recovery and self._notify_fn is not None:
                        try:
                            sent = await self._notify_fn(
                                category="camera_health",
                                dedup_key=f"camera_health_recovered:{dev_id}",
                                title=f"Camera recovered: {name}",
                                message="Camera is back online and healthy",
                                severity="info",
                                details={
                                    "device_id": dev_id,
                                    "camera_name": name,
                                    "trigger": trigger,
                                },
                            )
                            if sent is not None:
                                notified_count += 1
                                self.total_notifications_triggered += 1
                        except Exception as exc:  # noqa: BLE001
                            _LOGGER.warning("Health recovery notify failed: %s", exc)

            summary = {
                "checked_at": checked_at,
                "trigger": trigger,
                "total_cameras": len(results),
                "healthy_count": len(results) - len(unhealthy),
                "unhealthy_count": len(unhealthy),
                "notifications_sent": notified_count,
                "refresh_error": refresh_error,
                "unhealthy": unhealthy,
                "cameras": results,
            }
            self.total_checks_run += 1
            self.last_check_at = checked_at
            self.last_check_summary = summary
            self.history.append(summary)

            if not unhealthy:
                self._log(
                    "ok" if results else "info",
                    f"Health check ({trigger}): {len(results)}/{len(results)} cameras healthy",
                    {"trigger": trigger, "total_cameras": len(results)},
                )
            self._emit_change()
            return redact(summary)

    def status(self) -> dict[str, Any]:
        return redact(
            {
                "running": self.is_running,
                "config": self.config.as_dict(),
                "next_scheduled_iso": list(self.next_scheduled_iso),
                "next_scheduled_offsets_s": list(self.next_scheduled_offsets_s),
                "last_check_at": self.last_check_at,
                "last_check_summary": self.last_check_summary,
                "total_checks_run": self.total_checks_run,
                "total_failures_detected": self.total_failures_detected,
                "total_notifications_triggered": self.total_notifications_triggered,
                "camera_states": dict(self._camera_states),
                "history": list(self.history)[-15:],
            }
        )
