"""Nirula's Flagship Opening / Closing HQ Digest engine for Probe Studio."""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import os
from pathlib import Path
import re
import time
from typing import Any, TYPE_CHECKING

from custom_components.ezykam.core.redact import redact
from custom_components.ezykam.core.webrtc import PROFILE_SUB
from tools.probe_studio.recorder import _ensure_private_dir, _ensure_private_file, _validate_token
from tools.probe_studio.vision import (
    VisionConfig,
    analyze_qsr_scene,
    render_annotated_jpeg,
)

if TYPE_CHECKING:
    from tools.probe_studio.service import ProbeStudioService

ALLOWED_DIGEST_KINDS = ("opening", "closing", "ad_hoc", "manual")
MAX_SAVED_DIGESTS = 50


def _utcnow_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


class DigestEngine:
    """Builds, persists, and serves redacted Flagship HQ Readiness Digests."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root).resolve()
        _ensure_private_dir(self.root)

    def resolve_asset(self, date_str: str, filename: str) -> Path:
        date_tok = _validate_token(date_str, "date")
        file_tok = _validate_token(filename, "filename")
        if file_tok.startswith(".") or not (
            file_tok.endswith(".jpg") or file_tok.endswith(".json")
        ):
            raise ValueError("Invalid digest filename")
        target = (self.root / date_tok / file_tok).resolve()
        if not target.is_relative_to(self.root):
            raise ValueError("Path escapes digest root")
        if not target.is_file():
            raise FileNotFoundError(target)
        return target

    def list_digests(self, *, limit: int = 20) -> list[dict[str, Any]]:
        if not self.root.is_dir():
            return []
        files = [
            p
            for p in self.root.rglob("*_digest_*.json")
            if not p.name.startswith(".") and p.is_file()
        ]
        files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        out: list[dict[str, Any]] = []
        for p in files[: max(1, limit)]:
            try:
                out.append(json.loads(p.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                continue
        return out

    def _enforce_retention(self, *, max_digests: int = MAX_SAVED_DIGESTS) -> None:
        if not self.root.is_dir():
            return
        files = [
            p
            for p in self.root.rglob("*_digest_*.json")
            if not p.name.startswith(".") and p.is_file()
        ]
        files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for stale in files[max_digests:]:
            try:
                data = json.loads(stale.read_text(encoding="utf-8"))
                for row in data.get("outlets") or []:
                    snap_name = row.get("snapshot_filename")
                    snap_date = row.get("snapshot_date")
                    if snap_name and snap_date:
                        (self.root / str(snap_date) / str(snap_name)).unlink(missing_ok=True)
            except Exception:  # noqa: BLE001
                pass
            stale.unlink(missing_ok=True)

    async def generate_digest(
        self,
        service: "ProbeStudioService",
        *,
        kind: str = "ad_hoc",
        sample_idle: bool = False,
        max_idle_probes: int = 3,
    ) -> dict[str, Any]:
        """Collect readiness telemetry + AI vision snapshots across discovered outlets."""
        norm_kind = str(kind or "ad_hoc").strip().lower()
        if norm_kind not in ALLOWED_DIGEST_KINDS:
            raise ValueError(f"Unsupported digest kind {kind!r}; use {ALLOWED_DIGEST_KINDS}")

        now_local = dt.datetime.now()
        date_folder = now_local.strftime("%Y-%m-%d")
        stamp = now_local.strftime("%Y%m%d-%H%M%S")
        day_dir = self.root / date_folder
        _ensure_private_dir(day_dir)

        # One shareList round-trip per authenticated shard gives dp109/dp110 SD card metrics for all outlets at once.
        sd_by_dev: dict[str, dict[str, Any]] = {}
        clients_to_poll: list[Any] = []
        primary_client = getattr(service, "_client", None)
        if primary_client is not None and primary_client.is_authenticated:
            clients_to_poll.append(primary_client)
        shard_mgr = getattr(service, "shard_manager", None)
        if shard_mgr is not None:
            for sh in shard_mgr.shards.values():
                if sh.client is not None and sh.client.is_authenticated:
                    clients_to_poll.append(sh.client)

        if clients_to_poll:
            from tools.probe_studio.service import _parse_sd_storage

            for cl in clients_to_poll:
                try:
                    share_items = await cl.share_list()
                    if isinstance(share_items, list):
                        for item in share_items:
                            if isinstance(item, dict) and item.get("devId"):
                                parsed = _parse_sd_storage((item.get("dataPointInfo") or {}).get("dps"))
                                if parsed is not None:
                                    sd_by_dev[str(item["devId"])] = parsed
                except Exception:  # noqa: BLE001
                    pass

        cameras = (
            service.all_cameras()
            if hasattr(service, "all_cameras")
            else (list(service.discovery.cameras) if service.discovery else [])
        )
        outlets: list[dict[str, Any]] = []
        probed_idle = 0

        for cam in cameras:
            dev_id = cam.device_id
            state = service.streams.get(dev_id)
            started_temp = False

            if state is None and sample_idle and cam.online and probed_idle < max_idle_probes:
                try:
                    probed_idle += 1
                    await service.start_stream(dev_id, profile=PROFILE_SUB, target_fps=5.0, allow_hevc=True)
                    started_temp = True
                    state = service.streams.get(dev_id)
                    if state is not None:
                        deadline = time.monotonic() + 8.0
                        while time.monotonic() < deadline and state.latest_frame is None:
                            await asyncio.sleep(0.25)
                except Exception as exc:  # noqa: BLE001
                    service._log_event("warn", "digest", f"[{dev_id}] Idle sample skipped: {exc}")
                    state = None

            try:
                vision_data: dict[str, Any] | None = None
                snapshot_url: str | None = None
                snapshot_filename: str | None = None
                ice_path: dict[str, Any] | None = None
                ring_status: dict[str, Any] | None = None
                live_fps = 0.0
                bitrate_kbps = 0.0
                recent_alerts: list[dict[str, Any]] = []

                if state is not None:
                    ice_path = state.session.stats.describe_ice_path(forced_relay=state.force_relay)
                    ring_status = state.ring_buffer.status()
                    live_fps = round(state.live_fps, 1)
                    bitrate_kbps = state.bitrate_kbps
                    cfg = service.vision_configs.get(dev_id) or VisionConfig()
                    if state.latest_frame is not None:
                        loop = asyncio.get_running_loop()
                        if state.vision_worker is not None:
                            vision_data = await loop.run_in_executor(
                                None, state.vision_worker.score_sync, state.latest_frame
                            )
                            recent_alerts = list(state.vision_worker.recent_alerts)[-5:]
                        else:
                            from tools.probe_studio.vision import _to_bgr_array

                            bgr = _to_bgr_array(state.latest_frame)
                            dets, inf_ms, luma = await loop.run_in_executor(
                                None,
                                lambda b=bgr, c=cfg: service.detector.infer_bgr(
                                    b, conf_threshold=c.confidence_threshold, iou_threshold=c.iou_threshold
                                ),
                            )
                            vision_data = analyze_qsr_scene(
                                dets,
                                mean_luma=luma,
                                inf_ms=inf_ms,
                                width=bgr.shape[1],
                                height=bgr.shape[0],
                                config=cfg,
                                detector_info=service.detector.describe(),
                            )
                        jpg = render_annotated_jpeg(
                            state.latest_frame,
                            vision_data,
                            counter_zone=cfg.counter_zone,
                            quality=82,
                        )
                        snap_name = f"{stamp}_{re.sub(r'[^A-Za-z0-9_.-]+', '_', dev_id)}.jpg"
                        snap_path = day_dir / snap_name
                        snap_path.write_bytes(jpg)
                        _ensure_private_file(snap_path)
                        snapshot_filename = snap_name
                        snapshot_url = f"/api/digest/{date_folder}/{snap_name}"
                    elif state.vision_worker is not None:
                        vision_data = state.vision_worker.latest_result
                        recent_alerts = list(state.vision_worker.recent_alerts)[-5:]

                sd_info = sd_by_dev.get(dev_id) or (
                    (service.history_cache.get(dev_id) or {}).get("sd_storage")
                )
                verdict, reasons = _evaluate_verdict(
                    online=cam.online,
                    kind=norm_kind,
                    vision_data=vision_data,
                    sd_info=sd_info,
                    stream_state=state,
                )
                outlets.append(
                    {
                        "device_id": dev_id,
                        "camera_name": cam.name or dev_id,
                        "online": cam.online,
                        "streaming": state is not None,
                        "sampled_temporarily": started_temp,
                        "verdict": verdict,
                        "reasons": reasons,
                        "vision": vision_data,
                        "sd_storage": sd_info,
                        "ice_path": ice_path,
                        "ring_buffer": ring_status,
                        "live_fps": live_fps,
                        "bitrate_kbps": bitrate_kbps,
                        "recent_alerts": recent_alerts,
                        "snapshot_date": date_folder if snapshot_filename else None,
                        "snapshot_filename": snapshot_filename,
                        "snapshot_url": snapshot_url,
                    }
                )
            finally:
                if started_temp:
                    await service.stop_stream(dev_id)

        auth_sum = service._auth_summary()
        summary = {
            "total_cameras": len(outlets),
            "online_cameras": sum(1 for o in outlets if o["online"]),
            "streaming_cameras": sum(1 for o in outlets if o["streaming"] or o["sampled_temporarily"]),
            "ready_count": sum(1 for o in outlets if o["verdict"] == "READY"),
            "attention_count": sum(1 for o in outlets if o["verdict"] == "ATTENTION"),
            "offline_count": sum(1 for o in outlets if o["verdict"] == "OFFLINE"),
            "total_people_detected": sum(
                int((o.get("vision") or {}).get("people_count") or 0) for o in outlets
            ),
            "lights_on_count": sum(
                1 for o in outlets if (o.get("vision") or {}).get("lights_on") is True
            ),
            "session_age_days": auth_sum.get("session_age_days"),
            "session_nearing_expiry": auth_sum.get("nearing_expiry"),
        }

        digest_id = f"{stamp}_digest_{norm_kind}"
        json_filename = f"{digest_id}.json"
        payload = redact(
            {
                "digest_id": digest_id,
                "kind": norm_kind,
                "generated_at": _utcnow_iso(),
                "generated_local": now_local.isoformat(timespec="seconds"),
                "date": date_folder,
                "json_url": f"/api/digest/{date_folder}/{json_filename}",
                "summary": summary,
                "outlets": outlets,
            }
        )
        tmp_path = day_dir / f".{json_filename}.tmp"
        final_path = day_dir / json_filename
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        _ensure_private_file(tmp_path)
        os.replace(tmp_path, final_path)
        _ensure_private_file(final_path)
        self._enforce_retention()
        return payload


def _evaluate_verdict(
    *,
    online: bool,
    kind: str,
    vision_data: dict[str, Any] | None,
    sd_info: dict[str, Any] | None,
    stream_state: Any,
) -> tuple[str, list[str]]:
    if not online:
        return "OFFLINE", ["Camera reported offline by cloud"]
    reasons: list[str] = []
    if stream_state is not None and stream_state.last_error:
        reasons.append(f"Stream error: {stream_state.last_error}")
    if sd_info is not None and sd_info.get("status_code") not in (None, 1):
        reasons.append(f"MicroSD status warning (dp110={sd_info.get('status_code')})")
    if vision_data is not None:
        alerts = vision_data.get("active_alerts") or []
        reasons.extend(f"Active alert: {a}" for a in alerts)
        if kind == "opening" and vision_data.get("lights_on") is False:
            reasons.append(f"Store appears dark during opening check (luma={vision_data.get('mean_luma')})")
        if kind == "closing" and int(vision_data.get("people_count") or 0) > 0:
            reasons.append(f"People still visible at closing check ({vision_data.get('people_count')})")
    if reasons:
        return "ATTENTION", reasons
    return "READY", ["Online & healthy"]
