"""POS billing correlation & unbilled counter handoff shrinkage detection engine."""

from __future__ import annotations

import csv
import datetime as dt
import io
import json
from pathlib import Path
import threading
import time
import uuid
from typing import Any

from custom_components.ezykam.core.redact import redact
from tools.probe_studio.recorder import _ensure_private_dir, _ensure_private_file

MAX_POS_RECORDS = 1000


def _parse_epoch(val: Any, default_now: float | None = None) -> float:
    if isinstance(val, (int, float)) and float(val) > 0:
        n = float(val)
        return n / 1000.0 if n >= 1e12 else n
    if isinstance(val, str) and val.strip():
        s = val.strip()
        try:
            num = float(s)
            return num / 1000.0 if num >= 1e12 else num
        except ValueError:
            pass
        parsed = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        return parsed.timestamp()
    return time.time() if default_now is None else default_now


def _iso_from_epoch(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).isoformat()


def _csv_safe(val: Any) -> str:
    """Prevent CSV formula injection (=, +, -, @) in Excel audit exports."""
    s = str(val if val is not None else "")
    if s and s[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + s
    return s


def find_sd_clip_for_epoch(
    history_report: dict[str, Any] | None, target_epoch: float
) -> dict[str, int] | None:
    """Locate an SD-card clip [st, ed] overlapping ``target_epoch`` if history is cached."""
    if not isinstance(history_report, dict):
        return None
    ts = int(round(target_epoch))
    clips = ((history_report.get("jarvis_sd") or {}).get("data") or {}).get("clips") or []
    if not clips:
        clips = (history_report.get("sd_mqtt") or {}).get("files") or []
    best: dict[str, int] | None = None
    best_dist = 10**9
    for c in clips:
        try:
            st = int(c.get("st") or c.get("startTime") or 0)
            ed = int(c.get("ed") or c.get("endTime") or st)
        except (TypeError, ValueError):
            continue
        if st <= 0:
            continue
        if st - 10 <= ts <= ed + 10:
            return {"st": st, "ed": ed}
        dist = min(abs(ts - st), abs(ts - ed))
        if dist < best_dist and dist <= 300:
            best_dist = dist
            best = {"st": st, "ed": ed}
    return best


class PosCorrelationEngine:
    """Bidirectional correlation between POS bills and AI counter handoff activity."""

    def __init__(self, store_path: Path | None = None) -> None:
        self._store_path = store_path
        self._lock = threading.Lock()
        self.window_before_s: float = 15.0
        self.window_after_s: float = 45.0
        self.interaction_debounce_s: float = 30.0
        self.clock_offsets_s: dict[str, float] = {}
        self.orders: list[dict[str, Any]] = []
        self.interactions: list[dict[str, Any]] = []
        self._last_interaction_by_dev: dict[str, float] = {}
        self._load()

    def _load(self) -> None:
        if self._store_path is None or not self._store_path.is_file():
            return
        try:
            raw = json.loads(self._store_path.read_text(encoding="utf-8"))
            self.window_before_s = float(raw.get("window_before_s", 15.0))
            self.window_after_s = float(raw.get("window_after_s", 45.0))
            self.clock_offsets_s = {
                str(k): float(v) for k, v in (raw.get("clock_offsets_s") or {}).items()
            }
            self.orders = list(raw.get("orders") or [])[-MAX_POS_RECORDS:]
            self.interactions = list(raw.get("interactions") or [])[-MAX_POS_RECORDS:]
        except Exception:  # noqa: BLE001
            pass

    def _persist_locked(self) -> None:
        if self._store_path is None:
            return
        _ensure_private_dir(self._store_path.parent)
        payload = redact(
            {
                "window_before_s": self.window_before_s,
                "window_after_s": self.window_after_s,
                "clock_offsets_s": self.clock_offsets_s,
                "orders": self.orders[-MAX_POS_RECORDS:],
                "interactions": self.interactions[-MAX_POS_RECORDS:],
            }
        )
        tmp = self._store_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        _ensure_private_file(tmp)
        tmp.replace(self._store_path)
        _ensure_private_file(self._store_path)

    def update_settings(
        self,
        *,
        window_before_s: float | None = None,
        window_after_s: float | None = None,
        clock_offsets_s: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if window_before_s is not None:
                self.window_before_s = max(1.0, min(300.0, float(window_before_s)))
            if window_after_s is not None:
                self.window_after_s = max(5.0, min(600.0, float(window_after_s)))
            if clock_offsets_s:
                for dev, off in clock_offsets_s.items():
                    self.clock_offsets_s[str(dev)] = max(-3600.0, min(3600.0, float(off)))
            self._persist_locked()
            return self._settings_dict_locked()

    def _settings_dict_locked(self) -> dict[str, Any]:
        return {
            "window_before_s": self.window_before_s,
            "window_after_s": self.window_after_s,
            "clock_offsets_s": dict(self.clock_offsets_s),
        }

    def ingest_pos_orders(
        self,
        items: list[dict[str, Any]],
        *,
        camera_lookup: dict[str, str] | None = None,
        history_cache: dict[str, dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Record POS billing receipts and correlate immediately against Vision activity."""
        now_epoch = time.time()
        ingested: list[dict[str, Any]] = []
        with self._lock:
            for item in items:
                dev_id = str(item.get("device_id") or "").strip()
                if not dev_id and item.get("store_name") and camera_lookup:
                    target_name = str(item["store_name"]).strip().lower()
                    for cid, cname in camera_lookup.items():
                        if target_name in cname.lower() or cname.lower() in target_name:
                            dev_id = cid
                            break
                if not dev_id:
                    raise ValueError("Each POS order requires a valid device_id or matching store_name")

                order_id = str(item.get("order_id") or f"ORD-{uuid.uuid4().hex[:8].upper()}")
                raw_ts = _parse_epoch(item.get("pos_ts") or item.get("timestamp"), now_epoch)
                offset = self.clock_offsets_s.get(dev_id, 0.0)
                aligned_ts = raw_ts + offset
                amount = max(0.0, float(item.get("amount_inr") or item.get("amount") or 0.0))
                items_count = max(1, int(item.get("items_count") or 1))
                pay_mode = str(item.get("payment_mode") or "UPI").upper()
                cashier_id = str(item.get("cashier_id") or "POS-01")
                cam_name = (camera_lookup or {}).get(dev_id) or str(item.get("camera_name") or dev_id)
                sd_hint = find_sd_clip_for_epoch(
                    (history_cache or {}).get(dev_id), aligned_ts
                )

                order = {
                    "event_id": uuid.uuid4().hex[:12],
                    "device_id": dev_id,
                    "camera_name": cam_name,
                    "order_id": order_id,
                    "pos_ts": round(aligned_ts, 3),
                    "pos_ts_iso": _iso_from_epoch(aligned_ts),
                    "clock_offset_s": offset,
                    "amount_inr": round(amount, 2),
                    "items_count": items_count,
                    "payment_mode": pay_mode,
                    "cashier_id": cashier_id,
                    "status": "PENDING",
                    "matched_interaction_id": None,
                    "delta_s": None,
                    "sd_clip_hint": sd_hint,
                    "vault_clip_filename": None,
                }
                self._match_order_locked(order)
                self.orders.append(order)
                ingested.append(order)

            self.orders = self.orders[-MAX_POS_RECORDS:]
            self._persist_locked()
        return redact(ingested)

    def _match_order_locked(self, order: dict[str, Any]) -> None:
        ts = float(order["pos_ts"])
        dev_id = order["device_id"]
        best_inter: dict[str, Any] | None = None
        best_dist = 1e9
        for inter in self.interactions:
            if inter["device_id"] != dev_id:
                continue
            if inter["matched_order_id"] is not None:
                continue
            inter_ts = float(inter["detected_ts"])
            # Expect Vision activity within [pos - window_after_s, pos + window_before_s]
            if (ts - self.window_after_s) <= inter_ts <= (ts + self.window_before_s):
                dist = abs(ts - inter_ts)
                if dist < best_dist:
                    best_dist = dist
                    best_inter = inter
        if best_inter is not None:
            delta = round(ts - float(best_inter["detected_ts"]), 1)
            order["status"] = "MATCHED"
            order["matched_interaction_id"] = best_inter["interaction_id"]
            order["delta_s"] = delta
            best_inter["status"] = "MATCHED"
            best_inter["matched_order_id"] = order["order_id"]
            best_inter["amount_inr"] = order["amount_inr"]
            best_inter["delta_s"] = delta
            if order.get("vault_clip_filename") and not best_inter.get("vault_clip_filename"):
                best_inter["vault_clip_filename"] = order["vault_clip_filename"]

    def record_counter_interaction(
        self,
        *,
        device_id: str,
        camera_name: str,
        people_count: int,
        counter_staff_count: int,
        lights_on: bool,
        detected_ts: float | None = None,
        force: bool = False,
        history_cache: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any] | None:
        """Register an AI-observed counter customer/handoff interaction."""
        ts = time.time() if detected_ts is None else float(detected_ts)
        with self._lock:
            last_ts = self._last_interaction_by_dev.get(device_id, 0.0)
            if not force and (ts - last_ts) < self.interaction_debounce_s:
                return None
            self._last_interaction_by_dev[device_id] = ts

            sd_hint = find_sd_clip_for_epoch((history_cache or {}).get(device_id), ts)
            inter: dict[str, Any] = {
                "interaction_id": uuid.uuid4().hex[:12],
                "device_id": device_id,
                "camera_name": camera_name,
                "detected_ts": round(ts, 3),
                "detected_ts_iso": _iso_from_epoch(ts),
                "people_count": int(people_count),
                "counter_staff_count": int(counter_staff_count),
                "lights_on": bool(lights_on),
                "status": "PENDING",
                "matched_order_id": None,
                "amount_inr": None,
                "delta_s": None,
                "sd_clip_hint": sd_hint,
                "vault_clip_filename": None,
                "reason": "Awaiting matching POS receipt inside reconciliation window",
            }
            # Try immediate match against already-arrived POS bills
            best_ord: dict[str, Any] | None = None
            best_dist = 1e9
            for order in self.orders:
                if order["device_id"] != device_id or order["matched_interaction_id"] is not None:
                    continue
                ord_ts = float(order["pos_ts"])
                if (ts - self.window_before_s) <= ord_ts <= (ts + self.window_after_s):
                    dist = abs(ord_ts - ts)
                    if dist < best_dist:
                        best_dist = dist
                        best_ord = order
            if best_ord is not None:
                delta = round(float(best_ord["pos_ts"]) - ts, 1)
                inter["status"] = "MATCHED"
                inter["matched_order_id"] = best_ord["order_id"]
                inter["amount_inr"] = best_ord["amount_inr"]
                inter["delta_s"] = delta
                inter["reason"] = f"Verified against POS order {best_ord['order_id']}"
                best_ord["status"] = "MATCHED"
                best_ord["matched_interaction_id"] = inter["interaction_id"]
                best_ord["delta_s"] = delta

            self.interactions.append(inter)
            self.interactions = self.interactions[-MAX_POS_RECORDS:]
            self._persist_locked()
            return redact(inter)

    def attach_clip_to_latest(self, device_id: str, filename: str, *, trigger_ts: float | None = None) -> None:
        with self._lock:
            changed = False
            for inter in reversed(self.interactions):
                if inter["device_id"] == device_id and inter.get("vault_clip_filename") is None:
                    if trigger_ts is None or abs(float(inter["detected_ts"]) - trigger_ts) <= 120.0:
                        inter["vault_clip_filename"] = filename
                        changed = True
                        break
            if changed:
                self._persist_locked()

    def reconcile_expired(self, *, now_epoch: float | None = None) -> list[dict[str, Any]]:
        """Promote timed-out PENDING counter interactions into UNBILLED_EXCEPTION."""
        now = time.time() if now_epoch is None else float(now_epoch)
        newly_flagged: list[dict[str, Any]] = []
        with self._lock:
            for inter in self.interactions:
                if inter["status"] != "PENDING":
                    continue
                if (now - float(inter["detected_ts"])) > self.window_after_s:
                    inter["status"] = "UNBILLED_EXCEPTION"
                    inter["reason"] = (
                        f"Counter activity observed with no POS receipt within +{self.window_after_s:.0f}s"
                    )
                    newly_flagged.append(dict(inter))
            if newly_flagged:
                self._persist_locked()
        return redact(newly_flagged)

    def clear_events(self) -> None:
        with self._lock:
            self.orders.clear()
            self.interactions.clear()
            self._last_interaction_by_dev.clear()
            self._persist_locked()

    def summary(self) -> dict[str, Any]:
        self.reconcile_expired()
        with self._lock:
            total_orders = len(self.orders)
            matched_orders = sum(1 for o in self.orders if o["status"] == "MATCHED")
            total_inter = len(self.interactions)
            matched_inter = sum(1 for i in self.interactions if i["status"] == "MATCHED")
            exceptions = sum(1 for i in self.interactions if i["status"] == "UNBILLED_EXCEPTION")
            pending = sum(1 for i in self.interactions if i["status"] == "PENDING")
            verified_sales_inr = round(
                sum(float(o["amount_inr"]) for o in self.orders if o["status"] == "MATCHED"), 2
            )
            total_sales_inr = round(sum(float(o["amount_inr"]) for o in self.orders), 2)
            exception_rate = (
                round((exceptions / max(1, matched_inter + exceptions)) * 100.0, 1)
                if (matched_inter + exceptions)
                else 0.0
            )
            return redact(
                {
                    "settings": self._settings_dict_locked(),
                    "stats": {
                        "total_orders": total_orders,
                        "matched_orders": matched_orders,
                        "total_interactions": total_inter,
                        "matched_interactions": matched_inter,
                        "unbilled_exceptions": exceptions,
                        "pending_interactions": pending,
                        "exception_rate_pct": exception_rate,
                        "total_sales_inr": total_sales_inr,
                        "verified_sales_inr": verified_sales_inr,
                    },
                    "recent_orders": list(reversed(self.orders[-30:])),
                    "recent_interactions": list(reversed(self.interactions[-30:])),
                }
            )

    def export_csv(self) -> str:
        """Render redacted CSV audit log of all POS interactions & exceptions."""
        self.reconcile_expired()
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "record_type",
                "status",
                "device_id",
                "camera_name",
                "timestamp_utc",
                "order_id",
                "amount_inr",
                "delta_s",
                "sd_clip_start",
                "sd_clip_end",
                "vault_clip",
                "reason",
            ]
        )
        with self._lock:
            for inter in reversed(self.interactions):
                sd = inter.get("sd_clip_hint") or {}
                writer.writerow(
                    [
                        "COUNTER_ACTIVITY",
                        _csv_safe(inter.get("status")),
                        _csv_safe(inter.get("device_id")),
                        _csv_safe(inter.get("camera_name")),
                        _csv_safe(inter.get("detected_ts_iso")),
                        _csv_safe(inter.get("matched_order_id") or ""),
                        _csv_safe(inter.get("amount_inr") or ""),
                        _csv_safe(inter.get("delta_s") if inter.get("delta_s") is not None else ""),
                        _csv_safe(sd.get("st") or ""),
                        _csv_safe(sd.get("ed") or ""),
                        _csv_safe(inter.get("vault_clip_filename") or ""),
                        _csv_safe(inter.get("reason") or ""),
                    ]
                )
            for order in reversed(self.orders):
                if order.get("status") == "MATCHED":
                    continue
                sd = order.get("sd_clip_hint") or {}
                writer.writerow(
                    [
                        "POS_ORDER",
                        _csv_safe(order.get("status")),
                        _csv_safe(order.get("device_id")),
                        _csv_safe(order.get("camera_name")),
                        _csv_safe(order.get("pos_ts_iso")),
                        _csv_safe(order.get("order_id")),
                        _csv_safe(order.get("amount_inr")),
                        _csv_safe(order.get("delta_s") if order.get("delta_s") is not None else ""),
                        _csv_safe(sd.get("st") or ""),
                        _csv_safe(sd.get("ed") or ""),
                        _csv_safe(order.get("vault_clip_filename") or ""),
                        "Unmatched POS receipt",
                    ]
                )
        return buf.getvalue()
