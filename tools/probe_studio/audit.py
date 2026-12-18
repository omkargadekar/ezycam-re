"""Cryptographically hash-chained immutable security audit ledger (S3/WORM pattern)."""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import json
import os
from pathlib import Path
import threading
from typing import Any

from custom_components.ezykam.core.redact import redact
from tools.probe_studio.pos import _csv_safe
from tools.probe_studio.recorder import _ensure_private_dir, _ensure_private_file

MAX_RECENT_CACHE = 250


def _utcnow_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _canonical_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _compute_entry_hash(body: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(body).encode("utf-8")).hexdigest()


class ImmutableAuditLog:
    """Append-only hash-chained security & compliance audit log."""

    def __init__(self, ledger_path: Path) -> None:
        self.ledger_path = Path(ledger_path).resolve()
        _ensure_private_dir(self.ledger_path.parent)
        self._lock = threading.Lock()
        self._last_seq = 0
        self._last_hash = "GENESIS"
        self._recent: list[dict[str, Any]] = []
        self._load_tail()

    def _load_tail(self) -> None:
        if not self.ledger_path.is_file():
            return
        with self._lock:
            self._recent.clear()
            self._last_seq = 0
            self._last_hash = "GENESIS"
            try:
                with self.ledger_path.open("r", encoding="utf-8") as fh:
                    for raw_line in fh:
                        line = raw_line.strip()
                        if not line:
                            continue
                        obj = json.loads(line)
                        self._last_seq = int(obj.get("seq") or (self._last_seq + 1))
                        self._last_hash = str(obj.get("entry_hash") or self._last_hash)
                        self._recent.append(obj)
                        if len(self._recent) > MAX_RECENT_CACHE:
                            self._recent.pop(0)
            except Exception:  # noqa: BLE001
                pass

    def record(
        self,
        action: str,
        *,
        actor: str = "operator",
        target: str = "",
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append one cryptographically linked audit record atomically."""
        with self._lock:
            seq = self._last_seq + 1
            body = redact(
                {
                    "seq": seq,
                    "ts": _utcnow_iso(),
                    "actor": str(actor or "operator")[:80],
                    "action": str(action or "unknown")[:80],
                    "target": str(target or "")[:160],
                    "details": details or {},
                    "prev_hash": self._last_hash,
                }
            )
            entry_hash = _compute_entry_hash(body)
            entry = dict(body)
            entry["entry_hash"] = entry_hash

            _ensure_private_dir(self.ledger_path.parent)
            with self.ledger_path.open("a", encoding="utf-8") as fh:
                fh.write(_canonical_json(entry) + "\n")
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass
            _ensure_private_file(self.ledger_path)

            self._last_seq = seq
            self._last_hash = entry_hash
            self._recent.append(entry)
            if len(self._recent) > MAX_RECENT_CACHE:
                self._recent.pop(0)
            return dict(entry)

    def verify(self) -> dict[str, Any]:
        """Verify monotonic sequence numbers, prev_hash pointers, and SHA-256 hashes."""
        with self._lock:
            if not self.ledger_path.is_file():
                return {
                    "intact": True,
                    "total_entries": 0,
                    "head_hash": "GENESIS",
                    "broken_lines": [],
                    "detail": "Audit ledger initialized (0 entries)",
                }

            broken: list[dict[str, Any]] = []
            prev_hash = "GENESIS"
            expected_seq = 1
            total = 0
            try:
                lines = self.ledger_path.read_text(encoding="utf-8").splitlines()
            except OSError as exc:
                return {
                    "intact": False,
                    "total_entries": 0,
                    "head_hash": "ERROR",
                    "broken_lines": [{"line": 0, "reason": str(exc)}],
                    "detail": f"Audit read error: {exc}",
                }

            for line_no, raw in enumerate(lines, start=1):
                s = raw.strip()
                if not s:
                    continue
                total += 1
                try:
                    obj = json.loads(s)
                except json.JSONDecodeError as exc:
                    broken.append({"line": line_no, "reason": f"invalid_json: {exc}"})
                    continue
                rec_seq = obj.get("seq")
                rec_prev = obj.get("prev_hash")
                rec_hash = obj.get("entry_hash")
                if rec_seq != expected_seq:
                    broken.append(
                        {
                            "line": line_no,
                            "seq": rec_seq,
                            "expected_seq": expected_seq,
                            "reason": "sequence_gap_or_reorder",
                        }
                    )
                if rec_prev != prev_hash:
                    broken.append(
                        {
                            "line": line_no,
                            "seq": rec_seq,
                            "reason": "prev_hash_mismatch",
                        }
                    )
                body = {k: v for k, v in obj.items() if k != "entry_hash"}
                calc_hash = _compute_entry_hash(body)
                if rec_hash != calc_hash:
                    broken.append(
                        {
                            "line": line_no,
                            "seq": rec_seq,
                            "reason": "entry_hash_tampered",
                        }
                    )
                prev_hash = str(rec_hash or calc_hash)
                expected_seq = (int(rec_seq) + 1) if isinstance(rec_seq, int) else (expected_seq + 1)

            intact = len(broken) == 0
            return {
                "intact": intact,
                "total_entries": total,
                "head_hash": prev_hash,
                "broken_lines": broken[:25],
                "detail": (
                    f"All {total} audit ledger entry(s) cryptographically verified"
                    if intact
                    else f"Audit ledger tamper detected across {len(broken)} check(s)"
                ),
            }

    def list_entries(self, *, action: str | None = None, limit: int = 80) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._recent)
        if action:
            act_lo = action.strip().lower()
            items = [e for e in items if act_lo in str(e.get("action") or "").lower()]
        items.reverse()
        return [redact(x) for x in items[: max(1, min(250, int(limit)))]]

    def summary(self, *, limit: int = 60, action: str | None = None) -> dict[str, Any]:
        verification = self.verify()
        entries = self.list_entries(action=action, limit=limit)
        return redact(
            {
                "verification": verification,
                "entries": entries,
            }
        )

    def export_csv(self) -> str:
        with self._lock:
            items = list(self._recent)
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["seq", "timestamp", "actor", "action", "target", "entry_hash", "prev_hash", "details_json"])
        for e in items:
            writer.writerow(
                [
                    _csv_safe(e.get("seq")),
                    _csv_safe(e.get("ts")),
                    _csv_safe(e.get("actor")),
                    _csv_safe(e.get("action")),
                    _csv_safe(e.get("target")),
                    _csv_safe(e.get("entry_hash")),
                    _csv_safe(e.get("prev_hash")),
                    _csv_safe(json.dumps(redact(e.get("details") or {}), ensure_ascii=False)),
                ]
            )
        return buf.getvalue()
