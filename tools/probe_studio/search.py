"""SQLite-backed visual & natural-language incident search index."""

from __future__ import annotations

import base64
import datetime as dt
import hashlib
import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any
import uuid

import cv2
import numpy as np

from custom_components.ezykam.core.redact import redact
from tools.probe_studio.recorder import _ensure_private_dir, _ensure_private_file
from tools.probe_studio.vision import _to_bgr_array

EMBEDDING_DIM = 64
MAX_INDEX_ENTRIES = 2000


def _utcnow_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _text_projection(text: str, dims: int = 16) -> np.ndarray:
    """Deterministic char-trigram + word-token signed hash projection (zero external weights)."""
    vec = np.zeros(dims, dtype=np.float32)
    cleaned = " ".join(str(text or "").lower().replace("_", " ").replace("-", " ").split())
    if not cleaned:
        return vec
    tokens = cleaned.split()
    grams: list[str] = []
    for tok in tokens:
        grams.append(f"w:{tok}")
        if len(tok) >= 3:
            for i in range(len(tok) - 2):
                grams.append(tok[i : i + 3])
    for g in grams:
        digest = hashlib.blake2b(g.encode("utf-8"), digest_size=4).digest()
        idx = int.from_bytes(digest[:2], "little") % dims
        sign = 1.0 if (digest[2] & 1) == 0 else -1.0
        weight = 2.0 if g.startswith("w:") else 0.6
        vec[idx] += sign * weight
    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec /= norm
    return vec


def _visual_descriptor(bgr: np.ndarray | None) -> np.ndarray:
    """48-d lightweight visual embedding (4x2 RGB spatial means + HSV + gradient energy)."""
    if bgr is None:
        return np.zeros(48, dtype=np.float32)
    small = cv2.resize(bgr, (64, 32), interpolation=cv2.INTER_AREA)
    # 4 cols x 2 rows = 8 patches x 3 BGR means = 24 dims
    patches: list[float] = []
    for r in range(2):
        for c in range(4):
            patch = small[r * 16 : (r + 1) * 16, c * 16 : (c + 1) * 16]
            means = np.mean(patch, axis=(0, 1)) / 255.0
            patches.extend([float(means[0]), float(means[1]), float(means[2])])

    # 16-bin hue/saturation/value summary = 16 dims
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist_h = cv2.calcHist([hsv], [0], None, [12], [0, 180]).flatten()
    hist_h = hist_h / max(1.0, float(np.sum(hist_h)))
    sat_mean = float(np.mean(hsv[:, :, 1])) / 255.0
    val_mean = float(np.mean(hsv[:, :, 2])) / 255.0
    sat_std = float(np.std(hsv[:, :, 1])) / 255.0
    val_std = float(np.std(hsv[:, :, 2])) / 255.0

    # 8-dim edge density across 4x2 grid
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy) / 255.0
    edges: list[float] = []
    for r in range(2):
        for c in range(4):
            edges.append(float(np.mean(mag[r * 16 : (r + 1) * 16, c * 16 : (c + 1) * 16])))

    vec = np.asarray(
        patches + [float(x) for x in hist_h] + [sat_mean, val_mean, sat_std, val_std] + edges,
        dtype=np.float32,
    )
    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec /= norm
    return vec


def compute_scene_embedding(bgr: np.ndarray | None, caption_text: str) -> np.ndarray:
    """Combine 48-d visual appearance vector + 16-d text projection into 64-d unit vector."""
    vis = _visual_descriptor(bgr)
    txt = _text_projection(caption_text, dims=16)
    comb = np.concatenate([vis * 0.78, txt * 0.62]).astype(np.float32)
    norm = float(np.linalg.norm(comb))
    if norm > 1e-6:
        comb /= norm
    return comb


def _encode_thumb_b64(bgr: np.ndarray | None) -> str | None:
    if bgr is None:
        return None
    try:
        h, w = bgr.shape[:2]
        scale = min(180.0 / max(1, w), 102.0 / max(1, h))
        tw, th = max(32, int(round(w * scale))), max(18, int(round(h * scale)))
        thumb = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 68])
        if ok:
            return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
    except Exception:  # noqa: BLE001
        return None
    return None


class VideoSearchIndex:
    """Thread-safe SQLite incident & keyframe semantic/visual search store."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path).resolve()
        _ensure_private_dir(self.db_path.parent)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS video_frames (
                        id TEXT PRIMARY KEY,
                        ts TEXT NOT NULL,
                        ts_epoch REAL NOT NULL,
                        store_id TEXT NOT NULL,
                        device_id TEXT NOT NULL,
                        camera_name TEXT NOT NULL,
                        source TEXT NOT NULL,
                        people_count INTEGER NOT NULL DEFAULT 0,
                        queue_count INTEGER NOT NULL DEFAULT 0,
                        lights_on INTEGER NOT NULL DEFAULT 1,
                        privacy_blurred INTEGER NOT NULL DEFAULT 0,
                        objects_json TEXT NOT NULL,
                        caption TEXT NOT NULL,
                        tags TEXT NOT NULL,
                        clip_url TEXT,
                        thumb_b64 TEXT,
                        embedding BLOB NOT NULL
                    )
                    """
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_vf_epoch ON video_frames(ts_epoch DESC)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_vf_dev ON video_frames(device_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_vf_store ON video_frames(store_id)")
                conn.commit()
            finally:
                conn.close()
            _ensure_private_file(self.db_path)

    def _prune_locked(self, conn: sqlite3.Connection) -> None:
        row = conn.execute("SELECT COUNT(*) AS cnt FROM video_frames").fetchone()
        cnt = int(row["cnt"]) if row else 0
        if cnt > MAX_INDEX_ENTRIES:
            excess = cnt - MAX_INDEX_ENTRIES
            conn.execute(
                "DELETE FROM video_frames WHERE id IN (SELECT id FROM video_frames ORDER BY ts_epoch ASC LIMIT ?)",
                (excess,),
            )

    def index_entry(
        self,
        *,
        device_id: str,
        camera_name: str,
        store_id: str = "primary",
        source: str = "live_vision",
        frame: Any = None,
        vision_result: dict[str, Any] | None = None,
        extra_tags: list[str] | None = None,
        clip_url: str | None = None,
        ts_iso: str | None = None,
        ts_epoch: float | None = None,
        entry_id: str | None = None,
    ) -> dict[str, Any]:
        """Index one keyframe, digest card, vault chunk, or POS exception for search."""
        bgr: np.ndarray | None = None
        if frame is not None:
            try:
                bgr = _to_bgr_array(frame)
            except Exception:  # noqa: BLE001
                bgr = None

        vis = vision_result or {}
        people_count = int(vis.get("people_count") or 0)
        queue_count = int(vis.get("queue_count") or 0)
        lights_on = bool(vis.get("lights_on", True))
        privacy_blurred = bool(vis.get("privacy_blur", False))
        objects = vis.get("objects") if isinstance(vis.get("objects"), dict) else {}

        tag_tokens: list[str] = [
            str(store_id),
            str(device_id),
            str(camera_name),
            str(source),
            "lights_on" if lights_on else "dark closed lights_off",
        ]
        if people_count > 0:
            tag_tokens.append(f"person people count_{people_count}")
        else:
            tag_tokens.append("empty unoccupied")
        if queue_count >= 2:
            tag_tokens.append("queue crowd waiting line")
        if privacy_blurred:
            tag_tokens.append("privacy blurred anonymized")
        for lbl, cnt in objects.items():
            tag_tokens.append(f"{lbl} {lbl}x{cnt}")
        for al in vis.get("active_alerts") or []:
            tag_tokens.append(str(al))
        for ext in extra_tags or []:
            tag_tokens.append(str(ext))

        tags_str = " ".join(tag_tokens).lower()
        obj_summary = ", ".join(f"{k}:{v}" for k, v in objects.items()) or "no-objects"
        caption = (
            f"{camera_name} ({store_id}) · {'Lights ON' if lights_on else 'DARK'} · "
            f"{people_count} person(s), queue={queue_count} · {obj_summary}"
        )
        if extra_tags:
            caption += " · " + " ".join(str(x) for x in extra_tags)

        emb = compute_scene_embedding(bgr, f"{caption} {tags_str}")
        thumb_b64 = _encode_thumb_b64(bgr)
        row_id = entry_id or f"vf-{uuid.uuid4().hex[:12]}"
        iso = ts_iso or _utcnow_iso()
        ep = float(ts_epoch if ts_epoch is not None else time.time())

        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO video_frames (
                        id, ts, ts_epoch, store_id, device_id, camera_name, source,
                        people_count, queue_count, lights_on, privacy_blurred,
                        objects_json, caption, tags, clip_url, thumb_b64, embedding
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        row_id,
                        iso,
                        ep,
                        str(store_id),
                        str(device_id),
                        str(camera_name),
                        str(source),
                        people_count,
                        queue_count,
                        1 if lights_on else 0,
                        1 if privacy_blurred else 0,
                        json.dumps(redact(objects)),
                        str(redact(caption)),
                        str(redact(tags_str)),
                        clip_url,
                        thumb_b64,
                        emb.tobytes(),
                    ),
                )
                self._prune_locked(conn)
                conn.commit()
            finally:
                conn.close()

        return {
            "id": row_id,
            "ts": iso,
            "store_id": store_id,
            "device_id": device_id,
            "camera_name": camera_name,
            "source": source,
            "people_count": people_count,
            "queue_count": queue_count,
            "lights_on": lights_on,
            "privacy_blurred": privacy_blurred,
            "caption": caption,
            "clip_url": clip_url,
        }

    def search(
        self,
        q: str = "",
        *,
        store_id: str | None = None,
        device_id: str | None = None,
        lights_on: bool | None = None,
        min_people: int | None = None,
        similar_to_id: str | None = None,
        limit: int = 30,
    ) -> dict[str, Any]:
        """Search indexed scenes via hybrid lexical + semantic/visual cosine similarity."""
        clauses: list[str] = []
        params: list[Any] = []
        if store_id:
            clauses.append("store_id = ?")
            params.append(store_id)
        if device_id:
            clauses.append("device_id = ?")
            params.append(device_id)
        if lights_on is not None:
            clauses.append("lights_on = ?")
            params.append(1 if lights_on else 0)
        if min_people is not None:
            clauses.append("people_count >= ?")
            params.append(int(min_people))

        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    f"SELECT * FROM video_frames {where_sql} ORDER BY ts_epoch DESC LIMIT 600",
                    params,
                ).fetchall()
                anchor_row = (
                    conn.execute("SELECT embedding FROM video_frames WHERE id = ?", (similar_to_id,)).fetchone()
                    if similar_to_id
                    else None
                )
            finally:
                conn.close()

        anchor_vec: np.ndarray | None = None
        if anchor_row is not None:
            anchor_vec = np.frombuffer(anchor_row["embedding"], dtype=np.float32)

        q_clean = " ".join(str(q or "").lower().strip().split())
        q_tokens = [tok for tok in q_clean.replace(",", " ").split() if len(tok) >= 2]
        q_txt_vec = _text_projection(q_clean, dims=16) if q_clean else None

        scored: list[tuple[float, sqlite3.Row]] = []
        for row in rows:
            emb = np.frombuffer(row["embedding"], dtype=np.float32)
            if anchor_vec is not None and len(anchor_vec) == EMBEDDING_DIM and len(emb) == EMBEDDING_DIM:
                # Focus cosine similarity on 48-d visual part when finding visually similar frames
                vis_a = anchor_vec[:48]
                vis_b = emb[:48]
                denom = float(np.linalg.norm(vis_a) * np.linalg.norm(vis_b))
                sim = float(np.dot(vis_a, vis_b) / denom) if denom > 1e-6 else 0.0
                if row["id"] == similar_to_id:
                    sim = 1.0
                scored.append((sim, row))
                continue

            if not q_tokens:
                scored.append((1.0, row))
                continue

            hay = f"{row['caption']} {row['tags']}".lower()
            hits = sum(1 for tok in q_tokens if tok in hay)
            lex_score = hits / len(q_tokens)

            sem_score = 0.0
            if q_txt_vec is not None and len(emb) == EMBEDDING_DIM:
                txt_part = emb[48:]
                denom = float(np.linalg.norm(q_txt_vec) * np.linalg.norm(txt_part))
                if denom > 1e-6:
                    sem_score = max(0.0, float(np.dot(q_txt_vec, txt_part) / denom))

            combined = (0.72 * lex_score) + (0.28 * sem_score)
            if hits > 0 or sem_score >= 0.45:
                scored.append((combined, row))

        if q_tokens or anchor_vec is not None:
            scored.sort(key=lambda item: (round(item[0], 4), float(item[1]["ts_epoch"])), reverse=True)
        else:
            scored.sort(key=lambda item: float(item[1]["ts_epoch"]), reverse=True)

        results: list[dict[str, Any]] = []
        for score, row in scored[: max(1, min(100, int(limit)))]:
            results.append(
                {
                    "id": row["id"],
                    "ts": row["ts"],
                    "store_id": row["store_id"],
                    "device_id": row["device_id"],
                    "camera_name": row["camera_name"],
                    "source": row["source"],
                    "people_count": row["people_count"],
                    "queue_count": row["queue_count"],
                    "lights_on": bool(row["lights_on"]),
                    "privacy_blurred": bool(row["privacy_blurred"]),
                    "objects": json.loads(row["objects_json"]),
                    "caption": row["caption"],
                    "clip_url": row["clip_url"],
                    "thumb_b64": row["thumb_b64"],
                    "score": round(float(score), 3),
                }
            )
        return redact({"query": q, "similar_to_id": similar_to_id, "count": len(results), "results": results})

    def stats(self) -> dict[str, Any]:
        with self._lock:
            conn = self._connect()
            try:
                tot = conn.execute("SELECT COUNT(*) AS cnt FROM video_frames").fetchone()["cnt"]
                by_src_rows = conn.execute(
                    "SELECT source, COUNT(*) AS cnt FROM video_frames GROUP BY source"
                ).fetchall()
            finally:
                conn.close()
        return {
            "total_indexed": int(tot),
            "embedding_dim": EMBEDDING_DIM,
            "by_source": {r["source"]: int(r["cnt"]) for r in by_src_rows},
        }
