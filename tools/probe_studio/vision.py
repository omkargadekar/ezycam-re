"""Real-time 2 fps ONNX Vision pipeline for Nirula's flagship camera analytics.

Consumes frames from live WebRTC sessions via :class:`FpsRateLimiter` without
touching disk, dropping stale frames under load rather than queuing latency.
Computes scene luminance (lights on/closed check), COCO object detections via
CPU ONNX Runtime (YOLOv8n FP32), QSR counter/queue occupancy, and triggers
bounded pre-roll alert callbacks for instant zero-copy MP4 evidence capture.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import datetime as dt
import logging
import os
from pathlib import Path
import queue
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

from custom_components.ezykam.core.redact import redact
from tools.probe_studio.recorder import FpsRateLimiter

_LOGGER = logging.getLogger(__name__)

DEFAULT_VISION_FPS = 2.0
DEFAULT_CONFIDENCE = 0.25
DEFAULT_IOU = 0.45
DEFAULT_LIGHTS_LUMA_THRESHOLD = 45.0

COCO_CLASSES: tuple[str, ...] = (
    "person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa",
    "pottedplant", "bed", "diningtable", "toilet", "tvmonitor", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
)


def _utcnow_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _to_bgr_array(frame: Any) -> np.ndarray:
    """Convert ``av.VideoFrame``, ``PIL.Image``, or numpy RGB/BGR frame to uint8 BGR."""
    if isinstance(frame, np.ndarray):
        if frame.ndim == 3 and frame.shape[2] == 3:
            return frame
        raise ValueError(f"Unexpected ndarray shape: {frame.shape}")
    if hasattr(frame, "to_ndarray"):
        return frame.to_ndarray(format="bgr24")
    if isinstance(frame, Image.Image):
        rgb = np.asarray(frame.convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if hasattr(frame, "to_image"):
        rgb = np.asarray(frame.to_image().convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    raise TypeError(f"Unsupported frame type for vision: {type(frame).__name__}")


def _sanitize_zone(zone: Any) -> list[float] | None:
    if not zone or not isinstance(zone, (list, tuple)) or len(zone) != 4:
        return None
    try:
        x1, y1, x2, y2 = (max(0.0, min(1.0, float(v))) for v in zone)
    except (TypeError, ValueError):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return [round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)]


@dataclass(slots=True)
class VisionConfig:
    """Configurable QSR camera analytics thresholds for one camera."""

    enabled: bool = True
    target_fps: float = DEFAULT_VISION_FPS
    confidence_threshold: float = DEFAULT_CONFIDENCE
    iou_threshold: float = DEFAULT_IOU
    crowd_alert_threshold: int = 5
    unattended_alert_seconds: float = 120.0
    alert_cooldown_seconds: float = 60.0
    auto_clip_on_alert: bool = True
    after_hours_mode: bool = False
    counter_zone: list[float] | None = None
    privacy_blur: bool = False

    def sanitized(self) -> "VisionConfig":
        return VisionConfig(
            enabled=bool(self.enabled),
            target_fps=max(0.2, min(10.0, float(self.target_fps))),
            confidence_threshold=max(0.05, min(0.95, float(self.confidence_threshold))),
            iou_threshold=max(0.1, min(0.9, float(self.iou_threshold))),
            crowd_alert_threshold=max(1, min(50, int(self.crowd_alert_threshold))),
            unattended_alert_seconds=max(5.0, min(3600.0, float(self.unattended_alert_seconds))),
            alert_cooldown_seconds=max(5.0, min(3600.0, float(self.alert_cooldown_seconds))),
            auto_clip_on_alert=bool(self.auto_clip_on_alert),
            after_hours_mode=bool(self.after_hours_mode),
            counter_zone=_sanitize_zone(self.counter_zone),
            privacy_blur=bool(self.privacy_blur),
        )

    def merged_with(self, patch: dict[str, Any]) -> "VisionConfig":
        return VisionConfig(
            enabled=bool(patch.get("enabled", self.enabled)),
            target_fps=float(patch.get("target_fps", self.target_fps)),
            confidence_threshold=float(patch.get("confidence_threshold", self.confidence_threshold)),
            iou_threshold=float(patch.get("iou_threshold", self.iou_threshold)),
            crowd_alert_threshold=int(patch.get("crowd_alert_threshold", self.crowd_alert_threshold)),
            unattended_alert_seconds=float(patch.get("unattended_alert_seconds", self.unattended_alert_seconds)),
            alert_cooldown_seconds=float(patch.get("alert_cooldown_seconds", self.alert_cooldown_seconds)),
            auto_clip_on_alert=bool(patch.get("auto_clip_on_alert", self.auto_clip_on_alert)),
            after_hours_mode=bool(patch.get("after_hours_mode", self.after_hours_mode)),
            counter_zone=patch["counter_zone"] if "counter_zone" in patch else self.counter_zone,
            privacy_blur=bool(patch.get("privacy_blur", self.privacy_blur)),
        ).sanitized()

    def as_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "target_fps": self.target_fps,
            "confidence_threshold": self.confidence_threshold,
            "iou_threshold": self.iou_threshold,
            "crowd_alert_threshold": self.crowd_alert_threshold,
            "unattended_alert_seconds": self.unattended_alert_seconds,
            "alert_cooldown_seconds": self.alert_cooldown_seconds,
            "auto_clip_on_alert": self.auto_clip_on_alert,
            "after_hours_mode": self.after_hours_mode,
            "counter_zone": self.counter_zone,
            "privacy_blur": self.privacy_blur,
        }


@dataclass(slots=True)
class Detection:
    label: str
    class_id: int
    confidence: float
    bbox_px: list[int]
    bbox_norm: list[float]
    zone: str = "floor"

    def as_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "class_id": self.class_id,
            "confidence": round(self.confidence, 3),
            "bbox_px": self.bbox_px,
            "bbox_norm": [round(v, 4) for v in self.bbox_norm],
            "zone": self.zone,
        }


class YoloOnnxDetector:
    """Thread-safe CPU ONNX Runtime detector for YOLOv8 FP32 models."""

    def __init__(
        self,
        model_path: Path | None = None,
        classes_path: Path | None = None,
        *,
        intra_threads: int = 4,
    ) -> None:
        env_model = os.environ.get("EZYKAM_YOLO_MODEL")
        repo_models = Path(__file__).resolve().parents[2] / ".session" / "models"
        self.model_path = Path(env_model) if env_model else (model_path or repo_models / "yolov8n.onnx")
        cpath = classes_path or repo_models / "coco_classes.txt"
        self.classes = self._load_classes(cpath)
        self._lock = threading.Lock()
        self._session: ort.InferenceSession | None = None
        self._input_name: str = "images"
        self._input_size: int = 640
        self._load_error: str | None = None
        self._intra_threads = max(1, int(intra_threads))
        self._try_load()

    @staticmethod
    def _load_classes(path: Path) -> tuple[str, ...]:
        if path.is_file():
            lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if len(lines) >= 80:
                return tuple(lines[:80])
        return COCO_CLASSES

    def _try_load(self) -> None:
        if not self.model_path.is_file():
            self._load_error = f"ONNX model not found at {self.model_path}"
            return
        try:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self._intra_threads
            opts.inter_op_num_threads = 1
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            sess = ort.InferenceSession(
                str(self.model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            inp = sess.get_inputs()[0]
            self._input_name = inp.name
            if len(inp.shape) == 4 and isinstance(inp.shape[2], int):
                self._input_size = int(inp.shape[2])
            self._session = sess
            self._load_error = None
            _LOGGER.info("Loaded ONNX model %s (size=%d, threads=%d)", self.model_path.name, self._input_size, self._intra_threads)
        except Exception as exc:  # noqa: BLE001
            self._load_error = f"{type(exc).__name__}: {exc}"
            self._session = None

    @property
    def model_loaded(self) -> bool:
        return self._session is not None

    def describe(self) -> dict[str, Any]:
        return {
            "model_name": self.model_path.name,
            "model_loaded": self.model_loaded,
            "input_size": self._input_size,
            "providers": ["CPUExecutionProvider"],
            "intra_threads": self._intra_threads,
            "error": self._load_error,
        }

    def infer_bgr(
        self,
        bgr: np.ndarray,
        *,
        conf_threshold: float = DEFAULT_CONFIDENCE,
        iou_threshold: float = DEFAULT_IOU,
    ) -> tuple[list[Detection], float, float]:
        """Run object detection + brightness check on one uint8 BGR image.

        Returns ``(detections, inference_ms, mean_luma)``.
        """
        h, w = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        mean_luma = float(np.mean(gray))
        if self._session is None:
            return [], 0.0, mean_luma

        sz = self._input_size
        scale = min(sz / w, sz / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((sz, sz, 3), 114, dtype=np.uint8)
        dw, dh = (sz - nw) // 2, (sz - nh) // 2
        canvas[dh : dh + nh, dw : dw + nw] = resized

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        blob = rgb.transpose(2, 0, 1)[None].astype(np.float32) * (1.0 / 255.0)

        t0 = time.perf_counter()
        with self._lock:
            if self._session is None:
                return [], 0.0, mean_luma
            outputs = self._session.run(None, {self._input_name: blob})
        inf_ms = (time.perf_counter() - t0) * 1000.0

        raw = outputs[0][0].T  # (N, 4 + num_classes)
        class_scores = raw[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        confs = class_scores[np.arange(len(raw)), class_ids]
        mask = confs >= conf_threshold
        if not np.any(mask):
            return [], inf_ms, mean_luma

        filtered_boxes = raw[mask, :4]
        filtered_cids = class_ids[mask]
        filtered_confs = confs[mask]

        xywh_list: list[list[float]] = []
        conf_list: list[float] = []
        cid_list: list[int] = []
        for row, cid, cf in zip(filtered_boxes, filtered_cids, filtered_confs):
            cx, cy, bw, bh = row
            x1 = max(0.0, (float(cx - bw / 2.0) - dw) / scale)
            y1 = max(0.0, (float(cy - bh / 2.0) - dh) / scale)
            bw_orig = max(1.0, min(float(w) - x1, float(bw) / scale))
            bh_orig = max(1.0, min(float(h) - y1, float(bh) / scale))
            xywh_list.append([x1, y1, bw_orig, bh_orig])
            conf_list.append(float(cf))
            cid_list.append(int(cid))

        keep = cv2.dnn.NMSBoxesBatched(
            xywh_list, conf_list, cid_list, conf_threshold, iou_threshold
        )
        indices = keep.flatten().tolist() if len(keep) else []
        dets: list[Detection] = []
        for idx in indices:
            x1, y1, bw_orig, bh_orig = xywh_list[idx]
            x2 = min(float(w), x1 + bw_orig)
            y2 = min(float(h), y1 + bh_orig)
            cid = cid_list[idx]
            label = self.classes[cid] if cid < len(self.classes) else f"class_{cid}"
            dets.append(
                Detection(
                    label=label,
                    class_id=cid,
                    confidence=conf_list[idx],
                    bbox_px=[round(x1), round(y1), round(x2), round(y2)],
                    bbox_norm=[x1 / w, y1 / h, x2 / w, y2 / h],
                )
            )
        dets.sort(key=lambda d: d.confidence, reverse=True)
        return dets, inf_ms, mean_luma


def analyze_qsr_scene(
    dets: list[Detection],
    *,
    mean_luma: float,
    inf_ms: float,
    width: int,
    height: int,
    config: VisionConfig,
    detector_info: dict[str, Any],
) -> dict[str, Any]:
    """Compute retail/QSR counter & customer metrics from raw detections."""
    lights_on = mean_luma >= DEFAULT_LIGHTS_LUMA_THRESHOLD
    people_total = 0
    counter_staff_count = 0
    queue_count = 0
    zone_rect = config.counter_zone
    objects_summary: dict[str, int] = {}

    for det in dets:
        objects_summary[det.label] = objects_summary.get(det.label, 0) + 1
        if det.label != "person":
            det.zone = "floor"
            continue
        people_total += 1
        if zone_rect is not None:
            zx1, zy1, zx2, zy2 = zone_rect
            bx1, by1, bx2, by2 = det.bbox_norm
            cx = (bx1 + bx2) * 0.5
            cy = (by1 + by2) * 0.5
            if (zx1 <= cx <= zx2 and zy1 <= cy <= zy2) or (zx1 <= cx <= zx2 and zy1 <= by2 <= zy2):
                det.zone = "counter"
                counter_staff_count += 1
            else:
                det.zone = "queue"
                queue_count += 1
        else:
            det.zone = "floor"

    if zone_rect is not None:
        counter_staffed = counter_staff_count > 0
    else:
        # Without explicit counter ROI coordinates, treat any detected person as staffed presence
        counter_staffed = people_total > 0
        queue_count = people_total

    return {
        "scored_at": _utcnow_iso(),
        "frame_size": [int(width), int(height)],
        "inference_ms": round(inf_ms, 1),
        "mean_luma": round(mean_luma, 1),
        "lights_on": lights_on,
        "people_count": people_total,
        "counter_staff_count": counter_staff_count,
        "queue_count": queue_count,
        "counter_staffed": counter_staffed,
        "objects": objects_summary,
        "detections": [d.as_dict() for d in dets],
        "privacy_blur": bool(config.privacy_blur),
        "model": detector_info,
    }


def apply_privacy_blur(bgr: np.ndarray, detections: list[dict[str, Any]]) -> np.ndarray:
    """Anonymize detected people in-place via pixelation + Gaussian blur for compliance."""
    h, w = bgr.shape[:2]
    for d in detections:
        if str(d.get("label") or "") != "person":
            continue
        bx1, by1, bx2, by2 = d.get("bbox_px") or [0, 0, 0, 0]
        x1 = max(0, min(w, int(bx1)))
        y1 = max(0, min(h, int(by1)))
        x2 = max(0, min(w, int(bx2)))
        y2 = max(0, min(h, int(by2)))
        if (x2 - x1) < 6 or (y2 - y1) < 6:
            continue
        roi = bgr[y1:y2, x1:x2]
        rw, rh = x2 - x1, y2 - y1
        # Pixelate down then Gaussian-blur up so identity/faces cannot be reconstructed cleanly
        tiny = cv2.resize(roi, (max(4, rw // 14), max(4, rh // 14)), interpolation=cv2.INTER_LINEAR)
        mosaic = cv2.resize(tiny, (rw, rh), interpolation=cv2.INTER_NEAREST)
        bgr[y1:y2, x1:x2] = cv2.GaussianBlur(mosaic, (0, 0), sigmaX=4.0)
    return bgr


def render_annotated_jpeg(
    frame: Any,
    vision_snapshot: dict[str, Any] | None,
    *,
    counter_zone: list[float] | None = None,
    quality: int = 84,
    privacy_blur: bool | None = None,
) -> bytes:
    """Draw QSR bounding boxes, zone overlay, optional privacy blur, and HUD metrics onto JPEG bytes."""
    bgr = _to_bgr_array(frame).copy()
    h, w = bgr.shape[:2]
    dets = (vision_snapshot or {}).get("detections") or []
    blur_on = bool(privacy_blur) if privacy_blur is not None else bool((vision_snapshot or {}).get("privacy_blur", False))
    if blur_on and dets:
        apply_privacy_blur(bgr, dets)

    if counter_zone and len(counter_zone) == 4:
        zx1, zy1, zx2, zy2 = (
            int(counter_zone[0] * w),
            int(counter_zone[1] * h),
            int(counter_zone[2] * w),
            int(counter_zone[3] * h),
        )
        cv2.rectangle(bgr, (zx1, zy1), (zx2, zy2), (245, 158, 11), 2)
        cv2.putText(
            bgr,
            "COUNTER ZONE",
            (zx1 + 6, max(18, zy1 + 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (245, 158, 11),
            2,
            cv2.LINE_AA,
        )

    for d in dets:
        bx1, by1, bx2, by2 = d.get("bbox_px") or [0, 0, 0, 0]
        label = str(d.get("label") or "obj")
        conf = float(d.get("confidence") or 0.0)
        zone = str(d.get("zone") or "floor")
        color = (34, 197, 94) if zone == "counter" else ((59, 130, 246) if label == "person" else (168, 85, 247))
        cv2.rectangle(bgr, (int(bx1), int(by1)), (int(bx2), int(by2)), color, 2)
        text = f"{label} {int(conf * 100)}%"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        top = max(0, int(by1) - th - 6)
        cv2.rectangle(bgr, (int(bx1), top), (int(bx1) + tw + 8, int(by1)), color, -1)
        cv2.putText(
            bgr,
            text,
            (int(bx1) + 4, max(th + 2, int(by1) - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (10, 12, 16),
            1,
            cv2.LINE_AA,
        )

    # Top status bar pill
    v = vision_snapshot or {}
    blur_tag = " | BLUR" if blur_on else ""
    hud = (
        f"AI 2fps{blur_tag} | People: {v.get('people_count', 0)} | "
        f"Queue: {v.get('queue_count', 0)} | "
        f"Lights: {'ON' if v.get('lights_on', True) else 'DARK'} | "
        f"{v.get('inference_ms', '--')}ms"
    )
    cv2.rectangle(bgr, (10, 10), (min(w - 10, 560), 38), (9, 13, 24), -1)
    cv2.putText(
        bgr,
        hud,
        (18, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (241, 245, 249),
        1,
        cv2.LINE_AA,
    )

    ok_enc, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok_enc:
        raise RuntimeError("OpenCV JPEG encode failed")
    return buf.tobytes()


class CameraVisionWorker:
    """Rate-limited background AI analyzer attached to one active WebRTC stream."""

    def __init__(
        self,
        *,
        device_id: str,
        camera_name: str,
        detector: YoloOnnxDetector,
        config: VisionConfig | None = None,
        on_alert: Callable[[dict[str, Any]], Any] | None = None,
        on_scored: Callable[[dict[str, Any], np.ndarray], Any] | None = None,
        detector_fn: Callable[[np.ndarray, float, float], tuple[list[Detection], float, float]] | None = None,
    ) -> None:
        self.device_id = str(device_id)
        self.camera_name = str(camera_name)
        self.detector = detector
        self.config = (config or VisionConfig()).sanitized()
        self._on_alert = on_alert
        self._on_scored = on_scored
        self._detector_fn = detector_fn

        self._limiter = FpsRateLimiter(self.config.target_fps)
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=2)
        self._stop_sentinel = object()
        self._lock = threading.Lock()
        self._stopped = False

        self.frames_scored = 0
        self.queue_drops = 0
        self._avg_inf_ms = 0.0
        self.latest_result: dict[str, Any] | None = None
        self.recent_alerts: deque[dict[str, Any]] = deque(maxlen=25)
        self._last_alert_mono: dict[str, float] = {}
        self._unattended_since_mono: float | None = None
        self._unattended_seconds: float = 0.0

        self._thread = threading.Thread(
            target=self._run_loop,
            name=f"ezykam-ai-{self.device_id[:8]}",
            daemon=True,
        )
        self._thread.start()

    def update_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            merged = self.config.merged_with(patch)
            self.config = merged
        self._limiter.set_target_fps(merged.target_fps)
        return merged.as_dict()

    def feed_frame(self, frame: Any) -> bool:
        """Accept a video frame for 2 fps AI inference without ever blocking callers."""
        with self._lock:
            if self._stopped or not self.config.enabled:
                return False
        if not self._limiter.allow(frame):
            return False
        try:
            bgr = _to_bgr_array(frame).copy()
        except Exception:  # noqa: BLE001
            return False
        # Drop oldest stale queued frame so latency never builds up
        if self._queue.full():
            try:
                self._queue.get_nowait()
                self.queue_drops += 1
            except queue.Empty:
                pass
        try:
            self._queue.put_nowait(bgr)
            return True
        except queue.Full:
            self.queue_drops += 1
            return False

    def score_sync(self, frame: Any) -> dict[str, Any]:
        """Run one synchronous AI check (e.g. for Opening/Closing HQ Digest)."""
        bgr = _to_bgr_array(frame)
        return self._score_bgr(bgr)

    def _score_bgr(self, bgr: np.ndarray) -> dict[str, Any]:
        with self._lock:
            cfg = self.config
        h, w = bgr.shape[:2]
        if self._detector_fn is not None:
            dets, inf_ms, mean_luma = self._detector_fn(bgr, cfg.confidence_threshold, cfg.iou_threshold)
            det_info = {"model_name": "custom", "model_loaded": True}
        else:
            dets, inf_ms, mean_luma = self.detector.infer_bgr(
                bgr,
                conf_threshold=cfg.confidence_threshold,
                iou_threshold=cfg.iou_threshold,
            )
            det_info = self.detector.describe()

        result = analyze_qsr_scene(
            dets,
            mean_luma=mean_luma,
            inf_ms=inf_ms,
            width=w,
            height=h,
            config=cfg,
            detector_info=det_info,
        )

        now_mono = time.monotonic()
        emitted_alerts: list[dict[str, Any]] = []
        with self._lock:
            self.frames_scored += 1
            n = self.frames_scored
            self._avg_inf_ms = ((self._avg_inf_ms * (n - 1)) + inf_ms) / n if n else inf_ms

            if result["lights_on"] and not result["counter_staffed"]:
                if self._unattended_since_mono is None:
                    self._unattended_since_mono = now_mono
                self._unattended_seconds = now_mono - self._unattended_since_mono
            else:
                self._unattended_since_mono = None
                self._unattended_seconds = 0.0

            result["unattended_seconds"] = round(self._unattended_seconds, 1)
            result["avg_inference_ms"] = round(self._avg_inf_ms, 1)

            candidates: list[tuple[str, str]] = []
            if cfg.after_hours_mode and result["people_count"] >= 1:
                candidates.append(
                    (
                        "after_hours_person",
                        f"After-hours person detected ({result['people_count']} in frame)",
                    )
                )
            if result["people_count"] >= cfg.crowd_alert_threshold:
                candidates.append(
                    (
                        "crowd_spike",
                        f"Queue/crowd threshold reached ({result['people_count']} >= {cfg.crowd_alert_threshold})",
                    )
                )
            if (
                cfg.counter_zone is not None
                and result["lights_on"]
                and self._unattended_seconds >= cfg.unattended_alert_seconds
            ):
                candidates.append(
                    (
                        "unattended_counter",
                        f"Counter unattended for {self._unattended_seconds:.0f}s while store lit",
                    )
                )

            result["active_alerts"] = [k for k, _ in candidates]
            self.latest_result = redact(result)

            for kind, msg in candidates:
                last_at = self._last_alert_mono.get(kind, 0.0)
                if (now_mono - last_at) >= cfg.alert_cooldown_seconds:
                    self._last_alert_mono[kind] = now_mono
                    alert_entry = redact(
                        {
                            "ts": _utcnow_iso(),
                            "device_id": self.device_id,
                            "camera_name": self.camera_name,
                            "kind": kind,
                            "message": msg,
                            "people_count": result["people_count"],
                            "queue_count": result["queue_count"],
                            "lights_on": result["lights_on"],
                            "auto_clip_requested": bool(cfg.auto_clip_on_alert),
                        }
                    )
                    self.recent_alerts.append(alert_entry)
                    emitted_alerts.append(alert_entry)

        if emitted_alerts and self._on_alert is not None:
            for al in emitted_alerts:
                try:
                    self._on_alert(al)
                except Exception as exc:  # noqa: BLE001
                    _LOGGER.warning("Vision alert callback error: %s", exc)
        if self._on_scored is not None:
            try:
                frame_out = apply_privacy_blur(bgr.copy(), result.get("detections") or []) if cfg.privacy_blur else bgr
                self._on_scored(result, frame_out)
            except Exception as exc:  # noqa: BLE001
                _LOGGER.debug("Vision scored callback error: %s", exc)
        return result

    def _run_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is self._stop_sentinel:
                break
            try:
                self._score_bgr(item)
            except Exception as exc:  # noqa: BLE001
                _LOGGER.debug("Vision score error on %s: %s", self.device_id, exc)

    def status(self) -> dict[str, Any]:
        with self._lock:
            return redact(
                {
                    "device_id": self.device_id,
                    "config": self.config.as_dict(),
                    "frames_scored": self.frames_scored,
                    "queue_drops": self.queue_drops,
                    "avg_inference_ms": round(self._avg_inf_ms, 1),
                    "unattended_seconds": round(self._unattended_seconds, 1),
                    "latest": self.latest_result,
                    "recent_alerts": list(self.recent_alerts),
                    "model": self.detector.describe(),
                }
            )

    def stop(self, timeout: float = 3.0) -> None:
        with self._lock:
            if self._stopped:
                return
            self._stopped = True
        while self._queue.full():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        try:
            self._queue.put_nowait(self._stop_sentinel)
        except queue.Full:
            pass
        self._thread.join(timeout=timeout)
