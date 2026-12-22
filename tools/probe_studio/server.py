"""HTTP, SSE, and MJPEG server for Ezykam Probe Studio."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

from aiohttp import web

from custom_components.ezykam.core import EzykamError, SessionExpiredError
from custom_components.ezykam.core.compat import use_compatible_event_loop
from custom_components.ezykam.core.webrtc import PROFILE_MAIN

from .service import ProbeStudioService

_LOGGER = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
SERVICE_KEY: web.AppKey[ProbeStudioService] = web.AppKey("probe_service", ProbeStudioService)


def _json_error(message: str, *, status: int = 400, code: str = "error") -> web.Response:
    return web.json_response({"ok": False, "code": code, "error": message}, status=status)


async def _parse_json_body(request: web.Request) -> dict[str, Any]:
    if not request.can_read_body:
        return {}
    raw = await request.text()
    if not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("Invalid JSON request body") from exc
    if not isinstance(parsed, dict):
        raise ValueError("JSON body must be an object")
    return parsed


def create_app(service: ProbeStudioService) -> web.Application:
    """Create the configured aiohttp application."""
    app = web.Application()
    app[SERVICE_KEY] = service

    async def handle_index(_request: web.Request) -> web.FileResponse:
        return web.FileResponse(STATIC_DIR / "index.html")

    async def handle_state(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        return web.json_response(svc.snapshot())

    async def handle_events(request: web.Request) -> web.StreamResponse:
        svc = request.app[SERVICE_KEY]
        resp = web.StreamResponse(
            status=200,
            reason="OK",
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )
        await resp.prepare(request)
        queue = svc.subscribe()
        try:
            init_payload = json.dumps({"type": "state", "data": svc.snapshot()})
            await resp.write(f"event: state\ndata: {init_payload}\n\n".encode("utf-8"))
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15.0)
                    ev_type = event.get("type", "message")
                    body = json.dumps(event)
                    await resp.write(f"event: {ev_type}\ndata: {body}\n\n".encode("utf-8"))
                except asyncio.TimeoutError:
                    await resp.write(b": keepalive\n\n")
        except (asyncio.CancelledError, ConnectionResetError):
            pass
        finally:
            svc.unsubscribe(queue)
        return resp

    async def handle_start_qr(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        try:
            auth_status = await svc.start_qr_login()
            return web.json_response({"ok": True, "auth_status": auth_status})
        except EzykamError as exc:
            return _json_error(str(exc), status=502, code=type(exc).__name__)

    async def handle_restore(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        try:
            restored = await svc.restore_saved_session(auto_discover=True)
        except Exception as exc:  # noqa: BLE001
            return _json_error(str(exc), status=502, code=type(exc).__name__)
        if not restored:
            return _json_error(
                "No valid saved session available or session was rejected.",
                status=401,
                code="session_unavailable",
            )
        return web.json_response({"ok": True, "state": svc.snapshot()})

    async def handle_logout(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        try:
            body = await _parse_json_body(request)
        except ValueError as exc:
            return _json_error(str(exc), status=400)
        await svc.logout(delete_saved_file=bool(body.get("delete_saved_file", False)))
        return web.json_response({"ok": True})

    async def handle_qr_png(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        png = svc.get_qr_png()
        if png is None:
            return web.Response(status=404, text="No active QR challenge")
        return web.Response(
            body=png,
            content_type="image/png",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    async def handle_discovery(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        try:
            body = await _parse_json_body(request)
            probe_rtc = bool(body.get("probe_rtc", True))
            await svc.run_discovery(probe_rtc=probe_rtc)
            return web.json_response({"ok": True, "state": svc.snapshot()})
        except ValueError as exc:
            return _json_error(str(exc), status=400)
        except RuntimeError as exc:
            return _json_error(str(exc), status=409, code="not_authenticated")
        except SessionExpiredError as exc:
            return _json_error(str(exc), status=401, code="session_expired")
        except EzykamError as exc:
            return _json_error(str(exc), status=502, code=type(exc).__name__)

    async def handle_probe_all_rtc(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        try:
            assessments = await svc.probe_all_rtc()
            return web.json_response(
                {"ok": True, "assessments": [a.as_dict() for a in assessments]}
            )
        except RuntimeError as exc:
            return _json_error(str(exc), status=409, code="not_authenticated")
        except SessionExpiredError as exc:
            return _json_error(str(exc), status=401, code="session_expired")

    async def handle_probe_camera(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        device_id = request.match_info["device_id"]
        try:
            assessment = await svc.probe_rtc(device_id)
            return web.json_response({"ok": True, "assessment": assessment.as_dict()})
        except RuntimeError as exc:
            return _json_error(str(exc), status=409, code="not_authenticated")
        except SessionExpiredError as exc:
            return _json_error(str(exc), status=401, code="session_expired")
        except EzykamError as exc:
            return _json_error(str(exc), status=502, code=type(exc).__name__)

    async def handle_stream_start(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        device_id = request.match_info["device_id"]
        try:
            body = await _parse_json_body(request)
            profile = str(body.get("profile") or PROFILE_MAIN)
            force_relay = bool(body.get("force_relay", False))
            ice_mode = str(body.get("ice_mode")) if body.get("ice_mode") is not None else None
            target_fps = float(body.get("target_fps", 0.0) or 0.0)
            allow_hevc = bool(body.get("allow_hevc", True))
            decode_video_frames = bool(body.get("decode_video_frames", True))
            hevc_decode_interval_s = float(body.get("hevc_decode_interval_s", 0.0) or 0.0)
            replay = body.get("replay")
            if replay is not None and not isinstance(replay, dict):
                raise ValueError("replay must be an object with start_time and end_time")
        except (ValueError, TypeError) as exc:
            return _json_error(str(exc), status=400, code="bad_request")
        try:
            telemetry = await svc.start_stream(
                device_id,
                profile=profile,
                force_relay=force_relay,
                ice_mode=ice_mode,
                target_fps=target_fps,
                allow_hevc=allow_hevc,
                replay=replay,
                decode_video_frames=decode_video_frames,
                hevc_decode_interval_s=hevc_decode_interval_s,
            )
            return web.json_response({"ok": True, "telemetry": telemetry})
        except LookupError as exc:
            return _json_error(str(exc), status=404, code="camera_not_found")
        except ValueError as exc:
            return _json_error(str(exc), status=400, code="bad_request")
        except RuntimeError as exc:
            return _json_error(str(exc), status=409, code="precondition_failed")
        except EzykamError as exc:
            return _json_error(str(exc), status=502, code=type(exc).__name__)

    async def handle_stream_stop(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        device_id = request.match_info["device_id"]
        stopped = await svc.stop_stream(device_id)
        return web.json_response({"ok": True, "stopped": stopped})

    async def handle_stream_multi(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        try:
            body = await _parse_json_body(request)
            profile = str(body.get("profile") or PROFILE_MAIN)
            force_relay = bool(body.get("force_relay", False))
            ice_mode = str(body.get("ice_mode")) if body.get("ice_mode") is not None else None
            target_fps = float(body.get("target_fps", 0.0) or 0.0)
            allow_hevc = bool(body.get("allow_hevc", True))
            max_count = max(1, min(6, int(body.get("max_count", 2))))
            device_ids = body.get("device_ids")
            if device_ids is not None and not isinstance(device_ids, list):
                raise ValueError("device_ids must be a list")
            results = await svc.start_multi_streams(
                device_ids=[str(d) for d in device_ids] if device_ids else None,
                profile=profile,
                force_relay=force_relay,
                ice_mode=ice_mode,
                max_count=max_count,
                target_fps=target_fps,
                allow_hevc=allow_hevc,
            )
            return web.json_response({"ok": True, "results": results})
        except (ValueError, TypeError) as exc:
            return _json_error(str(exc), status=400, code="bad_request")
        except RuntimeError as exc:
            return _json_error(str(exc), status=409, code="precondition_failed")
        except EzykamError as exc:
            return _json_error(str(exc), status=502, code=type(exc).__name__)

    async def handle_snapshot_save(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        device_id = request.match_info["device_id"]
        try:
            result = svc.save_snapshot_png(device_id)
            return web.json_response({"ok": True, "snapshot": result})
        except RuntimeError as exc:
            return _json_error(str(exc), status=409, code="no_frame")

    async def handle_snapshot_jpg(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        device_id = request.match_info["device_id"]
        jpeg = svc.get_latest_jpeg(device_id)
        if jpeg is None:
            return web.Response(status=404, text="No frame available")
        return web.Response(
            body=jpeg,
            content_type="image/jpeg",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    async def handle_mjpeg(request: web.Request) -> web.StreamResponse:
        svc = request.app[SERVICE_KEY]
        device_id = request.match_info["device_id"]
        if device_id not in svc.streams:
            return web.Response(status=404, text="Stream not active")

        resp = web.StreamResponse(
            headers={
                "Content-Type": "multipart/x-mixed-replace; boundary=frame",
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "Pragma": "no-cache",
                "Connection": "close",
            }
        )
        await resp.prepare(request)
        prefix = b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
        try:
            async for jpeg in svc.iter_mjpeg(device_id):
                transport = request.transport
                if transport is None or transport.is_closing():
                    break
                await resp.write(
                    prefix
                    + str(len(jpeg)).encode("ascii")
                    + b"\r\n\r\n"
                    + jpeg
                    + b"\r\n"
                )
        except (asyncio.CancelledError, ConnectionResetError):
            pass
        return resp

    async def handle_report(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        payload = json.dumps(svc.export_report(), indent=2, ensure_ascii=False)
        return web.Response(
            text=payload,
            content_type="application/json",
            headers={
                "Content-Disposition": 'attachment; filename="ezykam-probe-report.json"',
                "Cache-Control": "no-store",
            },
        )

    async def handle_set_fps(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        device_id = request.match_info["device_id"]
        try:
            body = await _parse_json_body(request)
            target_fps = float(body.get("target_fps", 0.0) or 0.0)
            telemetry = svc.set_stream_fps(device_id, target_fps)
            return web.json_response({"ok": True, "telemetry": telemetry})
        except LookupError as exc:
            return _json_error(str(exc), status=404, code="stream_not_active")
        except (ValueError, TypeError) as exc:
            return _json_error(str(exc), status=400, code="bad_request")

    async def handle_set_clarity(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        device_id = request.match_info["device_id"]
        try:
            body = await _parse_json_body(request)
            clarity = str(body.get("clarity") or "main")
            telemetry = await svc.switch_clarity(device_id, clarity)
            return web.json_response({"ok": True, "telemetry": telemetry})
        except LookupError as exc:
            return _json_error(str(exc), status=404, code="camera_not_found")
        except (ValueError, TypeError) as exc:
            return _json_error(str(exc), status=400, code="bad_request")
        except RuntimeError as exc:
            return _json_error(str(exc), status=409, code="precondition_failed")
        except EzykamError as exc:
            return _json_error(str(exc), status=502, code=type(exc).__name__)

    async def handle_set_speaker(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        device_id = request.match_info["device_id"]
        try:
            body = await _parse_json_body(request)
            enabled = bool(body.get("enabled", False))
            res = await svc.set_speaker(device_id, enabled)
            return web.json_response({"ok": True, "speaker": res})
        except LookupError as exc:
            return _json_error(str(exc), status=404, code="stream_not_active")
        except EzykamError as exc:
            return _json_error(str(exc), status=502, code=type(exc).__name__)

    async def handle_ptz_move(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        device_id = request.match_info["device_id"]
        try:
            body = await _parse_json_body(request)
            direction = str(body.get("direction") or "")
            auto_stop_s = float(body.get("auto_stop_s", 0.8))
            res = await svc.ptz_move(device_id, direction, auto_stop_s=auto_stop_s)
            return web.json_response({"ok": True, "ptz": res})
        except LookupError as exc:
            return _json_error(str(exc), status=404, code="camera_not_found")
        except ValueError as exc:
            return _json_error(str(exc), status=400, code="bad_request")
        except RuntimeError as exc:
            return _json_error(str(exc), status=409, code="not_authenticated")
        except EzykamError as exc:
            return _json_error(str(exc), status=502, code=type(exc).__name__)

    async def handle_ptz_stop(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        device_id = request.match_info["device_id"]
        try:
            res = await svc.ptz_stop(device_id)
            return web.json_response({"ok": True, "ptz": res})
        except LookupError as exc:
            return _json_error(str(exc), status=404, code="camera_not_found")
        except RuntimeError as exc:
            return _json_error(str(exc), status=409, code="not_authenticated")
        except EzykamError as exc:
            return _json_error(str(exc), status=502, code=type(exc).__name__)

    async def handle_recorder_policy(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        try:
            body = await _parse_json_body(request)
            policy = svc.update_recorder_policy(body)
            return web.json_response({"ok": True, "policy": policy})
        except (ValueError, TypeError) as exc:
            return _json_error(str(exc), status=400, code="bad_request")

    async def handle_record_start(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        device_id = request.match_info["device_id"]
        try:
            body = await _parse_json_body(request)
            rec = svc.start_recording(device_id, patch=body or None)
            return web.json_response({"ok": True, "recorder": rec})
        except (ValueError, TypeError) as exc:
            return _json_error(str(exc), status=400, code="bad_request")
        except RuntimeError as exc:
            return _json_error(str(exc), status=409, code="stream_not_active")

    async def handle_record_pause(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        device_id = request.match_info["device_id"]
        try:
            body = await _parse_json_body(request)
            paused = bool(body.get("paused", True))
            rec = svc.pause_recording(device_id, paused)
            return web.json_response({"ok": True, "recorder": rec})
        except LookupError as exc:
            return _json_error(str(exc), status=404, code="recorder_not_active")

    async def handle_record_rotate(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        device_id = request.match_info["device_id"]
        try:
            rec = svc.rotate_recording(device_id)
            return web.json_response({"ok": True, "recorder": rec})
        except LookupError as exc:
            return _json_error(str(exc), status=404, code="recorder_not_active")

    async def handle_record_stop(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        device_id = request.match_info["device_id"]
        try:
            completed = await svc.stop_recording(device_id)
            return web.json_response({"ok": True, "completed": completed})
        except LookupError as exc:
            return _json_error(str(exc), status=404, code="recorder_not_active")

    async def handle_recordings_list(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        device_id = request.query.get("device_id") or None
        try:
            listing = svc.vault.list_chunks(device_id=device_id)
            return web.json_response(
                {
                    "ok": True,
                    "policy": svc.recorder_policy.as_dict(),
                    "active": {d: r.status() for d, r in svc.recorders.items()},
                    "vault": listing,
                }
            )
        except ValueError as exc:
            return _json_error(str(exc), status=400, code="bad_request")

    async def handle_recording_file(request: web.Request) -> web.StreamResponse:
        svc = request.app[SERVICE_KEY]
        device_id = request.match_info["device_id"]
        date_str = request.match_info["date"]
        filename = request.match_info["filename"]
        try:
            path, is_encrypted, decrypted = svc.vault.read_chunk_for_playback(
                device_id, date_str, filename
            )
        except ValueError as exc:
            return _json_error(str(exc), status=400, code="bad_request")
        except FileNotFoundError:
            return _json_error("Recording chunk not found", status=404, code="not_found")
        headers = {"Cache-Control": "no-store"}
        if request.query.get("download") == "1":
            headers["Content-Disposition"] = f'attachment; filename="{path.name}"'
        if is_encrypted and decrypted is not None:
            return web.Response(body=decrypted, content_type="video/mp4", headers=headers)
        return web.FileResponse(path, headers=headers)

    async def handle_recording_delete(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        device_id = request.match_info["device_id"]
        date_str = request.match_info["date"]
        filename = request.match_info["filename"]
        try:
            svc.vault.delete_chunk(device_id, date_str, filename)
            svc._emit_state()
            return web.json_response({"ok": True})
        except ValueError as exc:
            return _json_error(str(exc), status=400, code="bad_request")
        except FileNotFoundError:
            return _json_error("Recording chunk not found", status=404, code="not_found")

    async def handle_recordings_purge(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        try:
            body = await _parse_json_body(request)
            device_id = body.get("device_id") or None
            deleted = svc.vault.purge(device_id=device_id)
            svc._emit_state()
            return web.json_response({"ok": True, "deleted": deleted})
        except ValueError as exc:
            return _json_error(str(exc), status=400, code="bad_request")

    async def handle_history_query(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        device_id = request.match_info["device_id"]
        try:
            body = await _parse_json_body(request)
            date_str = body.get("date") or None
            tz = str(body.get("timezone_offset") or "+05:30")
            report = await svc.query_history(
                device_id, date_str=date_str, timezone_offset=tz
            )
            return web.json_response({"ok": True, "history": report})
        except LookupError as exc:
            return _json_error(str(exc), status=404, code="camera_not_found")
        except ValueError as exc:
            return _json_error(str(exc), status=400, code="bad_request")
        except RuntimeError as exc:
            return _json_error(str(exc), status=409, code="not_authenticated")
        except EzykamError as exc:
            return _json_error(str(exc), status=502, code=type(exc).__name__)

    async def handle_preroll_flush(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        device_id = request.match_info["device_id"]
        try:
            body = await _parse_json_body(request)
            trig = str(body.get("trigger") or "manual_preroll")
            win = body.get("window_seconds")
            clip = await svc.flush_preroll_clip(
                device_id,
                trigger=trig,
                window_seconds=float(win) if win is not None else None,
            )
            return web.json_response({"ok": True, "clip": clip})
        except ValueError as exc:
            return _json_error(str(exc), status=400, code="bad_request")
        except RuntimeError as exc:
            return _json_error(str(exc), status=409, code="preroll_unavailable")

    async def handle_vision_config(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        device_id = request.match_info["device_id"]
        try:
            body = await _parse_json_body(request)
            cfg = svc.update_vision_config(device_id, body)
            return web.json_response({"ok": True, "vision_config": cfg})
        except LookupError as exc:
            return _json_error(str(exc), status=404, code="camera_not_found")
        except (ValueError, TypeError) as exc:
            return _json_error(str(exc), status=400, code="bad_request")

    async def handle_vision_snapshot_jpg(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        device_id = request.match_info["device_id"]
        jpeg = svc.get_annotated_vision_jpeg(device_id)
        if jpeg is None:
            return web.Response(status=404, text="No frame available")
        return web.Response(
            body=jpeg,
            content_type="image/jpeg",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    async def handle_digest_list(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        return web.json_response(
            {
                "ok": True,
                "schedule": dict(svc._digest_schedule),
                "digests": svc.digest_engine.list_digests(limit=20),
            }
        )

    async def handle_digest_generate(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        try:
            body = await _parse_json_body(request)
            kind = str(body.get("kind") or "ad_hoc")
            sample_idle = bool(body.get("sample_idle", False))
            max_idle = int(body.get("max_idle_probes", 3))
            digest = await svc.generate_digest(
                kind=kind, sample_idle=sample_idle, max_idle_probes=max_idle
            )
            return web.json_response({"ok": True, "digest": digest})
        except (ValueError, TypeError) as exc:
            return _json_error(str(exc), status=400, code="bad_request")
        except RuntimeError as exc:
            return _json_error(str(exc), status=409, code="not_authenticated")

    async def handle_digest_schedule(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        try:
            body = await _parse_json_body(request)
            sched = svc.update_digest_schedule(body)
            return web.json_response({"ok": True, "schedule": sched})
        except (ValueError, TypeError) as exc:
            return _json_error(str(exc), status=400, code="bad_request")

    async def handle_digest_asset(request: web.Request) -> web.StreamResponse:
        svc = request.app[SERVICE_KEY]
        date_str = request.match_info["date"]
        filename = request.match_info["filename"]
        try:
            path = svc.digest_engine.resolve_asset(date_str, filename)
        except ValueError as exc:
            return _json_error(str(exc), status=400, code="bad_request")
        except FileNotFoundError:
            return _json_error("Digest asset not found", status=404, code="not_found")
        return web.FileResponse(path, headers={"Cache-Control": "no-store"})

    async def handle_boost_hd(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        device_id = request.match_info["device_id"]
        try:
            body = await _parse_json_body(request)
            dur = float(body.get("duration_s", 30.0))
            reason = str(body.get("reason") or "manual")
            reneg = bool(body.get("renegotiate", True))
            tel = await svc.trigger_hd_boost(
                device_id, duration_s=dur, reason=reason, renegotiate=reneg
            )
            return web.json_response({"ok": True, "telemetry": tel})
        except LookupError as exc:
            return _json_error(str(exc), status=404, code="stream_not_active")
        except (ValueError, TypeError) as exc:
            return _json_error(str(exc), status=400, code="bad_request")
        except RuntimeError as exc:
            return _json_error(str(exc), status=409, code="boost_failed")

    async def handle_shards_list(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        return web.json_response({"ok": True, "shards": svc.list_shards_summary()})

    async def handle_shard_create(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        try:
            body = await _parse_json_body(request)
            shard_id = str(body.get("shard_id") or "")
            label = body.get("label") or None
            region = str(body.get("region") or "EU")
            if body.get("start_qr"):
                sh = await svc.shard_manager.start_qr_login(shard_id, label=label, region=region)
                return web.json_response({"ok": True, "shard": sh})
            shard = svc.shard_manager.ensure_shard(shard_id, label=label, region=region)
            return web.json_response({"ok": True, "shard": shard.auth_summary()})
        except (ValueError, TypeError) as exc:
            return _json_error(str(exc), status=400, code="bad_request")
        except EzykamError as exc:
            return _json_error(str(exc), status=502, code=type(exc).__name__)

    async def handle_shard_qr_start(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        shard_id = request.match_info["shard_id"]
        try:
            body = await _parse_json_body(request)
            sh = await svc.shard_manager.start_qr_login(
                shard_id,
                label=body.get("label") or None,
                region=str(body.get("region") or "EU"),
            )
            return web.json_response({"ok": True, "shard": sh})
        except ValueError as exc:
            return _json_error(str(exc), status=400, code="bad_request")
        except EzykamError as exc:
            return _json_error(str(exc), status=502, code=type(exc).__name__)

    async def handle_shard_qr_png(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        shard_id = request.match_info["shard_id"]
        shard = svc.shard_manager.shards.get(shard_id)
        if shard is None or shard.challenge is None or not shard.challenge.image_png:
            return web.Response(status=404, text="No active QR challenge for shard")
        return web.Response(
            body=shard.challenge.image_png,
            content_type="image/png",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    async def handle_shard_restore(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        shard_id = request.match_info["shard_id"]
        try:
            ok_res = await svc.shard_manager.restore_shard(shard_id, auto_discover=True)
            if not ok_res:
                return _json_error("No valid saved session for shard", status=404, code="no_session")
            return web.json_response({"ok": True, "shards": svc.list_shards_summary()})
        except ValueError as exc:
            return _json_error(str(exc), status=400, code="bad_request")

    async def handle_shard_delete(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        shard_id = request.match_info["shard_id"]
        try:
            deleted = await svc.remove_shard_safe(shard_id)
            if not deleted:
                return _json_error("Shard not found", status=404, code="not_found")
            return web.json_response({"ok": True, "shards": svc.list_shards_summary()})
        except ValueError as exc:
            return _json_error(str(exc), status=400, code="bad_request")

    async def handle_shards_check_expiry(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        sent = await svc.check_session_expiry_alerts()
        return web.json_response(
            {"ok": True, "alerts_sent": sent, "shards": svc.list_shards_summary()}
        )

    async def handle_notifications_status(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        return web.json_response({"ok": True, "notifications": svc.notifier.status()})

    async def handle_notifications_config(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        try:
            body = await _parse_json_body(request)
            cfg = svc.notifier.update_config(body)
            svc._emit_state()
            return web.json_response({"ok": True, "config": cfg})
        except (ValueError, TypeError) as exc:
            return _json_error(str(exc), status=400, code="bad_request")

    async def handle_notifications_test(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        try:
            res = await svc.notifier.send_alert(
                category="test",
                dedup_key="manual_test",
                title="Probe Studio Fleet Webhook Test",
                message="Nirula's multi-outlet alert pipeline connected cleanly.",
                severity="info",
                details={"shards": len(svc.list_shards_summary())},
                bypass_cooldown=True,
            )
            svc._emit_state()
            return web.json_response({"ok": True, "delivery": res})
        except RuntimeError as exc:
            return _json_error(str(exc), status=409, code="webhook_not_configured")

    async def handle_pos_summary(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        return web.json_response({"ok": True, "pos": svc.pos_engine.summary()})

    async def handle_pos_ingest(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        try:
            body = await _parse_json_body(request)
            items = body.get("orders") if isinstance(body.get("orders"), list) else [body]
            cam_lookup = {c.device_id: (c.name or c.device_id) for c in svc.all_cameras()}
            ingested = svc.pos_engine.ingest_pos_orders(
                items, camera_lookup=cam_lookup, history_cache=svc.history_cache
            )
            svc._log_event("info", "pos", f"Ingested {len(ingested)} POS bill(s)")
            svc._emit_state()
            return web.json_response({"ok": True, "ingested": ingested, "pos": svc.pos_engine.summary()})
        except (ValueError, TypeError) as exc:
            return _json_error(str(exc), status=400, code="bad_request")

    async def handle_pos_interaction(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        try:
            body = await _parse_json_body(request)
            dev_id = str(body.get("device_id") or "")
            if not dev_id:
                raise ValueError("device_id is required")
            cam_lookup = {c.device_id: (c.name or c.device_id) for c in svc.all_cameras()}
            cam_name = cam_lookup.get(dev_id) or str(body.get("camera_name") or dev_id)
            inter = svc.pos_engine.record_counter_interaction(
                device_id=dev_id,
                camera_name=cam_name,
                people_count=int(body.get("people_count", 2)),
                counter_staff_count=int(body.get("counter_staff_count", 1)),
                lights_on=bool(body.get("lights_on", True)),
                detected_ts=float(body["detected_ts"]) if "detected_ts" in body else None,
                force=True,
                history_cache=svc.history_cache,
            )
            svc._emit_state()
            return web.json_response({"ok": True, "interaction": inter, "pos": svc.pos_engine.summary()})
        except (ValueError, TypeError) as exc:
            return _json_error(str(exc), status=400, code="bad_request")

    async def handle_pos_reconcile(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        try:
            body = await _parse_json_body(request)
            now_ep = float(body["now_epoch"]) if "now_epoch" in body else None
            flagged = svc.pos_engine.reconcile_expired(now_epoch=now_ep)
            for exc_item in flagged:
                await svc.notifier.send_alert(
                    category="pos_exception",
                    dedup_key=f"pos:{exc_item['device_id']}:{exc_item['interaction_id']}",
                    title=f"Unbilled Handoff Exception · {exc_item['camera_name']}",
                    message=exc_item["reason"],
                    severity="warn",
                    details=exc_item,
                )
            svc._emit_state()
            return web.json_response({"ok": True, "newly_flagged": flagged, "pos": svc.pos_engine.summary()})
        except (ValueError, TypeError) as exc:
            return _json_error(str(exc), status=400, code="bad_request")

    async def handle_pos_settings(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        try:
            body = await _parse_json_body(request)
            updated = svc.pos_engine.update_settings(
                window_before_s=body.get("window_before_s"),
                window_after_s=body.get("window_after_s"),
                clock_offsets_s=body.get("clock_offsets_s"),
            )
            svc._emit_state()
            return web.json_response({"ok": True, "settings": updated})
        except (ValueError, TypeError) as exc:
            return _json_error(str(exc), status=400, code="bad_request")

    async def handle_pos_clear(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        svc.pos_engine.clear_events()
        svc._emit_state()
        return web.json_response({"ok": True, "pos": svc.pos_engine.summary()})

    async def handle_pos_csv(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        csv_text = svc.pos_engine.export_csv()
        return web.Response(
            text=csv_text,
            content_type="text/csv",
            headers={
                "Content-Disposition": 'attachment; filename="nirulas-pos-audit.csv"',
                "Cache-Control": "no-store",
            },
        )

    async def handle_metrics_json(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        return web.json_response({"ok": True, "metrics": svc.get_metrics()})

    async def handle_metrics_prometheus(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        body = svc.get_prometheus_metrics()
        return web.Response(
            text=body,
            headers={
                "Content-Type": "text/plain; version=0.0.4; charset=utf-8",
                "Cache-Control": "no-store",
            },
        )

    async def handle_vault_verify(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        dev = request.query.get("device_id") or None
        try:
            audit = svc.verify_vault_chain(device_id=dev)
            svc._emit_state()
            return web.json_response({"ok": True, "audit": audit})
        except ValueError as exc:
            return _json_error(str(exc), status=400, code="bad_request")

    async def handle_edge_status(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        return web.json_response({"ok": True, "edge": svc.edge_status()})

    async def handle_edge_config(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        try:
            body = await _parse_json_body(request)
            cfg = svc.update_edge_config(body)
            return web.json_response({"ok": True, "config": cfg, "edge": svc.edge_status()})
        except (ValueError, TypeError) as exc:
            return _json_error(str(exc), status=400, code="bad_request")

    async def handle_edge_flush(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        res = await svc.flush_edge_outbox()
        return web.json_response({"ok": True, "sync": res, "edge": svc.edge_status()})

    async def handle_edge_enqueue_test(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        try:
            body = await _parse_json_body(request)
            dev_id = str(body.get("device_id") or "edge_node")
            kind = str(body.get("kind") or "edge_test_alert")
            msg = str(body.get("message") or "Store-Edge offline resilience probe")
            res = await svc.enqueue_edge_event(
                kind=kind,
                device_id=dev_id,
                payload={"message": msg, "simulate_offline": svc.edge_agent.config.simulate_internet_down},
            )
            return web.json_response({"ok": True, **res})
        except (ValueError, TypeError) as exc:
            return _json_error(str(exc), status=400, code="bad_request")

    async def handle_edge_clear(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        svc.edge_agent.clear_hq_and_outbox()
        svc._emit_state()
        return web.json_response({"ok": True, "edge": svc.edge_status()})

    async def handle_hq_ingest(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        try:
            body = await _parse_json_body(request)
            rec = svc.edge_agent.receive_hq_event(body)
            svc._emit_state()
            return web.json_response({"ok": True, "received": rec})
        except (ValueError, TypeError) as exc:
            return _json_error(str(exc), status=400, code="bad_request")

    async def handle_hq_inbox(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        st = svc.edge_status()
        return web.json_response({"ok": True, "hq_inbox": st["hq_inbox"]})

    async def handle_bakeoff(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        return web.json_response({"ok": True, "bakeoff": svc.get_bakeoff_report()})

    async def handle_health_monitor_status(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        return web.json_response({"ok": True, "health_monitor": svc.get_health_monitor_status()})

    async def handle_health_monitor_config(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        try:
            body = await _parse_json_body(request)
            status = svc.update_health_monitor_config(body)
            return web.json_response({"ok": True, "health_monitor": status})
        except (ValueError, TypeError) as exc:
            return _json_error(str(exc), status=400, code="bad_request")

    async def handle_health_monitor_run_now(request: web.Request) -> web.Response:
        svc = request.app[SERVICE_KEY]
        summary = await svc.run_health_check_now()
        return web.json_response({"ok": True, "result": summary})

    async def on_startup(app: web.Application) -> None:
        svc = app[SERVICE_KEY]
        if svc.health_monitor.config.enabled:
            svc.start_health_monitor()

    async def on_cleanup(app: web.Application) -> None:
        await app[SERVICE_KEY].shutdown()

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_get("/", handle_index)
    app.router.add_static("/static", STATIC_DIR)
    app.router.add_get("/api/state", handle_state)
    app.router.add_get("/api/events", handle_events)
    app.router.add_post("/api/auth/qr", handle_start_qr)
    app.router.add_post("/api/auth/restore", handle_restore)
    app.router.add_post("/api/auth/logout", handle_logout)
    app.router.add_get("/api/auth/qr.png", handle_qr_png)
    app.router.add_post("/api/discovery", handle_discovery)
    app.router.add_post("/api/rtc/probe-all", handle_probe_all_rtc)
    app.router.add_post("/api/cameras/{device_id}/probe", handle_probe_camera)
    app.router.add_post("/api/cameras/{device_id}/stream/start", handle_stream_start)
    app.router.add_post("/api/cameras/{device_id}/stream/stop", handle_stream_stop)
    app.router.add_post("/api/cameras/{device_id}/fps", handle_set_fps)
    app.router.add_post("/api/cameras/{device_id}/clarity", handle_set_clarity)
    app.router.add_post("/api/cameras/{device_id}/boost-hd", handle_boost_hd)
    app.router.add_post("/api/cameras/{device_id}/speaker", handle_set_speaker)
    app.router.add_post("/api/cameras/{device_id}/ptz/move", handle_ptz_move)
    app.router.add_post("/api/cameras/{device_id}/ptz/stop", handle_ptz_stop)
    app.router.add_post("/api/cameras/{device_id}/history", handle_history_query)
    app.router.add_post("/api/cameras/{device_id}/record/start", handle_record_start)
    app.router.add_post("/api/cameras/{device_id}/record/pause", handle_record_pause)
    app.router.add_post("/api/cameras/{device_id}/record/rotate", handle_record_rotate)
    app.router.add_post("/api/cameras/{device_id}/record/stop", handle_record_stop)
    app.router.add_post("/api/cameras/{device_id}/preroll/flush", handle_preroll_flush)
    app.router.add_post("/api/cameras/{device_id}/vision/config", handle_vision_config)
    app.router.add_get("/api/cameras/{device_id}/vision/snapshot.jpg", handle_vision_snapshot_jpg)
    app.router.add_post("/api/recorder/policy", handle_recorder_policy)
    app.router.add_get("/api/recordings", handle_recordings_list)
    app.router.add_get("/api/recordings/{device_id}/{date}/{filename}", handle_recording_file)
    app.router.add_delete("/api/recordings/{device_id}/{date}/{filename}", handle_recording_delete)
    app.router.add_post("/api/recordings/purge", handle_recordings_purge)
    app.router.add_get("/api/digest", handle_digest_list)
    app.router.add_post("/api/digest/generate", handle_digest_generate)
    app.router.add_post("/api/digest/schedule", handle_digest_schedule)
    app.router.add_get("/api/digest/{date}/{filename}", handle_digest_asset)
    app.router.add_get("/api/shards", handle_shards_list)
    app.router.add_post("/api/shards", handle_shard_create)
    app.router.add_post("/api/shards/check-expiry", handle_shards_check_expiry)
    app.router.add_post("/api/shards/{shard_id}/qr", handle_shard_qr_start)
    app.router.add_get("/api/shards/{shard_id}/qr.png", handle_shard_qr_png)
    app.router.add_post("/api/shards/{shard_id}/restore", handle_shard_restore)
    app.router.add_delete("/api/shards/{shard_id}", handle_shard_delete)
    app.router.add_get("/api/notifications", handle_notifications_status)
    app.router.add_post("/api/notifications/config", handle_notifications_config)
    app.router.add_post("/api/notifications/test", handle_notifications_test)
    app.router.add_get("/api/pos", handle_pos_summary)
    app.router.add_post("/api/pos/events", handle_pos_ingest)
    app.router.add_post("/api/pos/interactions", handle_pos_interaction)
    app.router.add_post("/api/pos/reconcile", handle_pos_reconcile)
    app.router.add_post("/api/pos/settings", handle_pos_settings)
    app.router.add_post("/api/pos/clear", handle_pos_clear)
    app.router.add_get("/api/pos/exceptions.csv", handle_pos_csv)
    app.router.add_get("/api/metrics", handle_metrics_json)
    app.router.add_get("/metrics", handle_metrics_prometheus)
    app.router.add_get("/api/vault/verify", handle_vault_verify)
    app.router.add_get("/api/edge/status", handle_edge_status)
    app.router.add_post("/api/edge/config", handle_edge_config)
    app.router.add_post("/api/edge/outbox/flush", handle_edge_flush)
    app.router.add_post("/api/edge/outbox/enqueue-test", handle_edge_enqueue_test)
    app.router.add_post("/api/edge/clear", handle_edge_clear)
    app.router.add_post("/api/hq/ingest", handle_hq_ingest)
    app.router.add_get("/api/hq/inbox", handle_hq_inbox)
    app.router.add_get("/api/bakeoff", handle_bakeoff)
    app.router.add_get("/api/health-monitor", handle_health_monitor_status)
    app.router.add_post("/api/health-monitor/config", handle_health_monitor_config)
    app.router.add_post("/api/health-monitor/run-now", handle_health_monitor_run_now)
    app.router.add_post("/api/cameras/stream-multi", handle_stream_multi)
    app.router.add_post("/api/cameras/{device_id}/snapshot", handle_snapshot_save)
    app.router.add_get("/api/cameras/{device_id}/snapshot.jpg", handle_snapshot_jpg)
    app.router.add_get("/api/cameras/{device_id}/stream.mjpg", handle_mjpeg)
    app.router.add_get("/api/report.json", handle_report)
    return app


def run_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    repo_root: Path | None = None,
) -> None:
    """Start the local Probe Studio server."""
    use_compatible_event_loop()
    root = repo_root or Path(__file__).resolve().parents[2]
    service = ProbeStudioService(
        session_path=root / ".session" / "ezykam_session.json",
        frames_dir=root / ".session" / "frames",
    )
    app = create_app(service)
    print(f"Ezykam Probe Studio running at http://{host}:{port}")
    web.run_app(app, host=host, port=port, print=None)
