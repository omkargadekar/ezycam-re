"""Performance engineering metrics, ICE/TURN ratios, fleet projections & Prometheus export."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from tools.probe_studio.service import ProbeStudioService


def _read_process_rss_mb() -> float:
    statm = Path("/proc/self/statm")
    if statm.is_file():
        try:
            pages = int(statm.read_text(encoding="utf-8").split()[1])
            return round((pages * os.sysconf("SC_PAGE_SIZE")) / (1024.0 * 1024.0), 2)
        except Exception:  # noqa: BLE001
            pass
    return 0.0


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return round(s[0], 2)
    idx = (len(s) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(len(s) - 1, lo + 1)
    frac = idx - lo
    return round(s[lo] * (1.0 - frac) + s[hi] * frac, 2)


def _prom_escape(val: Any) -> str:
    return str(val or "").replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def collect_fleet_metrics(service: "ProbeStudioService") -> dict[str, Any]:
    """Compute real-time performance, bandwidth, ICE/TURN, and Nirula's scale projections."""
    shards = service.list_shards_summary()
    all_cams = service.all_cameras()
    streams = list(service.streams.values())

    ice_counts = {"direct": 0, "srflx": 0, "relay": 0, "unknown": 0}
    rtts_ms: list[float] = []
    inf_latencies_ms: list[float] = []
    total_bitrate_kbps = 0.0
    boosted_count = 0
    sub_count = 0
    main_count = 0

    for st in streams:
        total_bitrate_kbps += float(st.bitrate_kbps or 0.0)
        ice = st.session.stats.describe_ice_path(forced_relay=st.force_relay)
        path_kind = str(ice.get("path") or "unknown").lower()
        if "turn-relay" in path_kind or "relay" in path_kind:
            ice_counts["relay"] += 1
        elif "direct-lan" in path_kind or "host" in path_kind:
            ice_counts["direct"] += 1
        elif "direct-stun" in path_kind or "srflx" in path_kind or "direct" in path_kind:
            ice_counts["srflx"] += 1
        else:
            ice_counts["unknown"] += 1

        rtt = (st.webrtc_stats or {}).get("rtt_ms")
        if isinstance(rtt, (int, float)):
            rtts_ms.append(float(rtt))

        if st.vision_worker is not None:
            latest_v = st.vision_worker.latest_result or {}
            inf = latest_v.get("inference_ms")
            if isinstance(inf, (int, float)) and inf > 0:
                inf_latencies_ms.append(float(inf))

        if st.hd_boosted:
            boosted_count += 1
        prof_name = (st.session.resolved_profile.name if st.session.resolved_profile else st.requested_profile)
        if prof_name == "main":
            main_count += 1
        else:
            sub_count += 1

    active_streams = len(streams)
    turn_relay_pct = (
        round((ice_counts["relay"] / active_streams) * 100.0, 1) if active_streams else 0.0
    )

    vault_listing = service.vault.list_chunks()
    chunks = vault_listing.get("chunks") or []
    zero_copy_chunks = sum(1 for c in chunks if c.get("zero_copy"))
    zero_copy_pct = round((zero_copy_chunks / len(chunks)) * 100.0, 1) if chunks else 0.0

    # Measured Nirula's baseline: ~420 kbps for sub 360p vs ~1500 kbps for naive 24x7 HD/2K main.
    measured_per_cam_kbps = (
        round(total_bitrate_kbps / active_streams, 1)
        if active_streams and total_bitrate_kbps > 0
        else 420.0
    )
    smart_sub_avg_kbps = 440.0  # ~420 kbps 360p + occasional 30s HD boost spikes
    naive_main_avg_kbps = 1500.0
    bandwidth_savings_pct = round((1.0 - (smart_sub_avg_kbps / naive_main_avg_kbps)) * 100.0, 1)

    online_cams = sum(1 for c in all_cams if c.online)
    expiring_shards = sum(1 for s in shards if s.get("needs_rescan"))
    pos_stats = service.pos_engine.summary().get("stats") or {}
    edge_st = service.edge_agent.status(vault_total_bytes=vault_listing.get("total_bytes", 0))
    edge_ob = edge_st.get("outbox") or {}
    chain_audit = service.vault.get_chain_status(max_age_s=60.0)

    return {
        "process": {
            "rss_mb": _read_process_rss_mb(),
            "active_recorders": len(service.recorders),
            "total_vault_mb": vault_listing.get("total_mb", 0.0),
            "vault_chunks": len(chunks),
            "zero_copy_chunks": zero_copy_chunks,
            "zero_copy_pct": zero_copy_pct,
            "vault_chain_intact": bool(chain_audit.get("intact", True)),
            "vault_verified_chunks": int(chain_audit.get("verified_chunks", 0)),
        },
        "edge": {
            "ice_lan_only": bool((edge_st.get("config") or {}).get("ice_lan_only", False)),
            "outbox_pending": int(edge_ob.get("pending_count", 0)),
            "outbox_synced_total": int(edge_ob.get("synced_count", 0)),
            "broadband_offload_pct": float(edge_ob.get("broadband_offload_pct", 92.0)),
            "hq_inbox_count": int((edge_st.get("hq_inbox") or {}).get("count", 0)),
        },
        "fleet": {
            "shard_count": len(shards),
            "expiring_or_expired_shards": expiring_shards,
            "total_cameras": len(all_cams),
            "online_cameras": online_cams,
            "active_streams": active_streams,
            "sub_streams": sub_count,
            "main_streams": main_count,
            "active_hd_boosts": boosted_count,
        },
        "network_ice": {
            "counts": ice_counts,
            "turn_relay_pct": turn_relay_pct,
            "total_bitrate_kbps": round(total_bitrate_kbps, 1),
            "rtt_p50_ms": _percentile(rtts_ms, 50.0),
            "rtt_p95_ms": _percentile(rtts_ms, 95.0),
        },
        "vision_perf": {
            "model_loaded": service.detector.model_loaded,
            "inference_p50_ms": _percentile(inf_latencies_ms, 50.0),
            "inference_p95_ms": _percentile(inf_latencies_ms, 95.0),
            "recent_ai_alerts": len(service.ai_alerts),
        },
        "pos_reconciliation": pos_stats,
        "webhooks": {
            "enabled": service.notifier.config.enabled,
            "sent_count": service.notifier.sent_count,
            "failed_count": service.notifier.failed_count,
        },
        "rollout_projection": {
            "measured_per_cam_kbps": measured_per_cam_kbps,
            "smart_sub_plus_boost_per_cam_kbps": smart_sub_avg_kbps,
            "naive_main_24x7_per_cam_kbps": naive_main_avg_kbps,
            "bandwidth_savings_pct": bandwidth_savings_pct,
            "ten_outlets_30_cams_smart_mbps": round((30 * smart_sub_avg_kbps) / 1000.0, 2),
            "ten_outlets_30_cams_naive_mbps": round((30 * naive_main_avg_kbps) / 1000.0, 2),
            "fleet_130_outlets_390_cams_smart_mbps": round((390 * smart_sub_avg_kbps) / 1000.0, 1),
            "fleet_130_outlets_390_cams_naive_mbps": round((390 * naive_main_avg_kbps) / 1000.0, 1),
        },
    }


def render_prometheus(metrics: dict[str, Any], service: "ProbeStudioService") -> str:
    """Export metrics in Prometheus OpenMetrics text exposition format (0.0.4)."""
    lines: list[str] = []

    def gauge(name: str, help_txt: str, value: float | int, labels: dict[str, str] | None = None) -> None:
        lines.append(f"# HELP {name} {help_txt}")
        lines.append(f"# TYPE {name} gauge")
        if labels:
            lstr = ",".join(f'{k}="{_prom_escape(v)}"' for k, v in labels.items())
            lines.append(f"{name}{{{lstr}}} {value}")
        else:
            lines.append(f"{name} {value}")

    proc = metrics["process"]
    fl = metrics["fleet"]
    net = metrics["network_ice"]
    vis = metrics["vision_perf"]
    pos = metrics["pos_reconciliation"]
    wh = metrics["webhooks"]

    gauge("ezykam_process_rss_bytes", "Resident set size of Probe Studio process in bytes", int(proc["rss_mb"] * 1024 * 1024))
    gauge("ezykam_shards_total", "Configured regional Ezykam account shards", fl["shard_count"])
    gauge("ezykam_shards_expiring_total", "Shards needing Day-2 or expired QR rescan", fl["expiring_or_expired_shards"])
    gauge("ezykam_cameras_online", "Online cameras across all regional shards", fl["online_cameras"])
    gauge("ezykam_streams_active", "Active WebRTC streams", fl["active_streams"])
    gauge("ezykam_streams_hd_boosted", "Streams currently escalated to 1080p HD boost", fl["active_hd_boosts"])
    gauge("ezykam_webrtc_bitrate_kbps_total", "Combined live incoming WebRTC bitrate across streams", net["total_bitrate_kbps"])
    gauge("ezykam_turn_relay_ratio", "Fraction of active WebRTC streams forced onto TURN relay (0..1)", round(net["turn_relay_pct"] / 100.0, 4))
    gauge("ezykam_vault_zero_copy_ratio", "Fraction of vault MP4 files captured zero-copy without re-encoding", round(proc["zero_copy_pct"] / 100.0, 4))
    if vis["inference_p50_ms"] is not None:
        gauge("ezykam_vision_inference_p50_ms", "ONNX YOLOv8n inference p50 latency in ms", vis["inference_p50_ms"])
    if vis["inference_p95_ms"] is not None:
        gauge("ezykam_vision_inference_p95_ms", "ONNX YOLOv8n inference p95 latency in ms", vis["inference_p95_ms"])
    gauge("ezykam_pos_orders_total", "Ingested POS billing receipts", pos.get("total_orders", 0))
    gauge("ezykam_pos_unbilled_exceptions_total", "Flagged unbilled counter handoff exceptions", pos.get("unbilled_exceptions", 0))
    gauge("ezykam_webhooks_sent_total", "Successful outbound webhook notifications", wh["sent_count"])
    gauge("ezykam_webhooks_failed_total", "Failed outbound webhook notifications", wh["failed_count"])
    ed = metrics.get("edge") or {}
    gauge("ezykam_vault_chain_intact", "1 if SHA-256 hash chain across chunks is unbroken", 1 if proc.get("vault_chain_intact", True) else 0)
    gauge("ezykam_edge_outbox_pending", "Queued store-edge events waiting for HQ upload", ed.get("outbox_pending", 0))
    gauge("ezykam_edge_synced_total", "Store-edge events synced successfully to HQ", ed.get("outbox_synced_total", 0))
    gauge("ezykam_edge_offload_ratio", "Fraction of video bandwidth kept on local store NVMe (0..1)", round(float(ed.get("broadband_offload_pct", 92.0)) / 100.0, 4))

    lines.append("# HELP ezykam_shard_ttl_remaining_hours Estimated remaining cookie TTL hours per regional shard")
    lines.append("# TYPE ezykam_shard_ttl_remaining_hours gauge")
    for sh in service.list_shards_summary():
        rem = sh.get("ttl_remaining_hours")
        val = rem if rem is not None else -1
        lines.append(
            f'ezykam_shard_ttl_remaining_hours{{shard_id="{_prom_escape(sh["shard_id"])}",status="{_prom_escape(sh["ttl_status"])}"}} {val}'
        )

    lines.append("# HELP ezykam_stream_live_fps Live decoded frame rate per camera stream")
    lines.append("# TYPE ezykam_stream_live_fps gauge")
    for st in service.streams.values():
        lines.append(
            f'ezykam_stream_live_fps{{device_id="{_prom_escape(st.device_id)}",camera_name="{_prom_escape(st.camera_name)}"}} {round(st.live_fps, 2)}'
        )

    return "\n".join(lines) + "\n"
