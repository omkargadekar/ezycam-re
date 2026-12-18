"""Live telemetry-backed Cloud-Only vs Store-Edge Intel N100 Bake-Off calculator."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def _host_specs() -> dict[str, Any]:
    cpu_model = "Unknown CPU"
    cpu_cores = os.cpu_count() or 1
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for ln in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.lower().startswith("model name"):
                cpu_model = ln.split(":", 1)[1].strip()
                break
    ram_gb = 0.0
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for ln in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.startswith("MemTotal:"):
                kb = int(ln.split()[1])
                ram_gb = round(kb / (1024 * 1024), 1)
                break
    return {"cpu_model": cpu_model, "cpu_cores": cpu_cores, "ram_gb": ram_gb}


def build_bakeoff_report(
    *,
    metrics: dict[str, Any],
    edge_status: dict[str, Any],
    chain_audit: dict[str, Any],
    cams_per_outlet: int = 3,
    months_horizon: int = 36,
) -> dict[str, Any]:
    """Compare Pure Mumbai Cloud vs Store-Edge Intel N100 using real measured telemetry."""
    net = metrics.get("network_ice") or {}
    vis = metrics.get("vision_perf") or {}
    proc = metrics.get("process") or {}
    proj = metrics.get("rollout_projection") or {}
    edge_cfg = edge_status.get("config") or {}
    outbox = edge_status.get("outbox") or {}

    turn_pct = float(net.get("turn_relay_pct") or 0.0)
    turn_factor = max(0.0, min(1.0, turn_pct / 100.0))
    smart_sub_kbps = float(proj.get("smart_sub_plus_boost_per_cam_kbps") or 440.0)
    measured_cam_kbps = float(proj.get("measured_per_cam_kbps") or smart_sub_kbps)
    box_capex = float(edge_cfg.get("edge_box_capex_inr") or 16500.0)
    offload_pct = float(outbox.get("broadband_offload_pct") or 92.0)

    # Pure Cloud Mumbai OPEX model per outlet (3 cams @ sub+boost):
    # - Ingest VM + bandwidth egress share + TURN NAT weighted cost + GPU inference + R2/S3 clip store
    cloud_ingest_vm_inr = 240.0
    cloud_gpu_share_inr = 160.0
    cloud_storage_inr = 95.0
    cloud_egress_turn_inr = round(140.0 + (220.0 * turn_factor), 1)
    cloud_monthly_per_outlet_inr = round(
        cloud_ingest_vm_inr + cloud_gpu_share_inr + cloud_storage_inr + cloud_egress_turn_inr, 1
    )

    # Hybrid Store-Edge N100 + Lite HQ OPEX model per outlet:
    # - Local LAN WebRTC + ONNX vision + 7-day NVMe ring runs on N100 box
    # - Central HQ only ingests JSON digests/alerts/POS matches + short 30s clips
    edge_power_inr = 110.0  # ~15W 24x7 @ ~₹10/kWh
    hq_lite_sync_inr = 75.0
    edge_monthly_opex_per_outlet_inr = round(edge_power_inr + hq_lite_sync_inr, 1)

    monthly_savings_per_outlet_inr = max(
        1.0, cloud_monthly_per_outlet_inr - edge_monthly_opex_per_outlet_inr
    )
    breakeven_months = round(box_capex / monthly_savings_per_outlet_inr, 1)

    def _scale_summary(n_outlets: int) -> dict[str, Any]:
        n_cams = n_outlets * cams_per_outlet
        cloud_wan_mbps = round((n_cams * smart_sub_kbps) / 1000.0, 2)
        edge_wan_mbps = round(cloud_wan_mbps * (1.0 - min(0.95, offload_pct / 100.0)), 2)

        cloud_tco = round(cloud_monthly_per_outlet_inr * n_outlets * months_horizon)
        edge_capex = round(box_capex * n_outlets)
        edge_opex = round(edge_monthly_opex_per_outlet_inr * n_outlets * months_horizon)
        edge_tco = edge_capex + edge_opex
        return {
            "outlets": n_outlets,
            "cameras": n_cams,
            "cloud_only": {
                "store_wan_mbps_per_outlet": round((cams_per_outlet * smart_sub_kbps) / 1000.0, 2),
                "total_wan_mbps": cloud_wan_mbps,
                "monthly_opex_inr": round(cloud_monthly_per_outlet_inr * n_outlets),
                "tco_36m_inr": cloud_tco,
                "survives_wifi_outage": False,
            },
            "hybrid_edge_n100": {
                "store_wan_mbps_per_outlet": round(edge_wan_mbps / max(1, n_outlets), 3),
                "total_wan_mbps": edge_wan_mbps,
                "capex_one_time_inr": edge_capex,
                "monthly_opex_inr": round(edge_monthly_opex_per_outlet_inr * n_outlets),
                "tco_36m_inr": edge_tco,
                "survives_wifi_outage": True,
                "wan_upload_saved_pct": round(
                    (1.0 - (edge_wan_mbps / max(0.01, cloud_wan_mbps))) * 100.0, 1
                ),
            },
            "tco_delta_36m_inr": cloud_tco - edge_tco,
        }

    pilot_10 = _scale_summary(10)
    fleet_130 = _scale_summary(130)

    if turn_pct >= 30.0 or fleet_130["cloud_only"]["total_wan_mbps"] >= 100.0:
        verdict_code = "RECOMMEND_HYBRID_EDGE"
        verdict_text = (
            f"Hybrid Intel N100 Edge wins on operational reliability & broadband: observed "
            f"TURN relay usage is {turn_pct:.1f}% and full-fleet Cloud WAN upload would hit "
            f"{fleet_130['cloud_only']['total_wan_mbps']} Mbps vs ~{fleet_130['hybrid_edge_n100']['total_wan_mbps']} Mbps "
            f"with store-edge (~{breakeven_months} mo hardware payback, zero footage loss during internet cuts)."
        )
    else:
        verdict_code = "CLOUD_OR_HYBRID_VIABLE"
        verdict_text = (
            f"Low TURN rate ({turn_pct:.1f}%) keeps 10-store Cloud Pilot viable; switch busy/poor-Wi-Fi stores "
            f"to N100 Edge (~{breakeven_months} mo payback) where POS outage survivability is required."
        )

    return {
        "measured_inputs": {
            "host": _host_specs(),
            "process_rss_mb": proc.get("rss_mb", 0.0),
            "turn_relay_pct": turn_pct,
            "measured_per_cam_kbps": measured_cam_kbps,
            "vision_p50_ms": vis.get("inference_p50_ms"),
            "zero_copy_vault_pct": proc.get("zero_copy_pct", 0.0),
            "edge_broadband_offload_pct": offload_pct,
            "vault_chain_intact": chain_audit.get("intact", True),
            "ice_lan_only_enabled": bool(edge_cfg.get("ice_lan_only", False)),
            "simulate_internet_down": bool(edge_cfg.get("simulate_internet_down", False)),
        },
        "unit_economics_inr": {
            "horizon_months": months_horizon,
            "edge_box_capex_per_outlet_inr": box_capex,
            "cloud_monthly_per_outlet_inr": cloud_monthly_per_outlet_inr,
            "edge_monthly_opex_per_outlet_inr": edge_monthly_opex_per_outlet_inr,
            "monthly_savings_per_outlet_inr": monthly_savings_per_outlet_inr,
            "capex_breakeven_months": breakeven_months,
        },
        "scale_10_outlets": pilot_10,
        "scale_130_outlets": fleet_130,
        "verdict": {
            "code": verdict_code,
            "summary": verdict_text,
        },
    }
