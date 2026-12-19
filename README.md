# Ezykam RE — Zero-Copy WebRTC Recorder, Probe Studio & Cloud Bridge

![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![Tests](https://img.shields.io/badge/tests-154%20passing-brightgreen)
![License](https://img.shields.io/badge/license-MIT-informational)

> **Upstream Attribution:** This repository is forked from and built on top of **[JerryInd/Ezykam-HA-integration](https://github.com/JerryInd/EzyKam-HA-integration)** (MIT License).
> `@JerryInd` reverse-engineered the CP Plus Ezykam+ cloud protocol and authored the foundational cloud-only Home Assistant integration (`custom_components/ezykam/`). We took that upstream codebase as our starting point and added the zero-copy WebRTC recording pipeline, resilience/watchdog fixes, Probe Studio telemetry suite, and automated chaos/scale test suite detailed below.

*Not affiliated with CP Plus. All cloud endpoints remain undocumented and subject to upstream portal changes.*

---

## What We Built on Top of Upstream

### 1. Zero-Copy Media Pipeline & Selective Decode (`custom_components/ezykam/core/webrtc.py`)
* **Zero-copy H.264 RTP receiver tap (`_hook_h264_receiver`, `on_h264_au`)**: Forwards encoded H.264 Annex-B Access Units directly from `aiortc` to the chunk recorder while bypassing the video decoder queue whenever `decode_video_frames=False` (preserving `None` shutdown sentinels).
* **Bounded HEVC fMP4 assembler & sparse decode gating (`Fmp4SegmentAssembler`, `set_decode_policy`)**: Caps inflight pending DataChannel fMP4 fragments (`max_pending`) so lost/incomplete GOP fragments are evicted cleanly without unbounded memory growth, and adds `hevc_decode_interval_s` for sparse frame decoding during zero-copy capture.
* **ICE mode control & capability parsing (`SkillCapabilities`, `parse_capabilities`, `build_ice_servers(..., allow_turn=...)`)**: Supports direct/STUN (`Zero-TURN`) alongside TURN relay testing.

### 2. Extended Ezykam Protocol & Control APIs (`custom_components/ezykam/core/client.py`, `mqtt.py`)
* **Cloud & microSD playback APIs**: Added `jarvis_config`, `jarvis_config_v4`, `jarvis_sd_list`, `jarvis_sd_allocate`, `jarvis_sd_play`, `jarvis_sd_status`, `jarvis_sd_close`, `cloud_date_list`, `cloud_video_list`, `cloud_url`, `cloud_range_url`, `cloud_download_urls`, `cloud_events`, `message_list`, and `share_list`.
* **PTZ & low-power camera helpers**: Added `ptz_control`, `ptz_stop`, `low_power_wakeup_topic`, `low_power_status_topic`, and `low_power_wakeup_payload`.

### 3. Crash-Safe Chunked MP4 Vault (`tools/probe_studio/recorder.py`)
* **IDR-aligned zero-copy fragmented MP4 (`RecorderSession`, `RecorderPolicy`, `extract_h264_nal_types`)**: Waits for valid IDR/SPS/PPS keyframes (for H.264 passthrough) or init segments (for HEVC fMP4 passthrough) before opening or rotating `.part.mp4` chunks (`frag_keyframe+empty_moov`, defaulting to rolling `900s` / 15-minute chunks).
* **Incremental SHA-256 & async chunk sealing (`HashingBinaryWriter`, `ChunkVault.submit_seal`)**: Hashes bytes incrementally during buffered writes (`64 KiB` buffer) and offloads `fsync`, atomic rename, and metadata sidecar persistence to a background `ThreadPoolExecutor` (`ezykam-seal`) so chunk rotation does not stall incoming packets.
* **Tamper-evident hash chain & fast status checks (`ChunkVault.verify_chain`, `get_chain_status`)**: Links per-device chunks from `GENESIS` (`prev_sha256 -> sha256 -> chain_hash`), caches audit summaries, and defers full-disk re-hashing above `128 MB` unless `/api/vault/verify` is triggered explicitly.
* **Crash cleanup & vault protections**: Automatically removes orphaned `*.part.mp4` and `*.json.tmp` staging leftovers on `ChunkVault` startup (`_cleanup_orphaned_partials`), enforces `0o700`/`0o600` permissions, supports bounded retention (`max_total_mb`, `max_age_hours`), maintains a `30s` `SegmentRingBuffer` pre-roll buffer, and supports optional local AES-256-GCM encryption (`encrypt_at_rest`).

### 4. Connection Watchdog & Blackout Recovery (`tools/probe_studio/service.py`, `static/app.js`)
* **Fast drop detection (`_watch_stream_health`)**: Reacts immediately when the peer `connectionState` enters `failed` or `closed` (rather than waiting for the full `freeze_reconnect_s` stall window) and triggers `_reconnect_frozen_stream` on silent media stalls.
* **Recorder-preserving auto-reconnect**: Retries failed reconnects with bounded backoff (`min(5.0, 0.8 * attempt)`) up to `max_watchdog_reconnects` while keeping the active `RecorderSession` attached (`preserve_recorder=True`), automatically resetting retry counters after sustained healthy streaming (`healthy_reset_s`), and surfacing `RECONNECTING`, `[Zero-TURN]`/`[Relay]`, and `Zero-Copy` status in the Probe Studio HUD.

### 5. Probe Studio Web UI, Metrics & Edge/Fleet Modules (`tools/probe_studio/`)
* **Standalone Local Control Center (`python -m tools.probe_studio`)**: Exposes a web UI and HTTP/SSE/MJPEG API (`server.py`) at `http://127.0.0.1:8765` for QR authentication, camera discovery, RTC probing, multi-stream startup, PTZ/clarity controls, chunk recording, and redacted diagnostics without requiring Home Assistant.
* **Observability (`telemetry.py`)**: Provides `/api/metrics` (JSON) and `/metrics` (Prometheus OpenMetrics) covering process RSS memory, active streams/recorders, ICE/TURN counts, zero-copy chunk ratios, vault chain status, and per-stream FPS.
* **Modular Operations & Analytics Tooling**:
  * `shards.py` (`ShardManager`): multi-account sharding & 3-day cookie TTL tracking
  * `vision.py` (`YoloOnnxDetector`, `CameraVisionWorker`): rate-limited CPU ONNX detection worker
  * `edge.py` (`EdgeStoreAgent`): offline FIFO sync outbox & HQ receiver endpoints
  * `pos.py` (`PosCorrelationEngine`): POS billing correlation & CSV export
  * `audit.py` (`ImmutableAuditLog`), `digest.py` (`DigestEngine`), `fleet.py` (`FleetControlPlane`), `notifier.py` (`AlertNotifier`), `search.py` (`VideoSearchIndex`), and `bakeoff.py`.

---

## Verified Tests & Chaos Results

* **Automated pytest suite (`python -m pytest -q tests`)**: **154 passing** tests across upstream core integration tests (`test_auth.py`, `test_client.py`, `test_discovery.py`, `test_integration_layout.py`, `test_models.py`, `test_mqtt.py`, `test_redact.py`, `test_webrtc.py`) and added tests (`test_probe_studio.py`, `test_deep_protocol_and_recorder.py`, `test_phase1_vision_ring_digest.py`, `test_phase2_shards_pos_boost_metrics.py`, `test_phase3_edge_chain_bakeoff.py`, `test_zero_copy_h264_and_scale_fixes.py`, `test_robustness_chaos.py`).
* **240-Camera Sharded Chaos & Crash-Recovery Verification** (observed from our local sharded chaos stress run across live + synthetic RTP/fMP4 feeds):
  * **1,793,830 packets fed** alongside **15,676 injected drops** and **500 corrupt packets** through baseline, 3s blackout, 2x bitrate stress, 5% drop/corrupt, and `SIGKILL` recovery phases with **0 writer errors** in every phase.
  * **559 sealed MP4 chunks** verified with an **unbroken SHA-256 hash chain** (`0` tampered files, `0` broken links) after `SIGKILL`, and **60 orphaned `.part.mp4` partials** cleaned automatically on `ChunkVault` startup (`60 -> 0`).
  * **Live 3-second blackout recovery**: Two live cameras automatically reconnected and resumed streaming in **5.6s** and **6.1s** (`5615.3 ms` / `6148.6 ms`).

---

## Quick Start

### Standalone Probe Studio & Test Suite

```bash
git clone https://github.com/omkargadekar/ezycam-re.git
cd ezycam-re

python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

# Run all 154 automated tests
python -m pytest

# Launch local Probe Studio web console (http://127.0.0.1:8765)
python -m tools.probe_studio --host 127.0.0.1 --port 8765
```

### Home Assistant Integration (Upstream Core + Extensions)

1. Copy `custom_components/ezykam/` into `<your-ha-config>/custom_components/ezykam` (or add `https://github.com/omkargadekar/ezycam-re` as a custom repository in HACS under **Integration**).
2. Restart Home Assistant, then add **CP Plus Ezykam** under **Settings → Devices & services** and sign in by scanning the QR code with the **ezyKam+** app.

---

## Repository Layout

```text
custom_components/ezykam/
├── core/                  # Standalone cloud protocol, discovery, MQTT, redaction & WebRTC
├── config_flow.py         # Home Assistant QR sign-in, reauth & options
├── coordinator.py         # Discovery + on-demand stream coordinator
├── camera.py              # Camera entities & MJPEG proxy
├── binary_sensor.py       # Online/offline availability sensors
├── web.py                 # QR challenge endpoint
└── diagnostics.py         # Redacted HA diagnostics dump
tools/probe_studio/        # Standalone Web UI, zero-copy chunk vault, telemetry & fleet modules
tests/                     # 154 unit, integration, scale & chaos tests
scripts/                   # Live probe, verification & personal-data scan utilities
docs/                      # Upstream audit, RPi install, troubleshooting & upgrade notes
```

---

## Security Notes

* **QR login only** — account passwords are never stored in the integration.
* Session tokens (`s-sid`), MQTT credentials, and TURN credentials are masked through [`custom_components/ezykam/core/redact.py`](custom_components/ezykam/core/redact.py).
* Runtime session files (`.session/`), HAR captures, and `.env` files are git-ignored; `ChunkVault` enforces `0o700` directory and `0o600` file permissions where supported.

---

## Upstream Foundation & License

* Original project: [JerryInd/Ezykam-HA-integration](https://github.com/JerryInd/EzyKam-HA-integration) (documented in [`DEVELOPMENT_STATUS.md`](DEVELOPMENT_STATUS.md) and [`docs/`](docs/)).
* License: **MIT**
