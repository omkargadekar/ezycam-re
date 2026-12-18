"""Standalone live probe and telemetry studio for CP Plus Ezykam cameras.

Reuses :mod:`custom_components.ezykam.core` directly without requiring Home
Assistant, exposing a local web UI for QR authentication, camera discovery,
RTC capability inspection, live WebRTC streaming, and redacted diagnostics.
"""

from __future__ import annotations
