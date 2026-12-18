"""CLI launcher for Ezykam Probe Studio."""

from __future__ import annotations

import argparse
import logging

from .server import run_server


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Launch local web UI for Ezykam QR auth, RTC probing, and live WebRTC telemetry."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--verbose", action="store_true", help="Enable DEBUG logs")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)-7s %(name)s: %(message)s",
    )
    if not args.verbose:
        logging.getLogger("aiohttp").setLevel(logging.WARNING)
        logging.getLogger("aioice").setLevel(logging.WARNING)

    run_server(host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
