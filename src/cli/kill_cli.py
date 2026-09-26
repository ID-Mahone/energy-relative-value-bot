"""Operator CLI for the emergency kill switch: ``python3 -m src.cli.kill_cli --status``."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

from src.risk.kill_switch import EmergencyKillSwitch


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and execute trip / reset / status; returns an exit code."""
    parser = argparse.ArgumentParser(description="Quant Engine Emergency Management")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--trip", action="store_true", help="Manually trip the kill switch")
    group.add_argument("--reset", action="store_true", help="Reset the kill switch")
    group.add_argument("--status", action="store_true", help="Check kill switch status")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)

    try:
        if args.trip:
            EmergencyKillSwitch.trip("Manual Operator CLI Trigger")
        elif args.reset:
            EmergencyKillSwitch.reset()
        elif args.status:
            print("🛑 KILL SWITCH STATUS: TRIPPED (TRADING FROZEN)" if EmergencyKillSwitch.is_tripped()
                  else "🟢 KILL SWITCH STATUS: ARMED & NORMAL")
        else:
            parser.print_help()
    except OSError as exc:
        print(f"❌ Kill switch operation failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
