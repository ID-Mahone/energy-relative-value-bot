import sys
import argparse
from src.risk.kill_switch import EmergencyKillSwitch

def main():
    parser = argparse.ArgumentParser(description="Quant Engine Emergency Management")
    parser.add_argument("--trip", action="store_true", help="Manually trip the kill switch")
    parser.add_argument("--reset", action="store_true", help="Reset the kill switch")
    parser.add_argument("--status", action="store_true", help="Check kill switch status")

    args = parser.parse_args()

    if args.trip:
        EmergencyKillSwitch.trip("Manual Operator CLI Trigger")
    elif args.reset:
        EmergencyKillSwitch.reset()
    elif args.status:
        if EmergencyKillSwitch.is_tripped():
            print("🛑 KILL SWITCH STATUS: TRIPPED (TRADING FROZEN)")
        else:
            print("🟢 KILL SWITCH STATUS: ARMED & NORMAL")
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
