"""
NetGuard AI — Clean Reset Script
=================================
Deletes all generated JSON + CSV log files so you can
start a completely fresh test session from zero.

Run this BEFORE starting run_netguard.py for a clean test.

Usage:
    python reset_logs.py           (asks for confirmation)
    python reset_logs.py --yes     (no prompt, delete immediately)
"""

import os
import sys
import glob

BASE = os.path.dirname(os.path.abspath(__file__))
OUTER = os.path.normpath(os.path.join(BASE, ".."))

# ─── Files to delete ────────────────────────────────────────
JSON_FILES = [
    os.path.join(OUTER, "ids_log_v3.jsonl"),
    os.path.join(OUTER, "ids_metrics.json"),
    os.path.join(OUTER, "ips_log_v2.jsonl"),
    os.path.join(OUTER, "ips_blocked_ips.json"),
    os.path.join(OUTER, "ips_metrics.json"),
    os.path.join(OUTER, "irs_log.jsonl"),
    os.path.join(OUTER, "irs_metrics.json"),
]

CSV_FILES = [
    os.path.join(BASE, "ids_log_v3.csv"),
    os.path.join(BASE, "ids_log.csv"),
    os.path.join(BASE, "ips_log.csv"),
    os.path.join(BASE, "ips_greyzone.csv"),
]

ALL_FILES = JSON_FILES + CSV_FILES

# ─── Main ───────────────────────────────────────────────────
def main():
    auto_yes = "--yes" in sys.argv or "-y" in sys.argv

    print("\n╔══════════════════════════════════════════════════╗")
    print("║   NetGuard AI — Log Reset                        ║")
    print("╚══════════════════════════════════════════════════╝\n")

    existing = [f for f in ALL_FILES if os.path.exists(f)]
    if not existing:
        print("✓ No log files found. Already clean!\n")
        return

    print("Files to delete:")
    total_size = 0
    for f in existing:
        size = os.path.getsize(f)
        total_size += size
        print(f"  [{size/1024:.1f} KB]  {os.path.basename(f)}")
    print(f"\n  Total: {total_size/1024/1024:.1f} MB across {len(existing)} files\n")

    if not auto_yes:
        ans = input("Delete all log files? (yes/no): ").strip().lower()
        if ans not in ("yes", "y"):
            print("Cancelled.\n")
            return

    deleted, failed = 0, 0
    for f in existing:
        try:
            os.remove(f)
            print(f"  ✓ Deleted  {os.path.basename(f)}")
            deleted += 1
        except Exception as e:
            print(f"  ✗ Failed   {os.path.basename(f)}  ({e})")
            failed += 1

    print(f"\n{'─'*50}")
    print(f"  Deleted : {deleted} files")
    if failed:
        print(f"  Failed  : {failed} files (may be open by another process)")
    print("\n✓ Ready for a fresh test session.")
    print("  Run:  python run_netguard.py\n")

if __name__ == "__main__":
    main()
