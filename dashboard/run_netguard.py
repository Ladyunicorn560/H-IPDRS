"""
╔══════════════════════════════════════════════════════════════════╗
║        NetGuard AI — Unified System Launcher                    ║
║                                                                  ║
║  Starts the full pipeline in the correct order:                  ║
║                                                                  ║
║   Network Traffic (Kali)                                         ║
║       ↓                                                          ║
║   [1] IPS_REAL_TIME.py   — First prevention layer               ║
║       BLOCK / ALERT(→IDS) / PASS                                 ║
║       ↓ (ALERT flows forwarded)                                  ║
║   [2] IDS_REAL_TIME.py   — Deep classification layer            ║
║       identify attack group + type                               ║
║       ↓ (IDS results written to ids_log_v3.json)                 ║
║   [3] IRS_REAL_TIME.py   — DQN response agent                   ║
║       allow / alert / rate_limit / block / isolate               ║
║       ↓ (all JSON logs written to Dashboard_imp/)                ║
║   [4] app.py (Flask)     — Dashboard backend                     ║
║       serves http://127.0.0.1:5000                               ║
║                                                                  ║
║  Usage:                                                          ║
║    python run_netguard.py                    (all components)    ║
║    python run_netguard.py --no-sniff         (IRS + Dashboard)  ║
║    python run_netguard.py --dashboard-only   (Flask only)        ║
╚══════════════════════════════════════════════════════════════════╝

NOTE: IPS_REAL_TIME and IDS_REAL_TIME use Scapy packet capture.
      Run this launcher as Administrator for full functionality.
      IRS_REAL_TIME and the Dashboard do NOT need admin rights.
"""

import sys
import os
import time
import argparse
import subprocess
import threading
import signal
import webbrowser
from datetime import datetime

# ─── Paths ───────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ─── Colors (Windows ANSI — works in Windows Terminal / VS Code) ─────
RESET  = "\033[0m"
BOLD   = "\033[1m"
RED    = "\033[91m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
PURPLE = "\033[95m"
GREY   = "\033[90m"
DIM    = "\033[2m"

# Enable ANSI on Windows
if sys.platform == "win32":
    import ctypes
    ctypes.windll.kernel32.SetConsoleMode(
        ctypes.windll.kernel32.GetStdHandle(-11), 7)

# ─── Process registry ────────────────────────────────────────────────
_processes: dict[str, subprocess.Popen] = {}
_stop_event = threading.Event()

# ─── Component definitions ───────────────────────────────────────────
COMPONENTS = [
    {
        "key":      "dashboard",
        "label":    "Dashboard (Flask)",
        "script":   "app.py",
        "color":    CYAN,
        "order":    1,
        "needs_admin": False,
        "startup_wait": 2.0,   # seconds to wait before starting next component
        "health_url": "http://127.0.0.1:5000/api/overview",
    },
    {
        "key":      "ips",
        "label":    "IPS Real-Time",
        "script":   "IPS_REAL_TIME.py",
        "color":    RED,
        "order":    2,
        "needs_admin": True,
        "startup_wait": 3.0,
    },
    {
        "key":      "ids",
        "label":    "IDS Real-Time",
        "script":   "IDS_REAL_TIME.py",
        "color":    YELLOW,
        "order":    3,
        "needs_admin": True,
        "startup_wait": 2.0,
    },
    {
        "key":      "irs",
        "label":    "IRS Real-Time (DQN Agent)",
        "script":   "IRS_REAL_TIME.py",
        "color":    PURPLE,
        "order":    4,
        "needs_admin": False,
        "startup_wait": 1.0,
    },
]


# ─── Helpers ─────────────────────────────────────────────────────────
def ts() -> str:
    return datetime.now().strftime("%H:%M:%S")


def banner():
    print(f"""
{CYAN}{BOLD}╔══════════════════════════════════════════════════════════╗
║           NetGuard AI  —  Unified Launcher                ║
╚══════════════════════════════════════════════════════════╝{RESET}
{DIM}  Pipeline: Kali Traffic → IPS → IDS → IRS → Dashboard{RESET}
""")


def log(label: str, color: str, msg: str):
    print(f"{GREY}[{ts()}]{RESET} {color}{BOLD}[{label}]{RESET} {msg}")


def resolve_script_path(script: str) -> str:
    path = os.path.join(BASE_DIR, script)
    if os.path.exists(path):
        return path
    live_path = os.path.join(BASE_DIR, "..", "live_demo", script)
    if os.path.exists(live_path):
        return os.path.abspath(live_path)
    return path


def check_file(script: str) -> bool:
    path = resolve_script_path(script)
    if not os.path.exists(path):
        print(f"{RED}  ✗ Script not found: {path}{RESET}")
        return False
    return True


def wait_for_health(url: str, timeout: float = 10.0) -> bool:
    """Poll a URL until it responds 200 or timeout."""
    try:
        import urllib.request
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                r = urllib.request.urlopen(url, timeout=1)
                if r.status == 200:
                    return True
            except Exception:
                time.sleep(0.5)
    except ImportError:
        time.sleep(timeout)
    return False


# ─── Log streamer: pipes subprocess stdout → our terminal ────────────
def stream_output(proc: subprocess.Popen, label: str, color: str):
    """Read subprocess stdout line-by-line and prefix with [LABEL]."""
    try:
        for raw_line in proc.stdout:
            if _stop_event.is_set():
                break
            line = raw_line.rstrip()
            if line:
                print(f"{GREY}[{ts()}]{RESET} {color}[{label}]{RESET} {line}")
    except Exception:
        pass


# ─── Start one component ─────────────────────────────────────────────
def start_component(comp: dict) -> bool:
    key    = comp["key"]
    label  = comp["label"]
    script = comp["script"]
    color  = comp["color"]

    if not check_file(script):
        return False

    script_path = resolve_script_path(script)
    script_cwd  = os.path.dirname(script_path)
    log(label, color, f"Starting → python {script}")

    try:
        proc = subprocess.Popen(
            [sys.executable, script_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=script_cwd,
            # Keep process alive even if launcher's console closes
            creationflags=(
                subprocess.CREATE_NEW_PROCESS_GROUP
                if sys.platform == "win32" else 0
            ),
        )
        _processes[key] = proc

        # Stream output in background thread
        t = threading.Thread(
            target=stream_output,
            args=(proc, label, color),
            daemon=True,
        )
        t.start()

        # Wait for startup
        wait = comp.get("startup_wait", 1.0)

        # For dashboard: wait for health check instead of bare sleep
        health_url = comp.get("health_url")
        if health_url:
            log(label, color, f"Waiting for Flask to be ready...")
            if wait_for_health(health_url, timeout=wait + 8):
                log(label, color, f"{GREEN}Ready ✓  {health_url}{RESET}")
            else:
                log(label, color, f"{YELLOW}Health check timed out — still starting...{RESET}")
        else:
            time.sleep(wait)

        # Verify process is still alive
        if proc.poll() is not None:
            log(label, color, f"{RED}✗ Process exited early (code {proc.returncode}){RESET}")
            return False

        log(label, color, f"{GREEN}Running  (PID {proc.pid}){RESET}")
        return True

    except Exception as e:
        log(label, color, f"{RED}Failed to start: {e}{RESET}")
        return False


# ─── Monitor: restart crashed components ─────────────────────────────
def monitor_loop(active_keys: list[str]):
    """Check every 5 seconds. Restart a component if it crashes."""
    comp_map = {c["key"]: c for c in COMPONENTS}
    while not _stop_event.is_set():
        time.sleep(5)
        for key in active_keys:
            proc = _processes.get(key)
            if proc and proc.poll() is not None:
                comp = comp_map[key]
                log(comp["label"], comp["color"],
                    f"{YELLOW}⚠ Crashed (exit {proc.returncode}) — restarting in 3s...{RESET}")
                time.sleep(3)
                start_component(comp)


# ─── Shutdown ─────────────────────────────────────────────────────────
def shutdown(signum=None, frame=None):
    print(f"\n{YELLOW}{BOLD}[Launcher] Shutting down all components...{RESET}")
    _stop_event.set()
    for key, proc in _processes.items():
        if proc.poll() is None:
            print(f"  {GREY}Terminating [{key}] PID {proc.pid}...{RESET}")
            try:
                if sys.platform == "win32":
                    proc.send_signal(signal.CTRL_BREAK_EVENT)
                else:
                    proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
    print(f"{GREEN}All components stopped. Goodbye.{RESET}")
    sys.exit(0)

signal.signal(signal.SIGINT,  shutdown)
signal.signal(signal.SIGTERM, shutdown)


# ─── Status printer ──────────────────────────────────────────────────
def print_status(active_keys: list[str]):
    print(f"\n{CYAN}{BOLD}{'─'*56}")
    print(f"  SYSTEM STATUS  [{ts()}]")
    print(f"{'─'*56}{RESET}")
    comp_map = {c["key"]: c for c in COMPONENTS}
    for key in active_keys:
        proc = _processes.get(key)
        comp = comp_map[key]
        if proc and proc.poll() is None:
            status = f"{GREEN}● Running{RESET}  PID {proc.pid}"
        elif proc:
            status = f"{RED}✗ Exited  (code {proc.returncode}){RESET}"
        else:
            status = f"{GREY}○ Not started{RESET}"
        print(f"  {comp['color']}{comp['label']:<28}{RESET} {status}")
    print(f"{CYAN}{'─'*56}{RESET}")
    print(f"  Dashboard : {CYAN}http://127.0.0.1:5000{RESET}")
    print(f"  Stop      : {YELLOW}Ctrl+C{RESET}")
    print(f"{CYAN}{'─'*56}{RESET}\n")


# ─── Pre-flight checks ───────────────────────────────────────────────
def preflight_checks(active_comps: list[dict]) -> bool:
    print(f"{BOLD}Pre-flight checks:{RESET}")
    ok = True

    # Check all scripts exist
    for comp in active_comps:
        path = os.path.join(BASE_DIR, comp["script"])
        exists = os.path.exists(path)
        mark = f"{GREEN}✓{RESET}" if exists else f"{RED}✗{RESET}"
        print(f"  {mark}  {comp['script']}")
        if not exists:
            ok = False

    # Check model for IRS
    irs_model = os.path.join(BASE_DIR, "..", "idrs_primary_model.pth")
    irs_needed = any(c["key"] == "irs" for c in active_comps)
    if irs_needed:
        exists = os.path.exists(irs_model)
        mark = f"{GREEN}✓{RESET}" if exists else f"{YELLOW}⚠{RESET}"
        print(f"  {mark}  idrs_primary_model.pth{'  ← Run IRS.py first if missing' if not exists else ''}")
        if not exists:
            print(f"     {YELLOW}IRS_REAL_TIME will be skipped (model missing){RESET}")

    # Check IPS model
    ips_model = os.path.join(BASE_DIR, "final_adaptive_ips.pkl")
    ips_needed = any(c["key"] == "ips" for c in active_comps)
    if ips_needed:
        exists = os.path.exists(ips_model)
        mark = f"{GREEN}✓{RESET}" if exists else f"{RED}✗{RESET}"
        print(f"  {mark}  final_adaptive_ips.pkl")

    # Check IDS models
    ids_needed = any(c["key"] == "ids" for c in active_comps)
    if ids_needed:
        models_dir = os.path.join(BASE_DIR, "models")
        exists = os.path.isdir(models_dir)
        mark = f"{GREEN}✓{RESET}" if exists else f"{RED}✗{RESET}"
        print(f"  {mark}  models/ directory")

    print()
    return ok


# ─── Main ────────────────────────────────────────────────────────────
def main():
    banner()

    parser = argparse.ArgumentParser(
        description="NetGuard AI — Unified Launcher",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--no-sniff", action="store_true",
        help="Skip IPS + IDS (no Scapy needed). Only IRS + Dashboard.",
    )
    parser.add_argument(
        "--dashboard-only", action="store_true",
        help="Only start the Flask dashboard.",
    )
    parser.add_argument(
        "--no-browser", action="store_true",
        help="Don't auto-open the browser.",
    )
    parser.add_argument(
        "--no-monitor", action="store_true",
        help="Don't auto-restart crashed components.",
    )
    args = parser.parse_args()

    # Decide which components to start
    if args.dashboard_only:
        active_keys = ["dashboard"]
    elif args.no_sniff:
        active_keys = ["dashboard", "irs"]
    else:
        active_keys = ["dashboard", "ips", "ids", "irs"]

    comp_map   = {c["key"]: c for c in COMPONENTS}
    active_comps = [comp_map[k] for k in active_keys]

    print(f"{BOLD}Mode:{RESET} {CYAN}{', '.join(c['label'] for c in active_comps)}{RESET}\n")

    # Pre-flight
    preflight_checks(active_comps)

    # Start components in order
    print(f"{BOLD}Starting components...{RESET}\n")
    started_keys = []
    for comp in sorted(active_comps, key=lambda c: c["order"]):
        # Skip IRS if model is missing
        if comp["key"] == "irs":
            irs_model = os.path.join(BASE_DIR, "..", "idrs_primary_model.pth")
            if not os.path.exists(irs_model):
                log(comp["label"], comp["color"],
                    f"{YELLOW}Skipping — idrs_primary_model.pth not found{RESET}")
                continue

        success = start_component(comp)
        if success:
            started_keys.append(comp["key"])
        elif comp["key"] in ("dashboard",):
            print(f"{RED}Critical component failed — aborting.{RESET}")
            shutdown()

    # Open browser
    if not args.no_browser and "dashboard" in started_keys:
        time.sleep(1)
        log("Browser", CYAN, "Opening http://127.0.0.1:5000 ...")
        webbrowser.open("http://127.0.0.1:5000")

    # Print status
    print_status(started_keys)

    # Start monitor thread
    if not args.no_monitor and started_keys:
        t = threading.Thread(
            target=monitor_loop, args=(started_keys,), daemon=True
        )
        t.start()

    # Keep launcher alive — print a status update every 60 seconds
    interval = 60
    elapsed  = 0
    print(f"{GREY}Launcher is running. Press {YELLOW}Ctrl+C{GREY} to stop all components.{RESET}\n")

    while not _stop_event.is_set():
        time.sleep(1)
        elapsed += 1
        if elapsed % interval == 0:
            print_status(started_keys)


if __name__ == "__main__":
    main()
