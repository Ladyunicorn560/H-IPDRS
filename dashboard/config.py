# ============================================================
# NetGuard AI — Lab Network Configuration (Template)
# Configure your isolated test lab parameters below.
# Both IDS_REAL_TIME.py and IPS_REAL_TIME.py read from here.
# ============================================================

# ─── Network Interface ───────────────────────────────────────
# Find yours with: python -c "from scapy.all import get_if_list; print(get_if_list())"
# e.g., "Ethernet", "eth0", or r"\Device\NPF_{YOUR_INTERFACE_GUID}"
INTERFACE = "Ethernet"

# ─── Trusted / Safe IPs ─────────────────────────────────────
# These IPs will NEVER be blocked or flagged, regardless of traffic.
# Include your own host machine, gateway, DNS servers.
SAFE_IPS = {
    "127.0.0.1",      # loopback
    "8.8.8.8",        # Google DNS
    "8.8.4.4",        # Google DNS
}

# ─── Attacker / Lab IPs ──────────────────────────────────────
# IPs in your isolated test lab that generate test traffic.
# IDS will only classify traffic FROM/TO these IPs.
# Set to an empty set {} to monitor ALL traffic from any IP:
ATTACKER_IPS = set()

# ─── Flow Timeouts ───────────────────────────────────────────
ACTIVE_TIMEOUT = 30    # Finalize flow after 30 s of activity
IDLE_TIMEOUT   = 10    # Finalize flow after 10 s of inactivity
MIN_PACKETS    = 3     # Skip flows with fewer than this many packets
BATCH_SIZE     = 20    # Flows to batch before inference

# ─── IPS Settings ────────────────────────────────────────────
AUTO_BLOCK     = False  # Set True to automatically add firewall block rules
BLOCK_DURATION = 300    # Seconds before auto-unblock (0 = permanent)

# ─── Phase Signalling Ports ──────────────────────────────────
# Phase signaling ports for live laboratory testing
IPS_PHASE_PORT = 9998
IDS_PHASE_PORT = 9999
