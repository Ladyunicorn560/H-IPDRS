# ============================================================
# IRS REAL-TIME — Intrusion Response System (DQN+PER)
# ============================================================
# Architecture:
#   IDS_REAL_TIME  →  ids_log_v3.json  ──┐
#   IPS_REAL_TIME  →  ips_log_v2.json  ──┤→ IRS_REAL_TIME → response action
#                                          │   (loads idrs_primary_model.pth)
#
# Responsibilities:
#   1.  Watch ids_log_v3.json for new IDS detections (tail mode)
#   2.  For each detected attack, build the 6-element DQN state vector
#   3.  Run inference on saved DQN model (PlainQNet)
#   4.  Output response action: allow / alert / rate_limit / block / isolate
#   5.  Log to irs_log.json  +  save live metrics to irs_metrics.json
#   6.  Dashboard-compatible JSON format throughout
#
# Files required:
#   ../idrs_primary_model.pth   — trained DQN weights
#   ../ids_log_v3.json          — written by IDS_REAL_TIME
#   ../ips_log_v2.json          — written by IPS_REAL_TIME (optional)
# ============================================================

import json
import os
import time
import threading
import atexit
import torch
import torch.nn as nn
import numpy as np
from datetime import datetime
from collections import deque

# ============================================================
# CONFIG
# ============================================================
BASE_DIR         = os.path.dirname(os.path.abspath(__file__))
OUTER_DIR        = os.path.normpath(os.path.join(BASE_DIR, ".."))

MODEL_FILE       = os.path.join(OUTER_DIR, "idrs_primary_model.pth")
IDS_JSON_FILE    = os.path.join(OUTER_DIR, "ids_log_v3.jsonl")
IPS_JSON_FILE    = os.path.join(OUTER_DIR, "ips_log_v2.jsonl")
IRS_LOG_FILE     = os.path.join(OUTER_DIR, "irs_log.jsonl")
IRS_METRICS_FILE = os.path.join(OUTER_DIR, "irs_metrics.json")

POLL_INTERVAL    = 2.0   # seconds between checking for new IDS events
METRICS_INTERVAL = 60    # seconds between saving metrics snapshot
WINDOW_SIZE      = 50    # sliding window for attack rate (matches IRS.py)

SESSION_START    = time.time()

# ============================================================
# DOMAIN MAPS  (mirror IRS.py exactly)
# ============================================================
STATE_SIZE   = 6
NUM_ACTIONS  = 5
ACTIONS      = {0: "allow", 1: "alert", 2: "rate_limit", 3: "block", 4: "isolate"}
ACTION_STRENGTH = {0: 0.00, 1: 0.25, 2: 0.50, 3: 0.75, 4: 1.00}

GROUP_SEVERITY = {
    "U2R": 1.00, "DoS": 0.85, "Bot": 0.80,
    "Web": 0.65, "R2L": 0.55, "Probe": 0.40,
    "Normal": 0.00, "Unknown": 0.50,
}
MISS_COST = {
    "U2R": 1.00, "DoS": 0.90, "Bot": 0.85,
    "Web": 0.70, "R2L": 0.60, "Probe": 0.35,
    "Normal": 0.00, "Unknown": 0.50,
}

# ============================================================
# DQN NETWORK  (must match IRS.py PlainQNet exactly)
# ============================================================
class PlainQNet(nn.Module):
    """DQN with LayerNorm — identical to IRS.py PlainQNet."""
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(STATE_SIZE, 256), nn.LayerNorm(256), nn.ReLU(),
            nn.Linear(256, 256),        nn.LayerNorm(256), nn.ReLU(),
            nn.Linear(256, NUM_ACTIONS),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

# ============================================================
# LOAD MODEL
# ============================================================
print("=" * 64)
print("  IRS REAL-TIME — DQN+PER Response Agent")
print(f"  Model : {MODEL_FILE}")
print(f"  IDS input : {IDS_JSON_FILE}")
print(f"  IRS log   : {IRS_LOG_FILE}")
print("=" * 64)

if not os.path.exists(MODEL_FILE):
    raise FileNotFoundError(
        f"IRS model not found: {MODEL_FILE}\n"
        "Run IRS.py training first to generate idrs_primary_model.pth"
    )

dqn = PlainQNet()
state_dict = torch.load(MODEL_FILE, map_location="cpu")

# Handle state-dict mismatches gracefully (some checkpoints save full agent state)
if isinstance(state_dict, dict):
    if "online" in state_dict:
        state_dict = state_dict["online"]
    elif "model_state" in state_dict:
        state_dict = state_dict["model_state"]

try:
    dqn.load_state_dict(state_dict, strict=True)
    print("[OK] Model loaded (strict)")
except RuntimeError:
    dqn.load_state_dict(state_dict, strict=False)
    print("[WARN] Model loaded (partial  non-strict)")

dqn.eval()
print(f"   Parameters: {sum(p.numel() for p in dqn.parameters()):,}")

# ============================================================
# STATE VECTOR CONSTRUCTION  (mirrors Agent.make_state in IRS.py)
# ============================================================
# state = [binary_confidence, group_confidence, severity_norm,
#           recent_attack_rate, last_action_normalized, progress]
#
# For real-time inference:
#  - binary_confidence  ← detection.confidence from IDS log
#  - group_confidence   ← same (IDS outputs this as a single conf value)
#  - severity_norm      ← GROUP_SEVERITY[attack_group] × confidence
#  - recent_attack_rate ← rolling mean over WINDOW_SIZE recent is_attack flags
#  - last_action        ← last IRS action idx (tracked in state)
#  - progress           ← fixed to 1.0 at inference (fully trained agent)

attack_window  = deque(maxlen=WINDOW_SIZE)   # recent is_attack flags (0/1)
last_action    = 0                            # last action index

def build_state(ids_entry: dict) -> np.ndarray:
    """Build a 6-element state vector from an IDS detection entry."""
    det   = ids_entry.get("detection", {})
    group = det.get("attack_group", "Normal")
    conf  = float(det.get("confidence", 0.0))
    is_atk = int(det.get("is_attack", False))

    binary_conf  = float(np.clip(conf, 0.0, 1.0))
    group_conf   = float(np.clip(conf, 0.0, 1.0))   # same source for real-time
    base_sev     = GROUP_SEVERITY.get(group, 0.5)
    severity_norm = float(np.clip(base_sev * conf, 0.0, 1.0))
    recent_rate  = float(np.mean(list(attack_window))) if attack_window else 0.0
    last_act_norm = last_action / (NUM_ACTIONS - 1)
    progress     = 1.0   # fully trained agent at inference

    return np.array([
        binary_conf, group_conf, severity_norm,
        recent_rate, last_act_norm, progress,
    ], dtype=np.float32)

def run_inference(ids_entry: dict) -> dict:
    """Run DQN inference on an IDS detection. Returns enriched result dict."""
    global last_action

    det   = ids_entry.get("detection", {})
    flow  = ids_entry.get("flow", {})
    mets  = ids_entry.get("metrics", {})
    val   = ids_entry.get("validation", {})
    group = det.get("attack_group", "Normal")
    conf  = float(det.get("confidence", 0.0))
    is_atk = int(det.get("is_attack", False))

    # Update window
    attack_window.append(is_atk)

    # If it's not an attack → still record but action = allow
    if not is_atk:
        q_values = [0.0] * NUM_ACTIONS
        action_idx = 0
        return _build_result(ids_entry, action_idx, q_values, group, conf, is_atk)

    # Build state + forward pass
    state_vec = build_state(ids_entry)
    with torch.no_grad():
        q_tensor  = dqn(torch.tensor(state_vec).unsqueeze(0))
        q_values  = q_tensor.squeeze(0).tolist()
        action_idx = int(torch.argmax(q_tensor).item())

    last_action = action_idx
    return _build_result(ids_entry, action_idx, q_values, group, conf, is_atk)


def _build_result(ids_entry, action_idx, q_values, group, conf, is_atk) -> dict:
    """Package inference result into dashboard-compatible JSON structure."""
    det  = ids_entry.get("detection", {})
    flow = ids_entry.get("flow", {})
    mets = ids_entry.get("metrics", {})
    val  = ids_entry.get("validation", {})

    severity     = GROUP_SEVERITY.get(group, 0.5)
    miss_c       = MISS_COST.get(group, 0.5)
    action_str   = ACTIONS[action_idx]
    action_str_u = action_str.upper()

    return {
        "timestamp":       ids_entry.get("timestamp", datetime.now().strftime('%Y-%m-%d %H:%M:%S')),
        "timestamp_epoch": ids_entry.get("timestamp_epoch", time.time()),
        "flow": {
            "src_ip":   flow.get("src_ip", ""),
            "dst_ip":   flow.get("dst_ip", ""),
            "src_port": flow.get("src_port", 0),
            "dst_port": flow.get("dst_port", 0),
            "protocol": flow.get("protocol", ""),
        },
        "metrics": {
            "packet_rate": mets.get("packet_rate", 0),
            "syn_rate":    mets.get("syn_rate", 0),
            "duration_s":  mets.get("duration_s", 0),
            "total_packets": mets.get("total_packets", 0),
        },
        "ids_detection": {
            "is_attack":    bool(is_atk),
            "attack_group": group,
            "attack_type":  det.get("attack_type", "Normal"),
            "confidence":   round(conf, 4),
        },
        "irs_decision": {
            "action":          action_str,
            "action_display":  action_str_u,
            "action_idx":      action_idx,
            "action_strength": ACTION_STRENGTH[action_idx],
            "severity_score":  round(severity, 4),
            "miss_cost":       round(miss_c, 4),
            "q_values": {
                ACTIONS[i]: round(q_values[i], 4)
                for i in range(NUM_ACTIONS)
            },
            "state_vector": {
                "binary_confidence":  round(float(build_state(ids_entry)[0]), 4),
                "group_confidence":   round(float(build_state(ids_entry)[1]), 4),
                "severity_norm":      round(float(build_state(ids_entry)[2]), 4),
                "recent_attack_rate": round(float(build_state(ids_entry)[3]), 4),
                "last_action_norm":   round(float(build_state(ids_entry)[4]), 4),
                "progress":           1.0,
            },
        },
        "validation": {
            "kali_phase":       val.get("kali_phase", "NORMAL"),
            "expected_type":    val.get("expected_type", "Normal"),
            "correct_detection": val.get("correct_prediction", True),
        },
    }

# ============================================================
# JSON APPENDER  (thread-safe append to irs_log.json)
# ============================================================
irs_log_lock = threading.Lock()

def append_irs_log(entry: dict):
    with irs_log_lock:
        existing = []
        if os.path.exists(IRS_LOG_FILE):
            try:
                with open(IRS_LOG_FILE, "r", encoding="utf-8") as f:
                    existing = json.load(f)
                if not isinstance(existing, list):
                    existing = []
            except Exception:
                existing = []
        existing.append(entry)
        with open(IRS_LOG_FILE, "w", encoding="utf-8") as f:
            json.dump(existing, f, indent=2, default=str)

# Initialize empty log file
if not os.path.exists(IRS_LOG_FILE):
    with open(IRS_LOG_FILE, "w", encoding="utf-8") as f:
        json.dump([], f)

# ============================================================
# METRICS TRACKER
# ============================================================
metrics = {
    "total": 0, "attacks_detected": 0, "normal": 0,
    "action_counts": {a: 0 for a in ACTIONS.values()},
    "group_counts":  {},
    "tp": 0, "fp": 0, "tn": 0, "fn": 0,
}
metrics_lock = threading.Lock()

def update_metrics(result: dict):
    irs_dec = result.get("irs_decision", {})
    ids_det = result.get("ids_detection", {})
    val     = result.get("validation", {})

    action     = irs_dec.get("action", "allow")
    is_atk     = ids_det.get("is_attack", False)
    group      = ids_det.get("attack_group", "Normal")
    expected   = val.get("kali_phase", "NORMAL") != "NORMAL"
    correct    = val.get("correct_detection", True)

    with metrics_lock:
        metrics["total"] += 1
        if is_atk:
            metrics["attacks_detected"] += 1
            metrics["group_counts"][group] = metrics["group_counts"].get(group, 0) + 1
            if expected:
                metrics["tp"] += 1
            else:
                metrics["fp"] += 1
        else:
            metrics["normal"] += 1
            if expected:
                metrics["fn"] += 1
            else:
                metrics["tn"] += 1
        metrics["action_counts"][action] = metrics["action_counts"].get(action, 0) + 1


def save_metrics_json():
    """Save current IRS metrics to irs_metrics.json (dashboard format)."""
    with metrics_lock:
        tp    = metrics["tp"]; fp = metrics["fp"]
        tn    = metrics["tn"]; fn = metrics["fn"]
        total = metrics["total"]
        atk   = metrics["attacks_detected"]
        nrm   = metrics["normal"]
        ac    = dict(metrics["action_counts"])
        gc    = dict(metrics["group_counts"])

    elapsed = round(time.time() - SESSION_START, 2)
    dr   = tp / max(tp + fn, 1)
    fpr  = fp / max(fp + tn, 1)
    acc  = (tp + tn) / max(total, 1)
    prec = tp / max(tp + fp, 1)
    f1   = 2 * prec * dr / max(prec + dr, 1e-9)
    fps  = total / max(elapsed, 1)

    per_group_dr = {}
    for grp, cnt in gc.items():
        per_group_dr[grp] = {
            "count":    cnt,
            "dr":       round(cnt / max(atk, 1), 4),
        }

    snapshot = {
        "timestamp": datetime.now().isoformat(),
        "model": "DQN+PER (Primary Phase-2)",
        "summary": {
            "total_flows":       total,
            "attack_flows":      atk,
            "normal_flows":      nrm,
            "elapsed_seconds":   elapsed,
        },
        "performance_metrics": {
            "detection_rate":      round(dr,   4),
            "false_positive_rate": round(fpr,  4),
            "accuracy":            round(acc,  4),
            "precision":           round(prec, 4),
            "f1_score":            round(f1,   4),
        },
        "confusion_matrix": {
            "true_positives":  tp, "false_positives": fp,
            "true_negatives":  tn, "false_negatives":  fn,
        },
        "throughput": {
            "flows_per_second": round(fps, 2),
        },
        "action_distribution": ac,
        "per_group_detection":  per_group_dr,
        "group_severity_map":   GROUP_SEVERITY,
    }

    try:
        with open(IRS_METRICS_FILE, "w", encoding="utf-8") as f:
            json.dump(snapshot, f, indent=2)
    except Exception as e:
        print(f"[IRS] metrics save error: {e}")

atexit.register(save_metrics_json)

# ============================================================
# TAIL-WATCHER — reads new IDS log entries as they arrive
# ============================================================
def load_ids_log() -> list:
    """Load all entries from ids_log_v3.json."""
    if not os.path.exists(IDS_JSON_FILE):
        return []
    try:
        with open(IDS_JSON_FILE, "r", encoding="utf-8", errors="replace") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except json.JSONDecodeError:
        # Recover from truncated file
        try:
            with open(IDS_JSON_FILE, "r", encoding="utf-8", errors="replace") as f:
                raw = f.read()
            last = raw.rfind("},")
            if last > 0:
                trimmed = raw[:last + 1] + "\n]"
                candidate = ("[" + trimmed) if not trimmed.lstrip().startswith("[") else trimmed
                return json.loads(candidate)
        except Exception:
            pass
        return []
    except Exception:
        return []

def tail_watcher():
    """
    Continuously watch ids_log_v3.json for new entries.
    Processes only entries that have NOT been seen before (by index).
    """
    print("[IRS] Watcher started — polling IDS log every "
          f"{POLL_INTERVAL}s ...")
    last_idx = 0   # last processed index in the IDS log

    # Bootstrap: count existing entries but don't process them
    entries = load_ids_log()
    last_idx = len(entries)
    print(f"[IRS] Bootstrap: {last_idx} existing IDS entries skipped "
          "(will process new ones only)")

    while True:
        time.sleep(POLL_INTERVAL)
        try:
            entries = load_ids_log()
            new_entries = entries[last_idx:]
            if not new_entries:
                continue

            for entry in new_entries:
                if not isinstance(entry, dict):
                    continue
                try:
                    result = run_inference(entry)
                    update_metrics(result)
                    # Async write to avoid blocking the watcher loop
                    threading.Thread(
                        target=append_irs_log, args=(result,), daemon=True
                    ).start()

                    # Print to console
                    _print_result(result)
                except Exception as ex:
                    print(f"[IRS] Inference error: {ex}")

            last_idx = len(entries)

        except Exception as ex:
            print(f"[IRS] Watcher error: {ex}")

# ============================================================
# TERMINAL OUTPUT
# ============================================================
RESET  = '\033[0m'
RED    = '\033[91m'
YELLOW = '\033[93m'
GREEN  = '\033[92m'
CYAN   = '\033[96m'
PURPLE = '\033[95m'

ACTION_COLORS = {
    "allow":      GREEN,
    "alert":      YELLOW,
    "rate_limit": YELLOW,
    "block":      RED,
    "isolate":    PURPLE,
}

def _print_result(result: dict):
    ids_det  = result.get("ids_detection", {})
    irs_dec  = result.get("irs_decision", {})
    flow     = result.get("flow", {})
    ts       = result.get("timestamp", "")[-8:]   # HH:MM:SS

    is_atk   = ids_det.get("is_attack", False)
    group    = ids_det.get("attack_group", "Normal")
    atype    = ids_det.get("attack_type", "Normal")
    conf     = ids_det.get("confidence", 0)
    action   = irs_dec.get("action", "allow")
    strength = irs_dec.get("action_strength", 0)
    src      = flow.get("src_ip", "?")
    q_max    = max(irs_dec.get("q_values", {}).values(), default=0)

    color = ACTION_COLORS.get(action, RESET)

    if is_atk:
        print(
            f"{color}[{ts}] IRS !! {action.upper():<12} | "
            f"{group:<6} | {atype:<35} | "
            f"conf:{conf:.0%} | Q={q_max:.2f} | "
            f"src:{src}{RESET}"
        )
    else:
        print(
            f"{GREEN}[{ts}] IRS ✓  allow       | "
            f"Normal{'':<29} | conf:{conf:.0%} | src:{src}{RESET}"
        )

# ============================================================
# METRICS PRINTER
# ============================================================
def metrics_printer():
    while True:
        time.sleep(METRICS_INTERVAL)
        with metrics_lock:
            tp    = metrics["tp"]; fp = metrics["fp"]
            tn    = metrics["tn"]; fn = metrics["fn"]
            total = metrics["total"]
            ac    = dict(metrics["action_counts"])
        dr  = tp / max(tp + fn, 1)
        fpr = fp / max(fp + tn, 1)
        acc = (tp + tn) / max(total, 1)
        ts  = datetime.now().strftime('%H:%M:%S')
        ac_str = "  ".join(f"{k}:{v}" for k, v in ac.items() if v > 0)
        print(
            f"\n[{ts}] IRS METRICS | Flows:{total} "
            f"DR:{dr:.0%} FPR:{fpr:.0%} Acc:{acc:.0%} "
            f"TP:{tp} FP:{fp} TN:{tn} FN:{fn} | {ac_str}\n",
            flush=True
        )
        save_metrics_json()

threading.Thread(target=metrics_printer, daemon=True).start()

# ============================================================
# STARTUP
# ============================================================
print("\n" + "=" * 64)
print("  IRS REAL-TIME — Online Inference Mode")
print(f"  Watching : {IDS_JSON_FILE}")
print(f"  IRS log  : {IRS_LOG_FILE}")
print(f"  Metrics  : {IRS_METRICS_FILE}")
print(f"  Actions  : {list(ACTIONS.values())}")
print(f"  State dim: {STATE_SIZE}  |  Poll interval: {POLL_INTERVAL}s")
print("=" * 64)
print("  ISOLATE   = highest threat (U2R / DoS at high rate)")
print("  BLOCK     = definite attack (DoS / Bot / Web)")
print("  RATE_LIMIT= sustained attack at moderate confidence")
print("  ALERT     = grey zone — forward to human / IPS")
print("  ALLOW     = normal traffic")
print("=" * 64 + "\n")

# Run watcher in foreground (blocking)
tail_watcher()
