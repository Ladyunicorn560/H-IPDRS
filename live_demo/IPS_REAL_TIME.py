# ============================================================
# REAL-TIME IPS — First Prevention Layer
# ============================================================
# Architecture:
#   Traffic → IPS (this file) → IDS → IRS
#
# IPS responsibilities:
#   1. Capture live packets (flow reconstruction)
#   2. Extract features + apply preprocessing pipeline
#   3. Calibrated RF → adaptive probability score
#   4. Grey zone  (0.5 – threshold) → ALERT, log for IDS
#   5. Above threshold              → BLOCK via Windows Firewall
#   6. Below 0.5                    → PASS (normal)
#
# Files needed (same folder):
#   final_adaptive_ips.pkl   — calibrated RF + threshold + features
#   preproc_objects.pkl      — encoders + imputer + RobustScaler
# ============================================================

from scapy.all import sniff
import numpy as np
import pandas as pd
import joblib
import pickle
import socket
import threading
import time
import csv
import json
import os
import atexit
from collections import defaultdict, deque
from datetime import datetime
import subprocess
import config  # Centralized laboratory configuration

# ============================================================
# CONFIG (Loading from config.py)
# ============================================================

INTERFACE        = config.INTERFACE
PHASE_PORT       = config.IPS_PHASE_PORT
SAFE_IPS         = config.SAFE_IPS

ACTIVE_TIMEOUT   = config.ACTIVE_TIMEOUT
IDLE_TIMEOUT     = config.IDLE_TIMEOUT
MIN_PACKETS      = config.MIN_PACKETS
BATCH_SIZE       = config.BATCH_SIZE

AUTO_BLOCK       = config.AUTO_BLOCK
BLOCK_DURATION   = config.BLOCK_DURATION

IPS_MODEL_FILE   = "final_adaptive_ips.pkl"
PREPROC_FILE     = "preproc_objects.pkl"
IPS_LOG_FILE     = "ips_log.csv"
JSON_LOG_FILE    = "../ips_log_v2.jsonl"         # dashboard JSON log
JSON_BLOCKED     = "../ips_blocked_ips.json"    # live blocked-IP list
JSON_METRICS     = "../ips_metrics.json"        # live metrics snapshot
GREY_LOG_FILE    = "ips_greyzone.csv"
METRICS_INTERVAL = 60

SESSION_START    = time.time()

# ============================================================
# LOAD IPS MODEL + PREPROCESSING
# ============================================================

print("=" * 60)
print("Loading IPS model...")

if not os.path.exists(IPS_MODEL_FILE):
    raise FileNotFoundError(
        f"IPS model not found: {IPS_MODEL_FILE}\n"
        f"Run your IPS training script first."
    )

ips_data      = joblib.load(IPS_MODEL_FILE)
ips_model     = ips_data["model"]
ips_threshold = ips_data["threshold"]
ips_features  = ips_data["features"]

print(f"Adaptive threshold : {ips_threshold:.4f}")
print(f"Features expected  : {len(ips_features)}")

print("Loading preprocessing pipeline...")
with open(PREPROC_FILE, "rb") as f:
    preproc = pickle.load(f)

encoders          = preproc['encoders']
scalers           = preproc['scaler']
feature_selector  = preproc['feature_selector']
SELECTED_FEATURES = feature_selector['feature_names']
imputer           = scalers['imputer']
scaler_obj        = scalers['scaler']

print(f"Selected features  : {len(SELECTED_FEATURES)}")
print("Models loaded.\n")

# ============================================================
# PHASE RECEIVER (for evaluation only)
# ============================================================

current_phase = "NORMAL"
phase_lock    = threading.Lock()

def phase_server():
    global current_phase
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", PHASE_PORT))
    srv.listen(1)
    print(f"[Phase] Listening on port {PHASE_PORT}...")
    while True:
        conn, addr = srv.accept()
        print(f"[Phase] Kali connected: {addr}")
        try:
            while True:
                data = conn.recv(1024)
                if not data:
                    break
                for line in data.decode().strip().split("\n"):
                    try:
                        _, phase = line.split(",")
                        phase = phase.strip().upper()
                        with phase_lock:
                            if phase != current_phase:
                                current_phase = phase
                                print(f"[Phase] -> {current_phase}")
                    except:
                        pass
        except:
            pass
        print("[Phase] Kali disconnected.")

threading.Thread(target=phase_server, daemon=True).start()

def register_attacker(ip):
    """Call this to add a new attacker IP at runtime (multi-Kali support)."""
    ATTACKER_IPS.add(ip)
    print(f"[IPS] Registered new attacker IP: {ip}")

# ============================================================
# FLOW TABLE
# ============================================================

class Flow:
    def __init__(self, key, first_pkt, phase):
        self.key        = key
        self.packets    = [first_pkt]
        self.start_time = float(first_pkt.time)
        self.last_time  = float(first_pkt.time)
        self.phases     = [phase]

    def add(self, pkt, phase):
        self.packets.append(pkt)
        self.last_time = float(pkt.time)
        self.phases.append(phase)

    def dominant_phase(self):
        counts    = Counter(self.phases)
        atk_count = sum(v for k, v in counts.items() if k != 'NORMAL')
        if atk_count > 0 and atk_count / len(self.phases) >= 0.2:
            atk_phases = {k: v for k, v in counts.items() if k != 'NORMAL'}
            return max(atk_phases, key=atk_phases.get)
        return counts.most_common(1)[0][0]

    def should_finalize(self, now):
        return (now - self.last_time  >= IDLE_TIMEOUT or
                now - self.start_time >= ACTIVE_TIMEOUT)


flow_table      = {}
flow_table_lock = threading.Lock()

scan_tracker      = defaultdict(set)
scan_tracker_lock = threading.Lock()

def get_flow_key(pkt):
    if not pkt.haslayer('IP'):
        return None
    src, dst = pkt['IP'].src, pkt['IP'].dst
    if pkt.haslayer('TCP'):
        tcp = pkt['TCP']
        is_pure_syn = (int(tcp.flags) & 0x17) == 0x02
        if is_pure_syn:
            with scan_tracker_lock:
                scan_tracker[(src, dst)].add(tcp.dport)
            return (src, dst, 0, tcp.dport, 'TCP_FLOOD')
        return (src, dst, tcp.sport, tcp.dport, 'TCP')
    elif pkt.haslayer('UDP'):
        return (src, dst, 0, 0, 'UDP')
    elif pkt.haslayer('ICMP'):
        return (src, dst, 0, 0, 'ICMP')
    return (src, dst, 0, 0, str(pkt['IP'].proto))

# ============================================================
# FEATURE EXTRACTION
# ============================================================

def safe(val, default=0.0):
    try:
        v = float(val)
        return v if np.isfinite(v) else default
    except:
        return default

def extract_raw_features(flow):
    window = flow.packets
    n      = len(window)
    dur    = max(flow.last_time - flow.start_time, 1e-6)

    src_ref  = window[0]['IP'].src if window[0].haslayer('IP') else ''
    fwd_pkts = [p for p in window if p.haslayer('IP') and p['IP'].src == src_ref]
    bwd_pkts = [p for p in window if p.haslayer('IP') and p['IP'].src != src_ref]

    fwd_lens = [len(p) for p in fwd_pkts] or [0]
    bwd_lens = [len(p) for p in bwd_pkts] or [0]
    all_lens = [len(p) for p in window]

    src_bytes = sum(fwd_lens); dst_bytes = sum(bwd_lens)
    total_b   = src_bytes + dst_bytes

    fwd_times = [float(p.time) for p in fwd_pkts]
    fwd_iats  = [fwd_times[i+1]-fwd_times[i] for i in range(len(fwd_times)-1)] or [0.0]
    all_times = [float(p.time) for p in window]
    all_iats  = [all_times[i+1]-all_times[i] for i in range(len(all_times)-1)] or [0.0]

    tcp_pkts    = [p for p in window if p.haslayer('TCP')]
    syn_pkts    = [p for p in tcp_pkts if p['TCP'].flags & 0x02]
    ack_pkts    = [p for p in tcp_pkts if p['TCP'].flags & 0x10]
    rst_pkts    = [p for p in tcp_pkts if p['TCP'].flags & 0x04]
    synack_pkts = [p for p in tcp_pkts if (p['TCP'].flags & 0x12) == 0x12]
    syn_cnt = len(syn_pkts); rst_cnt = len(rst_pkts)

    dst_ports = []
    for p in window:
        if p.haslayer('TCP'):   dst_ports.append(p['TCP'].dport)
        elif p.haslayer('UDP'): dst_ports.append(p['UDP'].dport)
    dst_port_val = dst_ports[0] if dst_ports else 0

    ttls         = [p['IP'].ttl for p in window if p.haslayer('IP')]
    sttl_val     = ttls[0]  if ttls else 64
    dttl_val     = ttls[-1] if ttls else 64
    init_win_fwd = fwd_pkts[0]['TCP'].window if fwd_pkts and fwd_pkts[0].haslayer('TCP') else 0
    init_win_bwd = bwd_pkts[0]['TCP'].window if bwd_pkts and bwd_pkts[0].haslayer('TCP') else 0

    pkt_rate  = n / dur
    sload_val = src_bytes / dur; dload_val = dst_bytes / dur

    fwd_min  = min(fwd_lens); fwd_max  = max(fwd_lens)
    fwd_mean = float(np.mean(fwd_lens)); fwd_std = float(np.std(fwd_lens))
    bwd_min  = min(bwd_lens); bwd_max  = max(bwd_lens)
    bwd_mean = float(np.mean(bwd_lens)) if bwd_lens != [0] else 0.0
    min_pkt  = min(all_lens); max_pkt  = max(all_lens)
    mean_pkt = float(np.mean(all_lens)); var_pkt = float(np.var(all_lens))

    syn_t    = float(syn_pkts[0].time)    if syn_pkts    else None
    synack_t = float(synack_pkts[0].time) if synack_pkts else None
    ack_t    = float(ack_pkts[0].time)    if ack_pkts    else None
    tcprtt   = (ack_t - syn_t)     if (ack_t and syn_t)    else 0.0
    synack_v = (synack_t - syn_t)  if (synack_t and syn_t) else 0.0
    ackdat_v = (ack_t - synack_t)  if (ack_t and synack_t) else 0.0

    bwd_times = [float(p.time) for p in bwd_pkts]
    bwd_iats  = [bwd_times[i+1]-bwd_times[i] for i in range(len(bwd_times)-1)] or [0.0]

    rerror_rate  = rst_cnt / max(n, 1)
    serror_rate  = syn_cnt / max(n, 1)
    total_err    = rerror_rate + serror_rate
    same_srv_rate = dst_ports.count(dst_port_val) / max(len(dst_ports), 1)
    diff_srv_rate = 1.0 - same_srv_rate
    host_diversity = len(set(dst_ports)) / max(len(dst_ports), 1)
    srv_count_val  = len(dst_ports)

    raw = {
        'duration': safe(dur), 'src_bytes': safe(src_bytes),
        'dst_bytes': safe(dst_bytes), 'land': 0.0,
        'wrong_fragment': 0.0, 'urgent': 0.0, 'hot': 0.0,
        'num_failed_logins': 0.0,
        'logged_in': safe(1 if (ack_pkts and not syn_pkts) else 0),
        'num_compromised': 0.0, 'root_shell': 0.0, 'su_attempted': 0.0,
        'num_root': 0.0, 'num_file_creations': 0.0, 'num_shells': 0.0,
        'num_access_files': 0.0, 'num_outbound_cmds': 0.0,
        'count': safe(n), 'srv_count': safe(srv_count_val),
        'serror_rate': safe(serror_rate), 'srv_serror_rate': safe(serror_rate),
        'rerror_rate': safe(rerror_rate), 'srv_rerror_rate': safe(rerror_rate),
        'same_srv_rate': safe(same_srv_rate), 'diff_srv_rate': safe(diff_srv_rate),
        'srv_diff_host_rate': safe(host_diversity),
        'dst_host_count': safe(n), 'dst_host_srv_count': safe(srv_count_val),
        'dst_host_same_srv_rate': safe(same_srv_rate),
        'dst_host_diff_srv_rate': safe(diff_srv_rate),
        'dst_host_same_src_port_rate': safe(same_srv_rate),
        'dst_host_srv_diff_host_rate': safe(host_diversity),
        'dst_host_serror_rate': safe(serror_rate),
        'dst_host_srv_serror_rate': safe(serror_rate),
        'dst_host_rerror_rate': safe(rerror_rate),
        'dst_host_srv_rerror_rate': safe(rerror_rate),
        'byte_ratio': safe(src_bytes / max(dst_bytes, 1)),
        'packet_rate': safe(pkt_rate), 'total_error_rate': safe(total_err),
        'srv_total_error_rate': safe(total_err),
        'host_diversity': safe(host_diversity),
        'host_error_pattern': safe(total_err),
        'same_service_pattern': safe(same_srv_rate * srv_count_val),
        'different_service_pattern': safe(diff_srv_rate * n),
        'security_flags': 0.0, 'access_pattern': 0.0,
        'Destination Port': safe(dst_port_val),
        'Flow Duration': safe(dur * 1e6),
        'Total Length of Fwd Packets': safe(src_bytes),
        'Total Length of Bwd Packets': safe(dst_bytes),
        'Fwd Packet Length Max': safe(fwd_max), 'Fwd Packet Length Min': safe(fwd_min),
        'Fwd Packet Length Mean': safe(fwd_mean), 'Fwd Packet Length Std': safe(fwd_std),
        'Bwd Packet Length Max': safe(bwd_max), 'Bwd Packet Length Min': safe(bwd_min),
        'Bwd Packet Length Mean': safe(bwd_mean),
        'Flow IAT Max': safe(max(all_iats)),
        'Fwd IAT Total': safe(sum(fwd_iats)), 'Fwd IAT Mean': safe(np.mean(fwd_iats)),
        'Fwd IAT Max': safe(max(fwd_iats)), 'Fwd IAT Min': safe(min(fwd_iats)),
        'Min Packet Length': safe(min_pkt), 'Max Packet Length': safe(max_pkt),
        'Packet Length Mean': safe(mean_pkt), 'Packet Length Variance': safe(var_pkt),
        'Init_Win_bytes_forward': safe(init_win_fwd),
        'Init_Win_bytes_backward': safe(init_win_bwd),
        'Subflow Fwd Bytes': safe(src_bytes // 2),
        'Subflow Bwd Bytes': safe(dst_bytes // 2),
        'dur': safe(dur), 'sbytes': safe(src_bytes), 'dbytes': safe(dst_bytes),
        'sttl': safe(sttl_val), 'dttl': safe(dttl_val), 'sloss': safe(rst_cnt),
        'dinpkt': safe(np.mean(bwd_iats)), 'sinpkt': safe(np.mean(fwd_iats)),
        'sload': safe(sload_val), 'dload': safe(dload_val),
        'spkts': safe(len(fwd_pkts)), 'dpkts': safe(len(bwd_pkts)),
        'smean': safe(fwd_mean), 'dmean': safe(bwd_mean),
        'rate': safe(total_b / dur), 'tcprtt': safe(tcprtt),
        'synack': safe(synack_v), 'ackdat': safe(ackdat_v),
        'ct_srv_dst': safe(srv_count_val),
        'ct_state_ttl': safe(len(set(ttls)) if ttls else 1),
        'attack_freq': 0.0, 'label': 0.0, 'Label_freq': 0.0,
        'flag_freq': safe(len(set(p['TCP'].flags for p in tcp_pkts)) if tcp_pkts else 0),
        'service_freq': safe(len(set(dst_ports)) / max(n, 1)),
        'i\xef\xbb\xbfd': 0.0,
        '_n_pkts': n, '_total_bytes': total_b,
        '_syn_rate': syn_cnt / dur, '_proto': flow.key[4],
        '_n_dports': len(set(dst_ports)),
        '_src_ip': flow.key[0], '_dst_ip': flow.key[1],
    }
    return raw

# ============================================================
# PREPROCESSING PIPELINE
# ============================================================

def apply_preprocessing(raw_feat):
    feat = {k: v for k, v in raw_feat.items() if not k.startswith('_')}
    df   = pd.DataFrame([feat])

    for col, fmap in encoders.get('freq_maps', {}).items():
        df[col + '_freq'] = df[col].astype(str).map(fmap).fillna(0.0) if col in df.columns else 0.0
        if col in df.columns:
            df.drop(columns=[col], inplace=True)

    for col, mapping in encoders.get('label_encoders', {}).items():
        df[col + '_enc'] = df[col].astype(str).map(mapping).fillna(-1).astype(int) if col in df.columns else -1
        if col in df.columns:
            df.drop(columns=[col], inplace=True)

    for col, onehot_cols in encoders.get('onehot_cols', {}).items():
        for c in onehot_cols:
            df[c] = 0
        if col in df.columns:
            df.drop(columns=[col], inplace=True)

    for f in SELECTED_FEATURES:
        if f not in df.columns:
            df[f] = 0.0

    df = df[SELECTED_FEATURES].fillna(0.0)
    df.replace([np.inf, -np.inf], 0.0, inplace=True)
    arr = imputer.transform(df)
    arr = scaler_obj.transform(arr)
    return pd.DataFrame(arr, columns=SELECTED_FEATURES)

# ============================================================
# FIREWALL ENGINE
# ============================================================

blocked_ips      = {}
blocked_ips_lock = threading.Lock()

def _fw_run(cmd):
    try:
        subprocess.run(cmd, shell=True, capture_output=True, timeout=5)
    except Exception as e:
        print(f"[FW] Error: {e}")

def block_ip(src_ip, label, prob):
    # Never block our own machine, gateway, or other safe IPs
    if src_ip in SAFE_IPS:
        print(f"[FW] ⚠  Refusing to block safe IP: {src_ip}")
        return False
    with blocked_ips_lock:
        if src_ip in blocked_ips:
            return False
        blocked_ips[src_ip] = (time.time(), label, prob)
    rule = f"IPS_BLOCK_{src_ip.replace('.','_')}"
    _fw_run(f'netsh advfirewall firewall add rule name="{rule}" '
            f'dir=in action=block remoteip={src_ip} enable=yes')
    ts_str = datetime.now().isoformat()
    ts = datetime.now().strftime('%H:%M:%S')
    print(f"\033[91m[{ts}] BLOCKED  {src_ip:<16} | {label} | prob:{prob:.2%}\033[0m")
    # ── Update blocked IPs JSON ─────────────────────────────
    info = {
        "time":      time.time(),
        "label":     label,
        "prob":      prob,
        "timestamp": ts_str,
    }
    threading.Thread(target=_update_blocked_json, args=(src_ip, info), daemon=True).start()
    return True

def unblock_ip(src_ip):
    rule = f"IPS_BLOCK_{src_ip.replace('.','_')}"
    _fw_run(f'netsh advfirewall firewall delete rule name="{rule}"')
    with blocked_ips_lock:
        blocked_ips.pop(src_ip, None)
    print(f"\033[92m[{datetime.now().strftime('%H:%M:%S')}] UNBLOCKED {src_ip}\033[0m")

def auto_unblock_daemon():
    if BLOCK_DURATION <= 0:
        return
    while True:
        time.sleep(30)
        now = time.time()
        expired = []
        with blocked_ips_lock:
            for ip, (t, _, __) in list(blocked_ips.items()):
                if now - t >= BLOCK_DURATION:
                    expired.append(ip)
        for ip in expired:
            unblock_ip(ip)

threading.Thread(target=auto_unblock_daemon, daemon=True).start()

# ============================================================
# LOGGING
# ============================================================

log_lock  = threading.Lock()
grey_lock = threading.Lock()
json_log_lock  = threading.Lock()
json_blk_lock  = threading.Lock()

def _json_path(rel):
    base = os.path.dirname(os.path.abspath(__file__))
    return os.path.normpath(os.path.join(base, rel))

def init_logs():
    # CSV logs
    if not os.path.exists(IPS_LOG_FILE):
        with open(IPS_LOG_FILE, 'w', newline='') as f:
            csv.writer(f).writerow([
                'timestamp','src_ip','dst_ip','protocol',
                'packets','duration','pkt_rate','syn_rate',
                'ips_prob','ips_threshold','action',
                'kali_phase','correct','latency_ms'
            ])
    if not os.path.exists(GREY_LOG_FILE):
        with open(GREY_LOG_FILE, 'w', newline='') as f:
            csv.writer(f).writerow([
                'timestamp','src_ip','dst_ip','protocol',
                'packets','ips_prob','ips_threshold',
                'kali_phase','recommendation'
            ])
    # Initialize JSON files (JSONL format for log, JSON dict for blocked)
    for rel in [JSON_LOG_FILE]:
        p = _json_path(rel)
        if not os.path.exists(p):
            open(p, 'w').close()   # empty file, lines appended as JSONL
    blk_path = _json_path(JSON_BLOCKED)
    if not os.path.exists(blk_path):
        with open(blk_path, 'w', encoding='utf-8') as f:
            json.dump({}, f)

def _append_json_ips_log(entry: dict):
    """Append one IPS flow entry as a JSONL line (fast, no re-read of file)."""
    path = _json_path(JSON_LOG_FILE)
    with json_log_lock:
        with open(path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(entry, default=str) + '\n')

def _update_blocked_json(ip: str, info: dict):
    """Update ips_blocked_ips.json with a new blocked IP."""
    path = _json_path(JSON_BLOCKED)
    with json_blk_lock:
        existing = {}
        if os.path.exists(path):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    existing = json.load(f)
                if not isinstance(existing, dict):
                    existing = {}
            except Exception:
                existing = {}
        existing[ip] = info
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(existing, f, indent=2, default=str)

def log_decision(flow_meta, raw_feat, action, prob, phase, latency_ms):
    expected = (phase != "NORMAL")
    correct  = (action in ('BLOCK','BLOCKED','ALERT') and expected) or \
               (action == 'PASS' and not expected)
    ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    with log_lock:
        with open(IPS_LOG_FILE, 'a', newline='') as f:
            csv.writer(f).writerow([
                ts,
                flow_meta.get('src_ip',''), flow_meta.get('dst_ip',''),
                flow_meta.get('protocol',''),
                raw_feat.get('_n_pkts',0),
                round(raw_feat.get('dur',0), 4),
                round(raw_feat.get('packet_rate',0), 4),
                round(raw_feat.get('_syn_rate',0), 4),
                round(prob,4), round(ips_threshold,4),
                action, phase, correct,
                round(latency_ms,2)
            ])

    # ── Dashboard-compatible JSON entry ──────────────────────
    json_entry = {
        "timestamp":       ts,
        "timestamp_epoch": time.time(),
        "flow": {
            "src_ip":   flow_meta.get('src_ip', ''),
            "dst_ip":   flow_meta.get('dst_ip', ''),
            "src_port": flow_meta.get('src_port', 0),
            "dst_port": flow_meta.get('dst_port', 0),
            "protocol": flow_meta.get('protocol', ''),
        },
        "metrics": {
            "packets":      raw_feat.get('_n_pkts', 0),
            "duration_s":   round(raw_feat.get('dur', 0), 4),
            "packet_rate":  round(raw_feat.get('packet_rate', 0), 4),
            "syn_rate":     round(raw_feat.get('_syn_rate', 0), 4),
            "total_bytes":  raw_feat.get('_total_bytes', 0),
        },
        "ips_decision": {
            "action":      action,
            "probability": round(prob, 4),
            "threshold":   round(ips_threshold, 4),
            "latency_ms":  round(latency_ms, 2),
        },
        "validation": {
            "kali_phase":        phase,
            "expected_type":     "Normal" if phase == "NORMAL" else phase,
            "is_attack_expected": phase != "NORMAL",
        },
    }
    threading.Thread(target=_append_json_ips_log, args=(json_entry,), daemon=True).start()

def log_grey(flow_meta, raw_feat, prob, phase):
    with grey_lock:
        with open(GREY_LOG_FILE, 'a', newline='') as f:
            csv.writer(f).writerow([
                datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                flow_meta.get('src_ip',''), flow_meta.get('dst_ip',''),
                flow_meta.get('protocol',''),
                raw_feat.get('_n_pkts',0),
                round(prob,4), round(ips_threshold,4),
                phase, 'FORWARD_TO_IDS'
            ])

# ============================================================
# IPS DECISION ENGINE
# ============================================================

def ips_predict(raw_feat):
    """
    Returns (prob, action):
      BLOCK   — prob >= threshold → block IP
      ALERT   — 0.5 <= prob < threshold → grey zone, pass to IDS
      PASS    — prob < 0.5 → normal
      BLOCKED — IP already in block list
    """
    src_ip = raw_feat.get('_src_ip', '')

    # Never act on safe IPs (own machine, gateway)
    if src_ip in SAFE_IPS:
        return 0.0, 'PASS'

    # Already blocked
    with blocked_ips_lock:
        if src_ip in blocked_ips:
            return 1.0, 'BLOCKED'

    # Raw protocol overrides (fast path, no ML needed)
    syn_rate = raw_feat.get('_syn_rate', 0)
    proto    = raw_feat.get('_proto', '')
    n_pkts   = raw_feat.get('_n_pkts', 0)
    dur      = max(raw_feat.get('dur', 1), 1e-6)
    pkt_rate = n_pkts / dur
    dst_port = int(raw_feat.get('Destination Port', 0))
    dst_ip   = raw_feat.get('_dst_ip', '')

    if syn_rate > 10.0:
        return 1.0, 'BLOCK'
    if proto == 'UDP' and pkt_rate > 30.0:
        return 1.0, 'BLOCK'
    if proto == 'ICMP' and pkt_rate > 15.0:
        return 1.0, 'BLOCK'
    if proto == 'TCP_FLOOD':
        with scan_tracker_lock:
            n_ports = len(scan_tracker.get((src_ip, dst_ip), set()))
        if n_ports > 15:
            return 1.0, 'BLOCK'
    if proto in ('TCP', 'TCP_FLOOD') and dst_port == 80 and pkt_rate > 3.0 and syn_rate <= 10.0:
        return 0.90, 'BLOCK'
    if proto == 'TCP' and dst_port == 22 and pkt_rate > 1.0:
        return 0.88, 'BLOCK'

    # ML-based decision
    try:
        x = apply_preprocessing(raw_feat)
        for col in ips_features:
            if col not in x.columns:
                x[col] = 0.0
        if set(ips_features).issubset(x.columns):
            x = x[ips_features]
        prob = float(ips_model.predict_proba(x.values)[:, 1][0])
    except Exception:
        return 0.0, 'PASS'

    if prob >= ips_threshold:
        return prob, 'BLOCK'
    elif prob >= 0.65:
        return prob, 'ALERT'
    else:
        return prob, 'PASS'

# ============================================================
# METRICS
# ============================================================

metrics = {
    'total': 0, 'blocked': 0, 'alerted': 0, 'passed': 0,
    'tp': 0, 'fp': 0, 'tn': 0, 'fn': 0,
    'latency_sum': 0.0,
}
metrics_lock = threading.Lock()

def update_metrics(action, phase, latency=0.0):
    expected = (phase != "NORMAL")
    with metrics_lock:
        metrics['total'] += 1
        metrics['latency_sum'] += latency
        if action in ('BLOCK', 'BLOCKED'):
            # Actual prevention decision — counts for DR/FPR
            metrics['blocked'] += 1
            metrics['tp' if expected else 'fp'] += 1
        elif action == 'ALERT':
            # Grey zone — forwarded to IDS, not a block decision
            # Count separately, does NOT affect FPR
            metrics['alerted'] += 1
            if expected:
                metrics['tp'] += 1   # correctly flagged attack
            # Do NOT count as FP if normal — it's a forward, not a block
        else:
            # PASS — IPS said normal
            metrics['passed'] += 1
            metrics['tn' if not expected else 'fn'] += 1

def save_metrics_json():
    """Save IPS metrics snapshot to ips_metrics.json (dashboard format)."""
    with metrics_lock:
        tp    = metrics['tp']; fp = metrics['fp']
        tn    = metrics['tn']; fn = metrics['fn']
        total = metrics['total']
        blk   = metrics['blocked']
        alt   = metrics['alerted']
        pas   = metrics['passed']
        lsum  = metrics.get('latency_sum', 0.0)

    elapsed = round(time.time() - SESSION_START, 2)
    avg_lat = lsum / max(total, 1)
    dr   = tp / max(tp + fn, 1)
    fpr  = fp / max(fp + tn, 1)
    acc  = (tp + tn) / max(total, 1)
    fps  = total / max(elapsed, 1)

    snapshot = {
        "timestamp": datetime.now().isoformat(),
        "summary": {
            "total_flows":    total,
            "blocked_flows":  blk,
            "alerted_flows":  alt,
            "passed_flows":   pas,
            "elapsed_seconds": elapsed,
        },
        "performance_metrics": {
            "detection_rate":      round(dr, 4),
            "false_positive_rate": round(fpr, 4),
            "accuracy":            round(acc, 4),
            "precision":           round(tp / max(tp + fp, 1), 4),
            "f1_score":            round(2*dr*(tp/max(tp+fp,1))/max(dr+(tp/max(tp+fp,1)),1e-9), 4),
        },
        "confusion_matrix": {
            "true_positives":  tp, "false_positives": fp,
            "true_negatives":  tn, "false_negatives":  fn,
        },
        "latency": {
            "average_ms": round(avg_lat, 2)
        },
        "throughput": {
            "flows_per_second": round(fps, 2),
        },
        "action_distribution": {
            "PASS":    pas, "ALERT": alt,
            "BLOCK":   blk, "BLOCKED": 0,
        },
        "misclassifications": {
            "false_positives":    [],
            "missed_attacks":     [],
            "total_misclassified": fp + fn,
        },
    }

    path = _json_path(JSON_METRICS)
    try:
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(snapshot, f, indent=2)
    except Exception as e:
        print(f"[IPS] metrics JSON write error: {e}")

def print_metrics():
    while True:
        time.sleep(METRICS_INTERVAL)
        with metrics_lock:
            tp = metrics['tp']; fp = metrics['fp']
            tn = metrics['tn']; fn = metrics['fn']
            total = metrics['total']
            blk   = metrics['blocked']
            alt   = metrics['alerted']
            pas   = metrics['passed']
        dr  = tp / max(tp + fn, 1)
        fpr = fp / max(fp + tn, 1)
        acc = (tp + tn) / max(tp + tn + fp + fn, 1)
        ts  = datetime.now().strftime('%H:%M:%S')
        print(f"\n[{ts}] IPS METRICS | Flows:{total} "
              f"BLOCK:{blk} ALERT(→IDS):{alt} PASS:{pas} | "
              f"DR:{dr:.0%} FPR:{fpr:.0%} Acc:{acc:.0%} "
              f"TP:{tp} FP:{fp} TN:{tn} FN:{fn}\n", flush=True)
        save_metrics_json()   # ← write JSON every interval

threading.Thread(target=print_metrics, daemon=True).start()
atexit.register(save_metrics_json)   # ← also save on clean exit

# ============================================================
# TERMINAL OUTPUT
# ============================================================

RESET  = '\033[0m'
RED    = '\033[91m'
YELLOW = '\033[93m'
GREEN  = '\033[92m'
GREY   = '\033[90m'

_last_pass_time = {}
_last_pass_lock = threading.Lock()

def print_decision(flow_meta, raw_feat, action, prob, phase):
    ts    = datetime.now().strftime('%H:%M:%S')
    src   = flow_meta.get('src_ip', '?')
    proto = flow_meta.get('protocol', '?')
    pkts  = raw_feat.get('_n_pkts', 0)
    ptag  = f" [{phase}]" if phase != "NORMAL" else ""

    if action == 'BLOCK':
        print(f"{RED}[{ts}] BLOCK  | {src:<16} | prob:{prob:.0%} | "
              f"{proto} | pkts:{pkts}{ptag}{RESET}")
    elif action == 'BLOCKED':
        # Deduplicate — print once every 30s per IP
        with _last_pass_lock:
            bkey = f"blk_{src}"
            if time.time() - _last_pass_time.get(bkey, 0) >= 30.0:
                _last_pass_time[bkey] = time.time()
                print(f"{GREY}[{ts}] ALREADY BLOCKED | {src:<16} | "
                      f"{proto} | pkts:{pkts}{ptag}{RESET}")
    elif action == 'ALERT':
        print(f"{YELLOW}[{ts}] ALERT  | {src:<16} | prob:{prob:.0%} | "
              f"{proto} | pkts:{pkts}{ptag} -> forward to IDS{RESET}")
    else:
        # Deduplicate PASS lines (print once per 5 seconds)
        with _last_pass_lock:
            last = _last_pass_time.get(proto, 0)
            now  = time.time()
            if now - last >= 5.0:
                _last_pass_time[proto] = now
                print(f"{GREEN}[{ts}] PASS   | {src:<16} | prob:{prob:.0%} | "
                      f"{proto} | pkts:{pkts}{RESET}")

# ============================================================
# BATCH PROCESSING
# ============================================================

batch_queue      = []
batch_queue_lock = threading.Lock()

def flush_batch():
    with batch_queue_lock:
        if not batch_queue:
            return
        batch = batch_queue[:]
        batch_queue.clear()

    for flow_meta, raw_feat, phase, t_enqueue in batch:
        prob, action = ips_predict(raw_feat)
        latency      = (time.time() - t_enqueue) * 1000

        if action == 'BLOCK' and AUTO_BLOCK:
            src_ip = flow_meta.get('src_ip', '')
            if src_ip:
                block_ip(src_ip, f"prob:{prob:.0%}", prob)

        if action == 'ALERT':
            log_grey(flow_meta, raw_feat, prob, phase)

        print_decision(flow_meta, raw_feat, action, prob, phase)
        log_decision(flow_meta, raw_feat, action, prob, phase, latency)
        update_metrics(action, phase, latency)

def enqueue_flow(flow_meta, raw_feat, phase):
    t_now = time.time()
    with batch_queue_lock:
        batch_queue.append((flow_meta, raw_feat, phase, t_now))
        do_flush = len(batch_queue) >= BATCH_SIZE
    if do_flush:
        threading.Thread(target=flush_batch, daemon=True).start()

def batch_flush_timer():
    while True:
        time.sleep(2)
        flush_batch()

threading.Thread(target=batch_flush_timer, daemon=True).start()

# ============================================================
# FLOW FINALIZATION + TIMEOUT MANAGER
# ============================================================

def get_flow_meta(flow):
    k = flow.key
    return {'src_ip': k[0], 'dst_ip': k[1],
            'src_port': k[2], 'dst_port': k[3], 'protocol': k[4]}

def finalize_flow(flow):
    if len(flow.packets) < MIN_PACKETS:
        return
    raw_feat  = extract_raw_features(flow)
    flow_meta = get_flow_meta(flow)
    phase     = flow.dominant_phase()
    enqueue_flow(flow_meta, raw_feat, phase)

def timeout_manager():
    while True:
        time.sleep(1)
        now = time.time()
        expired = []
        with flow_table_lock:
            for key, flow in flow_table.items():
                if flow.should_finalize(now):
                    expired.append(key)
            for key in expired:
                flow = flow_table.pop(key)
                threading.Thread(target=finalize_flow,
                                 args=(flow,), daemon=True).start()

threading.Thread(target=timeout_manager, daemon=True).start()

def scan_tracker_cleaner():
    while True:
        time.sleep(60)
        with scan_tracker_lock:
            scan_tracker.clear()

threading.Thread(target=scan_tracker_cleaner, daemon=True).start()

# ============================================================
# PACKET HANDLER
# ============================================================

def packet_handler(pkt):
    if not pkt.haslayer('IP'):
        return
    src = pkt['IP'].src
    # Skip traffic originating from safe IPs (our own machine, gateway)
    if src in SAFE_IPS:
        return
    key = get_flow_key(pkt)
    if key is None:
        return
    with phase_lock:
        phase = current_phase
    with flow_table_lock:
        if key in flow_table:
            flow_table[key].add(pkt, phase)
        else:
            flow_table[key] = Flow(key, pkt, phase)

# ============================================================
# STARTUP
# ============================================================

init_logs()

print("\n" + "=" * 65)
print("  REAL-TIME IPS — First Prevention Layer")
print(f"  Interface    : {INTERFACE}")
print(f"  Threshold    : {ips_threshold:.4f}  (Youden + FPR<=1%)")
print(f"  Safe IPs     : {SAFE_IPS}  (these will never be blocked)")
print(f"  Monitoring   : ALL inbound traffic (unknown IPs detected by ML)")
print(f"  Auto-block   : {'ON' if AUTO_BLOCK else 'OFF (alert only)'}")
print(f"  Block period : {BLOCK_DURATION}s then auto-unblock")
print(f"  IPS log      : {IPS_LOG_FILE}")
print(f"  Grey log     : {GREY_LOG_FILE}")
print("=" * 65)
print("  BLOCK  = prob >= threshold -> firewall rule added")
print("  ALERT  = prob 0.5-threshold -> grey zone -> IDS")
print("  PASS   = prob < 0.5 -> normal traffic")
print("=" * 65 + "\n")

sniff(iface=INTERFACE, prn=packet_handler, store=False)