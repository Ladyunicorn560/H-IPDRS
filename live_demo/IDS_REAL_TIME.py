# ============================================================
# REAL-TIME IDS v3 — 80-Feature Offline Model
# Flow Reconstruction + Preprocessing Pipeline at Inference
# models/ folder — bin_models, group_model, group_attack_models
# preproc_objects.pkl — encoders, scaler, feature_selector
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
from collections import defaultdict, deque, Counter
from datetime import datetime
import config  # Centralized laboratory configuration

# Resolve the absolute path of the directory containing this script.
# Done here to avoid NameError: name '__file__' is not defined during atexit shutdown.
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

# ============================================================
# CONFIG (Loading from config.py)
# ============================================================

INTERFACE        = config.INTERFACE
MODELS_DIR       = "models"
PHASE_PORT       = config.IDS_PHASE_PORT
TOP_K            = 3

ACTIVE_TIMEOUT   = config.ACTIVE_TIMEOUT
IDLE_TIMEOUT     = config.IDLE_TIMEOUT
MIN_PACKETS      = config.MIN_PACKETS
BATCH_SIZE       = config.BATCH_SIZE
CONF_THRESHOLD   = 0.55
LOG_FILE         = "ids_log_v3.csv"
JSON_LOG_FILE    = "../ids_log_v3.jsonl"
JSON_METRICS     = "../ids_metrics.json"
METRICS_INTERVAL = 60

SESSION_START    = time.time()

# IP FILTER — monitors ATTACKER_IPS from config.py + any set in env
_kali_env = os.environ.get("KALI_IPS", "")
_env_ips = set(ip.strip() for ip in _kali_env.split(",") if ip.strip())
KALI_IPS = config.ATTACKER_IPS.union(_env_ips)

if KALI_IPS:
    print(f"[IDS] IP filter ACTIVE — monitoring: {sorted(list(KALI_IPS))}")
else:
    print("[IDS] IP filter OFF — analyzing ALL traffic from any source IP")

# Kali phase → expected label (for evaluation)
PHASE_LABEL_MAP = {
    "ATTACK_SYN":      "Neptune_DoS",
    "ATTACK_UDP":      "UDPStorm_DoS",
    "ATTACK_ICMP":     "Smurf_DoS",
    "ATTACK_PORTSCAN": "PortScan_Probe",
    "ATTACK_WEB":      "WebAttack_SQLInjection",
    "ATTACK_AUTH":     "GuessPasswd_R2L",
    "NORMAL":          "Normal",
}

# ============================================================
# LOAD MODELS
# ============================================================

print(f"Loading models from {MODELS_DIR}/...")
bin_models          = joblib.load(f"{MODELS_DIR}/bin_models.pkl")
group_model         = joblib.load(f"{MODELS_DIR}/group_model.pkl")
group_attack_models = joblib.load(f"{MODELS_DIR}/group_attack_models.pkl")
group_encoders      = joblib.load(f"{MODELS_DIR}/group_encoders.pkl")
le_group            = joblib.load(f"{MODELS_DIR}/le_group.pkl")
FEATURE_NAMES       = joblib.load(f"{MODELS_DIR}/feature_list.pkl")
group_classes       = le_group.classes_

print(f"[OK] Models loaded.")
# Extract the exact feature names the model was trained on to prevent mismatch errors
try:
    if hasattr(bin_models[0], 'feature_names_in_'):
        MODEL_FEATURES = list(bin_models[0].feature_names_in_)
    else:
        # Fallback for XGBoost boosters
        MODEL_FEATURES = bin_models[0].get_booster().feature_names
    print(f"   Model expects {len(MODEL_FEATURES)} features.")
except Exception as e:
    print(f"   [!] Could not extract feature names from model: {e}")
    MODEL_FEATURES = FEATURE_NAMES   # fallback to the pickle list

# ============================================================
# LOAD PREPROCESSING PIPELINE
# ============================================================

print("Loading preprocessing pipeline (preproc_objects.pkl)...")
with open("preproc_objects.pkl", "rb") as f:
    preproc = pickle.load(f)

encoders         = preproc['encoders']       # label/onehot/freq encoders
scalers          = preproc['scaler']         # imputer + RobustScaler
feature_selector = preproc['feature_selector']  # selected feature names

SELECTED_FEATURES = feature_selector['feature_names']
imputer           = scalers['imputer']
scaler            = scalers['scaler']

print(f"[OK] Preprocessing loaded.")
print(f"   Selected features : {len(SELECTED_FEATURES)}")

# ============================================================
# STRUCTURED LOGGER
# ============================================================

log_lock      = threading.Lock()
json_log_lock = threading.Lock()

# ── JSON log: in-memory list, flushed periodically ──────────────
_json_entries      = []
_json_entries_lock = threading.Lock()

def _json_log_path():
    """Resolve JSON log path relative to this script's location."""
    return os.path.normpath(os.path.join(CURRENT_DIR, JSON_LOG_FILE))

def _json_metrics_path():
    return os.path.normpath(os.path.join(CURRENT_DIR, JSON_METRICS))

def append_json_log(entry: dict):
    """Append one flow entry to the JSON log as a JSONL line (fast, no re-read)."""
    path = _json_log_path()
    # JSONL format: one JSON object per line → no lock needed per append
    # The dashboard's safe_json_load will handle both [] and JSONL formats
    with json_log_lock:
        with open(path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(entry, default=str) + '\n')

def init_log():
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'timestamp', 'src_ip', 'dst_ip', 'src_port', 'dst_port',
                'protocol', 'duration', 'total_packets', 'total_bytes',
                'packet_rate', 'byte_rate', 'syn_rate',
                'is_attack', 'attack_group', 'attack_type', 'confidence',
                'kali_phase', 'correct', 'latency_ms'
            ])
    # Initialize JSON log as empty file (JSONL format — one entry per line)
    path = _json_log_path()
    if not os.path.exists(path):
        open(path, 'w').close()   # empty file, JSONL lines will be appended

def log_result(flow_meta, raw_feat, result, kali_phase, latency_ms):
    is_attack, group, attack_type, conf = result
    expected_attack = (kali_phase != "NORMAL")
    correct = (is_attack and expected_attack) or (not is_attack and not expected_attack)
    ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    with log_lock:
        with open(LOG_FILE, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                ts,
                flow_meta.get('src_ip',''), flow_meta.get('dst_ip',''),
                flow_meta.get('src_port',''), flow_meta.get('dst_port',''),
                flow_meta.get('protocol',''),
                round(raw_feat.get('dur', 0), 4),
                raw_feat.get('_n_pkts', 0),
                raw_feat.get('_total_bytes', 0),
                round(raw_feat.get('packet_rate', 0), 4),
                round(raw_feat.get('byte_rate', raw_feat.get('rate', 0)), 4),
                round(raw_feat.get('_syn_rate', 0), 4),
                int(is_attack), group, attack_type,
                round(conf, 4), kali_phase, correct,
                round(latency_ms, 2)
            ])

    # ── Build dashboard-compatible JSON entry ──────────────────
    json_entry = {
        "timestamp":          ts,
        "timestamp_epoch":    time.time(),
        "flow": {
            "src_ip":   flow_meta.get('src_ip', ''),
            "dst_ip":   flow_meta.get('dst_ip', ''),
            "src_port": flow_meta.get('src_port', 0),
            "dst_port": flow_meta.get('dst_port', 0),
            "protocol": flow_meta.get('protocol', ''),
        },
        "metrics": {
            "duration_s":     round(raw_feat.get('dur', 0), 4),
            "total_packets":  raw_feat.get('_n_pkts', 0),
            "total_bytes":    raw_feat.get('_total_bytes', 0),
            "packet_rate":    round(raw_feat.get('packet_rate', 0), 4),
            "byte_rate":      round(raw_feat.get('byte_rate', raw_feat.get('rate', 0)), 4),
            "syn_rate":       round(raw_feat.get('_syn_rate', 0), 4),
        },
        "detection": {
            "is_attack":           bool(is_attack),
            "attack_group":        group,
            "attack_type":         attack_type,
            "confidence":          round(conf, 4),
            "detection_latency_ms": round(latency_ms, 2),
        },
        "validation": {
            "kali_phase":         kali_phase,
            "expected_type":      PHASE_LABEL_MAP.get(kali_phase, 'Normal'),
            "correct_prediction": correct,
        },
    }
    threading.Thread(target=append_json_log, args=(json_entry,), daemon=True).start()

# ============================================================
# PHASE RECEIVER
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
                                print(f"[Phase] → {current_phase}")
                    except:
                        pass
        except:
            pass
        print("[Phase] Kali disconnected.")

threading.Thread(target=phase_server, daemon=True).start()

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
        counts = Counter(self.phases)
        # If any attack phase has significant presence, prefer it over NORMAL
        attack_count = sum(v for k, v in counts.items() if k != 'NORMAL')
        normal_count = counts.get('NORMAL', 0)
        total = len(self.phases)
        # If >20% of packets were during an attack phase, report as attack phase
        if attack_count > 0 and attack_count / total >= 0.2:
            # Return most common attack phase
            attack_phases = {k: v for k, v in counts.items() if k != 'NORMAL'}
            return max(attack_phases, key=attack_phases.get)
        return counts.most_common(1)[0][0]

    def should_finalize(self, now):
        return (now - self.last_time  >= IDLE_TIMEOUT or
                now - self.start_time >= ACTIVE_TIMEOUT)

flow_table      = {}
flow_table_lock = threading.Lock()

# Port scan tracker: counts distinct dports per (src,dst) over time
scan_tracker      = defaultdict(set)   # (src,dst) → set of dports seen
scan_tracker_lock = threading.Lock()

def get_flow_key(pkt):
    if not pkt.haslayer('IP'):
        return None
    src, dst = pkt['IP'].src, pkt['IP'].dst
    if pkt.haslayer('TCP'):
        tcp = pkt['TCP']
        is_pure_syn = (int(tcp.flags) & 0x17) == 0x02
        if is_pure_syn:
            # Track distinct dports for port scan detection
            with scan_tracker_lock:
                scan_tracker[(src, dst)].add(tcp.dport)
            # Group all SYN floods to same key (ignore sport, keep dport)
            # This means port 80 flood = one key, port scan = many keys
            return (src, dst, 0, tcp.dport, 'TCP_FLOOD')
        return (src, dst, tcp.sport, tcp.dport, 'TCP')
    elif pkt.haslayer('UDP'):
        return (src, dst, 0, 0, 'UDP')
    elif pkt.haslayer('ICMP'):
        return (src, dst, 0, 0, 'ICMP')
    return (src, dst, 0, 0, str(pkt['IP'].proto))

# ============================================================
# FEATURE EXTRACTION — 80 raw features (same as training)
# ============================================================

def safe(val, default=0.0):
    try:
        v = float(val)
        return v if np.isfinite(v) else default
    except:
        return default

def extract_raw_features(flow):
    """Extract all raw features from a flow — same logic as training pipeline."""
    window = flow.packets
    n      = len(window)
    t0     = flow.start_time
    t1     = flow.last_time
    dur    = max(t1 - t0, 1e-6)

    src_ref  = window[0]['IP'].src if window[0].haslayer('IP') else ''
    fwd_pkts = [p for p in window if p.haslayer('IP') and p['IP'].src == src_ref]
    bwd_pkts = [p for p in window if p.haslayer('IP') and p['IP'].src != src_ref]

    fwd_lens  = [len(p) for p in fwd_pkts] or [0]
    bwd_lens  = [len(p) for p in bwd_pkts] or [0]
    all_lens  = [len(p) for p in window]

    src_bytes = sum(fwd_lens)
    dst_bytes = sum(bwd_lens)
    total_b   = src_bytes + dst_bytes

    fwd_times = [float(p.time) for p in fwd_pkts]
    fwd_iats  = [fwd_times[i+1]-fwd_times[i]
                 for i in range(len(fwd_times)-1)] or [0.0]
    all_times = [float(p.time) for p in window]
    all_iats  = [all_times[i+1]-all_times[i]
                 for i in range(len(all_times)-1)] or [0.0]

    tcp_pkts    = [p for p in window if p.haslayer('TCP')]
    syn_pkts    = [p for p in tcp_pkts if p['TCP'].flags & 0x02]
    ack_pkts    = [p for p in tcp_pkts if p['TCP'].flags & 0x10]
    rst_pkts    = [p for p in tcp_pkts if p['TCP'].flags & 0x04]
    synack_pkts = [p for p in tcp_pkts if (p['TCP'].flags & 0x12) == 0x12]
    syn_cnt     = len(syn_pkts)
    rst_cnt     = len(rst_pkts)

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

    pkt_rate  = n         / dur
    sload_val = src_bytes / dur
    dload_val = dst_bytes / dur
    rate_val  = total_b   / dur

    fwd_min  = min(fwd_lens); fwd_max  = max(fwd_lens)
    fwd_mean = float(np.mean(fwd_lens)); fwd_std = float(np.std(fwd_lens))
    bwd_min  = min(bwd_lens); bwd_max  = max(bwd_lens)
    bwd_mean = float(np.mean(bwd_lens)) if bwd_lens != [0] else 0.0
    min_pkt  = min(all_lens); max_pkt  = max(all_lens)
    mean_pkt = float(np.mean(all_lens)); var_pkt = float(np.var(all_lens))

    syn_t    = float(syn_pkts[0].time)    if syn_pkts    else None
    synack_t = float(synack_pkts[0].time) if synack_pkts else None
    ack_t    = float(ack_pkts[0].time)    if ack_pkts    else None
    tcprtt   = (ack_t    - syn_t)    if (ack_t    and syn_t)    else 0.0
    synack_v = (synack_t - syn_t)    if (synack_t and syn_t)    else 0.0
    ackdat_v = (ack_t    - synack_t) if (ack_t    and synack_t) else 0.0

    bwd_times  = [float(p.time) for p in bwd_pkts]
    bwd_iats   = [bwd_times[i+1]-bwd_times[i]
                  for i in range(len(bwd_times)-1)] or [0.0]

    rerror_rate  = rst_cnt / max(n, 1)
    serror_rate  = syn_cnt / max(n, 1)
    total_err    = rerror_rate + serror_rate
    byte_ratio   = src_bytes / max(dst_bytes, 1)

    # service/host diversity (approximated within this flow)
    srv_count_val      = len(dst_ports)
    same_srv_rate_val  = dst_ports.count(dst_port_val) / max(len(dst_ports), 1)
    diff_srv_rate_val  = 1.0 - same_srv_rate_val
    host_diversity_val = len(set(dst_ports)) / max(len(dst_ports), 1)
    service_freq_val   = len(set(dst_ports)) / max(n, 1)

    # Raw feature dict — names match training column names exactly
    raw = {
        'duration':                      safe(dur),
        'src_bytes':                     safe(src_bytes),
        'dst_bytes':                     safe(dst_bytes),
        'land':                          0.0,
        'wrong_fragment':                0.0,
        'urgent':                        0.0,
        'hot':                           0.0,
        'num_failed_logins':             0.0,
        'logged_in':                     safe(1 if (ack_pkts and not syn_pkts) else 0),
        'num_compromised':               0.0,
        'root_shell':                    0.0,
        'su_attempted':                  0.0,
        'num_root':                      0.0,
        'num_file_creations':            0.0,
        'num_shells':                    0.0,
        'num_access_files':              0.0,
        'num_outbound_cmds':             0.0,
        'count':                         safe(n),
        'srv_count':                     safe(srv_count_val),
        'serror_rate':                   safe(serror_rate),
        'srv_serror_rate':               safe(serror_rate),
        'rerror_rate':                   safe(rerror_rate),
        'srv_rerror_rate':               safe(rerror_rate),
        'same_srv_rate':                 safe(same_srv_rate_val),
        'diff_srv_rate':                 safe(diff_srv_rate_val),
        'srv_diff_host_rate':            safe(host_diversity_val),
        'dst_host_count':                safe(n),
        'dst_host_srv_count':            safe(srv_count_val),
        'dst_host_same_srv_rate':        safe(same_srv_rate_val),
        'dst_host_diff_srv_rate':        safe(diff_srv_rate_val),
        'dst_host_same_src_port_rate':   safe(same_srv_rate_val),
        'dst_host_srv_diff_host_rate':   safe(host_diversity_val),
        'dst_host_serror_rate':          safe(serror_rate),
        'dst_host_srv_serror_rate':      safe(serror_rate),
        'dst_host_rerror_rate':          safe(rerror_rate),
        'dst_host_srv_rerror_rate':      safe(rerror_rate),
        # Engineered features (same as create_ids_features)
        'byte_ratio':                    safe(byte_ratio),
        'packet_rate':                   safe(pkt_rate),
        'total_error_rate':              safe(total_err),
        'srv_total_error_rate':          safe(total_err),
        'host_diversity':                safe(host_diversity_val),
        'host_error_pattern':            safe(total_err),
        'same_service_pattern':          safe(same_srv_rate_val * srv_count_val),
        'different_service_pattern':     safe(diff_srv_rate_val * n),
        'security_flags':                0.0,
        'access_pattern':                0.0,
        # CICIDS2017-style features
        'Destination Port':              safe(dst_port_val),
        'Flow Duration':                 safe(dur * 1e6),
        'Total Length of Fwd Packets':   safe(src_bytes),
        'Total Length of Bwd Packets':   safe(dst_bytes),
        'Fwd Packet Length Max':         safe(fwd_max),
        'Fwd Packet Length Min':         safe(fwd_min),
        'Fwd Packet Length Mean':        safe(fwd_mean),
        'Fwd Packet Length Std':         safe(fwd_std),
        'Bwd Packet Length Max':         safe(bwd_max),
        'Bwd Packet Length Min':         safe(bwd_min),
        'Bwd Packet Length Mean':        safe(bwd_mean),
        'Flow IAT Max':                  safe(max(all_iats)),
        'Fwd IAT Total':                 safe(sum(fwd_iats)),
        'Fwd IAT Mean':                  safe(np.mean(fwd_iats)),
        'Fwd IAT Max':                   safe(max(fwd_iats)),
        'Fwd IAT Min':                   safe(min(fwd_iats)),
        'Min Packet Length':             safe(min_pkt),
        'Max Packet Length':             safe(max_pkt),
        'Packet Length Mean':            safe(mean_pkt),
        'Packet Length Variance':        safe(var_pkt),
        'Init_Win_bytes_forward':        safe(init_win_fwd),
        'Init_Win_bytes_backward':       safe(init_win_bwd),
        'Subflow Fwd Bytes':             safe(src_bytes // 2),
        'Subflow Bwd Bytes':             safe(dst_bytes // 2),
        # NSL-KDD style features
        'dur':                           safe(dur),
        'sbytes':                        safe(src_bytes),
        'dbytes':                        safe(dst_bytes),
        'sttl':                          safe(sttl_val),
        'dttl':                          safe(dttl_val),
        'sloss':                         safe(rst_cnt),
        'dinpkt':                        safe(np.mean(bwd_iats)),
        'sinpkt':                        safe(np.mean(fwd_iats)),
        'sload':                         safe(sload_val),
        'dload':                         safe(dload_val),
        'spkts':                         safe(len(fwd_pkts)),
        'dpkts':                         safe(len(bwd_pkts)),
        'smean':                         safe(fwd_mean),
        'dmean':                         safe(bwd_mean),
        'rate':                          safe(rate_val),
        'tcprtt':                        safe(tcprtt),
        'synack':                        safe(synack_v),
        'ackdat':                        safe(ackdat_v),
        'ct_srv_dst':                    safe(srv_count_val),
        'ct_state_ttl':                  safe(len(set(ttls)) if ttls else 1),
        # zero-fill training-only stats
        'attack_freq':                   0.0,
        'label':                         0.0,
        'Label_freq':                    0.0,
        'flag_freq':                     safe(len(set(p['TCP'].flags for p in tcp_pkts)) if tcp_pkts else 0),
        'service_freq':                  safe(service_freq_val),
        'ï»¿id':                         0.0,
    }

    # Store summary stats for logging and raw overrides
    raw['_n_pkts']      = n
    raw['_total_bytes'] = total_b
    raw['_syn_rate']    = syn_cnt / dur
    raw['_proto']       = flow.key[4]        # TCP_FLOOD / UDP / ICMP / TCP
    raw['_n_dports']    = len(set(dst_ports)) # distinct destination ports
    raw['_src_ip']      = flow.key[0]
    raw['_dst_ip']      = flow.key[1]
    # Also store dst_port for web/auth overrides
    raw['Destination Port'] = dst_port_val

    return raw

# ============================================================
# APPLY PREPROCESSING PIPELINE
# ============================================================

def apply_preprocessing(raw_feat):
    """Apply same encoders + imputer + scaler used during training."""
    # Build a single-row DataFrame with raw features
    # Drop internal underscore keys used for logging
    feat = {k: v for k, v in raw_feat.items() if not k.startswith('_')}
    df   = pd.DataFrame([feat])

    # Apply categorical encoders (freq maps for protocol/service/flag)
    for col, fmap in encoders.get('freq_maps', {}).items():
        if col in df.columns:
            df[col + '_freq'] = df[col].astype(str).map(fmap).fillna(0.0)
            df.drop(columns=[col], inplace=True)
        else:
            df[col + '_freq'] = 0.0

    for col, mapping in encoders.get('label_encoders', {}).items():
        if col in df.columns:
            df[col + '_enc'] = df[col].astype(str).map(mapping).fillna(-1).astype(int)
            df.drop(columns=[col], inplace=True)
        else:
            df[col + '_enc'] = -1

    for col, onehot_cols in encoders.get('onehot_cols', {}).items():
        for c in onehot_cols:
            df[c] = 0   # unknown category → all zeros
        if col in df.columns:
            df.drop(columns=[col], inplace=True)

    # Ensure all selected features exist
    for feat_name in SELECTED_FEATURES:
        if feat_name not in df.columns:
            df[feat_name] = 0.0

    # Select only the features the model was trained on
    df = df[SELECTED_FEATURES]
    df = df.fillna(0.0)
    df.replace([np.inf, -np.inf], 0.0, inplace=True)

    # Apply imputer then scaler
    arr = imputer.transform(df)
    arr = scaler.transform(arr)

    return pd.DataFrame(arr, columns=SELECTED_FEATURES)

# ============================================================
# HIERARCHICAL PREDICTION
# ============================================================

def predict_one(raw_feat):
    t_start = time.time()

    # Raw feature overrides — protocol-level facts before any scaling
    syn_rate  = raw_feat.get('_syn_rate', 0)
    n_pkts    = raw_feat.get('_n_pkts', 0)
    dur       = max(raw_feat.get('dur', 1), 1e-6)
    pkt_rate  = n_pkts / dur
    proto     = raw_feat.get('_proto', '')
    n_dports  = raw_feat.get('_n_dports', 1)

    # SYN flood: many SYN packets per second
    if syn_rate > 10.0:
        return 1, 'DoS', 'Neptune_DoS', 1.0

    # UDP flood: high packet rate, UDP protocol, no TCP
    if proto == 'UDP' and pkt_rate > 50.0:
        return 1, 'DoS', 'UDPStorm_DoS', 1.0

    # ICMP flood: high packet rate, ICMP protocol
    if proto == 'ICMP' and pkt_rate > 20.0:
        return 1, 'DoS', 'Smurf_DoS', 1.0

    # Port scan: check global scan_tracker for many distinct dports from this src→dst
    src_ip = raw_feat.get('_src_ip', '')
    dst_ip = raw_feat.get('_dst_ip', '')
    if src_ip and dst_ip:
        with scan_tracker_lock:
            n_scanned_ports = len(scan_tracker.get((src_ip, dst_ip), set()))
        if n_scanned_ports > 15:
            return 1, 'Probe', 'PortScan_Probe', 1.0

    # Web attack: TCP to port 80 with high packet rate (not SYN flood)
    dport_val = int(raw_feat.get('Destination Port', 0))
    if proto in ('TCP', 'TCP_FLOOD') and dport_val == 80 and pkt_rate > 3.0 and syn_rate <= 10.0:
        return 1, 'Web', 'WebAttack_SQLInjection', 0.85

    # Auth brute-force: TCP to port 22 with repeated connections
    if proto == 'TCP' and dport_val == 22 and pkt_rate > 1.0:
        return 1, 'R2L', 'GuessPasswd_R2L', 0.85

    # Apply preprocessing pipeline
    try:
        x = apply_preprocessing(raw_feat)
    except Exception as e:
        return 0, 'Normal', f'PreprocessError: {e}', 0.0

    # Align features with what the model expects (fixes mismatch error)
    if 'MODEL_FEATURES' in globals() and MODEL_FEATURES:
        # Reorder columns to match model training, fill missing with 0, drop extras
        x = x.reindex(columns=MODEL_FEATURES, fill_value=0.0)

    # Level 1 — binary
    bin_votes = np.array([m.predict(x.values)[0] for m in bin_models])
    is_attack = int(np.round(bin_votes.mean()))

    if is_attack == 0:
        return 0, 'Normal', 'Normal', 1.0

    # Level 2 — group
    group_probs = group_model.predict_proba(x.values)[0]
    topk_idx    = np.argsort(group_probs)[-TOP_K:][::-1]
    topk_groups = group_classes[topk_idx]

    for grp in topk_groups:
        if grp not in group_attack_models:
            continue
        pred = group_encoders[grp].inverse_transform(
            group_attack_models[grp].predict(x.values)
        )[0]
        conf = float(group_probs[topk_idx[0]])
        if conf < CONF_THRESHOLD:
            return 0, 'Normal', 'Normal (low conf)', conf
        return 1, grp, pred, conf

    return 1, topk_groups[0], 'Unknown', float(group_probs[topk_idx[0]])

# ============================================================
# BATCH INFERENCE QUEUE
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
        t_start  = time.time()
        result   = predict_one(raw_feat)
        latency  = (time.time() - t_enqueue) * 1000
        print_result(flow_meta, raw_feat, result, phase)
        log_result(flow_meta, raw_feat, result, phase, latency)
        update_metrics(result, phase, latency)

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
# FINALIZE FLOW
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

# ============================================================
# FLOW TIMEOUT MANAGER
# ============================================================

def timeout_manager():
    while True:
        time.sleep(1)
        now     = time.time()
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
    """Clear scan tracker every 60s so port scan state doesn't persist forever."""
    while True:
        time.sleep(60)
        with scan_tracker_lock:
            scan_tracker.clear()

threading.Thread(target=scan_tracker_cleaner, daemon=True).start()

# ============================================================
# LIVE METRICS
# ============================================================

metrics = {
    'total': 0, 'attacks': 0, 'normals': 0,
    'tp': 0, 'fp': 0, 'tn': 0, 'fn': 0,
    'group_counts': defaultdict(int),
    'type_counts':  defaultdict(int),
    'latency_sum':  0.0,
}
metrics_lock = threading.Lock()

def update_metrics(result, phase, latency=0.0):
    is_attack, group, attack_type, conf = result
    expected = (phase != "NORMAL")
    with metrics_lock:
        metrics['total'] += 1
        metrics['latency_sum'] += latency
        if is_attack:
            metrics['attacks'] += 1
            metrics['group_counts'][group] += 1
            metrics['type_counts'][attack_type] += 1
            metrics['tp' if expected else 'fp'] += 1
        else:
            metrics['normals'] += 1
            metrics['tn' if not expected else 'fn'] += 1

def save_metrics_json():
    """Save current metrics snapshot as ids_metrics.json (dashboard format)."""
    with metrics_lock:
        tp    = metrics['tp']
        fp    = metrics['fp']
        tn    = metrics['tn']
        fn    = metrics['fn']
        total = metrics['total']
        atk   = metrics['attacks']
        nrm   = metrics['normals']
        gc    = dict(metrics['group_counts'])
        tc    = dict(metrics['type_counts'])
        lsum  = metrics.get('latency_sum', 0.0)

    elapsed = round(time.time() - SESSION_START, 2)
    dr   = tp / max(tp + fn, 1)
    fpr  = fp / max(fp + tn, 1)
    acc  = (tp + tn) / max(total, 1)
    prec = tp / max(tp + fp, 1)
    f1   = 2 * prec * dr / max(prec + dr, 1e-9)
    fps  = total / max(elapsed, 1)
    avg_lat = lsum / max(total, 1)

    top_types  = sorted(tc.items(), key=lambda x: -x[1])[:10]
    top_groups = sorted(gc.items(), key=lambda x: -x[1])[:6]

    snapshot = {
        "timestamp":   datetime.now().isoformat(),
        "summary": {
            "total_flows":    total,
            "attack_flows":   atk,
            "normal_flows":   nrm,
            "elapsed_seconds": elapsed,
        },
        "performance_metrics": {
            "detection_rate":      round(dr,   4),
            "false_positive_rate": round(fpr,  4),
            "accuracy":            round(acc,  4),
            "precision":           round(prec, 4),
            "f1_score":            round(f1,   4),
        },
        "confusion_matrix": {
            "true_positives":  tp,
            "false_positives": fp,
            "true_negatives":  tn,
            "false_negatives": fn,
        },
        "throughput": {
            "flows_per_second": round(fps, 2),
        },
        "latency": {
            "average_ms": round(avg_lat, 2)
        },
        "top_attack_types":  [{"attack_type": a, "count": c} for a, c in top_types],
        "top_attack_groups": [{"group": g, "count": c} for g, c in top_groups],
    }

    path = _json_metrics_path()
    try:
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(snapshot, f, indent=2)
    except Exception as e:
        print(f"[IDS] metrics JSON write error: {e}")

def print_metrics():
    while True:
        time.sleep(METRICS_INTERVAL)
        with metrics_lock:
            tp    = metrics['tp']
            fp    = metrics['fp']
            tn    = metrics['tn']
            fn    = metrics['fn']
            total = metrics['total']
            top   = sorted(metrics['type_counts'].items(), key=lambda x: -x[1])[:3]
        dr  = tp / max(tp + fn, 1)
        fpr = fp / max(fp + tn, 1)
        acc = (tp + tn) / max(tp + tn + fp + fn, 1)
        top_str = "  ".join(f"{a}:{c}" for a, c in top)
        ts = datetime.now().strftime('%H:%M:%S')
        print(f"\n[{ts}] METRICS | Flows:{total} DR:{dr:.0%} FPR:{fpr:.0%} Acc:{acc:.0%} TP:{tp} FP:{fp} TN:{tn} FN:{fn} | {top_str}\n", flush=True)
        save_metrics_json()   # ← write JSON snapshot every interval


threading.Thread(target=print_metrics, daemon=True).start()
atexit.register(save_metrics_json)  # ← also save on clean exit

# ============================================================
# TERMINAL OUTPUT
# ============================================================

COLORS = {
    'DoS':    '\033[91m', 'Probe': '\033[93m',
    'R2L':    '\033[95m', 'Web':   '\033[94m',
    'Bot':    '\033[91m', 'U2R':   '\033[91m',
}
RESET = '\033[0m'
GREEN = '\033[92m'
YELLOW = '\033[93m'

# Deduplication: track last MISSED print time per phase to avoid spam
_last_missed_phase = {}
_last_missed_lock  = threading.Lock()

def print_result(flow_meta, raw_feat, result, phase):
    global _last_missed_phase
    is_attack, group, attack_type, conf = result
    ts    = datetime.now().strftime('%H:%M:%S')
    proto = flow_meta.get('protocol', '?')
    pkts  = raw_feat.get('_n_pkts', 0)
    ptag  = f" [Kali:{phase}]" if phase != "NORMAL" else ""

    if is_attack:
        color = COLORS.get(group, '\033[91m')
        print(f"{color}[{ts}] ⚠  ATTACK | {group:<6} | {attack_type:<38} | "
              f"conf:{conf:.0%} | {proto} | pkts:{pkts}{ptag}{RESET}")
    else:
        if phase != "NORMAL":
            # Only print MISSED once every 5 seconds per phase to avoid spam
            with _last_missed_lock:
                last = _last_missed_phase.get(phase, 0)
                now  = time.time()
                if now - last >= 5.0:
                    _last_missed_phase[phase] = now
                    print(f"{YELLOW}[{ts}] ✗  MISSED | Normal predicted"
                          f"{'':20} | {proto} | pkts:{pkts}{ptag}{RESET}")
        else:
            print(f"{GREEN}[{ts}] ✓  Normal"
                  f"{'':44} | {proto} | pkts:{pkts}{RESET}")

# ============================================================
# PACKET HANDLER
# ============================================================

def packet_handler(pkt):
    if not pkt.haslayer('IP'):
        return
    src = pkt['IP'].src
    dst = pkt['IP'].dst

    # If KALI_IPS is non-empty, only process packets to/from those IPs
    if KALI_IPS and src not in KALI_IPS and dst not in KALI_IPS:
        return   # ignore traffic unrelated to known attacker IPs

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

init_log()

print("\n" + "="*70)
print("  REAL-TIME IDS v3 — 80-Feature Flow-Based Detection")
print(f"  Interface      : {INTERFACE}")
print(f"  Models         : {MODELS_DIR}/  ({len(FEATURE_NAMES)} features)")
print(f"  Preprocessing  : preproc_objects.pkl applied at inference")
print(f"  Active timeout : {ACTIVE_TIMEOUT}s  |  Idle: {IDLE_TIMEOUT}s")
print(f"  Min packets    : {MIN_PACKETS}  |  Conf threshold: {CONF_THRESHOLD}")
print(f"  Kali IP filter : {KALI_IPS}")
print(f"  Log file       : {LOG_FILE}")
print("="*70 + "\n")

sniff(iface=INTERFACE, prn=packet_handler, store=False)