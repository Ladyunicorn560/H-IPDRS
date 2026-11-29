from flask import Flask, jsonify, request, render_template
import json, os, time, uuid
from collections import Counter
from datetime import datetime

app = Flask(__name__)

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "..", "")   # outer Dashboard_imp folder
STATIC_DIR = os.path.join(BASE_DIR, "static")
CAPTURE_MANIFEST = os.path.join(BASE_DIR, "..", "capture_manifest.json")

def data_path(fname):
    return os.path.join(BASE_DIR, "..", fname)

def ensure_json_file(path, default):
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(default, f, indent=2)

def normalize_web_path(path):
    if not path:
        return ""
    norm = str(path).replace("\\", "/")
    if norm.startswith("/static/"):
        return norm
    if norm.startswith("static/"):
        return "/" + norm
    if os.path.isabs(path):
        try:
            rel = os.path.relpath(path, STATIC_DIR).replace("\\", "/")
            if not rel.startswith(".."):
                return f"/static/{rel}"
        except ValueError:
            pass
    return norm

def load_capture_manifest():
    ensure_json_file(CAPTURE_MANIFEST, [])
    try:
        with open(CAPTURE_MANIFEST, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []

def save_capture_manifest(entries):
    with open(CAPTURE_MANIFEST, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2)

def enrich_capture_entry(entry):
    item = dict(entry)
    item["id"] = item.get("id") or str(uuid.uuid4())
    item["title"] = item.get("title") or "Untitled capture"
    item["component"] = item.get("component", "Dashboard")
    item["kind"] = item.get("kind", "dashboard")
    item["phase"] = item.get("phase", "UNSPECIFIED")
    item["timestamp"] = item.get("timestamp") or datetime.now().isoformat(timespec="seconds")
    item["notes"] = item.get("notes", "")
    item["tags"] = item.get("tags", [])
    item["image_path"] = item.get("image_path", "")
    item["web_path"] = item.get("web_path") or normalize_web_path(item.get("image_path", ""))
    return item

# ─── Friendly names ────────────────────────────────────────────
ATTACK_FRIENDLY = {
    "Neptune_DoS":              "SYN Flood",
    "UDPStorm_DoS":             "UDP Storm",
    "Smurf_DoS":                "ICMP Smurf Flood",
    "DoS_Hulk":                 "HTTP Hulk DoS",
    "DoS_GoldenEye":            "GoldenEye DoS",
    "DoS_Slowloris":            "Slowloris DoS",
    "DoS_SlowHTTPTest":         "SlowHTTP DoS",
    "DDoS_Attack":              "DDoS",
    "PortScan_Probe":           "Port Scan",
    "Satan_Probe":              "Satan Probe",
    "IPSweep_Probe":            "IP Sweep",
    "Nmap_Probe":               "Nmap Scan",
    "Reconnaissance_Probe":     "Reconnaissance",
    "WebAttack_SQLInjection":   "SQL Injection",
    "WebAttack_XSS":            "XSS Attack",
    "WebAttack_BruteForce":     "Web Brute Force",
    "GuessPasswd_R2L":          "Password Brute Force",
    "FTPWrite_R2L":             "FTP Write Attack",
    "Bot_Attack":               "Botnet Activity",
    "Backdoor_Attack":          "Backdoor",
    "Shellcode_Attack":         "Shellcode Exploit",
    "Rootkit_U2R":              "Rootkit",
    "BufferOverflow_U2R":       "Buffer Overflow",
    "Normal (low conf)":        "Normal",
    "Normal":                   "Normal",
    "SYN_Flood":                "SYN Flood",
}

GROUP_META = {
    "DoS":    {"severity": "Critical", "color": "#EF4444", "score": 0.90},
    "U2R":    {"severity": "Critical", "color": "#FF0066", "score": 1.00},
    "Bot":    {"severity": "High",     "color": "#F97316", "score": 0.80},
    "Web":    {"severity": "High",     "color": "#F59E0B", "score": 0.65},
    "R2L":    {"severity": "Medium",   "color": "#EAB308", "score": 0.55},
    "Probe":  {"severity": "Low",      "color": "#3B82F6", "score": 0.40},
    "Normal": {"severity": "Safe",     "color": "#10B981", "score": 0.00},
}

PROTO_FRIENDLY = {
    "TCP_FLOOD": "TCP (Flood)",
    "UDP":       "UDP",
    "ICMP":      "ICMP",
    "TCP":       "TCP",
}

def safe_json_load(filepath):
    """
    Load a JSON log that may be:
      1. Standard JSON array  [ {...}, {...} ]          (old format)
      2. JSONL / newline-delimited  one object per line (new real-time format)
      3. Truncated / malformed — recover what we can
    Always returns a list of dicts.
    """
    if not os.path.exists(filepath):
        return []
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        raw = f.read().strip()
    if not raw:
        return []

    # ── 1. Standard JSON array ───────────────────────────────────
    try:
        result = json.loads(raw)
        return result if isinstance(result, list) else [result]
    except json.JSONDecodeError:
        pass

    # ── 2. JSONL — one JSON object per line ──────────────────────
    items = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                items.append(obj)
        except json.JSONDecodeError:
            pass
    if items:
        return items

    # ── 3. Last resort: trim to last valid closing brace ──────────
    last_bracket = raw.rfind("\n  },")
    if last_bracket > 0:
        trimmed = raw[:last_bracket+4] + "\n]"
        try:
            candidate = ("[" + trimmed) if not trimmed.lstrip().startswith("[") else trimmed
            return json.loads(candidate)
        except Exception:
            pass
    return []

def enrich_ids_entry(entry, idx):
    flow   = entry.get("flow", {})
    mets   = entry.get("metrics", {})
    det    = entry.get("detection", {})
    val    = entry.get("validation", {})
    group  = det.get("attack_group", "Normal")
    gmeta  = GROUP_META.get(group, GROUP_META["Normal"])
    atype  = det.get("attack_type", "Normal")
    return {
        "id":            idx,
        "timestamp":     entry.get("timestamp", ""),
        "src_ip":        flow.get("src_ip", ""),
        "dst_ip":        flow.get("dst_ip", ""),
        "src_port":      flow.get("src_port", 0),
        "dst_port":      flow.get("dst_port", 0),
        "protocol":      PROTO_FRIENDLY.get(flow.get("protocol", ""), flow.get("protocol", "")),
        "duration_s":    round(mets.get("duration_s", 0), 2),
        "total_packets": mets.get("total_packets", 0),
        "total_bytes":   mets.get("total_bytes", 0),
        "packet_rate":   round(mets.get("packet_rate", 0), 2),
        "byte_rate":     round(mets.get("byte_rate", 0), 2),
        "syn_rate":      round(mets.get("syn_rate", 0), 2),
        "is_attack":     det.get("is_attack", False),
        "attack_group":  group,
        "attack_type":   ATTACK_FRIENDLY.get(atype, atype),
        "attack_type_raw": atype,
        "confidence":    round(det.get("confidence", 0), 4),
        "latency_ms":    round(det.get("detection_latency_ms", 0), 1),
        "severity":      gmeta["severity"],
        "severity_score": gmeta["score"],
        "severity_color": gmeta["color"],
        "kali_phase":    val.get("kali_phase", "NORMAL"),
        "correct":       val.get("correct_prediction", True),
        "source":        "IDS",
    }

def enrich_ips_entry(entry, idx):
    flow  = entry.get("flow", {})
    mets  = entry.get("metrics", {})
    dec   = entry.get("ips_decision", {})
    val   = entry.get("validation", {})
    action = dec.get("action", "PASS")
    prob   = dec.get("probability", 0)

    # Infer attack group from kali_phase
    phase = val.get("kali_phase", "NORMAL")
    if phase == "NORMAL":
        group = "Normal"
    elif "SYN" in phase:
        group = "DoS"
    elif "UDP" in phase or "ICMP" in phase:
        group = "DoS"
    elif "PORT" in phase:
        group = "Probe"
    elif "WEB" in phase:
        group = "Web"
    elif "AUTH" in phase:
        group = "R2L"
    else:
        group = "Normal"

    gmeta = GROUP_META.get(group, GROUP_META["Normal"])
    return {
        "id":            idx,
        "timestamp":     entry.get("timestamp", ""),
        "src_ip":        flow.get("src_ip", ""),
        "dst_ip":        flow.get("dst_ip", ""),
        "src_port":      flow.get("src_port", 0),
        "dst_port":      flow.get("dst_port", 0),
        "protocol":      PROTO_FRIENDLY.get(flow.get("protocol", ""), flow.get("protocol", "")),
        "duration_s":    round(mets.get("duration_s", 0), 2),
        "total_packets": mets.get("packets", 0),
        "total_bytes":   mets.get("total_bytes", 0),
        "packet_rate":   round(mets.get("packet_rate", 0), 2),
        "syn_rate":      round(mets.get("syn_rate", 0), 2),
        "ips_action":    action,
        "probability":   round(prob, 4),
        "threshold":     round(dec.get("threshold", 0), 4),
        "latency_ms":    round(dec.get("latency_ms", 0), 1),
        "attack_group":  group,
        "attack_type":   ATTACK_FRIENDLY.get(val.get("expected_type", "Normal"), val.get("expected_type", "Normal")),
        "severity":      gmeta["severity"],
        "severity_color": gmeta["color"],
        "kali_phase":    phase,
        "is_attack_expected": val.get("is_attack_expected", False),
        "source":        "IPS",
    }

# ─── Routes ────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/ids-log")
def get_ids_log():
    page  = int(request.args.get("page", 1))
    limit = int(request.args.get("limit", 100))
    try:
        raw = safe_json_load(data_path("ids_log_v3.jsonl"))
        attacks = [enrich_ids_entry(e, i) for i, e in enumerate(raw) if isinstance(e, dict) and e.get("detection", {}).get("is_attack")]
        total = len(attacks)
        start = (page - 1) * limit
        end   = start + limit
        return jsonify({"data": attacks[start:end], "total": total, "page": page, "limit": limit})
    except Exception as ex:
        return jsonify({"error": str(ex)}), 500

@app.route("/api/ips-log")
def get_ips_log():
    page  = int(request.args.get("page", 1))
    limit = int(request.args.get("limit", 100))
    try:
        raw = safe_json_load(data_path("ips_log_v2.jsonl"))
        enriched = [enrich_ips_entry(e, i) for i, e in enumerate(raw) if isinstance(e, dict)]
        total = len(enriched)
        start = (page - 1) * limit
        end   = start + limit
        return jsonify({"data": enriched[start:end], "total": total, "page": page, "limit": limit})
    except Exception as ex:
        return jsonify({"error": str(ex)}), 500

@app.route("/api/recent-alerts")
def recent_alerts():
    """Last N alerts across both IDS and IPS logs for the live feed."""
    n = int(request.args.get("n", 20))
    try:
        ids_alerts, ips_blocks = [], []

        ids_raw = safe_json_load(data_path("ids_log_v3.jsonl"))
        for i, e in enumerate(ids_raw):
            if isinstance(e, dict) and e.get("detection", {}).get("is_attack"):
                ids_alerts.append(enrich_ids_entry(e, i))

        ips_raw = safe_json_load(data_path("ips_log_v2.jsonl"))
        for i, e in enumerate(ips_raw):
            if isinstance(e, dict) and e.get("ips_decision", {}).get("action") in ("BLOCK", "BLOCKED", "ALERT"):
                ips_blocks.append(enrich_ips_entry(e, i))

        combined = sorted(ids_alerts + ips_blocks,
                          key=lambda x: x.get("timestamp", ""), reverse=True)
        return jsonify(combined[:n])
    except Exception as ex:
        return jsonify({"error": str(ex)}), 500

@app.route("/api/ids-metrics")
def ids_metrics():
    try:
        with open(data_path("ids_metrics.json"), "r") as f:
            return jsonify(json.load(f))
    except Exception as ex:
        return jsonify({"error": str(ex)}), 500

@app.route("/api/ips-metrics")
def ips_metrics():
    try:
        with open(data_path("ips_metrics.json"), "r") as f:
            return jsonify(json.load(f))
    except Exception as ex:
        return jsonify({"error": str(ex)}), 500

@app.route("/api/blocked-ips")
def blocked_ips():
    try:
        with open(data_path("ips_blocked_ips.json"), "r") as f:
            raw = json.load(f)
        result = []
        for ip, info in raw.items():
            result.append({
                "ip":        ip,
                "label":     info.get("label", ""),
                "prob":      info.get("prob", 1.0),
                "timestamp": info.get("timestamp", ""),
            })
        return jsonify(result)
    except Exception as ex:
        return jsonify({"error": str(ex)}), 500

@app.route("/api/idrs-results")
def idrs_results():
    try:
        with open(data_path("idrs_results.json"), "r") as f:
            offline = json.load(f)
        
        # Merge live metrics if they exist
        irs_metrics_path = data_path("irs_metrics.json")
        if os.path.exists(irs_metrics_path):
            try:
                with open(irs_metrics_path, "r") as f:
                    live = json.load(f)
                if live.get("summary", {}).get("total_flows", 0) > 0:
                    # Map internal live keys to standard report keys
                    live_entry = live.get("performance_metrics", {})
                    live_entry["total_flows"] = live.get("summary", {}).get("total_flows", 0)
                    live_entry["action_distribution"] = live.get("action_distribution", {})
                    live_entry["avg_reward"] = 0.0 # live reward tracking not implemented in realtime
                    offline["live_agent"] = live_entry
            except: pass
            
        return jsonify(offline)
    except Exception as ex:
        return jsonify({"error": str(ex)}), 500

@app.route("/api/overview")
def overview():
    """Aggregate KPIs for the overview page."""
    try:
        # Safe load for all data files
        def get_json(path, default):
            if os.path.exists(path):
                try:
                    with open(path, "r") as f:
                        return json.load(f)
                except: return default
            return default

        ids_m = get_json(data_path("ids_metrics.json"), {})
        ips_m = get_json(data_path("ips_metrics.json"), {})
        blk   = get_json(data_path("ips_blocked_ips.json"), {})
        idrs_offline = get_json(data_path("idrs_results.json"), {"primary": {}})
        
        # Real-time IRS metrics fallback
        irs_metrics_path = data_path("irs_metrics.json")
        irs_live = {}
        if os.path.exists(irs_metrics_path):
            try:
                with open(irs_metrics_path, "r") as f:
                    irs_live = json.load(f)
            except: pass

        ids_perf = ids_m.get("performance_metrics", {})
        ips_perf = ips_m.get("performance_metrics", {})
        ips_sum  = ips_m.get("summary", {})
        ids_sum  = ids_m.get("summary", {})
        
        # Use live IRS if it has flows, otherwise offline primary
        if irs_live.get("summary", {}).get("total_flows", 0) > 0:
            irs_data = irs_live.get("performance_metrics", {})
            irs_summary = irs_live.get("summary", {})
            irs_source = "LIVE (Real-Time)"
        else:
            irs_data = idrs_offline.get("primary", {})
            irs_summary = {}
            irs_source = "OFFLINE (Training)"

        return jsonify({
            "ids": {
                "total_flows":      ids_sum.get("total_flows", 0),
                "attack_flows":     ids_sum.get("attack_flows", 0),
                "normal_flows":     ids_sum.get("normal_flows", 0),
                "detection_rate":   round(ids_perf.get("detection_rate", 0) * 100, 1),
                "false_positive_rate": round(ids_perf.get("false_positive_rate", 0) * 100, 1),
                "accuracy":         round(ids_perf.get("accuracy", 0) * 100, 1),
                "precision":        round(ids_perf.get("precision", 0) * 100, 1),
                "f1_score":         round(ids_perf.get("f1_score", 0) * 100, 1),
                "avg_latency_ms":   round(ids_m.get("latency", {}).get("average_ms", 0), 1),
                "flows_per_sec":    ids_m.get("throughput", {}).get("flows_per_second", 0),
                "top_attacks":      ids_m.get("top_attack_types", []),
                "top_groups":       ids_m.get("top_attack_groups", []),
                "per_phase":        ids_m.get("per_phase_detection", {}),
                "confusion":        ids_m.get("confusion_matrix", {}),
            },
            "ips": {
                "total_flows":      ips_sum.get("total_flows", 0),
                "blocked_flows":    ips_sum.get("blocked_flows", 0),
                "alerted_flows":    ips_sum.get("alerted_flows", 0),
                "passed_flows":     ips_sum.get("passed_flows", 0),
                "detection_rate":   round(ips_perf.get("detection_rate", 0) * 100, 1),
                "false_positive_rate": round(ips_perf.get("false_positive_rate", 0) * 100, 1),
                "accuracy":         round(ips_perf.get("accuracy", 0) * 100, 1),
                "avg_latency_ms":   round(ips_m.get("latency", {}).get("average_ms", 0), 1),
                "action_dist":      ips_m.get("action_distribution", {}),
                "per_phase":        ips_m.get("per_phase_detection", {}),
                "confusion":        ips_m.get("confusion_matrix", {}),
            },
            "irs": {
                "detection_rate":      round(irs_data.get("detection_rate", 0) * 100, 1),
                "false_positive_rate": round(irs_data.get("false_positive_rate", 0) * 100, 1),
                "f1_score":            round(irs_data.get("f1_score", 0) * 100, 1),
                "avg_reward":          round(irs_data.get("avg_reward", 0), 3),
                "roc_auc":             round(irs_data.get("roc_auc", 0), 4),
                "action_dist":         irs_live.get("action_distribution") or irs_data.get("action_distribution", {}),
                "per_group_dr":        irs_live.get("per_group_detection") or irs_data.get("per_group_dr", {}),
                "source":              irs_source,
                "total_flows":         irs_summary.get("total_flows", 0)
            },
            "blocked_count": len(blk),
        })
    except Exception as ex:
        return jsonify({"error": str(ex)}), 500

OVERVIEW_ATTACK_GROUPS = ("Bot", "DoS", "Probe", "R2L", "U2R", "Web")

def compute_attack_type_breakdown(ids_entries, top_n=10):
    """Count IDS-classified attack types directly from the IDS log."""
    counts = Counter()
    for entry in ids_entries:
        if not isinstance(entry, dict):
            continue
        det = entry.get("detection", {})
        if det.get("is_attack"):
            atype = det.get("attack_type", "Unknown")
            counts[atype] += 1
    return [{"attack_type": k, "count": v} for k, v in counts.most_common(top_n)]

def compute_ips_action_distribution(ips_entries):
    """Count IPS actions directly from the IPS log."""
    counts = Counter()
    for entry in ips_entries:
        if not isinstance(entry, dict):
            continue
        action = entry.get("ips_decision", {}).get("action")
        if action:
            counts[action] += 1
    ordered = {}
    for key in ("PASS", "ALERT", "BLOCK", "BLOCKED"):
        if key in counts:
            ordered[key] = counts[key]
    for key, val in counts.items():
        if key not in ordered:
            ordered[key] = val
    return ordered

def compute_attack_group_counts(ids_entries):
    """Count logged IDS flows by predicted attack_group directly from the IDS log."""
    counts = Counter()
    for entry in ids_entries:
        if not isinstance(entry, dict):
            continue
        det = entry.get("detection", {})
        group = det.get("attack_group")
        if group:
            counts[group] += 1
    result = {grp: counts.get(grp, 0) for grp in OVERVIEW_ATTACK_GROUPS}
    if counts.get("Normal", 0) > 0:
        result["Normal"] = counts["Normal"]
    return result

@app.route("/api/overview-charts")
def overview_charts():
    """Overview chart counts computed strictly from raw IDS and IPS logs."""
    try:
        ids_entries = safe_json_load(data_path("ids_log_v3.jsonl"))
        ips_entries = safe_json_load(data_path("ips_log_v2.jsonl"))
        return jsonify({
            "attack_types": compute_attack_type_breakdown(ids_entries),
            "ips_actions": compute_ips_action_distribution(ips_entries),
            "attack_groups": compute_attack_group_counts(ids_entries),
        })
    except Exception as ex:
        return jsonify({"error": str(ex)}), 500

@app.route("/api/human-action", methods=["POST"])
def human_action():
    """Record a human approve/override/monitor decision."""
    payload = request.get_json()
    action  = payload.get("action")
    alert_id= payload.get("alert_id")
    source  = payload.get("source", "IDS")
    return jsonify({
        "status": "recorded",
        "alert_id": alert_id,
        "action": action,
        "timestamp": datetime.now().isoformat(),
        "message": f"Human decision '{action}' recorded for alert #{alert_id}"
    })


# ─── IRS Real-Time endpoints ────────────────────────────────────
@app.route("/api/irs-log")
def irs_log():
    """Paginated IRS decision log (from IRS_REAL_TIME.py output)."""
    page  = int(request.args.get("page", 1))
    limit = int(request.args.get("limit", 50))
    try:
        raw = safe_json_load(data_path("irs_log.jsonl"))
        total = len(raw)
        start = (page - 1) * limit
        page_data = raw[start: start + limit]
        enriched = []
        for e in page_data:
            ids_det = e.get("ids_detection", {})
            irs_dec = e.get("irs_decision", {})
            group   = ids_det.get("attack_group", "Normal")
            meta    = GROUP_META.get(group, GROUP_META["Normal"])
            action  = irs_dec.get("action", "allow")
            e["severity"]       = meta["severity"]
            e["action_display"] = action.upper().replace("_", " ")
            e["friendly_type"]  = ATTACK_FRIENDLY.get(
                ids_det.get("attack_type", "Normal"), ids_det.get("attack_type", "Normal"))
            enriched.append(e)
        return jsonify({"data": enriched, "total": total, "page": page, "limit": limit})
    except Exception as ex:
        return jsonify({"error": str(ex)}), 500

@app.route("/api/irs-metrics")
def irs_metrics_rt():
    """Live IRS metrics from IRS_REAL_TIME.py."""
    try:
        path = data_path("irs_metrics.json")
        if not os.path.exists(path):
            return jsonify({"error": "irs_metrics.json not found — run IRS_REAL_TIME.py first"}), 404
        with open(path, "r", encoding="utf-8") as f:
            return jsonify(json.load(f))
    except Exception as ex:
        return jsonify({"error": str(ex)}), 500

if __name__ == "__main__":
    app.run(debug=True, port=5000)
