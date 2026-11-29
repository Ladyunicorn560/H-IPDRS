import argparse
import json
import os
from datetime import datetime
from uuid import uuid4

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTER_DIR = os.path.normpath(os.path.join(BASE_DIR, ".."))
STATIC_DIR = os.path.join(BASE_DIR, "static")
MANIFEST_PATH = os.path.join(OUTER_DIR, "capture_manifest.json")


def ensure_manifest():
    if not os.path.exists(MANIFEST_PATH):
        with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
            json.dump([], f, indent=2)


def load_manifest():
    ensure_manifest()
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else []


def save_manifest(entries):
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2)


def to_web_path(image_path):
    abs_path = os.path.abspath(image_path)
    rel = os.path.relpath(abs_path, STATIC_DIR).replace("\\", "/")
    if rel.startswith(".."):
        raise ValueError(
            "Screenshot must be stored inside Dashboard_imp/static so Flask can render it. "
            "Example: Dashboard_imp/static/captures/ips_syn_block.png"
        )
    return f"/static/{rel}"


def main():
    parser = argparse.ArgumentParser(
        description="Register a dashboard or terminal screenshot in capture_manifest.json"
    )
    parser.add_argument("--file", required=True, help="Path to the screenshot image")
    parser.add_argument("--title", required=True, help="Short card title")
    parser.add_argument("--component", default="Dashboard", help="IPS, IDS, IRS, Launcher, Dashboard, Kali")
    parser.add_argument("--kind", default="terminal", choices=["terminal", "dashboard"], help="Capture source type")
    parser.add_argument("--phase", default="UNSPECIFIED", help="Attack phase label, e.g. ATTACK_SYN")
    parser.add_argument("--notes", default="", help="Optional caption/description")
    parser.add_argument("--source-ip", dest="source_ip", default="", help="Optional source IP")
    parser.add_argument("--tags", nargs="*", default=[], help="Optional tag list")
    args = parser.parse_args()

    image_path = os.path.abspath(args.file)
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Screenshot not found: {image_path}")

    entry = {
        "id": str(uuid4()),
        "title": args.title,
        "component": args.component,
        "kind": args.kind,
        "phase": args.phase,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "notes": args.notes,
        "source_ip": args.source_ip,
        "tags": args.tags,
        "image_path": image_path,
        "web_path": to_web_path(image_path),
    }

    entries = load_manifest()
    entries.append(entry)
    save_manifest(entries)

    print("Capture registered")
    print(f"  Title     : {entry['title']}")
    print(f"  Component : {entry['component']}")
    print(f"  Kind      : {entry['kind']}")
    print(f"  Phase     : {entry['phase']}")
    print(f"  Web path  : {entry['web_path']}")


if __name__ == "__main__":
    main()
