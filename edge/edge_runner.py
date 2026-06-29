"""
READYCAST — Edge Runner (AWS IoT Greengrass v2 component)
=========================================================
Runs the *identical* READYCAST forecast core on a forward tactical node that may
be disconnected, degraded, intermittent, or limited (DDIL). The same numpy-only
engine that runs in the cloud Lambda runs here — no code fork.

What it does on the edge
------------------------
1. Loads the node's local data slice (carried forward; no network needed).
2. Runs forecast -> risk -> readiness -> pre-positioning, scoped to this node,
   entirely on-device.
3. Writes a local commander snapshot to the edge spool directory.
4. STORE-AND-FORWARD: queues the snapshot for the cloud. When connectivity
   returns (READYCAST_CLOUD_API reachable), it drains the queue; otherwise the
   node keeps operating on its own.

This is the resilience that contested logistics demands: if the link to the
rear drops, the forward logistician still gets demand forecasts and
pre-positioning guidance.

Greengrass deployment
---------------------
Packaged as component `com.readycast.forecast` (see recipe.json). Greengrass
runs this on a schedule / on demand. Credentials, when syncing, come from the
Greengrass token-exchange role (standard credential chain) — never hard-coded.

Local run (this is what we demo)
--------------------------------
    READYCAST_EDGE_NODE=FOB_FALCON python edge/edge_runner.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
for p in (os.path.join(ROOT, "engine"), ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

# Edge configuration from the environment (Greengrass component config maps here)
EDGE_NODE = os.environ.get("READYCAST_EDGE_NODE", "FOB_FALCON")
DATA_DIR = os.environ.get("READYCAST_DATA_DIR", os.path.join(ROOT, "data", "generated"))
SPOOL_DIR = os.environ.get("READYCAST_SPOOL", os.path.join(ROOT, "edge", "spool"))
SYNC_QUEUE = os.path.join(SPOOL_DIR, "sync_queue")
CLOUD_API = os.environ.get("READYCAST_CLOUD_API")  # e.g. https://api.../sync


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def run_edge_forecast(node_id: str) -> dict:
    """Run the shared core locally and scope the picture to this node."""
    import dataio
    import forecast as fc
    import prepo

    pkg = dataio.load(DATA_DIR)
    lk = dataio.lookups(pkg)

    # Same engine calls as the cloud pipeline — identical code path.
    parts_out, aggregate, cache = fc.run_forecast(pkg, lk)
    win = fc.window_info(pkg)
    readiness, _ = fc.project_readiness(pkg, lk, cache, win)
    risk = fc.score_risk(pkg, lk, cache, win)
    prepo_result, _ = prepo.optimize(pkg, lk, cache, win, risk)

    # Scope to this node for the forward commander.
    node = next((n for n in pkg["nodes"] if n["node_id"] == node_id), None)
    node_risk = [r for r in risk if r["node_id"] == node_id]
    node_readiness = [r for r in readiness if r["node_id"] == node_id]
    node_recs = [r for r in prepo_result["recommendations"] if r["to_node"] == node_id]

    crit = sum(1 for r in node_risk if r["category"] == "CRITICAL")
    high = sum(1 for r in node_risk if r["category"] == "HIGH")

    snapshot = {
        "node_id": node_id,
        "node_name": node["name"] if node else node_id,
        "connectivity": node["connectivity"] if node else "UNKNOWN",
        "computed_at": _now(),
        "computed_on": "edge",
        "engine_version": "reliability-core/1.0 (numpy)",
        "summary": {
            "critical_risks": crit,
            "high_risks": high,
            "spike_week": aggregate["week_labels"][aggregate["spike_week"]],
            "prepo_lines": len(node_recs),
            "prepo_units": sum(r["qty"] for r in node_recs),
            "must_arrive_by": prepo_result["summary"]["must_arrive_by"],
        },
        "top_risks": node_risk[:5],
        "recommendations": node_recs[:8],
        "platform_readiness": [
            {"platform": r["platform_name"],
             "min_availability_pct": round(r["min_availability"] * 100),
             "days_to_first_nmc": r["days_to_first_nmc"]}
            for r in sorted(node_readiness, key=lambda x: x["min_availability"])
        ],
    }
    return snapshot


def write_local(snapshot: dict) -> str:
    os.makedirs(SPOOL_DIR, exist_ok=True)
    path = os.path.join(SPOOL_DIR, f"snapshot_{snapshot['node_id']}.json")
    with open(path, "w") as f:
        json.dump(snapshot, f, indent=2)
    return path


def enqueue_for_sync(snapshot: dict) -> str:
    """Persist to the store-and-forward queue (survives reboots / outages)."""
    os.makedirs(SYNC_QUEUE, exist_ok=True)
    fname = f"{int(time.time())}_{snapshot['node_id']}.json"
    path = os.path.join(SYNC_QUEUE, fname)
    with open(path, "w") as f:
        json.dump(snapshot, f)
    return path


def try_drain_queue() -> dict:
    """Attempt to push queued snapshots to the cloud if reachable.

    Returns a small report. If the cloud is unreachable (DDIL) the queue is
    left intact and the node keeps operating — that's the whole point.
    """
    report = {"attempted": 0, "synced": 0, "remaining": 0, "online": False}
    if not os.path.isdir(SYNC_QUEUE):
        return report
    queued = sorted(f for f in os.listdir(SYNC_QUEUE) if f.endswith(".json"))
    report["attempted"] = len(queued)

    if not CLOUD_API:
        report["remaining"] = len(queued)
        return report  # no uplink configured -> stay queued

    try:
        import urllib.request
        for fname in queued:
            fpath = os.path.join(SYNC_QUEUE, fname)
            with open(fpath, "rb") as f:
                body = f.read()
            req = urllib.request.Request(
                CLOUD_API, data=body,
                headers={"content-type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=5) as resp:
                if 200 <= resp.status < 300:
                    os.remove(fpath)
                    report["synced"] += 1
        report["online"] = True
    except Exception:
        # link dropped mid-sync; whatever is left stays queued for next pass
        report["online"] = False
    report["remaining"] = len([f for f in os.listdir(SYNC_QUEUE)
                               if f.endswith(".json")])
    return report


def main() -> None:
    print(f"┌─ READYCAST EDGE NODE: {EDGE_NODE}")
    print(f"│  Computing on-device (no cloud dependency) … {_now()}")
    snap = run_edge_forecast(EDGE_NODE)
    local_path = write_local(snap)
    enqueue_for_sync(snap)
    sync = try_drain_queue()

    s = snap["summary"]
    print(f"│  Engine: {snap['engine_version']}  [computed_on={snap['computed_on']}]")
    print(f"│  {snap['node_name']}  ({snap['connectivity']} comms)")
    print(f"│  Risk: {s['critical_risks']} critical, {s['high_risks']} high  |  "
          f"demand spike {s['spike_week']}")
    print(f"│  Pre-position here: {s['prepo_units']} units / {s['prepo_lines']} "
          f"lines by {s['must_arrive_by']}")
    print(f"│  Worst platform readiness at this node:")
    for pr in snap["platform_readiness"][:4]:
        print(f"│     {pr['platform'][:34]:34} {pr['min_availability_pct']:>3}%  "
              f"(first NMC D+{pr['days_to_first_nmc']})")
    link = "ONLINE — synced to cloud" if sync["online"] else \
           ("OFFLINE — snapshot queued for store-and-forward"
            if not CLOUD_API or sync["remaining"] else "PARTIAL")
    print(f"│  Uplink: {link}  "
          f"(synced={sync['synced']}, queued={sync['remaining']})")
    print(f"└─ Local snapshot: {local_path}")


if __name__ == "__main__":
    main()
