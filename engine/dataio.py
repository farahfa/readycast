"""READYCAST — data package loader (shared by all components)."""
import json
import os
from datetime import date, datetime, timedelta

import pandas as pd


def _d(s):
    return datetime.strptime(s, "%Y-%m-%d").date()


def load(data_dir):
    """Load the full data package into a dict of frames/objects."""
    def j(name):
        with open(os.path.join(data_dir, name)) as f:
            return json.load(f)

    def c(name):
        return pd.read_csv(os.path.join(data_dir, name))

    scenario = j("scenario.json")
    pkg = {
        "scenario": scenario,
        "platforms": j("platforms.json"),
        "units": j("units.json"),
        "nodes": j("nodes.json"),
        "fleet_assignment": j("fleet_assignment.json"),
        "optempo": c("optempo.csv"),
        "environment": c("environment.csv"),
        "history": c("maintenance_history.csv"),
        "inventory": c("inventory.csv"),
        "resupply_windows": c("resupply_windows.csv"),
        "asset_init_usage": c("asset_init_usage.csv"),
        "current_date": _d(scenario["current_date"]),
        "horizon_days": scenario["horizon_days"],
    }
    cd = pkg["current_date"]
    pkg["forecast_dates"] = [cd + timedelta(days=i) for i in range(pkg["horizon_days"])]
    return pkg


def lookups(pkg):
    """Build fast dicts the engine needs repeatedly."""
    node_by_unit = {u["unit_id"]: u["node_id"] for u in pkg["units"]}
    nominal_hours = {p["platform_id"]: p["nominal_hours_per_day"] for p in pkg["platforms"]}
    platform_name = {p["platform_id"]: p["name"] for p in pkg["platforms"]}
    part_index = {}  # nsn -> part dict (+ platform_id)
    for p in pkg["platforms"]:
        for prt in p["parts"]:
            part_index[prt["nsn"]] = {**prt, "platform_id": p["platform_id"],
                                      "platform_name": p["name"]}
    opt = pkg["optempo"].set_index(["date", "unit_id"])["optempo_mult"].to_dict()
    env = pkg["environment"].set_index(["date", "node_id"])["stress_factor"].to_dict()
    node_meta = {n["node_id"]: n for n in pkg["nodes"]}
    return {
        "node_by_unit": node_by_unit,
        "nominal_hours": nominal_hours,
        "platform_name": platform_name,
        "part_index": part_index,
        "optempo_mult": opt,
        "stress": env,
        "node_meta": node_meta,
    }
