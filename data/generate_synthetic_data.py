"""
READYCAST — Synthetic MAGTF Dataset Generator
=============================================
Generates a realistic-but-unclassified data package for a deployed Marine
Air-Ground Task Force (MAGTF) operating in a contested-logistics scenario.

NOTHING here is real military data. Reliability parameters are plausible
engineering placeholders. In production these are sourced from GCSS-MC
maintenance history, the FED LOG / DLA cataloging data, and OEM reliability
data (see docs/INTEGRATION_STRATEGY).

Outputs (written to ../data/ and ../data/generated/):
  platforms.json          equipment + Class IX repair-parts catalog w/ reliability params
  units.json              MAGTF subordinate units, locations, fleet assignments
  nodes.json              forward nodes: storage capacity + DDIL connectivity profile
  optempo.csv             daily operational tempo per unit (history + forecast horizon)
  environment.csv         daily environmental stress per node
  maintenance_history.csv historical parts consumption (the "training" signal)
  inventory.csv           current on-hand stock per (node, NSN)
  resupply_windows.csv    scheduled/contested resupply opportunities
  scenario.json           scenario metadata (dates, horizon, phases)

Run:  python generate_synthetic_data.py
"""

import json
import math
import os
import random
from datetime import date, timedelta

import numpy as np
import pandas as pd

SEED = 4070
random.seed(SEED)
np.random.seed(SEED)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "generated")
os.makedirs(OUT, exist_ok=True)

# ----------------------------------------------------------------------------
# Time: 120 days of history + 60-day forecast horizon. "Day 0" = current date.
# ----------------------------------------------------------------------------
CURRENT_DATE = date(2026, 6, 29)
HISTORY_DAYS = 120
HORIZON_DAYS = 60
START_DATE = CURRENT_DATE - timedelta(days=HISTORY_DAYS)
END_DATE = CURRENT_DATE + timedelta(days=HORIZON_DAYS - 1)
ALL_DATES = [START_DATE + timedelta(days=i) for i in range((END_DATE - START_DATE).days + 1)]
HIST_DATES = [d for d in ALL_DATES if d < CURRENT_DATE]
FORECAST_DATES = [d for d in ALL_DATES if d >= CURRENT_DATE]

# Operational-tempo multipliers applied to a platform's nominal operating hours/day.
OPTEMPO_MULT = {"LOW": 0.4, "MED": 1.0, "HIGH": 1.5, "SURGE": 2.0}


def make_nsn(fsc):
    """Build a syntactically valid-looking NSN: FSC(4)-NIIN(9) with 01 (US) country code."""
    niin = "01" + "".join(str(random.randint(0, 9)) for _ in range(7))
    return f"{fsc}-{niin[:2]}-{niin[2:5]}-{niin[5:]}"


# ----------------------------------------------------------------------------
# Platform + parts catalog.
# Each part: Weibull(shape k, scale lambda in *operating hours*) reliability model,
# criticality (failure => platform Non-Mission-Capable), cost, weight, lead time.
# nominal_hours_per_day = operating/flight hours at MED tempo.
# ----------------------------------------------------------------------------
def part(name, fsc, k, lam_hours, critical, cost, weight_kg, lead_days):
    return {
        "nsn": make_nsn(fsc),
        "name": name,
        "fsc": fsc,
        "weibull_k": k,
        "weibull_lambda_hours": lam_hours,
        "critical": critical,
        "unit_cost_usd": cost,
        "weight_kg": weight_kg,
        "lead_time_days": lead_days,
    }


PLATFORM_DEFS = [
    {
        "platform_id": "M1A1",
        "name": "M1A1 Abrams Main Battle Tank",
        "domain": "ground",
        "fleet": 14,
        "nominal_hours_per_day": 6.0,
        "parts": [
            part("Track Shoe Assembly (T-158)", "2530", 2.6, 520, True, 1850, 24.0, 21),
            part("Engine Air Filter (V-pack)", "2940", 1.8, 140, True, 480, 6.0, 9),
            part("Final Drive Assembly", "2520", 2.9, 1600, True, 22000, 180.0, 35),
            part("Gas Turbine Recuperator Core", "2835", 3.1, 2100, True, 41000, 95.0, 60),
            part("Roadwheel/Arm Assembly", "2530", 2.2, 900, False, 1400, 38.0, 18),
            part("NBC Filter Element", "4240", 1.6, 300, False, 220, 2.5, 14),
        ],
    },
    {
        "platform_id": "LAV25",
        "name": "LAV-25 Light Armored Vehicle",
        "domain": "ground",
        "fleet": 16,
        "nominal_hours_per_day": 7.0,
        "parts": [
            part("Run-Flat Tire Insert (RFI)", "2610", 2.1, 480, True, 950, 22.0, 16),
            part("Transfer Case Assembly", "2520", 2.7, 1500, True, 8800, 70.0, 30),
            part("Hydraulic Steering Pump", "2530", 2.0, 700, True, 1600, 9.0, 18),
            part("Fuel Injector Set", "2910", 1.9, 600, False, 1250, 4.0, 21),
            part("Cooling Fan Clutch", "2930", 2.3, 850, False, 540, 7.5, 14),
        ],
    },
    {
        "platform_id": "ACV",
        "name": "Amphibious Combat Vehicle (ACV 1.1)",
        "domain": "ground",
        "fleet": 12,
        "nominal_hours_per_day": 6.5,
        "parts": [
            part("Marine Drive Seal Kit", "2520", 2.4, 600, True, 1900, 12.0, 28),
            part("Suspension Strut Assembly", "2510", 2.5, 900, True, 3200, 55.0, 25),
            part("Bilge Pump Assembly", "4320", 1.7, 400, False, 760, 9.0, 14),
            part("Engine Air Filter", "2940", 1.8, 150, True, 410, 5.5, 9),
            part("CV Driveshaft", "2520", 2.8, 1300, False, 2100, 28.0, 22),
        ],
    },
    {
        "platform_id": "JLTV",
        "name": "Joint Light Tactical Vehicle",
        "domain": "ground",
        "fleet": 30,
        "nominal_hours_per_day": 5.0,
        "parts": [
            part("Tire, Off-Road 395/85R20", "2610", 2.0, 420, True, 620, 38.0, 12),
            part("Brake Caliper Assembly", "2530", 2.3, 800, True, 540, 6.0, 14),
            part("Alternator (570A)", "2920", 2.1, 950, False, 880, 11.0, 16),
            part("Engine Oil Filter", "2940", 1.5, 120, False, 45, 1.2, 7),
            part("Shock Absorber, Heavy", "2510", 2.4, 700, False, 320, 8.0, 12),
        ],
    },
    {
        "platform_id": "MTVR",
        "name": "MTVR 7-Ton Tactical Truck",
        "domain": "ground",
        "fleet": 20,
        "nominal_hours_per_day": 5.5,
        "parts": [
            part("Drive Tire 16.00R20", "2610", 2.0, 450, True, 780, 65.0, 14),
            part("Air Brake Compressor", "2530", 2.2, 900, True, 1100, 18.0, 18),
            part("Fuel/Water Separator", "2910", 1.6, 200, False, 95, 1.5, 9),
            part("Clutch Assembly", "2520", 2.7, 1300, False, 2400, 40.0, 24),
            part("Radiator Assembly", "2930", 2.4, 1100, False, 1700, 35.0, 20),
        ],
    },
    {
        "platform_id": "M777",
        "name": "M777A2 155mm Lightweight Howitzer",
        "domain": "ground",
        "fleet": 6,
        "nominal_hours_per_day": 4.0,
        "parts": [
            part("Recoil Buffer Seal Kit", "1025", 2.5, 500, True, 1300, 8.0, 25),
            part("Breech Obturator Pad", "1025", 2.2, 350, True, 900, 3.0, 21),
            part("Elevation Actuator", "1025", 2.6, 800, False, 4200, 22.0, 30),
            part("Hydraulic Hose Assembly", "4720", 1.9, 400, False, 180, 2.0, 12),
        ],
    },
    {
        "platform_id": "AH1Z",
        "name": "AH-1Z Viper Attack Helicopter",
        "domain": "air",
        "fleet": 4,
        "nominal_hours_per_day": 2.4,  # flight hours
        "parts": [
            part("Main Rotor Blade (composite)", "1615", 3.0, 1400, True, 165000, 110.0, 75),
            part("T700 Engine HMU", "2840", 2.8, 900, True, 58000, 14.0, 60),
            part("Tail Rotor Gearbox", "1615", 2.9, 1100, True, 72000, 40.0, 65),
            part("Hydraulic Servo Actuator", "1650", 2.2, 600, True, 21000, 9.0, 40),
            part("Engine Inlet Particle Filter", "2840", 1.7, 180, True, 3400, 6.0, 21),
            part("Avionics Cooling Fan", "1660", 1.8, 700, False, 1900, 3.0, 18),
        ],
    },
    {
        "platform_id": "MV22",
        "name": "MV-22B Osprey Tiltrotor",
        "domain": "air",
        "fleet": 6,
        "nominal_hours_per_day": 2.8,
        "parts": [
            part("Proprotor Blade Assembly", "1615", 3.1, 1500, True, 210000, 95.0, 80),
            part("Nacelle Conversion Actuator", "1680", 2.7, 850, True, 96000, 33.0, 70),
            part("Engine Air Particle Separator", "2840", 1.7, 170, True, 4100, 8.0, 21),
            part("Prop-Rotor Gearbox Module", "1615", 2.9, 1200, True, 145000, 130.0, 90),
            part("Swashplate Bearing Set", "1615", 2.5, 700, True, 28000, 5.0, 45),
        ],
    },
    {
        "platform_id": "CH53E",
        "name": "CH-53E Super Stallion",
        "domain": "air",
        "fleet": 4,
        "nominal_hours_per_day": 2.6,
        "parts": [
            part("Main Rotor Damper", "1615", 2.6, 800, True, 34000, 18.0, 55),
            part("T64 Engine Fuel Control", "2840", 2.8, 950, True, 67000, 12.0, 60),
            part("Tail Rotor Pitch Link", "1615", 2.7, 900, True, 15000, 4.0, 40),
            part("Main Gearbox Oil Pump", "1615", 2.9, 1100, True, 88000, 22.0, 75),
            part("Engine Inlet Filter Barrier", "2840", 1.6, 160, True, 3800, 7.0, 21),
        ],
    },
    {
        "platform_id": "UH1Y",
        "name": "UH-1Y Venom Utility Helicopter",
        "domain": "air",
        "fleet": 3,
        "nominal_hours_per_day": 2.5,
        "parts": [
            part("Main Rotor Blade", "1615", 3.0, 1300, True, 120000, 90.0, 70),
            part("T700 Engine Module", "2840", 2.8, 920, True, 61000, 30.0, 60),
            part("Hydraulic Pump", "1650", 2.2, 650, True, 18000, 8.0, 35),
            part("Particle Separator Filter", "2840", 1.7, 175, True, 3200, 6.0, 21),
        ],
    },
]


# ----------------------------------------------------------------------------
# Forward nodes (locations) with storage capacity and DDIL connectivity.
# connectivity_profile drives where edge compute is required.
# ----------------------------------------------------------------------------
NODES = [
    {
        "node_id": "FOB_FALCON",
        "name": "FOB Falcon (forward land base)",
        "role": "forward",
        "lat": 33.51, "lon": 44.36,
        "storage_capacity_kg": 9000,
        "climate": "desert",
        "connectivity": "DDIL",            # denied/degraded/intermittent/limited
        "link_uptime_pct": 0.35,
    },
    {
        "node_id": "FARP_TALON",
        "name": "FARP Talon (forward arming/refuel point)",
        "role": "forward",
        "lat": 33.78, "lon": 44.05,
        "storage_capacity_kg": 4000,
        "climate": "desert",
        "connectivity": "LIMITED",
        "link_uptime_pct": 0.6,
    },
    {
        "node_id": "CAMP_ANCHOR",
        "name": "Camp Anchor (sea base / main support)",
        "role": "main",
        "lat": 29.38, "lon": 47.99,
        "storage_capacity_kg": 60000,
        "climate": "coastal",
        "connectivity": "GOOD",
        "link_uptime_pct": 0.98,
    },
]

# Subordinate MAGTF elements and the platforms/node they own.
# (Each platform type is owned by exactly one element so it maps to a single node.)
UNITS = [
    {"unit_id": "GCE", "name": "Ground Combat Element (BLT)", "node_id": "FOB_FALCON",
     "platforms": ["M1A1", "LAV25", "ACV", "JLTV", "MTVR", "M777"]},
    {"unit_id": "ACE_FWD", "name": "Aviation Combat Element (fwd det)", "node_id": "FARP_TALON",
     "platforms": ["AH1Z", "UH1Y"]},
    {"unit_id": "ACE_MAIN", "name": "Aviation Combat Element (main)", "node_id": "CAMP_ANCHOR",
     "platforms": ["MV22", "CH53E"]},
]


def build_optempo():
    """
    Build a daily op-tempo timeline per unit. The contested scenario has a
    decisive-action SURGE in forecast days 10-25, which is what drives the
    demand spike READYCAST is designed to anticipate.
    """
    rows = []
    for d in ALL_DATES:
        rel = (d - CURRENT_DATE).days  # negative in history, >=0 in forecast
        for u in UNITS:
            if rel < -90:
                base = "LOW"
            elif rel < 0:
                base = random.choices(["LOW", "MED"], weights=[0.45, 0.55])[0]
            elif 10 <= rel <= 25:
                base = "SURGE"
            elif 26 <= rel <= 40:
                base = "HIGH"
            else:
                base = "MED"
            # Aviation runs a touch hotter during the surge window.
            if base == "SURGE" and u["unit_id"].startswith("ACE"):
                level = "SURGE"
            else:
                level = base
            rows.append({"date": d.isoformat(), "unit_id": u["unit_id"], "optempo": level,
                         "optempo_mult": OPTEMPO_MULT[level]})
    return pd.DataFrame(rows)


def stress_factor(temp_c, dust_idx, terrain_idx, salt_idx):
    """Environmental acceleration factor (>=1) applied to operating hours.
    Must stay in sync with engine/reliability.py:stress_factor()."""
    return (1.0
            + 0.015 * max(0.0, temp_c - 30.0)
            + 0.35 * dust_idx
            + 0.20 * terrain_idx
            + 0.15 * salt_idx)


def build_environment():
    rows = []
    for d in ALL_DATES:
        for n in NODES:
            if n["climate"] == "desert":
                temp = np.clip(np.random.normal(42, 5), 20, 55)
                dust = np.clip(np.random.normal(0.55, 0.18), 0, 1)
                terrain = 0.6
                salt = 0.05
            else:  # coastal
                temp = np.clip(np.random.normal(33, 4), 18, 44)
                dust = np.clip(np.random.normal(0.15, 0.08), 0, 1)
                terrain = 0.2
                salt = 0.6
            sf = stress_factor(temp, dust, terrain, salt)
            rows.append({"date": d.isoformat(), "node_id": n["node_id"],
                         "temp_c": round(float(temp), 1), "dust_idx": round(float(dust), 3),
                         "terrain_idx": terrain, "salt_idx": salt,
                         "stress_factor": round(float(sf), 3)})
    return pd.DataFrame(rows)


def weibull_mtbf(k, lam):
    return lam * math.gamma(1.0 + 1.0 / k)


def build_history(optempo_df, env_df, platforms):
    """
    Simulate historical Class IX consumption from the reliability model so the
    'training' data is internally consistent with how parts actually fail.
    Returns (history_df, asset_init_usage) where asset_init_usage is each
    asset's accumulated effective-usage at CURRENT_DATE (drives near-term spikes).
    """
    unit_by_platform = {}
    for u in UNITS:
        for p in u["platforms"]:
            unit_by_platform.setdefault(p, []).append(u)

    opt = optempo_df.set_index(["date", "unit_id"])["optempo_mult"].to_dict()
    env = env_df.set_index(["date", "node_id"])["stress_factor"].to_dict()
    node_by_unit = {u["unit_id"]: u["node_id"] for u in UNITS}

    records = []
    asset_init_usage = {}  # (platform_id, part_nsn, asset_idx) -> accumulated usage at t0

    for plat in platforms:
        pid = plat["platform_id"]
        owning_units = unit_by_platform.get(pid, [])
        if not owning_units:
            continue
        # Spread the fleet across owning units.
        fleet = plat["fleet"]
        assignments = [owning_units[i % len(owning_units)] for i in range(fleet)]
        for part_def in plat["parts"]:
            k, lam = part_def["weibull_k"], part_def["weibull_lambda_hours"]
            # Per-asset accumulated usage; randomized start so the fleet has a
            # realistic age mix (some parts already deep into wear-out).
            u_acc = np.random.uniform(0, 0.6 * lam, size=fleet)
            for d in ALL_DATES:
                ds = d.isoformat()
                in_history = d < CURRENT_DATE
                day_consumed = 0
                for ai in range(fleet):
                    unit = assignments[ai]
                    mult = opt.get((ds, unit["unit_id"]), 1.0)
                    sf = env.get((ds, node_by_unit[unit["unit_id"]]), 1.0)
                    du = plat["nominal_hours_per_day"] * mult * sf
                    u0 = u_acc[ai]
                    u1 = u0 + du
                    # Weibull conditional failure prob over this increment.
                    p_fail = 1.0 - math.exp((u0 / lam) ** k - (u1 / lam) ** k)
                    if random.random() < p_fail:
                        day_consumed += 1
                        u_acc[ai] = 0.0  # renewal: replaced part starts fresh
                    else:
                        u_acc[ai] = u1
                if in_history and day_consumed > 0:
                    records.append({"date": ds, "platform_id": pid,
                                    "nsn": part_def["nsn"], "qty_consumed": day_consumed})
                if d == CURRENT_DATE - timedelta(days=1):
                    # Snapshot accumulated usage entering the forecast horizon.
                    for ai in range(fleet):
                        asset_init_usage[(pid, part_def["nsn"], ai)] = float(u_acc[ai])
    hist = pd.DataFrame(records)
    return hist, asset_init_usage, assignments_index(platforms, unit_by_platform)


def assignments_index(platforms, unit_by_platform):
    """Deterministic fleet->unit assignment, reused by the forecast engine."""
    idx = {}
    for plat in platforms:
        pid = plat["platform_id"]
        owning = unit_by_platform.get(pid, [])
        if not owning:
            continue
        idx[pid] = [owning[i % len(owning)]["unit_id"] for i in range(plat["fleet"])]
    return idx


def build_inventory(platforms):
    """
    Current on-hand stock per (node, NSN), sized as *days-of-supply* against the
    steady (MED-tempo) consumption rate. Forward nodes hold a lean ~10-15 days;
    the main base holds ~35-45 days. This is realistic par-level behavior — the
    contested-logistics crisis then emerges specifically where the surge plus
    denied resupply outruns the par, not everywhere at once.
    """
    node_main = "CAMP_ANCHOR"
    plat_node = {}
    for u in UNITS:
        for p in u["platforms"]:
            plat_node[p] = u["node_id"]
    climate_stress = {n["node_id"]: (1.4 if n["climate"] == "desert" else 1.25) for n in NODES}
    rows = []
    for plat in platforms:
        node = plat_node.get(plat["platform_id"], node_main)
        fleet = plat["fleet"]
        nominal = plat["nominal_hours_per_day"]
        sf = climate_stress.get(node, 1.3)
        for part_def in plat["parts"]:
            mtbf = weibull_mtbf(part_def["weibull_k"], part_def["weibull_lambda_hours"])
            # steady-state daily consumption at MED tempo
            rate = fleet * nominal * 1.0 * sf / mtbf
            fwd_days = np.random.uniform(12, 16)
            main_days = np.random.uniform(45, 55)
            fwd = int(math.ceil(rate * fwd_days))
            main = int(math.ceil(rate * main_days))
            # ensure at least a token spare so very-reliable lines aren't zero
            fwd = max(fwd, 1)
            main = max(main, 2)
            rows.append({"node_id": node, "nsn": part_def["nsn"], "on_hand": fwd})
            if node != node_main:
                rows.append({"node_id": node_main, "nsn": part_def["nsn"], "on_hand": main})
            else:
                rows[-1]["on_hand"] = fwd + main
    inv = pd.DataFrame(rows).groupby(["node_id", "nsn"], as_index=False)["on_hand"].sum()
    return inv


def build_resupply_windows():
    """
    Resupply schedule (explicit).
      Forward nodes (contested): two pre-surge windows allow deliberate
      pre-positioning before D+10; surge windows (D+16, D+24) are denial-prone.
      Main sea base (Camp Anchor): continuous sustainment (the source of supply,
      not contested) — frequent windows, negligible denial.
    """
    rows = []
    forward_nodes = [n for n in NODES if n["role"] == "forward"]
    main_nodes = [n for n in NODES if n["role"] == "main"]
    # forward: (rel_day, denial_prob)
    fwd_schedule = [(3, 0.10), (8, 0.12), (16, 0.45), (24, 0.40),
                    (32, 0.15), (40, 0.15), (48, 0.12), (56, 0.12)]
    for rel, denial in fwd_schedule:
        d = CURRENT_DATE + timedelta(days=rel)
        for node in forward_nodes:
            cap = 1800 if node["node_id"] == "FOB_FALCON" else 1000
            rows.append({"date": d.isoformat(), "node_id": node["node_id"],
                         "capacity_kg": cap, "denial_prob": denial})
    # main base: continuous resupply every ~7 days, large capacity, low denial
    for rel in range(0, HORIZON_DAYS, 7):
        d = CURRENT_DATE + timedelta(days=rel)
        for node in main_nodes:
            rows.append({"date": d.isoformat(), "node_id": node["node_id"],
                         "capacity_kg": 12000, "denial_prob": 0.02})
    return pd.DataFrame(rows)


def main():
    print("READYCAST synthetic data generation")
    print(f"  history: {START_DATE} .. {CURRENT_DATE - timedelta(days=1)} ({HISTORY_DAYS} d)")
    print(f"  horizon: {CURRENT_DATE} .. {END_DATE} ({HORIZON_DAYS} d)")

    platforms = PLATFORM_DEFS
    # enrich parts with MTBF for convenience
    for p in platforms:
        for pd_ in p["parts"]:
            pd_["mtbf_hours"] = round(weibull_mtbf(pd_["weibull_k"], pd_["weibull_lambda_hours"]), 1)

    optempo_df = build_optempo()
    env_df = build_environment()
    hist, asset_init, assign_idx = build_history(optempo_df, env_df, platforms)
    inv = build_inventory(platforms)
    windows = build_resupply_windows()

    # Persist
    with open(os.path.join(OUT, "platforms.json"), "w") as f:
        json.dump(platforms, f, indent=2)
    with open(os.path.join(OUT, "units.json"), "w") as f:
        json.dump(UNITS, f, indent=2)
    with open(os.path.join(OUT, "nodes.json"), "w") as f:
        json.dump(NODES, f, indent=2)
    optempo_df.to_csv(os.path.join(OUT, "optempo.csv"), index=False)
    env_df.to_csv(os.path.join(OUT, "environment.csv"), index=False)
    hist.to_csv(os.path.join(OUT, "maintenance_history.csv"), index=False)
    inv.to_csv(os.path.join(OUT, "inventory.csv"), index=False)
    windows.to_csv(os.path.join(OUT, "resupply_windows.csv"), index=False)

    # asset_init: flatten to records
    ai_rows = [{"platform_id": k[0], "nsn": k[1], "asset_idx": k[2], "usage_hours": v}
               for k, v in asset_init.items()]
    pd.DataFrame(ai_rows).to_csv(os.path.join(OUT, "asset_init_usage.csv"), index=False)

    # assignment index
    with open(os.path.join(OUT, "fleet_assignment.json"), "w") as f:
        json.dump(assign_idx, f, indent=2)

    scenario = {
        "scenario_name": "CONTESTED LITTORAL — Decisive Action Surge",
        "current_date": CURRENT_DATE.isoformat(),
        "history_days": HISTORY_DAYS,
        "horizon_days": HORIZON_DAYS,
        "phases": [
            {"name": "Shaping / Build-up", "rel_start": 0, "rel_end": 9, "tempo": "MED"},
            {"name": "Decisive Action SURGE", "rel_start": 10, "rel_end": 25, "tempo": "SURGE"},
            {"name": "Sustained Ops", "rel_start": 26, "rel_end": 40, "tempo": "HIGH"},
            {"name": "Consolidation", "rel_start": 41, "rel_end": 59, "tempo": "MED"},
        ],
        "optempo_multipliers": OPTEMPO_MULT,
        "n_platform_types": len(platforms),
        "n_part_lines": sum(len(p["parts"]) for p in platforms),
        "total_assets": sum(p["fleet"] for p in platforms),
    }
    with open(os.path.join(OUT, "scenario.json"), "w") as f:
        json.dump(scenario, f, indent=2)

    print(f"  platform types : {scenario['n_platform_types']}")
    print(f"  part lines     : {scenario['n_part_lines']}")
    print(f"  total assets   : {scenario['total_assets']}")
    print(f"  history records: {len(hist)}")
    print(f"  resupply windows: {len(windows)}")
    print(f"  -> wrote data package to {OUT}")


if __name__ == "__main__":
    main()
