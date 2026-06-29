"""
READYCAST — Forecast engine
===========================
Loads the data package, runs the reliability Monte-Carlo per part line, then
derives the three commander-facing products:

  1. DEMAND   — weekly P50/P90 repair-parts demand per NSN (+ a naive baseline
                for contrast), and the aggregate demand curve showing the spike.
  2. READINESS— per-platform availability projection: which platforms go
                Non-Mission-Capable (NMC) and when, given current stocks.
  3. RISK     — ranked (platform, part, node) risk scores feeding pre-positioning.

Writes JSON to ../outputs/ for the dashboard and the pre-positioning optimizer.
Run:  python forecast.py
"""
import json
import os
import sys
from datetime import datetime, timedelta

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataio  # noqa: E402
import reliability as rel  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "generated")
OUT = os.path.join(HERE, "..", "outputs")
os.makedirs(OUT, exist_ok=True)

TRIALS = 400


def daily_usage_matrix(pkg, lk, platform_id, nsn):
    """(N,T) stress-adjusted operating-hours per asset per forecast day."""
    fleet_units = pkg["fleet_assignment"][platform_id]      # list len N of unit_ids
    N = len(fleet_units)
    T = pkg["horizon_days"]
    nominal = lk["nominal_hours"][platform_id]
    du = np.zeros((N, T))
    for t, d in enumerate(pkg["forecast_dates"]):
        ds = d.isoformat()
        for i, unit in enumerate(fleet_units):
            mult = lk["optempo_mult"].get((ds, unit), 1.0)
            node = lk["node_by_unit"][unit]
            sf = lk["stress"].get((ds, node), 1.0)
            du[i, t] = nominal * mult * sf
    return du, fleet_units


def init_usage_vector(pkg, platform_id, nsn, n):
    rows = pkg["asset_init_usage"]
    sub = rows[(rows.platform_id == platform_id) & (rows.nsn == nsn)].sort_values("asset_idx")
    vals = sub["usage_hours"].to_numpy()
    if len(vals) < n:
        vals = np.concatenate([vals, np.zeros(n - len(vals))])
    return vals[:n]


def weekly_buckets(daily, horizon_days):
    """Sum a daily array into 7-day buckets; return (labels, values)."""
    n_weeks = (horizon_days + 6) // 7
    labels, vals = [], []
    for w in range(n_weeks):
        s, e = w * 7, min((w + 1) * 7, horizon_days)
        labels.append(f"W{w+1}")
        vals.append(float(np.sum(daily[s:e])))
    return labels, vals


def history_daily_for_part(pkg, nsn):
    """Trailing daily consumption series for a part (for the naive baseline)."""
    h = pkg["history"]
    sub = h[h.nsn == nsn]
    if sub.empty:
        return np.zeros(1)
    # bucket by date
    cd = pkg["current_date"]
    days = [(cd - timedelta(days=k)).isoformat() for k in range(pkg["scenario"]["history_days"], 0, -1)]
    by_date = sub.groupby("date")["qty_consumed"].sum().to_dict()
    return np.array([by_date.get(d, 0) for d in days], dtype=float)


def run_forecast(pkg, lk):
    parts_out = []
    agg_daily_mean = np.zeros(pkg["horizon_days"])
    agg_daily_p90 = np.zeros(pkg["horizon_days"])
    agg_baseline = np.zeros(pkg["horizon_days"])
    # store per-part daily arrays for downstream readiness/risk
    cache = {}

    seed = 0
    for p in pkg["platforms"]:
        pid = p["platform_id"]
        for prt in p["parts"]:
            nsn = prt["nsn"]
            du, fleet_units = daily_usage_matrix(pkg, lk, pid, nsn)
            u0 = init_usage_vector(pkg, pid, nsn, du.shape[0])
            seed += 1
            sim = rel.simulate_part_demand(u0, du, prt["weibull_k"],
                                           prt["weibull_lambda_hours"],
                                           trials=TRIALS, seed=seed)
            hist_daily = history_daily_for_part(pkg, nsn)
            base = rel.baseline_moving_average(hist_daily, pkg["horizon_days"])

            wl, w_mean = weekly_buckets(sim["daily_mean"], pkg["horizon_days"])
            _, w_p50 = weekly_buckets(sim["daily_p50"], pkg["horizon_days"])
            _, w_p90 = weekly_buckets(sim["daily_p90"], pkg["horizon_days"])
            _, w_base = weekly_buckets(base, pkg["horizon_days"])

            peak_week = int(np.argmax(w_mean)) + 1
            parts_out.append({
                "platform_id": pid,
                "platform_name": p["name"],
                "nsn": nsn,
                "name": prt["name"],
                "critical": prt["critical"],
                "mtbf_hours": prt.get("mtbf_hours"),
                "lead_time_days": prt["lead_time_days"],
                "unit_cost_usd": prt["unit_cost_usd"],
                "weight_kg": prt["weight_kg"],
                "week_labels": wl,
                "weekly_mean": [round(x, 2) for x in w_mean],
                "weekly_p50": [round(x, 2) for x in w_p50],
                "weekly_p90": [round(x, 2) for x in w_p90],
                "weekly_baseline": [round(x, 2) for x in w_base],
                "total_mean": round(sim["total_mean"], 1),
                "total_p50": round(sim["total_p50"], 1),
                "total_p90": round(sim["total_p90"], 1),
                "total_baseline": round(float(base.sum()), 1),
                "peak_week": peak_week,
            })
            agg_daily_mean += sim["daily_mean"]
            agg_daily_p90 += sim["daily_p90"]
            agg_baseline += base
            cache[nsn] = {
                "daily_mean": sim["daily_mean"],
                "daily_p90": sim["daily_p90"],
                "cum_mean": sim["cum_mean"],
                "cum_p90": sim["cum_p90"],
                "fleet_units": fleet_units,
                "platform_id": pid,
                "part": prt,
            }

    wl, agg_w_mean = weekly_buckets(agg_daily_mean, pkg["horizon_days"])
    _, agg_w_p90 = weekly_buckets(agg_daily_p90, pkg["horizon_days"])
    _, agg_w_base = weekly_buckets(agg_baseline, pkg["horizon_days"])
    peak_mean = max(agg_w_mean)
    peak_base = max(agg_w_base) if agg_w_base else 0.0
    spike_pct = round(100.0 * (peak_mean / peak_base - 1.0)) if peak_base > 1e-9 else None
    aggregate = {
        "week_labels": wl,
        "weekly_mean": [round(x, 1) for x in agg_w_mean],
        "weekly_p90": [round(x, 1) for x in agg_w_p90],
        "weekly_baseline": [round(x, 1) for x in agg_w_base],
        "spike_week": int(np.argmax(agg_w_mean)) + 1,
        "spike_vs_baseline_pct": spike_pct,
    }
    return parts_out, aggregate, cache


def node_for_nsn_inventory(pkg, nsn):
    """On-hand split by node for a given NSN."""
    inv = pkg["inventory"]
    sub = inv[inv.nsn == nsn]
    return {r.node_id: int(r.on_hand) for r in sub.itertuples()}


def window_info(pkg):
    """Resupply windows as forecast-day indices + denial probs, per node."""
    w = pkg["resupply_windows"]
    cd = pkg["current_date"]
    info = {}
    for r in w.itertuples():
        rel = (datetime.strptime(r.date, "%Y-%m-%d").date() - cd).days
        if rel < 0 or rel >= pkg["horizon_days"]:
            continue
        info.setdefault(r.node_id, {"days": [], "denial": []})
        info[r.node_id]["days"].append(rel)
        info[r.node_id]["denial"].append(float(r.denial_prob))
    return info


def project_readiness(pkg, lk, cache, win):
    """
    Per (platform, node) availability projection. An asset is grounded when a
    CRITICAL part it needs has failed and no spare is on hand at its node.
    Worst-case 'no-pre-positioning' view (contested resupply assumed denied).
    """
    # group part cache by (platform, node)
    plat_node = {}
    for u in pkg["units"]:
        for pid in u["platforms"]:
            plat_node.setdefault(pid, set()).add(u["node_id"])

    horizon = pkg["horizon_days"]
    out = []
    magtf_curve = np.zeros(horizon)
    magtf_fleet = 0

    for p in pkg["platforms"]:
        pid = p["platform_id"]
        fleet_units = pkg["fleet_assignment"][pid]
        # assets per node for this platform
        for node in plat_node.get(pid, []):
            node_asset_ct = sum(1 for un in fleet_units
                                if lk["node_by_unit"][un] == node)
            if node_asset_ct == 0:
                continue
            wd = win.get(node, {"days": [], "denial": []})
            B = np.zeros(horizon)   # total critical backorder (part-instances) at node
            drivers = []
            for prt in p["parts"]:
                if not prt["critical"]:
                    continue
                nsn = prt["nsn"]
                c = cache.get(nsn)
                if c is None:
                    continue
                share = node_asset_ct / max(len(fleet_units), 1)
                daily = c["daily_mean"] * share
                on_hand = node_for_nsn_inventory(pkg, nsn).get(node, 0)
                proj = rel.project_inventory(daily, on_hand, par=on_hand,
                                             window_rel_days=wd["days"],
                                             window_denial=wd["denial"], horizon=horizon)
                B += proj["backorder"]
                if proj["first_stockout_day"] is not None:
                    drivers.append({"nsn": nsn, "name": prt["name"],
                                    "first_nmc_day": int(proj["first_stockout_day"]),
                                    "lead_time_days": prt["lead_time_days"]})
            # Expected number of DISTINCT assets with >=1 unfilled critical part
            # (balls-into-bins): saturates gracefully instead of compounding to ~0.
            availability = np.exp(-B / max(node_asset_ct, 1))
            grounded = node_asset_ct * (1.0 - availability)
            dtf = None
            below = np.where(grounded >= 1.0)[0]
            if len(below):
                dtf = int(below[0])
            drivers = sorted(drivers, key=lambda x: x["first_nmc_day"])[:3]
            out.append({
                "platform_id": pid,
                "platform_name": p["name"],
                "node_id": node,
                "fleet_at_node": node_asset_ct,
                "availability_curve": [round(float(x), 3) for x in availability],
                "min_availability": round(float(availability.min()), 3),
                "end_availability": round(float(availability[-1]), 3),
                "days_to_first_nmc": dtf,
                "expected_nmc_assets_end": round(float(grounded[-1]), 1),
                "top_drivers": drivers,
            })
            magtf_curve += (node_asset_ct - grounded)
            magtf_fleet += node_asset_ct

    magtf_avail = (magtf_curve / max(magtf_fleet, 1))
    out_sorted = sorted(out, key=lambda x: x["min_availability"])
    summary = {
        "magtf_fleet": magtf_fleet,
        "magtf_availability_curve": [round(float(x), 3) for x in magtf_avail],
        "magtf_min_availability": round(float(magtf_avail.min()), 3),
        "magtf_end_availability": round(float(magtf_avail[-1]), 3),
    }
    return out_sorted, summary


def score_risk(pkg, lk, cache, win):
    """
    Ranked risk per (platform, part, node) using the resupply-aware inventory
    projection (consistent with the readiness model). Score (0-100) is an
    interpretable weighting of: shortfall severity, criticality, lead time,
    resupply-denial exposure, and how early the stockout hits.
    """
    rows = []
    # mean denial per node (resupply-denial exposure)
    w = pkg["resupply_windows"]
    node_denial = {}
    for n in pkg["nodes"]:
        sub = w[w.node_id == n["node_id"]]
        node_denial[n["node_id"]] = (float(sub["denial_prob"].mean()) if len(sub)
                                     else (0.1 if n["role"] == "main" else 0.4))
    H = pkg["horizon_days"]
    plat_node = {}
    for u in pkg["units"]:
        for pid in u["platforms"]:
            plat_node.setdefault(pid, set()).add(u["node_id"])

    for nsn, c in cache.items():
        prt = c["part"]
        pid = c["platform_id"]
        fleet_units = c["fleet_units"]
        for node in plat_node.get(pid, []):
            n_node = sum(1 for un in fleet_units if lk["node_by_unit"][un] == node)
            share = n_node / max(len(fleet_units), 1)
            if share == 0:
                continue
            wd = win.get(node, {"days": [], "denial": []})
            daily = c["daily_mean"] * share
            total_demand = float(daily.sum())
            on_hand = node_for_nsn_inventory(pkg, nsn).get(node, 0)
            proj = rel.project_inventory(daily, on_hand, par=on_hand,
                                         window_rel_days=wd["days"],
                                         window_denial=wd["denial"], horizon=H)
            unmet = proj["total_unmet"]
            peak_bo = proj["peak_backorder"]
            dts = proj["first_stockout_day"]
            # severity = peak fraction of the node's fleet grounded by THIS part
            sev = float(np.clip(peak_bo / max(n_node, 1), 0.0, 1.0))   # frac of demand unmet
            crit = 1.0 if prt["critical"] else 0.3
            lead_n = float(np.clip(prt["lead_time_days"] / 60.0, 0.0, 1.0))
            denial_n = float(np.clip(node_denial.get(node, 0.3) / 0.5, 0.0, 1.0))
            early = float(np.clip(1.0 - (dts / H), 0.0, 1.0)) if dts is not None else 0.0
            modifier = 0.70 + 0.12 * lead_n + 0.10 * denial_n + 0.08 * early       # in [0.70, 1.00]
            risk = 100.0 * sev * (0.6 + 0.4 * crit) * modifier
            risk = float(np.clip(risk, 0, 100))
            cat = ("CRITICAL" if risk >= 55 else "HIGH" if risk >= 34
                   else "MEDIUM" if risk >= 16 else "LOW")
            rows.append({
                "platform_id": pid,
                "platform_name": prt.get("platform_name", pid),
                "nsn": nsn,
                "name": prt["name"],
                "node_id": node,
                "critical": prt["critical"],
                "on_hand": on_hand,
                "horizon_demand_mean": round(total_demand, 1),
                "peak_backorder": round(peak_bo, 1),
                "unmet_end": round(unmet, 1),
                "stockout_days": proj["stockout_days"],
                "days_to_stockout": dts,
                "lead_time_days": prt["lead_time_days"],
                "unit_cost_usd": prt["unit_cost_usd"],
                "weight_kg": prt["weight_kg"],
                "risk_score": round(risk, 1),
                "category": cat,
            })
    rows = sorted(rows, key=lambda x: x["risk_score"], reverse=True)
    return rows


def main():
    pkg = dataio.load(DATA)
    lk = dataio.lookups(pkg)
    print(f"READYCAST forecast — scenario: {pkg['scenario']['scenario_name']}")
    print(f"  forecasting {pkg['scenario']['n_part_lines']} part lines across "
          f"{pkg['scenario']['total_assets']} assets, {pkg['horizon_days']}-day horizon, "
          f"{TRIALS} Monte-Carlo trials/part")

    parts_out, aggregate, cache = run_forecast(pkg, lk)
    win = window_info(pkg)
    readiness, readiness_summary = project_readiness(pkg, lk, cache, win)
    risk = score_risk(pkg, lk, cache, win)

    with open(os.path.join(OUT, "forecast.json"), "w") as f:
        json.dump({"scenario": pkg["scenario"], "aggregate": aggregate, "parts": parts_out}, f, indent=2)
    with open(os.path.join(OUT, "readiness.json"), "w") as f:
        json.dump({"by_platform_node": readiness, "summary": readiness_summary}, f, indent=2)
    with open(os.path.join(OUT, "risk.json"), "w") as f:
        json.dump({"risks": risk}, f, indent=2)

    n_crit = sum(1 for r in risk if r["category"] == "CRITICAL")
    n_high = sum(1 for r in risk if r["category"] == "HIGH")
    print(f"  aggregate demand spike at week {aggregate['spike_week']} "
          f"(P90 peak {max(aggregate['weekly_p90'])} vs flat baseline {max(aggregate['weekly_baseline'])})")
    print(f"  MAGTF projected min availability: {readiness_summary['magtf_min_availability']*100:.0f}% "
          f"(end {readiness_summary['magtf_end_availability']*100:.0f}%)")
    print(f"  risk lines: {n_crit} CRITICAL, {n_high} HIGH (of {len(risk)})")
    print(f"  -> wrote forecast.json, readiness.json, risk.json to {os.path.abspath(OUT)}")


if __name__ == "__main__":
    main()
