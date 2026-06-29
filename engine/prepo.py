"""
READYCAST — Pre-positioning optimizer
=====================================
Turns the forecast/risk picture into concrete pre-positioning ORDERS: what to
push from the main base to each forward node, how much, and by when — before
the resupply window closes and the surge begins.

Constraints modeled (the contested-logistics crux):
  * limited pre-surge resupply-window throughput (kg) per forward node,
  * forward node storage capacity (kg),
  * main-base on-hand (cannot strip the main base bare).

Policy: greedy by risk score (critical / long-lead / denial-exposed first),
recommending the quantity that eliminates the projected backorder, then packing
those into the available window tonnage. Each recommendation is re-simulated to
report the projected backorder-days avoided.
"""
import numpy as np

import reliability as rel


def _surge_start_rel(pkg):
    for ph in pkg["scenario"]["phases"]:
        if ph["tempo"] == "SURGE":
            return ph["rel_start"]
    return 10


def _forward_load_kg(pkg, lk, node):
    """Approx current stored tonnage at a node (on_hand x weight)."""
    inv = pkg["inventory"]
    sub = inv[inv.node_id == node]
    total = 0.0
    for r in sub.itertuples():
        p = lk["part_index"].get(r.nsn)
        if p:
            total += r.on_hand * p["weight_kg"]
    return total


def optimize(pkg, lk, cache, win, risk, target_availability=0.90):
    H = pkg["horizon_days"]
    surge = _surge_start_rel(pkg)
    main = "CAMP_ANCHOR"
    cd = pkg["current_date"]
    from datetime import timedelta
    must_arrive_by = (cd + timedelta(days=surge)).isoformat()

    node_meta = lk["node_meta"]
    # Pre-surge window tonnage available for pre-positioning, per forward node
    # (reserve ~40% of the window for routine resupply; pre-po gets ~60%).
    node_budget = {}
    for nid, n in node_meta.items():
        if n["role"] != "forward":
            continue
        wd = win.get(nid, {"days": [], "denial": []})
        pre = [(d, p) for d, p in zip(wd["days"], wd["denial"]) if d < surge]
        # window capacity is in resupply_windows.csv
        w = pkg["resupply_windows"]
        cap = 0.0
        for d, p in pre:
            row = w[(w.node_id == nid)]
            # match by rel day
            for rr in row.itertuples():
                from datetime import datetime
                rel_d = (datetime.strptime(rr.date, "%Y-%m-%d").date() - cd).days
                if rel_d == d:
                    cap += rr.capacity_kg * (1.0 - rr.denial_prob)
        store_free = max(0.0, node_meta[nid]["storage_capacity_kg"] - _forward_load_kg(pkg, lk, nid))
        node_budget[nid] = {"window_kg": 0.85 * cap, "store_kg": store_free}

    # main-base on-hand per nsn
    inv = pkg["inventory"]
    main_oh = {r.nsn: int(r.on_hand) for r in inv[inv.node_id == main].itertuples()}

    recs = []
    used = {nid: {"window_kg": 0.0, "store_kg": 0.0} for nid in node_budget}
    total_bod_avoided = 0.0

    # Walk risk list (already sorted desc). Only forward nodes are pre-positionable.
    for rk in risk:
        node = rk["node_id"]
        if node not in node_budget:
            continue
        nsn = rk["nsn"]
        part = lk["part_index"][nsn]
        c = cache.get(nsn)
        if c is None:
            continue
        n_units = pkg["fleet_assignment"][rk["platform_id"]]
        share = sum(1 for u in n_units if lk["node_by_unit"][u] == node) / max(len(n_units), 1)
        daily = c["daily_mean"] * share
        on_hand = rk["on_hand"]
        wd = win.get(node, {"days": [], "denial": []})

        reactive = rel.project_inventory(daily, on_hand, par=on_hand,
                                         window_rel_days=wd["days"], window_denial=wd["denial"],
                                         horizon=H)
        if reactive["peak_backorder"] < 0.5:
            continue  # nothing to fix
        # recommended qty = enough to clear projected backorder, capped by main on-hand reserve
        want = int(np.ceil(reactive["peak_backorder"]))
        avail_from_main = max(0, main_oh.get(nsn, 0) - 2)  # leave a small main reserve
        qty = min(want, avail_from_main)
        if qty <= 0:
            continue
        # capacity packing
        unit_kg = part["weight_kg"]
        rem_win = node_budget[node]["window_kg"] - used[node]["window_kg"]
        rem_store = node_budget[node]["store_kg"] - used[node]["store_kg"]
        max_by_cap = int(min(rem_win, rem_store) // max(unit_kg, 1e-6))
        qty = min(qty, max_by_cap)
        if qty <= 0:
            continue

        withpp = rel.project_inventory(daily, on_hand, par=on_hand,
                                       window_rel_days=wd["days"], window_denial=wd["denial"],
                                       horizon=H, prepo=qty)
        bod_avoided = float(reactive["backorder"].sum() - withpp["backorder"].sum())
        total_bod_avoided += bod_avoided
        used[node]["window_kg"] += qty * unit_kg
        used[node]["store_kg"] += qty * unit_kg
        main_oh[nsn] = main_oh.get(nsn, 0) - qty

        reason = (f"{'CRITICAL ' if part['critical'] else ''}{part['name']} for "
                  f"{sum(1 for u in n_units if lk['node_by_unit'][u]==node)}× {rk['platform_id']} "
                  f"at {node_meta[node]['name']}. Surge demand outruns forward stock by "
                  f"D+{reactive['first_stockout_day']}; next window is denial-prone. "
                  f"Push {qty} ea (~{qty*unit_kg:.0f} kg) through the pre-surge window.")
        recs.append({
            "nsn": nsn,
            "name": part["name"],
            "platform_id": rk["platform_id"],
            "platform_name": rk["platform_name"],
            "from_node": main,
            "to_node": node,
            "to_node_name": node_meta[node]["name"],
            "qty": qty,
            "unit_weight_kg": unit_kg,
            "weight_kg_total": round(qty * unit_kg, 1),
            "unit_cost_usd": part["unit_cost_usd"],
            "cost_total_usd": round(qty * part["unit_cost_usd"], 0),
            "must_arrive_by": must_arrive_by,
            "risk_score": rk["risk_score"],
            "category": rk["category"],
            "reactive_days_to_stockout": reactive["first_stockout_day"],
            "projected_days_to_stockout": withpp["first_stockout_day"],
            "backorder_days_avoided": round(bod_avoided, 0),
            "reason": reason,
        })

    by_node = {}
    for nid, b in node_budget.items():
        node_recs = [r for r in recs if r["to_node"] == nid]
        by_node[nid] = {
            "node_name": node_meta[nid]["name"],
            "window_capacity_kg": round(b["window_kg"], 0),
            "allocated_kg": round(used[nid]["window_kg"], 0),
            "utilization_pct": round(100 * used[nid]["window_kg"] / max(b["window_kg"], 1e-6), 0),
            "lines": len(node_recs),
        }

    summary = {
        "must_arrive_by": must_arrive_by,
        "total_lines": len(recs),
        "total_units": int(sum(r["qty"] for r in recs)),
        "total_weight_kg": round(sum(r["weight_kg_total"] for r in recs), 0),
        "total_cost_usd": round(sum(r["cost_total_usd"] for r in recs), 0),
        "backorder_days_avoided": round(total_bod_avoided, 0),
    }
    prepo_map = {(r["nsn"], r["to_node"]): r["qty"] for r in recs}
    return {"summary": summary, "by_node": by_node, "recommendations": recs}, prepo_map
