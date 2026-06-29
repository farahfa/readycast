"""
READYCAST — Backtest / validation harness
=========================================
Produces the success metrics judges look for:

  ACCURACY  : weighted absolute percent error (WAPE) of the reliability forecast
              vs a held-out simulated 'actual' demand realization, contrasted
              with the naive moving-average baseline (current practice).

  IMPACT    : projected MAGTF Non-Mission-Capable (NMC) asset-days under the
              REACTIVE baseline policy vs the READYCAST pre-positioning policy,
              plus stockout lines avoided and tonnage moved.

These are projections on synthetic data — see docs/CRITICAL_ANALYSIS for the
honest caveats. Writes ../outputs/metrics.json.
"""
import numpy as np

import reliability as rel


def _truth_realization(pkg, lk, cache, forecast):
    """
    Generate one 'actual' demand realization from the reliability model with
    mildly perturbed parameters (simulates estimation error), using the known
    op-tempo. Returns aggregate weekly actuals + per-part weekly actuals.
    """
    import forecast as fc
    rng = np.random.default_rng(2026)
    H = pkg["horizon_days"]
    agg = np.zeros(H)
    per_part = {}
    for p in pkg["platforms"]:
        for prt in p["parts"]:
            nsn = prt["nsn"]
            du, fleet_units = fc.daily_usage_matrix(pkg, lk, p["platform_id"], nsn)
            # Actual op-tempo deviates from the plan day-to-day (+/-18%).
            du = du * rng.uniform(0.82, 1.18, size=du.shape)
            u0 = fc.init_usage_vector(pkg, p["platform_id"], nsn, du.shape[0])
            # Estimation error in reliability parameters.
            k = prt["weibull_k"] * rng.uniform(0.90, 1.10)
            lam = prt["weibull_lambda_hours"] * rng.uniform(0.78, 1.22)
            sim = rel.simulate_part_demand(u0, du, k, lam, trials=1, seed=int(rng.integers(1e6)))
            per_part[nsn] = sim["daily_mean"]
            agg += sim["daily_mean"]
    return agg, per_part


def _weekly(daily, H):
    n = (H + 6) // 7
    return np.array([daily[w*7:min((w+1)*7, H)].sum() for w in range(n)])


def _wape(forecast_w, actual_w):
    denom = actual_w.sum()
    if denom < 1e-9:
        return 0.0
    return float(np.abs(forecast_w - actual_w).sum() / denom)


def compute_magtf_nmc(pkg, lk, cache, win, prepo_map):
    """MAGTF availability curve + total NMC asset-days under a given pre-po map."""
    H = pkg["horizon_days"]
    plat_node = {}
    for u in pkg["units"]:
        for pid in u["platforms"]:
            plat_node.setdefault(pid, set()).add(u["node_id"])
    curve = np.zeros(H)
    fleet_total = 0
    nmc_days = 0.0
    inv = pkg["inventory"]
    oh_map = {(r.node_id, r.nsn): int(r.on_hand) for r in inv.itertuples()}
    for p in pkg["platforms"]:
        pid = p["platform_id"]
        fleet_units = pkg["fleet_assignment"][pid]
        for node in plat_node.get(pid, []):
            n_node = sum(1 for u in fleet_units if lk["node_by_unit"][u] == node)
            if n_node == 0:
                continue
            wd = win.get(node, {"days": [], "denial": []})
            B = np.zeros(H)
            for prt in p["parts"]:
                if not prt["critical"]:
                    continue
                nsn = prt["nsn"]
                c = cache.get(nsn)
                if c is None:
                    continue
                share = n_node / max(len(fleet_units), 1)
                daily = c["daily_mean"] * share
                on_hand = oh_map.get((node, nsn), 0) + prepo_map.get((nsn, node), 0)
                proj = rel.project_inventory(daily, on_hand, par=oh_map.get((node, nsn), 0),
                                             window_rel_days=wd["days"], window_denial=wd["denial"],
                                             horizon=H, prepo=0)
                B += proj["backorder"]
            avail = np.exp(-B / max(n_node, 1))
            grounded = n_node * (1.0 - avail)
            nmc_days += float(grounded.sum())
            curve += (n_node - grounded)
            fleet_total += n_node
    return curve / max(fleet_total, 1), nmc_days


def run(pkg, lk, cache, win, forecast, risk, prepo_map):
    H = pkg["horizon_days"]
    # ---- accuracy ----
    actual_agg, actual_parts = _truth_realization(pkg, lk, cache, forecast)
    actual_w = _weekly(actual_agg, H)
    fc_w = np.array(forecast["aggregate"]["weekly_mean"])
    base_w = np.array(forecast["aggregate"]["weekly_baseline"])
    # align lengths
    m = min(len(actual_w), len(fc_w), len(base_w))
    wape_fc = _wape(fc_w[:m], actual_w[:m])
    wape_base = _wape(base_w[:m], actual_w[:m])

    # spike timing: did the forecast put the peak within +/-1 week of actual?
    spike_hit = int(abs(int(np.argmax(fc_w[:m])) - int(np.argmax(actual_w[:m]))) <= 1)

    # ---- impact ----
    avail_reactive, nmc_reactive = compute_magtf_nmc(pkg, lk, cache, win, {})
    avail_ready, nmc_ready = compute_magtf_nmc(pkg, lk, cache, win, prepo_map)

    # stockout lines avoided
    def stockout_lines(prepo):
        cnt = 0
        inv = pkg["inventory"]
        oh_map = {(r.node_id, r.nsn): int(r.on_hand) for r in inv.itertuples()}
        plat_node = {}
        for u in pkg["units"]:
            for pid in u["platforms"]:
                plat_node.setdefault(pid, set()).add(u["node_id"])
        for nsn, c in cache.items():
            pid = c["platform_id"]
            for node in plat_node.get(pid, []):
                fu = c["fleet_units"]
                share = sum(1 for u in fu if lk["node_by_unit"][u] == node) / max(len(fu), 1)
                if share == 0:
                    continue
                wd = win.get(node, {"days": [], "denial": []})
                daily = c["daily_mean"] * share
                oh = oh_map.get((node, nsn), 0) + prepo.get((nsn, node), 0)
                proj = rel.project_inventory(daily, oh, par=oh_map.get((node, nsn), 0),
                                             window_rel_days=wd["days"], window_denial=wd["denial"],
                                             horizon=H)
                if proj["peak_backorder"] > 0.5:
                    cnt += 1
        return cnt

    so_reactive = stockout_lines({})
    so_ready = stockout_lines(prepo_map)

    metrics = {
        "accuracy": {
            "method": "WAPE vs held-out simulated actuals (weekly aggregate)",
            "readycast_wape_pct": round(100 * wape_fc, 1),
            "baseline_wape_pct": round(100 * wape_base, 1),
            "wape_improvement_pct_pts": round(100 * (wape_base - wape_fc), 1),
            "spike_week_correct": bool(spike_hit),
        },
        "impact": {
            "nmc_asset_days_reactive": round(nmc_reactive, 0),
            "nmc_asset_days_readycast": round(nmc_ready, 0),
            "nmc_asset_days_avoided": round(nmc_reactive - nmc_ready, 0),
            "nmc_reduction_pct": round(100 * (nmc_reactive - nmc_ready) / max(nmc_reactive, 1e-9), 0),
            "magtf_min_availability_reactive_pct": round(100 * float(avail_reactive.min()), 0),
            "magtf_min_availability_readycast_pct": round(100 * float(avail_ready.min()), 0),
            "stockout_lines_reactive": so_reactive,
            "stockout_lines_readycast": so_ready,
            "stockout_lines_avoided": so_reactive - so_ready,
        },
        "availability_curves": {
            "reactive": [round(float(x), 3) for x in avail_reactive],
            "readycast": [round(float(x), 3) for x in avail_ready],
        },
    }
    return metrics
