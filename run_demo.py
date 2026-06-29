"""
READYCAST — end-to-end local pipeline
=====================================
Runs the full chain on the synthetic data and writes everything the dashboard
and docs need:

    forecast.json  readiness.json  risk.json  recommendations.json  metrics.json
    dashboard_data.json   (single bundle the static dashboard loads)

Usage:
    python run_demo.py            # uses existing data/generated
    python run_demo.py --regen    # regenerate synthetic data first
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(HERE, "engine")
DATA = os.path.join(HERE, "data", "generated")
OUT = os.path.join(HERE, "outputs")
sys.path.insert(0, ENGINE)
os.makedirs(OUT, exist_ok=True)


def main():
    if "--regen" in sys.argv:
        sys.path.insert(0, os.path.join(HERE, "data"))
        import generate_synthetic_data as gen
        gen.main()

    import dataio
    import forecast as fc
    import prepo
    import backtest

    pkg = dataio.load(DATA)
    lk = dataio.lookups(pkg)
    print(f"READYCAST pipeline — {pkg['scenario']['scenario_name']}")

    parts_out, aggregate, cache = fc.run_forecast(pkg, lk)
    win = fc.window_info(pkg)
    readiness, readiness_summary = fc.project_readiness(pkg, lk, cache, win)
    risk = fc.score_risk(pkg, lk, cache, win)
    prepo_result, prepo_map = prepo.optimize(pkg, lk, cache, win, risk)
    metrics = backtest.run(pkg, lk, cache, win, {"aggregate": aggregate}, risk, prepo_map)

    # individual artifacts
    dump = {
        "forecast.json": {"scenario": pkg["scenario"], "aggregate": aggregate, "parts": parts_out},
        "readiness.json": {"by_platform_node": readiness, "summary": readiness_summary},
        "risk.json": {"risks": risk},
        "recommendations.json": prepo_result,
        "metrics.json": metrics,
    }
    for name, obj in dump.items():
        with open(os.path.join(OUT, name), "w") as f:
            json.dump(obj, f, indent=2)

    # bundle for the static dashboard
    bundle = {
        "scenario": pkg["scenario"],
        "nodes": pkg["nodes"],
        "units": pkg["units"],
        "aggregate": aggregate,
        "parts": parts_out,
        "readiness": {"by_platform_node": readiness, "summary": readiness_summary},
        "risk": risk,
        "recommendations": prepo_result,
        "metrics": metrics,
        "generated_at": pkg["scenario"]["current_date"],
    }
    with open(os.path.join(OUT, "dashboard_data.json"), "w") as f:
        json.dump(bundle, f, indent=2)

    a = metrics["accuracy"]
    im = metrics["impact"]
    print("\n  ── VALIDATION ─────────────────────────────────────────────")
    print(f"  Forecast accuracy (WAPE):   READYCAST {a['readycast_wape_pct']}%  vs  "
          f"baseline {a['baseline_wape_pct']}%   (spike week correct: {a['spike_week_correct']})")
    print(f"  MAGTF NMC asset-days:       reactive {im['nmc_asset_days_reactive']:.0f}  ->  "
          f"READYCAST {im['nmc_asset_days_readycast']:.0f}   "
          f"({im['nmc_reduction_pct']:.0f}% fewer)")
    print(f"  MAGTF min availability:     reactive {im['magtf_min_availability_reactive_pct']:.0f}%  ->  "
          f"READYCAST {im['magtf_min_availability_readycast_pct']:.0f}%")
    print(f"  Stockout part-lines:        reactive {im['stockout_lines_reactive']}  ->  "
          f"READYCAST {im['stockout_lines_readycast']}  ({im['stockout_lines_avoided']} avoided)")
    print(f"  Pre-positioning order:      {prepo_result['summary']['total_lines']} lines, "
          f"{prepo_result['summary']['total_units']} ea, "
          f"{prepo_result['summary']['total_weight_kg']:.0f} kg, "
          f"must arrive by {prepo_result['summary']['must_arrive_by']}")
    print(f"\n  -> wrote 6 JSON artifacts to {os.path.abspath(OUT)}")


if __name__ == "__main__":
    main()
