"""
READYCAST — Forecast job Lambda
===============================
The scheduled / on-demand compute job. Runs the full reliability-forecast
pipeline and writes the result bundle to the S3 data lake, where the API Lambda
and the dashboard read it.

Deployed with the AWS-managed AWSSDKPandas layer (provides numpy + pandas);
credentials come from the Lambda execution role (standard credential chain).

Env:
    READYCAST_DATA_DIR    bundled synthetic data (default: ./data/generated)
    READYCAST_OUT_BUCKET  S3 bucket to write the bundle to
    READYCAST_OUT_KEY     object key (default: bundles/dashboard_data.json)
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, "engine"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

DATA_DIR = os.environ.get("READYCAST_DATA_DIR", os.path.join(HERE, "data", "generated"))
OUT_BUCKET = os.environ.get("READYCAST_OUT_BUCKET")
OUT_KEY = os.environ.get("READYCAST_OUT_KEY", "bundles/dashboard_data.json")


def build_bundle() -> dict:
    import dataio
    import forecast as fc
    import prepo
    import backtest

    pkg = dataio.load(DATA_DIR)
    lk = dataio.lookups(pkg)
    parts_out, aggregate, cache = fc.run_forecast(pkg, lk)
    win = fc.window_info(pkg)
    readiness, readiness_summary = fc.project_readiness(pkg, lk, cache, win)
    risk = fc.score_risk(pkg, lk, cache, win)
    prepo_result, prepo_map = prepo.optimize(pkg, lk, cache, win, risk)
    metrics = backtest.run(pkg, lk, cache, win, {"aggregate": aggregate}, risk, prepo_map)
    return {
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


def handler(event=None, context=None) -> dict:
    bundle = build_bundle()
    body = json.dumps(bundle, default=str)

    if OUT_BUCKET:
        import boto3
        boto3.client("s3").put_object(
            Bucket=OUT_BUCKET, Key=OUT_KEY, Body=body.encode("utf-8"),
            ContentType="application/json",
        )
        dest = f"s3://{OUT_BUCKET}/{OUT_KEY}"
    else:
        # local invocation: write next to the other outputs
        out = os.path.join(HERE, "outputs", "dashboard_data.json")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w") as f:
            f.write(body)
        dest = out

    return {
        "statusCode": 200,
        "bundle_written_to": dest,
        "part_lines": bundle["scenario"]["n_part_lines"],
        "critical_risks": sum(1 for r in bundle["risk"] if r["category"] == "CRITICAL"),
        "nmc_reduction_pct": bundle["metrics"]["impact"]["nmc_reduction_pct"],
    }


if __name__ == "__main__":
    print(json.dumps(handler(), indent=2))
