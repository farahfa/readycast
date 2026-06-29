"""
READYCAST — Partner API (FastAPI + AWS Lambda)
==============================================
A clean, documented HTTP interface over the READYCAST engine outputs. This is
the integration surface a system integrator or GCSS-MC adapter would call.

Endpoints
---------
    GET  /health                      liveness + data freshness
    GET  /scenario                    scenario + node/unit context
    GET  /forecast                    aggregate demand + per-part curves
            ?nsn=...&platform=...&critical_only=true
    GET  /risk                        risk board
            ?category=CRITICAL&node=FOB_FALCON&platform=M1A1
    GET  /recommendations             pre-positioning plan
            ?node=FOB_FALCON
    GET  /readiness                   platform x node availability projection
    GET  /metrics                     validation metrics
    POST /copilot   {"question": "..."}   grounded natural-language answer

Run locally
-----------
    uvicorn api.app:app --reload --port 8080        # from repo root
    curl localhost:8080/risk?category=CRITICAL
    curl -X POST localhost:8080/copilot -H 'content-type: application/json' \
         -d '{"question":"what should I pre-position to FOB Falcon?"}'

Deploy to Lambda
----------------
The module exposes `handler` (via Mangum) for API Gateway -> Lambda. In a real
deployment the data bundle is read from S3 (READYCAST_BUNDLE_S3=s3://.../bundle.json);
locally it falls back to outputs/dashboard_data.json. Credentials always come
from the standard AWS credential chain.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Any, Dict, List, Optional

# ---- repo paths -------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
BUNDLE_LOCAL = os.path.join(ROOT, "outputs", "dashboard_data.json")
BUNDLE_S3 = os.environ.get("READYCAST_BUNDLE_S3")  # optional s3://bucket/key

# Make engine + copilot importable whether run from root or as a package.
import sys
for p in (os.path.join(ROOT, "engine"), os.path.join(ROOT, "copilot"), ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)


# --------------------------------------------------------------------------- #
# Data loading (S3 in cloud, local file otherwise) — cached
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def load_bundle() -> Dict[str, Any]:
    if BUNDLE_S3 and BUNDLE_S3.startswith("s3://"):
        try:
            import boto3
            _, _, rest = BUNDLE_S3.partition("s3://")
            bucket, _, key = rest.partition("/")
            obj = boto3.client("s3").get_object(Bucket=bucket, Key=key)
            return json.loads(obj["Body"].read())
        except Exception:
            pass  # fall back to local bundle so the service still starts
    with open(BUNDLE_LOCAL) as f:
        return json.load(f)


@lru_cache(maxsize=1)
def get_copilot():
    from copilot import LogisticsCoPilot  # noqa: WPS433
    return LogisticsCoPilot(load_bundle())


# --------------------------------------------------------------------------- #
# FastAPI app
# --------------------------------------------------------------------------- #
try:
    from fastapi import FastAPI, HTTPException, Query
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel

    app = FastAPI(
        title="READYCAST API",
        version="1.0.0",
        description="Contested-logistics parts demand forecasting and "
                    "pre-positioning recommendations.",
    )
    # The dashboard is a static SPA; allow it to call the API from anywhere in
    # the prototype. Tighten to known origins before production.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    class CoPilotRequest(BaseModel):
        question: str

    # ---- endpoints --------------------------------------------------------- #
    @app.get("/health")
    def health() -> Dict[str, Any]:
        b = load_bundle()
        return {
            "status": "ok",
            "scenario": b["scenario"]["scenario_name"],
            "generated_at": b.get("generated_at"),
            "part_lines": b["scenario"]["n_part_lines"],
            "assets": b["scenario"]["total_assets"],
        }

    @app.get("/scenario")
    def scenario() -> Dict[str, Any]:
        b = load_bundle()
        return {"scenario": b["scenario"], "nodes": b["nodes"], "units": b["units"]}

    @app.get("/forecast")
    def forecast(
        nsn: Optional[str] = Query(None),
        platform: Optional[str] = Query(None),
        critical_only: bool = Query(False),
    ) -> Dict[str, Any]:
        b = load_bundle()
        parts = b["parts"]
        if nsn:
            parts = [p for p in parts if p["nsn"] == nsn]
        if platform:
            pl = platform.lower()
            parts = [p for p in parts if pl in p["platform_id"].lower()
                     or pl in p["platform_name"].lower()]
        if critical_only:
            parts = [p for p in parts if p["critical"]]
        return {"aggregate": b["aggregate"], "parts": parts, "count": len(parts)}

    @app.get("/risk")
    def risk(
        category: Optional[str] = Query(None, description="CRITICAL|HIGH|MEDIUM|LOW"),
        node: Optional[str] = Query(None),
        platform: Optional[str] = Query(None),
    ) -> Dict[str, Any]:
        b = load_bundle()
        rows = b["risk"]
        if category:
            rows = [r for r in rows if r["category"] == category.upper()]
        if node:
            rows = [r for r in rows if node.lower() in r["node_id"].lower()]
        if platform:
            rows = [r for r in rows if platform.lower() in r["platform_name"].lower()]
        return {"risks": rows, "count": len(rows)}

    @app.get("/recommendations")
    def recommendations(node: Optional[str] = Query(None)) -> Dict[str, Any]:
        b = load_bundle()
        recs = b["recommendations"]
        if node:
            filtered = [r for r in recs["recommendations"]
                        if node.lower() in r["to_node"].lower()]
            return {"summary": recs["summary"], "by_node": recs["by_node"],
                    "recommendations": filtered, "count": len(filtered)}
        return recs

    @app.get("/readiness")
    def readiness() -> Dict[str, Any]:
        return load_bundle()["readiness"]

    @app.get("/metrics")
    def metrics() -> Dict[str, Any]:
        return load_bundle()["metrics"]

    @app.post("/copilot")
    def copilot(req: CoPilotRequest) -> Dict[str, Any]:
        q = (req.question or "").strip()
        if not q:
            raise HTTPException(status_code=400, detail="question is required")
        return get_copilot().answer(q)

    # ---- AWS Lambda adapter ----------------------------------------------- #
    # Same app, served behind API Gateway via Mangum.
    try:
        from mangum import Mangum
        handler = Mangum(app)
    except Exception:
        handler = None

except ImportError:
    # FastAPI not installed (e.g. local engine-only environment). The module
    # still imports so tooling/tests can introspect it; the app is unavailable.
    app = None
    handler = None


# --------------------------------------------------------------------------- #
# Pure-Lambda fallback handler (no FastAPI/Mangum dependency)
# --------------------------------------------------------------------------- #
def lambda_handler(event: Dict[str, Any], context: Any = None) -> Dict[str, Any]:
    """Minimal API Gateway (HTTP API v2) handler usable without FastAPI.

    Lets the CDK stack deploy a working endpoint even on a lean Lambda runtime.
    """
    method = (event.get("requestContext", {})
                   .get("http", {})
                   .get("method", "GET")).upper()
    raw_path = event.get("rawPath", "/")
    path = raw_path.rstrip("/") or "/"
    qs = event.get("queryStringParameters") or {}
    b = load_bundle()

    def ok(body: Any, code: int = 200) -> Dict[str, Any]:
        return {
            "statusCode": code,
            "headers": {"content-type": "application/json",
                        "access-control-allow-origin": "*"},
            "body": json.dumps(body, default=str),
        }

    try:
        if path == "/health":
            return ok({"status": "ok",
                       "scenario": b["scenario"]["scenario_name"]})
        if path == "/scenario":
            return ok({"scenario": b["scenario"], "nodes": b["nodes"],
                       "units": b["units"]})
        if path == "/forecast":
            parts = b["parts"]
            if qs.get("nsn"):
                parts = [p for p in parts if p["nsn"] == qs["nsn"]]
            if qs.get("critical_only") in ("true", "1"):
                parts = [p for p in parts if p["critical"]]
            return ok({"aggregate": b["aggregate"], "parts": parts})
        if path == "/risk":
            rows = b["risk"]
            if qs.get("category"):
                rows = [r for r in rows if r["category"] == qs["category"].upper()]
            if qs.get("node"):
                rows = [r for r in rows if qs["node"].lower() in r["node_id"].lower()]
            return ok({"risks": rows})
        if path == "/recommendations":
            return ok(b["recommendations"])
        if path == "/readiness":
            return ok(b["readiness"])
        if path == "/metrics":
            return ok(b["metrics"])
        if path == "/copilot" and method == "POST":
            payload = json.loads(event.get("body") or "{}")
            q = (payload.get("question") or "").strip()
            if not q:
                return ok({"error": "question is required"}, 400)
            return ok(get_copilot().answer(q))
        return ok({"error": "not found", "path": path}, 404)
    except Exception as e:
        return ok({"error": str(e)}, 500)
