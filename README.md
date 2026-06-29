# READYCAST

**Predict the failure. Pre-position the part. Preserve the mission.**

Reliability-based repair-parts demand forecasting and pre-positioning for a
deployed Marine Air-Ground Task Force (MAGTF) operating in **contested,
communications-degraded (DDIL) logistics** — where resupply windows are limited,
delayed, or denied.

READYCAST forecasts *which* Class-IX parts will be needed, *when* demand will
spike, *which* platforms are at risk of going Not-Mission-Capable (NMC), and
generates a concrete **pre-positioning order** to place parts forward *before*
equipment fails.

---

## The problem with existing tools

Commercial and legacy demand-planning tools **extrapolate past consumption**.
That works in steady-state sustainment. It fails in contested operations, where
an op-tempo surge and a harsh environment drive failures that *have not happened
yet* and therefore are not in the consumption history. By the time the trend
appears in the data, the platform is already down.

## The READYCAST approach (the innovation)

Instead of extrapolating history, READYCAST models **why parts fail**:

1. **Reliability / physics-informed demand** — a usage-stress-adjusted Weibull
   conditional-hazard model. Each asset's accumulated operating hours, the
   projected op-tempo, and the environment (heat, dust, terrain, salt) drive a
   Monte-Carlo forecast of part demand. This predicts spikes *before* they enter
   the consumption record.
2. **Mission-risk propagation** — parts shortfall → backorder depth → expected
   grounded assets → platform availability → MAGTF readiness.
3. **Resupply-window-aware pre-positioning** — a window-and-denial-aware
   optimizer that places the right parts forward through the last open window
   before the surge.
4. **Edge-resilient GenAI decision support** — the same forecast core runs at a
   disconnected tactical node; an Amazon Bedrock "Logistics Co-Pilot" answers
   natural-language what-if questions, grounded in the computed numbers.

---

## Validated results

Backtested against held-out simulated actuals on a 115-asset MAGTF, 50 Class-IX
part lines, 60-day horizon (`python run_demo.py`):

| Metric | Baseline (moving avg) | READYCAST |
|---|---|---|
| Forecast error (WAPE) | 47.3% | **5.9%** (~8× better) |
| Demand spike week detected | no | **yes** |
| MAGTF Not-Mission-Capable asset-days | 794 | **411 (−48%)** |
| MAGTF minimum availability | 64% | **72%** |

**Recommended action:** pre-position **143 units across 26 lines (~2 tons)** to
the forward node, **arriving by 2026-07-09** — before the decisive-action surge.
Forward M1A1 availability troughs at **24%** under reactive resupply (first NMC
at D+15); READYCAST closes that gap.

---

## Architecture (edge + cloud)

```
            CONTESTED / DDIL EDGE                 │            AWS CLOUD (us-east-1)
                                                  │
  ┌────────────────────────────────────┐         │   ┌──────────────────────────────────┐
  │  Forward node (Greengrass v2)       │         │   │  S3 data lake  (KMS, versioned)   │
  │  com.readycast.forecast             │         │   │     bundles/dashboard_data.json   │
  │   • SAME numpy forecast core        │         │   └───────────────┬──────────────────┘
  │   • runs fully disconnected         │         │        write ▲     │ read
  │   • store-and-forward sync ─────────┼── POST ─┼────────────┐│     ▼
  └────────────────────────────────────┘  /sync  │   ┌────────┴┴──────────────┐
                                                  │   │ Forecast Lambda (hourly)│  numpy/pandas layer
                                                  │   └─────────────────────────┘
                                                  │   ┌─────────────────────────┐   ┌──────────────┐
   logisticians / SI / GCSS-MC  ── HTTPS ─────────┼──▶│ HTTP API → API Lambda   │──▶│ Amazon Bedrock│
                                                  │   │ /forecast /risk /prepo   │   │ Claude (Conv.)│
   dashboard (CloudFront + S3, OAC) ◀─────────────┼───│ /readiness /metrics      │   └──────────────┘
                                                  │   │ /copilot                 │
                                                  │   └─────────────────────────┘
```

The **identical** `engine/` (numpy-only core) runs in the cloud Forecast Lambda
**and** on the Greengrass edge node — no code fork. That shared core is the
modularity story: same logic in cloud, edge, API, local demo, and backtest.

---

## Repo map

```
readycast/
├── data/        synthetic MAGTF dataset generator (platforms, op-tempo, env, maint, inventory)
├── engine/      THE CORE (numpy): reliability model, forecast, readiness, risk, pre-positioning, backtest
├── copilot/     Bedrock Logistics Co-Pilot (Converse API, auto model resolution, grounded fallback)
├── api/         FastAPI partner API + AWS Lambda handlers
├── edge/        Greengrass v2 component (recipe + edge runner with store-and-forward)
├── infra/       AWS CDK stack (data lake, Lambdas, API GW, CloudFront, least-privilege IAM, KMS)
├── dashboard/   single-file operational dashboard (theater map, risk, forecast, readiness, co-pilot)
├── outputs/     generated JSON artifacts + dashboard bundle
├── lambda_forecast.py   forecast-job Lambda handler (writes bundle to S3)
└── run_demo.py  end-to-end local pipeline + validation summary
```

---

## Quickstart

```bash
make setup        # install deps
make demo         # run the full pipeline, print validated metrics
make copilot      # ask the Logistics Co-Pilot demo questions
make edge         # run a disconnected forward node + store-and-forward
make api          # serve the partner API on http://localhost:8080
```

Open `dashboard/dashboard.html` for the operational picture (it loads the bundle
in `outputs/`, so it works with no backend running).

## Demo script (≈3 min)

1. `make demo` → show the validated metrics (8× accuracy, −48% NMC asset-days).
2. Open the dashboard → theater map, demand spike vs flat baseline, risk
   heatmap, the M1A1 readiness collapse, the pre-positioning order.
3. Ask the Co-Pilot: *"What should I pre-position to FOB Falcon before the
   surge?"* → grounded, specific answer.
4. `make edge` → same forecast running on a disconnected node; snapshot queued
   for sync. Cut the link, it keeps working.

---

## API reference

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | liveness + data freshness |
| GET | `/scenario` | scenario + node/unit context |
| GET | `/forecast` | aggregate demand + per-part curves (`?nsn=&platform=&critical_only=`) |
| GET | `/risk` | risk board (`?category=&node=&platform=`) |
| GET | `/recommendations` | pre-positioning plan (`?node=`) |
| GET | `/readiness` | platform × node availability projection |
| GET | `/metrics` | validation metrics |
| POST | `/copilot` | `{"question": "..."}` → grounded answer |

---

## AWS deployment

```bash
cd infra
pip install -r requirements.txt
cdk deploy            # outputs API URL, dashboard URL, data-lake bucket
```

Then upload the dashboard and trigger the first forecast:

```bash
aws s3 cp ../dashboard/dashboard.html s3://<DashboardBucketName>/dashboard.html
aws lambda invoke --function-name <ForecastFunction> /dev/stdout
```

**Bedrock model access:** the co-pilot auto-resolves whichever Claude model is
enabled in the account (env `BEDROCK_MODEL_ID` overrides). Enable model access
once in the Bedrock console (first-use form per account). If access is not yet
granted — or the node is disconnected — the co-pilot falls back to a
deterministic, fully grounded responder, so the demo never fails.

---

## Security & feasibility

- **Encryption:** S3 data lake is KMS-encrypted (customer-managed key, rotation
  on) and TLS-only; dashboard bucket is private behind CloudFront (OAC).
- **Least privilege:** Forecast Lambda writes only its bundle prefix; API Lambda
  reads only that prefix and may invoke only Claude model ARNs.
- **Credentials:** always from the standard AWS credential chain / Greengrass
  token-exchange role. Nothing is ever hard-coded.
- **Path to accreditation:** the design targets AWS GovCloud, IL4/IL5, and a
  FedRAMP path. See `docs/` for the full Critical Analysis (security, scaling,
  cost) and Integration Strategy (GCSS-MC, DLA, PIEE, NSN/MILSTRIP standards).

## Assumptions & limitations

The prototype runs on a **synthetic** MAGTF dataset modeled on realistic USMC
platforms, NSN-style part lines, and contested-littoral op-tempo. Reliability
parameters (Weibull k, λ) would be calibrated from GCSS-MC maintenance history
in production. Full assumptions, constraints, cost analysis, and roadmap are in
`docs/`.
