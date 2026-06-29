"""
READYCAST — Logistics Co-Pilot (Amazon Bedrock)
================================================
A natural-language decision-support assistant for logistics leaders. It answers
questions like:

    "Which platforms are at greatest risk in the next two weeks?"
    "What should I pre-position to FOB Falcon before the surge?"
    "Why is the M1A1 fleet projected to go non-mission-capable?"

Design goals
------------
1. GROUNDED, NOT HALLUCINATED. Every answer is anchored to the numbers the
   READYCAST engine actually computed (forecast / risk / recommendations).
   The model is given a compact "situation brief" and instructed to answer
   only from it.

2. THE LIVE DEMO CAN NEVER FAIL ON MODEL ACCESS. The Bedrock model id is
   resolved at runtime from whatever is enabled in the account:
       BEDROCK_MODEL_ID env  ->  list_inference_profiles  ->
       list_foundation_models  ->  a small known-good candidate list.
   Bedrock is reached through the Converse API, which is uniform across Claude
   model generations.

3. DEGRADES GRACEFULLY. If boto3 / Bedrock is unavailable (e.g. an air-gapped
   edge node, or model access not yet granted), a deterministic rule-based
   responder answers from the same computed data, so the co-pilot is always
   useful — exactly the resilience a contested-logistics tool needs.

Credentials are always taken from the standard AWS credential chain. Nothing
is ever hard-coded here.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional

# Bedrock is reached only through the Converse API. Region comes from the
# environment / credential chain; never hard-coded.
DEFAULT_REGION = os.environ.get("AWS_REGION", "us-east-1")

# Priority list used only if discovery APIs are unavailable. Cross-region
# inference profile ids ("us.") are preferred because newer Claude models on
# Bedrock are served that way.
CANDIDATE_MODEL_IDS = [
    "us.anthropic.claude-sonnet-4-20250514-v1:0",
    "us.anthropic.claude-3-5-sonnet-20241022-v2:0",
    "anthropic.claude-3-5-sonnet-20241022-v2:0",
    "anthropic.claude-3-5-sonnet-20240620-v1:0",
    "anthropic.claude-3-sonnet-20240229-v1:0",
]

SYSTEM_PROMPT = (
    "You are READYCAST Co-Pilot, a logistics decision-support assistant for a "
    "deployed Marine Air-Ground Task Force operating in a contested, "
    "communications-degraded environment. You help commanders and logisticians "
    "decide which repair parts to pre-position, where, and by when.\n\n"
    "Rules:\n"
    "- Answer ONLY from the SITUATION BRIEF provided. Do not invent part "
    "numbers, quantities, dates, or platforms.\n"
    "- Be concise and decision-oriented. Lead with the answer, then the "
    "1-2 facts that justify it.\n"
    "- Use military logistics framing (NSN, NMC, pre-position, op-tempo). "
    "Speak plainly enough for a commander under time pressure.\n"
    "- If the brief does not contain the answer, say so and suggest what data "
    "would be needed. Never guess."
)


# --------------------------------------------------------------------------- #
# Situation brief — the grounding context
# --------------------------------------------------------------------------- #
def build_situation_brief(data: Dict[str, Any], max_risks: int = 8,
                          max_recs: int = 8) -> str:
    """Compact, model-friendly summary of the computed READYCAST picture."""
    sc = data["scenario"]
    agg = data["aggregate"]
    risks = data["risk"]
    recs = data["recommendations"]
    metrics = data["metrics"]
    rsum = data["readiness"]["summary"]

    lines: List[str] = []
    lines.append(f"SCENARIO: {sc['scenario_name']} (as of {sc['current_date']}).")
    lines.append(
        f"Force: {sc['total_assets']} assets, {sc['n_platform_types']} platform "
        f"types, {sc['n_part_lines']} Class-IX part lines, "
        f"{sc['horizon_days']}-day forecast horizon."
    )
    nodes = ", ".join(
        f"{n['name']} ({n['role']}, {n['connectivity']} comms)" for n in data["nodes"]
    )
    lines.append(f"Nodes: {nodes}.")

    sw = agg["spike_week"]
    lines.append(
        f"AGGREGATE DEMAND: spikes in {agg['week_labels'][sw]} "
        f"(+{agg['spike_vs_baseline_pct']:.0f}% vs a moving-average baseline). "
        f"Peak weekly demand P90 ~{max(agg['weekly_p90']):.0f} parts vs "
        f"~{max(agg['weekly_baseline']):.0f} for the baseline."
    )

    lines.append("\nTOP RISKS (part x node, highest first):")
    for r in risks[:max_risks]:
        d2s = r["days_to_stockout"]
        d2s_txt = f"{d2s}d to stockout" if d2s is not None else "no stockout projected"
        lines.append(
            f"- [{r['category']}] {r['name']} (NSN {r['nsn']}) on "
            f"{r['platform_name']} at {r['node_id']}: {d2s_txt}, "
            f"peak backorder {r['peak_backorder']:.0f}, "
            f"lead time {r['lead_time_days']}d, "
            f"{'mission-critical' if r['critical'] else 'non-critical'}."
        )

    s = recs["summary"]
    lines.append(
        f"\nPRE-POSITIONING PLAN: {s['total_lines']} lines, {s['total_units']} "
        f"units, {s['total_weight_kg']:.0f} kg; must arrive by {s['must_arrive_by']}."
    )
    for rc in recs["recommendations"][:max_recs]:
        lines.append(
            f"- Move {rc['qty']}x {rc['name']} (NSN {rc['nsn']}) -> {rc['to_node']} "
            f"for {rc['platform_name']} by {rc['must_arrive_by']} "
            f"[{rc['category']} risk]."
        )

    im = metrics["impact"]
    ac = metrics["accuracy"]
    lines.append(
        f"\nVALIDATED IMPACT: pre-positioning cuts Not-Mission-Capable "
        f"asset-days {im['nmc_asset_days_reactive']:.0f} -> "
        f"{im['nmc_asset_days_readycast']:.0f} ({im['nmc_reduction_pct']:.0f}% "
        f"fewer); lifts min fleet availability "
        f"{im['magtf_min_availability_reactive_pct']:.0f}% -> "
        f"{im['magtf_min_availability_readycast_pct']:.0f}%. Forecast WAPE "
        f"{ac['readycast_wape_pct']}% vs baseline {ac['baseline_wape_pct']}%."
    )
    bpn = data["readiness"]["by_platform_node"]
    if bpn:
        w = min(bpn, key=lambda x: x["min_availability"])
        lines.append(
            f"Worst-off (reactive): {w['platform_name']} at {w['node_id']} "
            f"troughs at {w['min_availability'] * 100:.0f}% availability "
            f"(first NMC ~D+{w['days_to_first_nmc']})."
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Bedrock model resolution
# --------------------------------------------------------------------------- #
def resolve_model_id(bedrock_client=None) -> Optional[str]:
    """Find a usable Claude model id without failing the demo.

    Order: BEDROCK_MODEL_ID env -> inference profiles -> foundation models ->
    known-good candidates. Returns None only if boto3 itself is missing.
    """
    env = os.environ.get("BEDROCK_MODEL_ID")
    if env:
        return env

    try:
        import boto3  # noqa: F401
    except Exception:
        return None

    try:
        bc = bedrock_client or boto3.client("bedrock", region_name=DEFAULT_REGION)
    except Exception:
        return CANDIDATE_MODEL_IDS[0]

    # 1) Cross-region inference profiles (preferred for newer Claude).
    try:
        profs = bc.list_inference_profiles().get("inferenceProfileSummaries", [])
        claude = [p for p in profs if "claude" in p.get("inferenceProfileId", "").lower()]
        if claude:
            claude.sort(key=lambda p: p.get("inferenceProfileId", ""), reverse=True)
            return claude[0]["inferenceProfileId"]
    except Exception:
        pass

    # 2) On-demand foundation models.
    try:
        fms = bc.list_foundation_models(byProvider="anthropic").get("modelSummaries", [])
        on_demand = [
            m for m in fms
            if "ON_DEMAND" in (m.get("inferenceTypesSupported") or [])
            and "claude" in m.get("modelId", "").lower()
        ]
        if on_demand:
            on_demand.sort(key=lambda m: m.get("modelId", ""), reverse=True)
            return on_demand[0]["modelId"]
    except Exception:
        pass

    # 3) Last-resort known-good list.
    return CANDIDATE_MODEL_IDS[0]


# --------------------------------------------------------------------------- #
# Deterministic fallback responder (no model required)
# --------------------------------------------------------------------------- #
class _RuleResponder:
    """Answers from the computed data using intent matching. Always available."""

    def __init__(self, data: Dict[str, Any]):
        self.data = data

    def answer(self, q: str) -> str:
        ql = q.lower()
        risks = self.data["risk"]
        recs = self.data["recommendations"]
        agg = self.data["aggregate"]
        im = self.data["metrics"]["impact"]

        # Optional platform filter mentioned in the question.
        plat = self._mentioned_platform(ql)

        if any(w in ql for w in ("pre-position", "preposition", "pre position",
                                 "what should i", "what do i move", "stage",
                                 "send forward", "recommend")):
            top = recs["recommendations"][:5]
            if plat:
                top = [r for r in recs["recommendations"] if plat in r["platform_name"].lower()][:5] or top
            if not top:
                return "No pre-positioning actions are recommended for that query."
            head = (f"Pre-position {recs['summary']['total_units']} units across "
                    f"{recs['summary']['total_lines']} lines, arriving by "
                    f"{recs['summary']['must_arrive_by']}. Highest-priority moves:")
            body = "\n".join(
                f"  - {r['qty']}x {r['name']} -> {r['to_node']} ({r['platform_name']}, "
                f"{r['category']} risk, by {r['must_arrive_by']})"
                for r in top
            )
            return head + "\n" + body

        if "why" in ql and plat:
            hits = [r for r in risks if plat in r["platform_name"].lower()][:3]
            if hits:
                lines = [f"{hits[0]['platform_name']} is at risk because:"]
                for r in hits:
                    d2s = r["days_to_stockout"]
                    when = f"projected stockout in {d2s} days" if d2s is not None else "tight margin"
                    lines.append(
                        f"  - {r['name']} (NSN {r['nsn']}) at {r['node_id']}: {when}, "
                        f"{r['lead_time_days']}-day lead time, peak backorder "
                        f"{r['peak_backorder']:.0f}. Op-tempo surge accelerates wear "
                        f"faster than past consumption would suggest."
                    )
                return "\n".join(lines)

        if any(w in ql for w in ("risk", "at risk", "which platform", "danger",
                                 "vulnerable", "worst", "exposed")):
            pool = [r for r in risks if r["category"] in ("CRITICAL", "HIGH")]
            if plat:
                pool = [r for r in risks if plat in r["platform_name"].lower()]
            pool = pool[:6] or risks[:6]
            head = "Highest-risk part/platform combinations:"
            body = "\n".join(
                f"  - [{r['category']}] {r['platform_name']} / {r['name']} at "
                f"{r['node_id']}: "
                + (f"{r['days_to_stockout']}d to stockout" if r['days_to_stockout'] is not None
                   else "watch") + f", lead time {r['lead_time_days']}d"
                for r in pool
            )
            return head + "\n" + body

        if any(w in ql for w in ("spike", "when", "surge", "peak", "demand")):
            sw = agg["spike_week"]
            return (f"Demand spikes in {agg['week_labels'][sw]} — about "
                    f"{agg['spike_vs_baseline_pct']:.0f}% above a moving-average "
                    f"baseline, driven by the decisive-action op-tempo surge. "
                    f"This is the window to have parts already forward.")

        if any(w in ql for w in ("availability", "readiness", "nmc",
                                 "mission capable", "impact", "benefit")):
            return (f"Reactive resupply lets the MAGTF fall to "
                    f"{im['magtf_min_availability_reactive_pct']:.0f}% min "
                    f"availability ({im['nmc_asset_days_reactive']:.0f} NMC "
                    f"asset-days). READYCAST pre-positioning holds it at "
                    f"{im['magtf_min_availability_readycast_pct']:.0f}% "
                    f"({im['nmc_asset_days_readycast']:.0f} NMC asset-days) — "
                    f"{im['nmc_reduction_pct']:.0f}% fewer.")

        # Default: a compact situation summary.
        crit = sum(1 for r in risks if r["category"] == "CRITICAL")
        high = sum(1 for r in risks if r["category"] == "HIGH")
        sw = agg["spike_week"]
        return (f"Situation: demand spikes in {agg['week_labels'][sw]} "
                f"(+{agg['spike_vs_baseline_pct']:.0f}%). {crit} critical and "
                f"{high} high-risk part lines. Recommended response: "
                f"pre-position {recs['summary']['total_units']} units by "
                f"{recs['summary']['must_arrive_by']} to cut projected NMC "
                f"asset-days by {im['nmc_reduction_pct']:.0f}%. Ask me about a "
                f"specific platform, node, or 'what to pre-position'.")

    def _mentioned_platform(self, ql: str) -> Optional[str]:
        names = set()
        for r in self.data["risk"]:
            names.add(r["platform_name"].lower())
        for token in re.split(r"[^a-z0-9]+", ql):
            for n in names:
                if token and token in n.split():
                    return token
        # also catch common shorthands
        for n in names:
            if n in ql:
                return n
        return None


# --------------------------------------------------------------------------- #
# Public Co-Pilot
# --------------------------------------------------------------------------- #
class LogisticsCoPilot:
    """Grounded Bedrock co-pilot with an always-available deterministic fallback."""

    def __init__(self, data: Dict[str, Any], region: str = DEFAULT_REGION,
                 model_id: Optional[str] = None):
        self.data = data
        self.region = region
        self.brief = build_situation_brief(data)
        self._fallback = _RuleResponder(data)
        self._runtime = None
        self._model_id = model_id

    # -- Bedrock plumbing ---------------------------------------------------- #
    def _ensure_runtime(self) -> bool:
        if self._runtime is not None:
            return True
        try:
            import boto3
            self._runtime = boto3.client("bedrock-runtime", region_name=self.region)
            if not self._model_id:
                self._model_id = resolve_model_id()
            return self._model_id is not None
        except Exception:
            return False

    def _bedrock_answer(self, question: str) -> str:
        resp = self._runtime.converse(
            modelId=self._model_id,
            system=[{"text": SYSTEM_PROMPT}],
            messages=[{
                "role": "user",
                "content": [{"text": f"SITUATION BRIEF:\n{self.brief}\n\n"
                                     f"QUESTION: {question}"}],
            }],
            inferenceConfig={"maxTokens": 600, "temperature": 0.2, "topP": 0.9},
        )
        blocks = resp["output"]["message"]["content"]
        return "".join(b.get("text", "") for b in blocks).strip()

    # -- Public API ---------------------------------------------------------- #
    def answer(self, question: str) -> Dict[str, Any]:
        """Return {answer, source, model_id}. Never raises for the caller."""
        if self._ensure_runtime():
            try:
                text = self._bedrock_answer(question)
                if text:
                    return {"answer": text, "source": "bedrock",
                            "model_id": self._model_id}
            except Exception as e:  # model access / throttle / network
                # fall through to deterministic answer; surface why in logs only
                os.environ.setdefault("READYCAST_LAST_BEDROCK_ERROR", str(e))
        return {"answer": self._fallback.answer(question),
                "source": "fallback", "model_id": self._model_id}


# --------------------------------------------------------------------------- #
# Convenience loader + CLI
# --------------------------------------------------------------------------- #
def load_copilot(bundle_path: Optional[str] = None) -> LogisticsCoPilot:
    here = os.path.dirname(os.path.abspath(__file__))
    bundle_path = bundle_path or os.path.join(here, "..", "outputs", "dashboard_data.json")
    with open(bundle_path) as f:
        data = json.load(f)
    return LogisticsCoPilot(data)


if __name__ == "__main__":
    import sys

    cp = load_copilot()
    if len(sys.argv) > 1:
        q = " ".join(sys.argv[1:])
        out = cp.answer(q)
        print(f"[{out['source']}] {out['answer']}")
    else:
        demo_qs = [
            "Which platforms are at greatest risk in the next two weeks?",
            "What should I pre-position to FOB Falcon before the surge?",
            "Why is the M1A1 fleet at risk?",
            "When does parts demand spike?",
            "What's the mission impact of acting now?",
        ]
        for q in demo_qs:
            out = cp.answer(q)
            print(f"\nQ: {q}\n[{out['source']}] {out['answer']}")
