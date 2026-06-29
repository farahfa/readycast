"""
READYCAST — Reliability core
============================
The forecasting IP. This module is intentionally dependency-light (numpy only)
and free of any AWS/data-loading code so the *exact same model* runs in:
  * the cloud forecast Lambda / container,
  * the AWS IoT Greengrass edge component (disconnected operation),
  * the local demo, and
  * the backtest harness.

Approach (why this beats consumption-extrapolation):
  Each repair part is modeled as a Weibull(shape k, scale lambda) failure
  process in *operating hours*. Demand is driven by the CONDITIONAL hazard
  given each asset's accumulated, environment-stress-adjusted usage. So when
  operational tempo surges (more hours) AND a cohort of assets is deep into
  wear-out, the model predicts the demand spike *before* it appears in the
  historical average. Monte-Carlo over the fleet yields P50/P90 demand bands.
"""

import math
import numpy as np


def weibull_mtbf(k: float, lam: float) -> float:
    """Mean time between failures (operating hours) for Weibull(k, lambda)."""
    return lam * math.gamma(1.0 + 1.0 / k)


def stress_factor(temp_c: float, dust_idx: float, terrain_idx: float, salt_idx: float) -> float:
    """
    Environmental acceleration factor (>= 1.0) applied to operating hours.
    Canonical definition — the data generator mirrors this formula.
      heat  -> +2%/degree C above 30
      dust  -> abrasive wear (filters, seals, bearings)
      terrain -> shock/vibration loading
      salt  -> corrosion (littoral/maritime)
    """
    return (1.0
            + 0.015 * max(0.0, temp_c - 30.0)
            + 0.35 * dust_idx
            + 0.20 * terrain_idx
            + 0.15 * salt_idx)


def conditional_failure_prob(u0: np.ndarray, du: np.ndarray, k: float, lam: float) -> np.ndarray:
    """
    P(part fails during the next `du` operating hours | survived to `u0`).
    Vectorized Weibull conditional failure probability.
    """
    u0 = np.maximum(u0, 0.0)
    u1 = u0 + np.maximum(du, 0.0)
    # survival ratio S(u1)/S(u0) = exp((u0/lam)^k - (u1/lam)^k)
    expo = (u0 / lam) ** k - (u1 / lam) ** k
    return 1.0 - np.exp(expo)


def simulate_part_demand(init_usage: np.ndarray,
                         daily_usage: np.ndarray,
                         k: float,
                         lam: float,
                         trials: int = 400,
                         seed: int = 0):
    """
    Monte-Carlo demand for ONE part line across a fleet over the horizon.

    init_usage  : (N,)  accumulated effective-usage hours per asset at t0
    daily_usage : (N,T) stress-adjusted operating hours per asset per day
    returns dict with:
       daily_mean (T,), daily_p50 (T,), daily_p90 (T,),
       total_mean, total_p50, total_p90, trials_total (S,)  cumulative per trial
    """
    rng = np.random.default_rng(seed)
    N, T = daily_usage.shape
    S = trials
    U = np.repeat(init_usage.reshape(1, N), S, axis=0).astype(float)  # (S, N)
    demand = np.zeros((S, T), dtype=float)
    for t in range(T):
        du_t = daily_usage[:, t]                      # (N,)
        p = conditional_failure_prob(U, du_t[None, :], k, lam)  # (S, N)
        fail = rng.random((S, N)) < p
        demand[:, t] = fail.sum(axis=1)
        # renewal: failed parts replaced -> usage resets to 0; survivors accrue
        U = np.where(fail, 0.0, U + du_t[None, :])
    cum = demand.cumsum(axis=1)
    trials_total = cum[:, -1]
    return {
        "daily_mean": demand.mean(axis=0),
        "daily_p50": np.quantile(demand, 0.50, axis=0),
        "daily_p90": np.quantile(demand, 0.90, axis=0),
        "cum_mean": cum.mean(axis=0),
        "cum_p50": np.quantile(cum, 0.50, axis=0),
        "cum_p90": np.quantile(cum, 0.90, axis=0),
        "total_mean": float(demand.sum(axis=1).mean()),
        "total_p50": float(np.quantile(demand.sum(axis=1), 0.50)),
        "total_p90": float(np.quantile(demand.sum(axis=1), 0.90)),
        "trials_total": trials_total,
    }


def baseline_moving_average(history_daily: np.ndarray, horizon: int) -> np.ndarray:
    """
    Naive baseline = today's practice: project the trailing daily mean flat
    across the horizon. Deliberately blind to the upcoming tempo surge — this
    is what READYCAST is measured against.
    """
    if len(history_daily) == 0:
        return np.zeros(horizon)
    window = history_daily[-30:] if len(history_daily) >= 30 else history_daily
    return np.full(horizon, float(window.mean()))


def project_inventory(daily_demand,
                      on_hand0: float,
                      par: float,
                      window_rel_days,
                      window_denial,
                      horizon: int,
                      prepo: float = 0.0,
                      refill_to: float = None):
    """
    Deterministic single-(part, node) inventory projection with contested resupply.

    daily_demand    : (T,) expected daily demand at this node
    on_hand0        : starting stock
    par             : reactive reorder target (what current practice replenishes to)
    window_rel_days : list of forecast-day indices when a resupply window occurs
    window_denial   : matching list of denial probabilities for those windows
    prepo           : extra units pushed forward at t0 (READYCAST policy lever)
    refill_to       : replenishment target at each window (defaults to par)

    Resupply is modeled at expected value: a window delivers (1 - denial) of the
    quantity needed to reach `refill_to`. Unmet demand accrues as BACKORDER,
    which is what grounds aircraft/vehicles (the readiness driver).

    returns dict: balance(T), backorder(T), stockout_days, total_unmet,
                  first_stockout_day, peak_backorder
    """
    refill_to = par if refill_to is None else refill_to
    wd = {int(d): float(p) for d, p in zip(window_rel_days, window_denial)}
    oh = float(on_hand0) + float(prepo)
    backorder = 0.0
    bal = np.zeros(horizon)
    bo = np.zeros(horizon)
    for t in range(horizon):
        if t in wd:
            deliver = max(0.0, refill_to - oh) * (1.0 - wd[t])
            oh += deliver
        backorder += float(daily_demand[t])
        filled = min(oh, backorder)
        oh -= filled
        backorder -= filled
        bal[t] = oh
        bo[t] = backorder
    first = int(np.argmax(bo > 0)) if np.any(bo > 0) else None
    return {
        "balance": bal,
        "backorder": bo,
        "stockout_days": int((bo > 1e-9).sum()),
        "total_unmet": float(bo[-1]),
        "first_stockout_day": first,
        "peak_backorder": float(bo.max()),
    }
