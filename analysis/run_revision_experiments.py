#!/usr/bin/env python3
"""Comprehensive, deterministic revision experiment suite for AVIC-Monitor (R1).

Addresses Reviewer 2 Comments 2, 3, 4, 5, 7, 8, 9, 10 and Reviewer 1 Weaknesses B, C, D:
  - Suite A: Direct experimental isolation of declining informational complementarity
             vs. frozen-fusion misspecification + comparison with Team-Loss monitoring.
  - Suite B: Same-null variance-adaptive comparators (AVIC-Env-VA, AVIC-FloorEnv-VA,
             AVIC-VA-OldBound, EB-SameNull, AVIC-IPW, open-horizon power-law prior),
             deadline-specific detection probabilities, and cumulative pre-alarm loss.
  - Suite C: Data-generating diversity & specificity controls (boundary-proximate nulls,
             AI/human competence shifts alone, benign & extreme prevalence shifts alone,
             temporary dip, and multi-changepoint drift) with exact population targets.
  - Suite D: Minimum-useful-gain threshold sensitivity (zero-gain, multiple positive
             thresholds, and asymmetric thresholds (c_H, c_A)).
  - Suite E: Query-floor ablations under common conservative bounds, IPW vs. AIPW, and
             four nuisance gain-regression specifications.
  - Suite F: Fixed calendar deadlines, unresolved buffer sizes, prefix-blocking durations,
             heavy-tailed Pareto delays, and permanent-missingness stress/failure analyses.
  - Traces:  Complete 3,000-row event-level processing traces for independent inspection.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import simulator as sim  # noqa: E402

TRACE_DIR = HERE / "event_traces"
TRACE_DIR.mkdir(parents=True, exist_ok=True)


def exact_population_metrics(
    regime_type: int,
    param_val: float,
    eps: float = 0.02,
    n_grid: int = 20000,
) -> dict[str, float]:
    """Deterministic numerical integration over context x in [-1, 1] and all 8 (Y, A, H) cells."""
    x = -1.0 + (np.arange(n_grid) + 0.5) * 2.0 / n_grid
    d = (x + 1.0) / 2.0
    ea0 = np.clip(0.10 + 0.20 * d, 0.04, 0.46)
    eh0 = np.clip(0.12 + 0.20 * (1.0 - d), 0.04, 0.46)
    prior0 = expit(1.10 * x)

    ea = ea0.copy()
    eh = eh0.copy()
    prior = prior0.copy()
    dep_true = -0.65
    dep_comb = -0.65
    adapt_all = False

    if regime_type == 0:  # Stationary at dependence param_val
        dep_true = param_val
    elif regime_type == 1:  # Primary frozen-fusion dependence drift (completed magnitude param_val)
        dep_true = -0.65 + 1.47 * param_val
    elif regime_type == 2:  # Pure informational redundancy drift (adapted oracle fusion: dep_comb == dep_true)
        dep_true = -0.65 + 1.47 * param_val
        dep_comb = dep_true
        adapt_all = True
    elif regime_type == 3:  # Pure fusion-rule misspecification (true dep=-0.65, combiner uses drifted dep_comb)
        dep_true = -0.65
        dep_comb = -0.65 + 1.47 * param_val
    elif regime_type == 4:  # AI competence shift alone (param_val added to ea)
        ea = np.clip(ea0 + param_val, 0.02, 0.48)
    elif regime_type == 5:  # Human competence shift alone (param_val added to eh)
        eh = np.clip(eh0 + param_val, 0.02, 0.48)
    elif regime_type == 6:  # Prevalence logit intercept shift alone (param_val added to logit)
        prior = expit(1.10 * x + param_val)

    def q11_fn(e1, e2, r):
        if r >= 0.0:
            return e1 * e2 + r * (np.minimum(e1, e2) - e1 * e2)
        return e1 * e2 + r * (e1 * e2 - np.maximum(0.0, e1 + e2 - 1.0))

    q11_true = q11_fn(ea, eh, dep_true)
    ea_s = ea if adapt_all else ea0
    eh_s = eh if adapt_all else eh0
    pr_s = prior if adapt_all else prior0
    q11_scorer = q11_fn(ea_s, eh_s, dep_comb)

    def jprob(ba, bh, e1, e2, q):
        if ba == 0 and bh == 0:
            return 1.0 - e1 - e2 + q
        if ba == 0 and bh == 1:
            return e2 - q
        if ba == 1 and bh == 0:
            return e1 - q
        return q

    loss_a = 0.0
    loss_h = 0.0
    loss_ah = 0.0
    loss_ah_oracle = 0.0

    for y in (0, 1):
        for a in (0, 1):
            for h in (0, 1):
                py = prior if y == 1 else (1.0 - prior)
                w = py * jprob(a ^ y, h ^ y, ea, eh, q11_true)

                la1 = (1.0 - ea_s) if a == 1 else ea_s
                la0 = ea_s if a == 1 else (1.0 - ea_s)
                pa = np.clip(pr_s * la1 / (pr_s * la1 + (1.0 - pr_s) * la0), eps, 1.0 - eps)

                lh1 = (1.0 - eh_s) if h == 1 else eh_s
                lh0 = eh_s if h == 1 else (1.0 - eh_s)
                ph = np.clip(pr_s * lh1 / (pr_s * lh1 + (1.0 - pr_s) * lh0), eps, 1.0 - eps)

                num = pr_s * jprob(1 - a, 1 - h, ea_s, eh_s, q11_scorer)
                den = num + (1.0 - pr_s) * jprob(a, h, ea_s, eh_s, q11_scorer)
                pah = np.clip(num / den, eps, 1.0 - eps)

                num_o = prior * jprob(1 - a, 1 - h, ea, eh, q11_true)
                den_o = num_o + (1.0 - prior) * jprob(a, h, ea, eh, q11_true)
                pah_o = np.clip(num_o / den_o, eps, 1.0 - eps)

                loss_a += float(np.mean(w * (-np.log(pa if y == 1 else (1.0 - pa)))))
                loss_h += float(np.mean(w * (-np.log(ph if y == 1 else (1.0 - ph)))))
                loss_ah += float(np.mean(w * (-np.log(pah if y == 1 else (1.0 - pah)))))
                loss_ah_oracle += float(np.mean(w * (-np.log(pah_o if y == 1 else (1.0 - pah_o)))))

    return {
        "pop_gain_h": loss_a - loss_ah,
        "pop_gain_a": loss_h - loss_ah,
        "pop_loss_a": loss_a,
        "pop_loss_h": loss_h,
        "pop_loss_ah": loss_ah,
        "pop_loss_ah_adapted": loss_ah_oracle,
    }


def compute_versioned_envelope(
    q_floor: float,
    q_ceil: float = 0.80,
    eps: float = 0.02,
    l_m: float = -0.25,
    u_m: float = 1.0,
    pure_info_mode: bool = False,
) -> tuple[float, float, float, float, float, float]:
    """Compute exact deterministic bounds (U_H_env, U_A_env, U_H_floor, U_A_floor, L_H_env, L_A_env)
    for the versioned scorer and query propensity design."""
    xs = np.linspace(-1.0, 1.0, 50001)
    d = (xs + 1.0) / 2.0
    ea0 = np.clip(0.10 + 0.20 * d, 0.04, 0.46)
    eh0 = np.clip(0.12 + 0.20 * (1.0 - d), 0.04, 0.46)
    prior0 = expit(1.10 * xs)

    # If pure_info_mode or pure_fusion_misspec varies combiner r_comb in [-0.65, 0.82], take supremum over r_comb in [-0.65, 0.82] too!
    r_grid = np.linspace(-0.65, 0.82, 31) if pure_info_mode else np.array([-0.65])

    max_zh = -1e9; max_za = -1e9
    min_zh = 1e9; min_za = 1e9
    sup_phi_h = u_m; sup_phi_a = u_m
    inf_phi_h = l_m; inf_phi_a = l_m

    for r_c in r_grid:
        if r_c >= 0.0:
            q11 = ea0 * eh0 + r_c * (np.minimum(ea0, eh0) - ea0 * eh0)
        else:
            q11 = ea0 * eh0 + r_c * (ea0 * eh0 - np.maximum(0.0, ea0 + eh0 - 1.0))

        for y in (0, 1):
            for a in (0, 1):
                for h in (0, 1):
                    la1 = (1.0 - ea0) if a == 1 else ea0
                    la0 = ea0 if a == 1 else (1.0 - ea0)
                    pa = np.clip(prior0 * la1 / (prior0 * la1 + (1.0 - prior0) * la0), eps, 1.0 - eps)
                    lh1 = (1.0 - eh0) if h == 1 else eh0
                    lh0 = eh0 if h == 1 else (1.0 - eh0)
                    ph = np.clip(prior0 * lh1 / (prior0 * lh1 + (1.0 - prior0) * lh0), eps, 1.0 - eps)

                    if (1 - a) == 0 and (1 - h) == 0: p_y1 = 1.0 - ea0 - eh0 + q11
                    elif (1 - a) == 0 and (1 - h) == 1: p_y1 = eh0 - q11
                    elif (1 - a) == 1 and (1 - h) == 0: p_y1 = ea0 - q11
                    else: p_y1 = q11

                    if a == 0 and h == 0: p_y0 = 1.0 - ea0 - eh0 + q11
                    elif a == 0 and h == 1: p_y0 = eh0 - q11
                    elif a == 1 and h == 0: p_y0 = ea0 - q11
                    else: p_y0 = q11

                    num = prior0 * p_y1
                    pah = np.clip(num / (num + (1.0 - prior0) * p_y0), eps, 1.0 - eps)

                    zh = np.log(pah if y == 1 else (1.0 - pah)) - np.log(pa if y == 1 else (1.0 - pa))
                    za = np.log(pah if y == 1 else (1.0 - pah)) - np.log(ph if y == 1 else (1.0 - ph))
                    pi = np.clip(q_floor + (q_ceil - q_floor) * (1.0 - np.abs(2.0 * pa - 1.0)), q_floor, q_ceil)

                    max_zh = max(max_zh, float(zh.max()))
                    max_za = max(max_za, float(za.max()))
                    min_zh = min(min_zh, float(zh.min()))
                    min_za = min(min_za, float(za.min()))

                    sup_phi_h = max(sup_phi_h, float((l_m + (zh - l_m) / pi).max()))
                    sup_phi_a = max(sup_phi_a, float((l_m + (za - l_m) / pi).max()))
                    inf_phi_h = min(inf_phi_h, float((u_m + (zh - u_m) / pi).min()))
                    inf_phi_a = min(inf_phi_a, float((u_m + (za - u_m) / pi).min()))

    u_h_floor = max(u_m, l_m + (max_zh - l_m) / q_floor)
    u_a_floor = max(u_m, l_m + (max_za - l_m) / q_floor)
    return sup_phi_h + 1e-4, sup_phi_a + 1e-4, u_h_floor + 1e-4, u_a_floor + 1e-4, inf_phi_h - 1e-4, inf_phi_a - 1e-4


@njit(inline="always")
def _build_features(x, a, pa, reg_mode):
    """Feature vector of dimension up to 9 for nuisance regression ablation (Suite E):
      reg_mode == 0: IPW (zero prediction)
      reg_mode == 1: Intercept only (d=1)
      reg_mode == 2: Linear context (1, x) (d=2)
      reg_mode == 5: Default 5-feature basis (1, x, A, p^A, 1-|2p^A-1|)
      reg_mode == 9: Rich 9-feature nonlinear/interaction basis
    """
    phi = np.zeros(9, dtype=np.float64)
    if reg_mode == 0:
        return phi, 0
    unc = 1.0 - abs(2.0 * pa - 1.0)
    phi[0] = 1.0
    if reg_mode == 1:
        return phi, 1
    phi[1] = x
    if reg_mode == 2:
        return phi, 2
    phi[2] = float(a)
    phi[3] = pa
    phi[4] = unc
    if reg_mode == 5:
        return phi, 5
    phi[5] = x * x
    phi[6] = x * float(a)
    phi[7] = pa * (1.0 - pa)
    phi[8] = x * unc
    return phi, 9


@njit(inline="always")
def _ridge_pred_n(beta, phi, dim, clip_lo, clip_hi):
    if dim == 0:
        return 0.0
    v = 0.0
    for j in range(dim):
        v += beta[j] * phi[j]
    return min(clip_hi, max(clip_lo, v))


@njit(inline="always")
def _ridge_upd_n(beta, pinv, phi, dim, target):
    if dim == 0:
        return
    px = np.zeros(9, dtype=np.float64)
    for i in range(dim):
        s = 0.0
        for j in range(dim):
            s += pinv[i, j] * phi[j]
        px[i] = s
    den = 1.0
    for i in range(dim):
        den += phi[i] * px[i]
    res = target
    for i in range(dim):
        res -= beta[i] * phi[i]
    for i in range(dim):
        beta[i] += (px[i] / den) * res
    for i in range(dim):
        for j in range(dim):
            pinv[i, j] -= px[i] * px[j] / den


@njit(parallel=True)
def run_unified_kernel(
    seeds,
    regime_code,
    param_val,
    trans_len,
    q_floor,
    delay_mode,
    delay_param,
    miss_prob,
    timeout_skip,
    reg_mode,
    c_h,
    c_a,
    M_orig_override,
    U_h_env,
    U_a_env,
    U_h_floor,
    U_a_floor,
    L_h_env,
    L_a_env,
    ref_h,
    ref_a,
    ref_sd_h,
    ref_sd_a,
    ref_loss_ah,
    cusum_thresh,
):
    """Unified parallel kernel evaluating 9 simultaneous monitoring procedures + operational buffer/loss metrics.

    Regimes:
      0: Stationary dependence r = param_val (param_val=-0.65 is primary null; closer to -0.23 is boundary null)
      1: Primary dependence drift (frozen fusion, magnitude = param_val)
      2: Pure informational redundancy drift (adapted oracle fusion q_t^{AH} uses q11(r_t), magnitude = param_val)
      3: Pure fusion-rule misspecification drift (true r=-0.65 fixed, combiner drifts with magnitude = param_val)
      4: AI competence shift alone (ea_shift = param_val)
      5: Human competence shift alone (eh_shift = param_val)
      6: Prevalence shift alone (prior_logit_shift = param_val)
      7: Temporary / transient complementarity dip (drifts to param_val on [1400, 1850], recovers to -0.65 after 1850)
      8: Multi-changepoint complementarity regime (t=1000: d=0.45; t=1700: d=0.10; t=2100: d=1.00)

    Delay modes:
      0: Geometric with mean = delay_param (0 => immediate)
      1: Heavy-tailed Pareto with tail exponent alpha_tail = delay_param (scale d0 = 4.0)

    9 Monitors simultaneously tracked on exact same completed-prefix sequence:
      0: AVIC-Orig          (symmetric bound M_orig, 6 fixed fractions, 35-step uniform restarts)
      1: AVIC-VA-OldBound   (symmetric bound M_orig, predictable EWMA-aGRAPA, 35-step uniform restarts)
      2: EB-SameNull        (Empirical-Bernstein variance-adaptive comparator on [L_env, U_env], all-event restarts)
      3: AVIC-FloorEnv-VA   (floor-only versioned cap U_floor, predictable EWMA-aGRAPA, all-event restarts)
      4: AVIC-Env-VA-Grid35 (versioned envelope U_env, predictable EWMA-aGRAPA, 35-step uniform restarts)
      5: AVIC-Env-VA        (versioned envelope U_env, predictable EWMA-aGRAPA, all-event uniform restarts)
      6: AVIC-Env-VA-Open   (versioned envelope U_env, predictable EWMA-aGRAPA, infinite-horizon power-law prior w_s)
      7: TeamLoss-AV        (anytime-valid monitor of joint loss R_t^{AH} <= R_0^{AH} + 0.035)
      8: CUSUM              (calibrated reference-departure comparator; Rolling-z also tracked in col offset)
    """
    n_reps = len(seeds)
    n_events = 3000
    onset = 1000 if regime_code == 8 else 1400
    is_null_regime = 1 if (regime_code == 0 or (regime_code == 1 and param_val <= 0.25) or (regime_code == 6 and abs(param_val) <= 0.70)) else 0

    eps = 0.02
    B = math.log((1.0 - eps) / eps)
    M_orig = M_orig_override if M_orig_override > 0.0 else (B * (2.0 / q_floor - 1.0))
    U_loss = -math.log(eps)
    r_tl_thresh = ref_loss_ah + 0.035
    L_dr_tl = U_loss * (1.0 - 1.0 / q_floor)

    W_h_eb = U_h_env - L_h_env
    W_a_eb = U_a_env - L_a_env

    fractions = np.array([0.01, 0.03, 0.08, 0.18, 0.35, 0.60])
    gammas = np.array([0.985, 0.995, 0.9985])
    boundary = math.log(2.0 / 0.05)
    boundary_tl = math.log(1.0 / 0.05)
    K35 = (n_events + 34) // 35
    log_K35_6 = math.log(float(K35 * 6))
    log_K35_3 = math.log(float(K35 * 3))
    log_Kall_3 = math.log(float(n_events * 3))

    # Precompute open-ended summable prior weights w_s for s = 0..n_events-1:
    # Let w_s = c_norm / ((s + 25.0)^1.4) where sum_{s=0}^infty w_s = 1!
    # Using upper integral bound: sum_{s=0}^infty (s + 25)^(-1.4) <= 25^(-1.4) + int_0^infty (x+25)^(-1.4) dx = 25^(-1.4) + 2.5 * 25^(-0.4)
    norm_inf = (25.0 ** (-1.4)) + 2.5 * (25.0 ** (-0.4))
    log_w_open = np.empty(n_events, dtype=np.float64)
    rem_mass_open = np.empty(n_events, dtype=np.float64)
    cum_w = 0.0
    for s in range(n_events):
        ws = ((float(s) + 25.0) ** (-1.4)) / norm_inf
        log_w_open[s] = math.log(ws / 3.0)  # equally split across 3 EWMA learners
        cum_w += ws
        rem_mass_open[s] = max(1e-15, 1.0 - cum_w)

    # Output matrix: per replicate, 9 monitors * 10 metrics + 10 stream-level buffer/blocking/rolling diagnostics = 100 cols!
    # Per monitor m in 0..8 (base = m * 10):
    #   +0: early/false alarm (alarm < onset if not null, or any alarm if regime_code==0)
    #   +1: post-onset detected (alarm >= onset)
    #   +2: event_delay (alarm_event - onset, or nan)
    #   +3: cal_delay (alarm_clock - onset, or nan)
    #   +4: det_ev_500 (post-onset event delay <= 500)
    #   +5: det_ev_1000 (post-onset event delay <= 1000)
    #   +6: det_cal_deadline_3000 (post-onset alarm_clock <= 3000, i.e., before stream issuance ends!)
    #   +7: det_cal_500 (post-onset alarm_clock - onset <= 500 and alarm_clock <= 3000)
    #   +8: cum_excess_team_loss (sum_{t=onset}^{min(alarm_event, 2999)} max(0, loss_ah - min(loss_a, loss_h)))
    #   +9: cum_usefulness_deficit (sum_{t=onset}^{min(alarm_event, 2999)} max(0, c_h - zh, c_a - za))
    # Extra columns 90..99:
    #   90: rolling_z any alarm (null) / early alarm
    #   91: rolling_z post-onset det
    #   92: max_buffer_backlog (max over u <= 3000 of resolved-but-blocked events t > N(u))
    #   93: max_unresolved_pending (max over u <= 3000 of queried-and-unresolved events t <= u)
    #   94: max_prefix_stall_duration (longest calendar run within u <= 3000 where N(u) fails to advance)
    #   95: prefix_at_3000 (N(3000), i.e. completed prefix when issuance ends at clock 3000)
    #   96: query_rate
    #   97: bound_violations
    #   98: mean_post_dr_h
    #   99: mean_post_dr_a
    out = np.zeros((n_reps, 100), dtype=np.float64)

    for r_idx in prange(n_reps):
        state = seeds[r_idx]
        if state == np.uint64(0):
            state = np.uint64(88172645463393265)

        x_arr = np.empty(n_events, dtype=np.float64)
        a_arr = np.empty(n_events, dtype=np.int8)
        pa_arr = np.empty(n_events, dtype=np.float64)
        zh_arr = np.empty(n_events, dtype=np.float64)
        za_arr = np.empty(n_events, dtype=np.float64)
        la_arr = np.empty(n_events, dtype=np.float64)
        lh_arr = np.empty(n_events, dtype=np.float64)
        lah_arr = np.empty(n_events, dtype=np.float64)
        pi_arr = np.empty(n_events, dtype=np.float64)
        q_arr = np.empty(n_events, dtype=np.int8)
        arr_arr = np.empty(n_events, dtype=np.int64)

        q_cnt = 0
        for t in range(n_events):
            state, u = sim._rng_uniform_step(state)
            x = 2.0 * u - 1.0
            x_arr[t] = x
            d = (x + 1.0) / 2.0
            ea0 = min(0.46, max(0.04, 0.10 + 0.20 * d))
            eh0 = min(0.46, max(0.04, 0.12 + 0.20 * (1.0 - d)))
            prior0 = sim._expit_scalar(1.10 * x)

            prog = min(1.0, max(0.0, float(t - onset) / max(1.0, float(trans_len))))
            ea = ea0; eh = eh0; prior = prior0
            dep_true = -0.65; dep_comb = -0.65

            if regime_code == 0:
                dep_true = param_val
            elif regime_code == 1:
                dep_true = -0.65 + 1.47 * param_val * prog
            elif regime_code == 2:
                dep_true = -0.65 + 1.47 * param_val * prog
                dep_comb = dep_true
            elif regime_code == 3:
                dep_true = -0.65
                dep_comb = -0.65 + 1.47 * param_val * prog
            elif regime_code == 4:
                ea = min(0.48, max(0.02, ea0 + param_val * prog))
            elif regime_code == 5:
                eh = min(0.48, max(0.02, eh0 + param_val * prog))
            elif regime_code == 6:
                prior = sim._expit_scalar(1.10 * x + param_val * prog)
            elif regime_code == 7:
                # Temporary dip on [1400, 1850], recovery by 2000
                if t < 1400:
                    eff = 0.0
                elif t <= 1650:
                    eff = float(t - 1400) / 250.0
                elif t <= 1850:
                    eff = 1.0
                elif t <= 2000:
                    eff = max(0.0, 1.0 - float(t - 1850) / 150.0)
                else:
                    eff = 0.0
                dep_true = -0.65 + 1.47 * param_val * eff
            elif regime_code == 8:
                # Multi-changepoint: [1000..1700) d=0.45, [1700..2100) d=0.10, [2100..3000) d=1.00
                if t < 1000:
                    eff = 0.0
                elif t < 1700:
                    eff = 0.45 * min(1.0, float(t - 1000) / 150.0)
                elif t < 2100:
                    eff = 0.10
                else:
                    eff = 0.10 + 0.90 * min(1.0, float(t - 2100) / 150.0)
                dep_true = -0.65 + 1.47 * eff

            q11_true = sim._dependence_q11(ea, eh, dep_true)
            q11_comb = sim._dependence_q11(ea0, eh0, dep_comb)

            state, u = sim._rng_uniform_step(state)
            y = 1 if u < prior else 0
            state, u = sim._rng_uniform_step(state)
            p00 = 1.0 - ea - eh + q11_true
            p01 = eh - q11_true
            p10 = ea - q11_true
            if u < p00 + p01:
                ea_b = 0; eh_b = 0 if u < p00 else 1
            else:
                ea_b = 1; eh_b = 0 if u < p00 + p01 + p10 else 1
            a = y ^ ea_b; h = y ^ eh_b
            a_arr[t] = a

            pa = sim._posterior_single(a, ea0, prior0, eps)
            ph = sim._posterior_single(h, eh0, prior0, eps)
            pah = sim._posterior_joint(a, h, ea0, eh0, q11_comb, prior0, eps)
            la = sim._log_loss_scalar(y, pa, eps)
            lh = sim._log_loss_scalar(y, ph, eps)
            lah = sim._log_loss_scalar(y, pah, eps)

            zh_arr[t] = la - lah
            za_arr[t] = lh - lah
            la_arr[t] = la; lh_arr[t] = lh; lah_arr[t] = lah
            pa_arr[t] = pa

            pi = min(0.80, max(q_floor, q_floor + (0.80 - q_floor) * (1.0 - abs(2.0 * pa - 1.0))))
            pi_arr[t] = pi
            state, u = sim._rng_uniform_step(state)
            q = 1 if u < pi else 0
            q_arr[t] = q
            q_cnt += q

            # Draw delay (and optional permanent missingness)
            is_perm_miss = 0
            if q == 1 and miss_prob > 0.0:
                state, um = sim._rng_uniform_step(state)
                if um < miss_prob:
                    is_perm_miss = 1

            if delay_mode == 0:
                if delay_param <= 0.0:
                    delay = 0
                elif delay_param <= 1.0:
                    delay = 1
                else:
                    state, ud = sim._rng_uniform_step(state)
                    ud = max(1e-15, min(1.0 - 1e-15, ud))
                    delay = int(math.ceil(math.log1p(-ud) / math.log1p(-1.0 / delay_param)))
            else:
                # Heavy-tailed Pareto: D = ceil(4.0 * ((1 - U)^(-1/alpha_tail) - 1)) + 1, capped at 12000 for bucket array memory
                state, ud = sim._rng_uniform_step(state)
                ud = max(1e-12, min(1.0 - 1e-6, ud))
                raw_d = 4.0 * ((1.0 - ud) ** (-1.0 / delay_param) - 1.0) + 1.0
                delay = min(12000, int(math.ceil(raw_d)))

            if q == 0:
                arr_arr[t] = t
            elif is_perm_miss == 1:
                arr_arr[t] = -1  # Never resolves!
            else:
                arr_arr[t] = t + delay

        # Build event-arrival linked list up to max_clock
        max_clock = n_events
        for t in range(n_events):
            if arr_arr[t] > max_clock:
                max_clock = int(arr_arr[t])
            elif arr_arr[t] < 0 and timeout_skip > 0 and t + timeout_skip > max_clock:
                max_clock = t + timeout_skip

        head = np.full(max_clock + 1, -1, dtype=np.int64)
        nxt = np.full(n_events, -1, dtype=np.int64)
        for t in range(n_events):
            if arr_arr[t] >= 0:
                rc = int(arr_arr[t])
                nxt[t] = head[rc]
                head[rc] = t
        avail = np.zeros(n_events, dtype=np.uint8)  # 1 = resolved, 2 = timed-out skipped

        # Nuisance ridge regressions
        bh = np.zeros(9); ba = np.zeros(9); bl = np.zeros(9)
        ph_m = np.eye(9) / 5.0; pa_m = np.eye(9) / 5.0; pl_m = np.eye(9) / 5.0
        mh_old = np.empty(n_events); ma_old = np.empty(n_events)
        mh_env = np.empty(n_events); ma_env = np.empty(n_events)
        ml_env = np.empty(n_events)

        # Monitor states
        la_h0 = np.full(6, -math.inf); la_a0 = np.full(6, -math.inf)
        la_h1 = np.full(3, -math.inf); la_a1 = np.full(3, -math.inf)
        la_h2 = np.full(3, -math.inf); la_a2 = np.full(3, -math.inf)
        la_h3 = np.full(3, -math.inf); la_a3 = np.full(3, -math.inf)
        la_h4 = np.full(3, -math.inf); la_a4 = np.full(3, -math.inf)
        la_h5 = np.full(3, -math.inf); la_a5 = np.full(3, -math.inf)
        la_h6 = np.full(3, -math.inf); la_a6 = np.full(3, -math.inf)
        la_tl = np.full(3, -math.inf)

        ew_mh_old = np.zeros(3); ew_vh_old = np.full(3, 0.30)
        ew_ma_old = np.zeros(3); ew_va_old = np.full(3, 0.30)
        ew_mh_env = np.zeros(3); ew_vh_env = np.full(3, 0.30)
        ew_ma_env = np.zeros(3); ew_va_env = np.full(3, 0.30)
        ew_mtl = np.zeros(3); ew_vtl = np.full(3, 0.30)

        cusum_h = 0.0; cusum_a = 0.0
        roll_h = np.zeros(120); roll_a = np.zeros(120)
        rsum_h = 0.0; rsum_a = 0.0; rcnt = 0
        roll_alarm_ev = -1

        alarm_ev = np.full(9, -1, dtype=np.int64)
        alarm_cl = np.full(9, -1, dtype=np.int64)

        next_p = 0
        resolved_total = 0
        issued_queried_unresolved = 0
        max_buf_backlog = 0
        max_unres_pending = 0
        cur_stall = 0
        max_stall = 0
        prefix_at_3000 = 0
        b_viol = 0
        post_dr_h_sum = 0.0; post_dr_a_sum = 0.0; post_rel_cnt = 0

        clip_lo_env = 0.0 if reg_mode == 0 else -0.25
        clip_hi_env = 0.0 if reg_mode == 0 else 1.0
        clip_lo_old = 0.0 if reg_mode == 0 else -B
        clip_hi_old = 0.0 if reg_mode == 0 else B

        for clock in range(max_clock + 1):
            if clock < n_events:
                phi_f, dim = _build_features(x_arr[clock], a_arr[clock], pa_arr[clock], reg_mode)
                mh_old[clock] = _ridge_pred_n(bh, phi_f, dim, clip_lo_old, clip_hi_old)
                ma_old[clock] = _ridge_pred_n(ba, phi_f, dim, clip_lo_old, clip_hi_old)
                mh_env[clock] = _ridge_pred_n(bh, phi_f, dim, clip_lo_env, clip_hi_env)
                ma_env[clock] = _ridge_pred_n(ba, phi_f, dim, clip_lo_env, clip_hi_env)
                ml_env[clock] = _ridge_pred_n(bl, phi_f, dim, 0.0, U_loss if reg_mode > 0 else 0.0)
                if q_arr[clock] == 1:
                    issued_queried_unresolved += 1

            idx = head[clock]
            while idx >= 0:
                if avail[idx] == 0:
                    avail[idx] = 1
                    resolved_total += 1
                    if q_arr[idx] == 1:
                        issued_queried_unresolved -= 1
                idx = nxt[idx]

            # Optional timeout-skip heuristic for permanently unresolved cases when timeout_skip > 0:
            if timeout_skip > 0 and next_p < n_events and next_p <= clock - timeout_skip and avail[next_p] == 0:
                avail[next_p] = 2  # timed out -> impute cached prediction only (heuristic failure recovery!)
                resolved_total += 1
                if q_arr[next_p] == 1:
                    issued_queried_unresolved -= 1

            prev_p = next_p
            while next_p < n_events and avail[next_p] != 0:
                idx = next_p
                st_flag = avail[idx]
                q = q_arr[idx]; pi = pi_arr[idx]
                if q == 1 and st_flag == 1:
                    dr_h_old = mh_old[idx] + (zh_arr[idx] - mh_old[idx]) / pi
                    dr_a_old = ma_old[idx] + (za_arr[idx] - ma_old[idx]) / pi
                    dr_h_env = mh_env[idx] + (zh_arr[idx] - mh_env[idx]) / pi
                    dr_a_env = ma_env[idx] + (za_arr[idx] - ma_env[idx]) / pi
                    dr_tl = ml_env[idx] + (lah_arr[idx] - ml_env[idx]) / pi
                else:
                    # Either Q=0 or timed-out skip heuristic (st_flag==2)
                    dr_h_old = mh_old[idx]; dr_a_old = ma_old[idx]
                    dr_h_env = mh_env[idx]; dr_a_env = ma_env[idx]
                    dr_tl = ml_env[idx]

                if dr_h_env > U_h_env + 1e-7 or dr_a_env > U_a_env + 1e-7:
                    b_viol += 1

                if idx >= onset:
                    post_dr_h_sum += dr_h_env
                    post_dr_a_sum += dr_a_env
                    post_rel_cnt += 1

                ns35 = 1 if (idx % 35 == 0) else 0
                in35 = K35 - (idx // 35 + 1)
                lin35 = -math.inf if in35 == 0 else math.log(float(in35))
                in_all = n_events - (idx + 1)
                lin_all = -math.inf if in_all == 0 else math.log(float(in_all))
                lin_open = math.log(rem_mass_open[idx])

                xi_h_old = c_h - dr_h_old; xi_a_old = c_a - dr_a_old
                xi_h_env = c_h - dr_h_env; xi_a_env = c_a - dr_a_env
                xi_tl = dr_tl - r_tl_thresh

                # 0: AVIC-Orig
                lmh0 = -math.inf; lma0 = -math.inf
                for f in range(6):
                    if ns35 == 1:
                        la_h0[f] = sim._logaddexp_scalar(la_h0[f], 0.0)
                        la_a0[f] = sim._logaddexp_scalar(la_a0[f], 0.0)
                    lf_h = fractions[f] / max(1e-6, M_orig - c_h)
                    lf_a = fractions[f] / max(1e-6, M_orig - c_a)
                    la_h0[f] += math.log(max(1e-15, 1.0 + lf_h * xi_h_old))
                    la_a0[f] += math.log(max(1e-15, 1.0 + lf_a * xi_a_old))
                    lmh0 = sim._logaddexp_scalar(lmh0, sim._logaddexp_scalar(la_h0[f], lin35) - log_K35_6)
                    lma0 = sim._logaddexp_scalar(lma0, sim._logaddexp_scalar(la_a0[f], lin35) - log_K35_6)
                if alarm_ev[0] < 0 and (lmh0 >= boundary or lma0 >= boundary):
                    alarm_ev[0] = idx; alarm_cl[0] = clock

                # Monitors 1..7 across 3 predictable EWMA learners
                lmh1 = -math.inf; lma1 = -math.inf
                lmh2 = -math.inf; lma2 = -math.inf
                lmh3 = -math.inf; lma3 = -math.inf
                lmh4 = -math.inf; lma4 = -math.inf
                lmh5 = -math.inf; lma5 = -math.inf
                lmh6 = lin_open;  lma6 = lin_open
                lmtl = -math.inf

                for g in range(3):
                    mho = max(0.0, ew_mh_old[g]); mao = max(0.0, ew_ma_old[g])
                    mhe = max(0.0, ew_mh_env[g]); mae = max(0.0, ew_ma_env[g])
                    mtlg = max(0.0, ew_mtl[g])

                    # 1: AVIC-VA-OldBound (35-step restarts)
                    lh1 = min(0.90 / max(1e-6, M_orig - c_h), mho / max(1e-4, ew_vh_old[g]))
                    la1 = min(0.90 / max(1e-6, M_orig - c_a), mao / max(1e-4, ew_va_old[g]))
                    if ns35 == 1:
                        la_h1[g] = sim._logaddexp_scalar(la_h1[g], 0.0)
                        la_a1[g] = sim._logaddexp_scalar(la_a1[g], 0.0)
                    la_h1[g] += math.log(max(1e-15, 1.0 + lh1 * xi_h_old))
                    la_a1[g] += math.log(max(1e-15, 1.0 + la1 * xi_a_old))
                    lmh1 = sim._logaddexp_scalar(lmh1, sim._logaddexp_scalar(la_h1[g], lin35) - log_K35_3)
                    lma1 = sim._logaddexp_scalar(lma1, sim._logaddexp_scalar(la_a1[g], lin35) - log_K35_3)

                    # 2: EB-SameNull
                    vh_eb = max(0.04, ew_vh_env[g] - ew_mh_env[g]**2)
                    va_eb = max(0.04, ew_va_env[g] - ew_ma_env[g]**2)
                    lh2 = min(0.85 / W_h_eb, mhe / vh_eb)
                    la2 = min(0.85 / W_a_eb, mae / va_eb)
                    uh2 = W_h_eb * lh2; psih2 = -math.log(1.0 - uh2) - uh2
                    ua2 = W_a_eb * la2; psia2 = -math.log(1.0 - ua2) - ua2
                    etah = min(U_h_env, max(L_h_env, c_h - ew_mh_env[g]))
                    etaa = min(U_a_env, max(L_a_env, c_a - ew_ma_env[g]))
                    la_h2[g] = sim._logaddexp_scalar(la_h2[g], 0.0) + (lh2 * xi_h_env - (psih2 / (W_h_eb * W_h_eb)) * (dr_h_env - etah)**2)
                    la_a2[g] = sim._logaddexp_scalar(la_a2[g], 0.0) + (la2 * xi_a_env - (psia2 / (W_a_eb * W_a_eb)) * (dr_a_env - etaa)**2)
                    lmh2 = sim._logaddexp_scalar(lmh2, sim._logaddexp_scalar(la_h2[g], lin_all) - log_Kall_3)
                    lma2 = sim._logaddexp_scalar(lma2, sim._logaddexp_scalar(la_a2[g], lin_all) - log_Kall_3)

                    # 3: AVIC-FloorEnv-VA
                    lh3 = min(0.90 / max(1e-6, U_h_floor - c_h), mhe / max(1e-4, ew_vh_env[g]))
                    la3 = min(0.90 / max(1e-6, U_a_floor - c_a), mae / max(1e-4, ew_va_env[g]))
                    la_h3[g] = sim._logaddexp_scalar(la_h3[g], 0.0) + math.log(max(1e-15, 1.0 + lh3 * xi_h_env))
                    la_a3[g] = sim._logaddexp_scalar(la_a3[g], 0.0) + math.log(max(1e-15, 1.0 + la3 * xi_a_env))
                    lmh3 = sim._logaddexp_scalar(lmh3, sim._logaddexp_scalar(la_h3[g], lin_all) - log_Kall_3)
                    lma3 = sim._logaddexp_scalar(lma3, sim._logaddexp_scalar(la_a3[g], lin_all) - log_Kall_3)

                    # Common envelope factor for Monitors 4, 5, 6
                    lh_e = min(0.90 / max(1e-6, U_h_env - c_h), mhe / max(1e-4, ew_vh_env[g]))
                    la_e = min(0.90 / max(1e-6, U_a_env - c_a), mae / max(1e-4, ew_va_env[g]))
                    f_he = math.log(max(1e-15, 1.0 + lh_e * xi_h_env))
                    f_ae = math.log(max(1e-15, 1.0 + la_e * xi_a_env))

                    # 4: AVIC-Env-VA-Grid35
                    if ns35 == 1:
                        la_h4[g] = sim._logaddexp_scalar(la_h4[g], 0.0)
                        la_a4[g] = sim._logaddexp_scalar(la_a4[g], 0.0)
                    la_h4[g] += f_he; la_a4[g] += f_ae
                    lmh4 = sim._logaddexp_scalar(lmh4, sim._logaddexp_scalar(la_h4[g], lin35) - log_K35_3)
                    lma4 = sim._logaddexp_scalar(lma4, sim._logaddexp_scalar(la_a4[g], lin35) - log_K35_3)

                    # 5: AVIC-Env-VA (all-event uniform restarts)
                    la_h5[g] = sim._logaddexp_scalar(la_h5[g], 0.0) + f_he
                    la_a5[g] = sim._logaddexp_scalar(la_a5[g], 0.0) + f_ae
                    lmh5 = sim._logaddexp_scalar(lmh5, sim._logaddexp_scalar(la_h5[g], lin_all) - log_Kall_3)
                    lma5 = sim._logaddexp_scalar(lma5, sim._logaddexp_scalar(la_a5[g], lin_all) - log_Kall_3)

                    # 6: AVIC-Env-VA-Open (infinite-horizon summable prior w_s)
                    la_h6[g] = sim._logaddexp_scalar(la_h6[g], log_w_open[idx]) + f_he
                    la_a6[g] = sim._logaddexp_scalar(la_a6[g], log_w_open[idx]) + f_ae
                    lmh6 = sim._logaddexp_scalar(lmh6, la_h6[g])
                    lma6 = sim._logaddexp_scalar(lma6, la_a6[g])

                    # 7: TeamLoss-AV
                    denom_tl = max(1e-6, r_tl_thresh - L_dr_tl)
                    ltl = min(0.90 / denom_tl, mtlg / max(1e-4, ew_vtl[g]))
                    la_tl[g] = sim._logaddexp_scalar(la_tl[g], 0.0) + math.log(max(1e-15, 1.0 + ltl * xi_tl))
                    lmtl = sim._logaddexp_scalar(lmtl, sim._logaddexp_scalar(la_tl[g], lin_all) - log_Kall_3)

                    # Predictable EWMA updates AFTER computing current factors
                    gm = gammas[g]
                    ew_mh_old[g] = gm * ew_mh_old[g] + (1.0 - gm) * xi_h_old
                    ew_vh_old[g] = gm * ew_vh_old[g] + (1.0 - gm) * (xi_h_old * xi_h_old)
                    ew_ma_old[g] = gm * ew_ma_old[g] + (1.0 - gm) * xi_a_old
                    ew_va_old[g] = gm * ew_va_old[g] + (1.0 - gm) * (xi_a_old * xi_a_old)

                    ew_mh_env[g] = gm * ew_mh_env[g] + (1.0 - gm) * xi_h_env
                    ew_vh_env[g] = gm * ew_vh_env[g] + (1.0 - gm) * (xi_h_env * xi_h_env)
                    ew_ma_env[g] = gm * ew_ma_env[g] + (1.0 - gm) * xi_a_env
                    ew_va_env[g] = gm * ew_va_env[g] + (1.0 - gm) * (xi_a_env * xi_a_env)

                    ew_mtl[g] = gm * ew_mtl[g] + (1.0 - gm) * xi_tl
                    ew_vtl[g] = gm * ew_vtl[g] + (1.0 - gm) * (xi_tl * xi_tl)

                if alarm_ev[1] < 0 and (lmh1 >= boundary or lma1 >= boundary):
                    alarm_ev[1] = idx; alarm_cl[1] = clock
                if alarm_ev[2] < 0 and (lmh2 >= boundary or lma2 >= boundary):
                    alarm_ev[2] = idx; alarm_cl[2] = clock
                if alarm_ev[3] < 0 and (lmh3 >= boundary or lma3 >= boundary):
                    alarm_ev[3] = idx; alarm_cl[3] = clock
                if alarm_ev[4] < 0 and (lmh4 >= boundary or lma4 >= boundary):
                    alarm_ev[4] = idx; alarm_cl[4] = clock
                if alarm_ev[5] < 0 and (lmh5 >= boundary or lma5 >= boundary):
                    alarm_ev[5] = idx; alarm_cl[5] = clock
                if alarm_ev[6] < 0 and (lmh6 >= boundary or lma6 >= boundary):
                    alarm_ev[6] = idx; alarm_cl[6] = clock
                if alarm_ev[7] < 0 and (lmtl >= boundary_tl):
                    alarm_ev[7] = idx; alarm_cl[7] = clock

                # 8: CUSUM (on dr_old to match baseline calibration)
                cusum_h = max(0.0, cusum_h + ref_h - dr_h_old - 0.01)
                cusum_a = max(0.0, cusum_a + ref_a - dr_a_old - 0.01)
                if alarm_ev[8] < 0 and (cusum_h >= cusum_thresh or cusum_a >= cusum_thresh):
                    alarm_ev[8] = idx; alarm_cl[8] = clock

                # Rolling-z diagnostic
                rp = idx % 120
                if rcnt >= 120:
                    rsum_h -= roll_h[rp]; rsum_a -= roll_a[rp]
                else:
                    rcnt += 1
                roll_h[rp] = dr_h_old; roll_a[rp] = dr_a_old
                rsum_h += dr_h_old; rsum_a += dr_a_old
                if rcnt >= 120 and roll_alarm_ev < 0:
                    rzh = (rsum_h / 120.0 - ref_h) / (ref_sd_h / math.sqrt(120.0))
                    rza = (rsum_a / 120.0 - ref_a) / (ref_sd_a / math.sqrt(120.0))
                    if rzh <= -1.9599639845 or rza <= -1.9599639845:
                        roll_alarm_ev = idx

                # Update nuisance regressions ONLY when actually observed (q == 1 and st_flag == 1)
                if q == 1 and st_flag == 1 and reg_mode > 0:
                    phi_u, dim_u = _build_features(x_arr[idx], a_arr[idx], pa_arr[idx], reg_mode)
                    _ridge_upd_n(bh, ph_m, phi_u, dim_u, zh_arr[idx])
                    _ridge_upd_n(ba, pa_m, phi_u, dim_u, za_arr[idx])
                    _ridge_upd_n(bl, pl_m, phi_u, dim_u, lah_arr[idx])

                avail[idx] = 0
                next_p += 1

            # Track calendar-time buffer & stall diagnostics during active stream window clock < n_events
            if clock < n_events:
                # resolved_total events have resolved so far, of which next_p have been released -> resolved_total - next_p are resolved-but-blocked!
                blocked_now = resolved_total - next_p
                if blocked_now > max_buf_backlog:
                    max_buf_backlog = blocked_now
                if issued_queried_unresolved > max_unres_pending:
                    max_unres_pending = issued_queried_unresolved
                if next_p == prev_p:
                    cur_stall += 1
                    if cur_stall > max_stall:
                        max_stall = cur_stall
                else:
                    cur_stall = 0
                if clock == n_events - 1:
                    prefix_at_3000 = next_p

        # Populate per-monitor summary metrics
        for m in range(9):
            base = m * 10
            a_ev = alarm_ev[m]
            a_cl = alarm_cl[m]
            stop_ev = n_events - 1
            if a_ev >= 0:
                if regime_code == 0:
                    out[r_idx, base + 0] = 1.0
                    out[r_idx, base + 2] = np.nan
                    out[r_idx, base + 3] = np.nan
                    stop_ev = a_ev
                elif a_ev < onset:
                    out[r_idx, base + 0] = 1.0
                    out[r_idx, base + 2] = np.nan
                    out[r_idx, base + 3] = np.nan
                    stop_ev = onset - 1
                else:
                    out[r_idx, base + 1] = 1.0
                    ev_d = float(a_ev - onset)
                    cl_d = float(a_cl - onset)
                    out[r_idx, base + 2] = ev_d
                    out[r_idx, base + 3] = cl_d
                    if ev_d <= 500.0:
                        out[r_idx, base + 4] = 1.0
                    if ev_d <= 1000.0:
                        out[r_idx, base + 5] = 1.0
                    if a_cl < n_events:
                        out[r_idx, base + 6] = 1.0
                        if cl_d <= 500.0:
                            out[r_idx, base + 7] = 1.0
                    stop_ev = a_ev
            else:
                out[r_idx, base + 2] = np.nan
                out[r_idx, base + 3] = np.nan

            cum_ex = 0.0
            cum_def = 0.0
            if regime_code != 0 and stop_ev >= onset:
                for t in range(onset, stop_ev + 1):
                    ex_t = lah_arr[t] - min(la_arr[t], lh_arr[t])
                    if ex_t > 0.0:
                        cum_ex += ex_t
                    df_t = max(c_h - zh_arr[t], c_a - za_arr[t])
                    if df_t > 0.0:
                        cum_def += df_t
            out[r_idx, base + 8] = cum_ex
            out[r_idx, base + 9] = cum_def

        if roll_alarm_ev >= 0:
            if regime_code == 0 or roll_alarm_ev < onset:
                out[r_idx, 90] = 1.0
            else:
                out[r_idx, 91] = 1.0
        out[r_idx, 92] = float(max_buf_backlog)
        out[r_idx, 93] = float(max_unres_pending)
        out[r_idx, 94] = float(max_stall)
        out[r_idx, 95] = float(prefix_at_3000)
        out[r_idx, 96] = float(q_cnt) / float(n_events)
        out[r_idx, 97] = float(b_viol)
        out[r_idx, 98] = post_dr_h_sum / max(1, post_rel_cnt)
        out[r_idx, 99] = post_dr_a_sum / max(1, post_rel_cnt)

    return out


MONITOR_NAMES = [
    "AVIC-Orig",
    "AVIC-VA-OldBound",
    "EB-SameNull",
    "AVIC-FloorEnv-VA",
    "AVIC-Env-VA-Grid35",
    "AVIC-Env-VA",
    "AVIC-Env-VA-Open",
    "TeamLoss-AV",
    "CUSUM",
]


def summarize_kernel_output(
    raw: np.ndarray,
    meta: dict,
    selected_monitors: list[int] | None = None,
) -> list[dict]:
    if selected_monitors is None:
        selected_monitors = list(range(len(MONITOR_NAMES)))
    n = len(raw)
    rows = []
    for m in selected_monitors:
        b = m * 10
        fa_cnt = float(raw[:, b + 0].sum())
        det_cnt = float(raw[:, b + 1].sum())
        fa_lo, fa_hi = sim.wilson_interval(fa_cnt, n)
        det_lo, det_hi = sim.wilson_interval(det_cnt, n)
        ev_d = raw[:, b + 2]
        cl_d = raw[:, b + 3]
        ev_valid = ev_d[~np.isnan(ev_d)]
        cl_valid = cl_d[~np.isnan(cl_d)]
        rec = dict(meta)
        rec.update({
            "monitor": MONITOR_NAMES[m],
            "replications": n,
            "false_or_early_alarm_rate": fa_cnt / n,
            "fa_ci95_low": fa_lo,
            "fa_ci95_high": fa_hi,
            "detection_rate": det_cnt / n,
            "det_ci95_low": det_lo,
            "det_ci95_high": det_hi,
            "median_event_delay": float(np.median(ev_valid)) if len(ev_valid) else float("nan"),
            "median_calendar_delay": float(np.median(cl_valid)) if len(cl_valid) else float("nan"),
            "detect_ev_within_500": float(raw[:, b + 4].mean()),
            "detect_ev_within_1000": float(raw[:, b + 5].mean()),
            "detect_cal_by_horizon_3000": float(raw[:, b + 6].mean()),
            "detect_cal_within_500": float(raw[:, b + 7].mean()),
            "mean_cum_excess_loss": float(raw[:, b + 8].mean()),
            "mean_cum_usefulness_deficit": float(raw[:, b + 9].mean()),
            "rolling_z_false_or_early_rate": float(raw[:, 90].mean()),
            "rolling_z_detection_rate": float(raw[:, 91].mean()),
            "mean_max_blocked_buffer": float(raw[:, 92].mean()),
            "p95_max_blocked_buffer": float(np.percentile(raw[:, 92], 95)),
            "mean_max_unresolved_pending": float(raw[:, 93].mean()),
            "mean_max_prefix_stall": float(raw[:, 94].mean()),
            "p95_max_prefix_stall": float(np.percentile(raw[:, 94], 95)),
            "mean_prefix_at_3000": float(raw[:, 95].mean()),
            "mean_prefix_lag_at_3000": float(3000.0 - raw[:, 95].mean()),
            "mean_query_rate": float(raw[:, 96].mean()),
            "bound_violations": int(raw[:, 97].sum()),
            "mean_post_dr_h": float(raw[:, 98].mean()),
            "mean_post_dr_a": float(raw[:, 99].mean()),
        })
        rows.append(rec)
    return rows


def export_single_event_trace(
    out_csv: Path,
    seed: np.uint64,
    regime_code: int,
    param_val: float,
    delay_mode: int,
    delay_param: float,
    c_h: float,
    c_a: float,
    U_h_env: float,
    U_a_env: float,
) -> None:
    """Export complete 3,000-row event-level trace showing exact issuance, caching, release, score, and e-process order (Reviewer 2 Comment 10)."""
    n_events = 3000
    onset = 1400
    eps = 0.02
    B = math.log((1.0 - eps) / eps)
    q_floor = 0.25
    M_orig = B * (2.0 / q_floor - 1.0)
    state = np.uint64(seed)

    x_arr = np.empty(n_events); a_arr = np.empty(n_events, dtype=int); h_arr = np.empty(n_events, dtype=int)
    y_arr = np.empty(n_events, dtype=int); pa_arr = np.empty(n_events); zh_arr = np.empty(n_events); za_arr = np.empty(n_events)
    pi_arr = np.empty(n_events); q_arr = np.empty(n_events, dtype=int); arr_arr = np.empty(n_events, dtype=int)

    for t in range(n_events):
        state, u = sim._rng_uniform_step(state)
        x = 2.0 * u - 1.0
        x_arr[t] = x
        d = (x + 1.0) / 2.0
        ea0 = min(0.46, max(0.04, 0.10 + 0.20 * d))
        eh0 = min(0.46, max(0.04, 0.12 + 0.20 * (1.0 - d)))
        prior0 = sim._expit_scalar(1.10 * x)
        prog = min(1.0, max(0.0, float(t - onset) / 250.0))
        dep = param_val if regime_code == 0 else (-0.65 + 1.47 * param_val * prog)
        q11 = sim._dependence_q11(ea0, eh0, dep)
        q11_0 = sim._dependence_q11(ea0, eh0, -0.65)
        state, u = sim._rng_uniform_step(state)
        y = 1 if u < prior0 else 0
        state, u = sim._rng_uniform_step(state)
        p00 = 1.0 - ea0 - eh0 + q11; p01 = eh0 - q11; p10 = ea0 - q11
        if u < p00 + p01:
            ea_b = 0; eh_b = 0 if u < p00 else 1
        else:
            ea_b = 1; eh_b = 0 if u < p00 + p01 + p10 else 1
        a = y ^ ea_b; h = y ^ eh_b
        y_arr[t] = y; a_arr[t] = a; h_arr[t] = h
        pa = sim._posterior_single(a, ea0, prior0, eps)
        ph = sim._posterior_single(h, eh0, prior0, eps)
        pah = sim._posterior_joint(a, h, ea0, eh0, q11_0, prior0, eps)
        zh_arr[t] = sim._log_loss_scalar(y, pa, eps) - sim._log_loss_scalar(y, pah, eps)
        za_arr[t] = sim._log_loss_scalar(y, ph, eps) - sim._log_loss_scalar(y, pah, eps)
        pa_arr[t] = pa
        pi = min(0.80, max(q_floor, q_floor + (0.80 - q_floor) * (1.0 - abs(2.0 * pa - 1.0))))
        pi_arr[t] = pi
        state, u = sim._rng_uniform_step(state)
        q = 1 if u < pi else 0
        q_arr[t] = q
        if delay_mode == 0:
            state, ud = sim._rng_uniform_step(state)
            ud = max(1e-15, min(1.0 - 1e-15, ud))
            delay = int(math.ceil(math.log1p(-ud) / math.log1p(-1.0 / delay_param)))
        else:
            state, ud = sim._rng_uniform_step(state)
            ud = max(1e-12, min(1.0 - 1e-6, ud))
            delay = min(12000, int(math.ceil(4.0 * ((1.0 - ud) ** (-1.0 / delay_param) - 1.0) + 1.0)))
        arr_arr[t] = t if q == 0 else t + delay

    max_cl = max(int(arr_arr.max()), n_events)
    buckets = [[] for _ in range(max_cl + 1)]
    for t in range(n_events):
        buckets[arr_arr[t]].append(t)

    avail = np.zeros(n_events, dtype=int)
    bh = np.zeros(5); ba = np.zeros(5)
    ph_m = np.eye(5) / 5.0; pa_m = np.eye(5) / 5.0
    mh_cached = np.zeros(n_events); ma_cached = np.zeros(n_events)
    rel_clock = np.zeros(n_events, dtype=int)
    dr_h_rec = np.zeros(n_events); dr_a_rec = np.zeros(n_events)
    logE_orig_h = np.zeros(n_events); logE_orig_a = np.zeros(n_events)
    logE_va_h = np.zeros(n_events); logE_va_a = np.zeros(n_events)
    buf_blocked_at_rel = np.zeros(n_events, dtype=int)

    fractions = np.array([0.01, 0.03, 0.08, 0.18, 0.35, 0.60])
    gammas = np.array([0.985, 0.995, 0.9985])
    K35 = (n_events + 34) // 35
    la_h0 = np.full(6, -math.inf); la_a0 = np.full(6, -math.inf)
    la_h5 = np.full(3, -math.inf); la_a5 = np.full(3, -math.inf)
    ew_mh = np.zeros(3); ew_vh = np.full(3, 0.30)
    ew_ma = np.zeros(3); ew_va = np.full(3, 0.30)

    next_p = 0; res_tot = 0
    for clock in range(max_cl + 1):
        if clock < n_events:
            p = pa_arr[clock]
            phi = np.array([1.0, x_arr[clock], float(a_arr[clock]), p, 1.0 - abs(2.0 * p - 1.0)])
            mh_cached[clock] = float(np.clip(bh @ phi, -0.25, 1.0))
            ma_cached[clock] = float(np.clip(ba @ phi, -0.25, 1.0))
        for idx in buckets[clock]:
            avail[idx] = 1
            res_tot += 1
        while next_p < n_events and avail[next_p] == 1:
            idx = next_p
            rel_clock[idx] = clock
            buf_blocked_at_rel[idx] = res_tot - (idx + 1)
            q = q_arr[idx]; pi = pi_arr[idx]
            dr_h = mh_cached[idx] + (zh_arr[idx] - mh_cached[idx]) / pi if q == 1 else mh_cached[idx]
            dr_a = ma_cached[idx] + (za_arr[idx] - ma_cached[idx]) / pi if q == 1 else ma_cached[idx]
            dr_h_rec[idx] = dr_h; dr_a_rec[idx] = dr_a

            ns35 = 1 if (idx % 35 == 0) else 0
            in35 = K35 - (idx // 35 + 1)
            lin35 = -math.inf if in35 == 0 else math.log(float(in35))
            lmh0 = -math.inf; lma0 = -math.inf
            for f in range(6):
                if ns35 == 1:
                    la_h0[f] = np.logaddexp(la_h0[f], 0.0)
                    la_a0[f] = np.logaddexp(la_a0[f], 0.0)
                la_h0[f] += math.log(1.0 + (fractions[f] / (M_orig - c_h)) * (c_h - dr_h))
                la_a0[f] += math.log(1.0 + (fractions[f] / (M_orig - c_a)) * (c_a - dr_a))
                lmh0 = np.logaddexp(lmh0, np.logaddexp(la_h0[f], lin35) - math.log(K35 * 6))
                lma0 = np.logaddexp(lma0, np.logaddexp(la_a0[f], lin35) - math.log(K35 * 6))
            logE_orig_h[idx] = lmh0; logE_orig_a[idx] = lma0

            in_all = n_events - (idx + 1)
            lin_all = -math.inf if in_all == 0 else math.log(float(in_all))
            lmh5 = -math.inf; lma5 = -math.inf
            xi_h = c_h - dr_h; xi_a = c_a - dr_a
            for g in range(3):
                lh_e = min(0.90 / (U_h_env - c_h), max(0.0, ew_mh[g]) / max(1e-4, ew_vh[g]))
                la_e = min(0.90 / (U_a_env - c_a), max(0.0, ew_ma[g]) / max(1e-4, ew_va[g]))
                la_h5[g] = np.logaddexp(la_h5[g], 0.0) + math.log(1.0 + lh_e * xi_h)
                la_a5[g] = np.logaddexp(la_a5[g], 0.0) + math.log(1.0 + la_e * xi_a)
                lmh5 = np.logaddexp(lmh5, np.logaddexp(la_h5[g], lin_all) - math.log(n_events * 3))
                lma5 = np.logaddexp(lma5, np.logaddexp(la_a5[g], lin_all) - math.log(n_events * 3))
                gm = gammas[g]
                ew_mh[g] = gm * ew_mh[g] + (1.0 - gm) * xi_h
                ew_vh[g] = gm * ew_vh[g] + (1.0 - gm) * (xi_h * xi_h)
                ew_ma[g] = gm * ew_ma[g] + (1.0 - gm) * xi_a
                ew_va[g] = gm * ew_va[g] + (1.0 - gm) * (xi_a * xi_a)
            logE_va_h[idx] = lmh5; logE_va_a[idx] = lma5

            if q == 1:
                pu = pa_arr[idx]
                phi_u = np.array([1.0, x_arr[idx], float(a_arr[idx]), pu, 1.0 - abs(2.0 * pu - 1.0)])
                sim._ridge_update(bh, ph_m, phi_u, zh_arr[idx])
                sim._ridge_update(ba, pa_m, phi_u, za_arr[idx])
            avail[idx] = 0
            next_p += 1

    trace_df = pd.DataFrame({
        "event_idx": np.arange(n_events),
        "context_x": np.round(x_arr, 6),
        "ai_signal": a_arr,
        "human_signal_latent": h_arr,
        "outcome_y": y_arr,
        "p_ai": np.round(pa_arr, 6),
        "propensity_pi": np.round(pi_arr, 6),
        "queried_Q": q_arr,
        "cached_m_H": np.round(mh_cached, 6),
        "cached_m_A": np.round(ma_cached, 6),
        "outcome_arrival_clock": arr_arr,
        "prefix_release_clock": rel_clock,
        "blocked_buffer_after_release": buf_blocked_at_rel,
        "aipw_phi_H": np.round(dr_h_rec, 6),
        "aipw_phi_A": np.round(dr_a_rec, 6),
        "logE_orig_H": np.round(logE_orig_h, 6),
        "logE_orig_A": np.round(logE_orig_a, 6),
        "logE_env_va_H": np.round(logE_va_h, 6),
        "logE_env_va_A": np.round(logE_va_a, 6),
    })
    trace_df.to_csv(out_csv, index=False)


def main():
    t0 = time.time()
    ref = sim.reference_summary_numpy()
    c_default = ref["reference_gain"] - 0.035
    pop_ref = exact_population_metrics(0, -0.65)
    ref_loss_ah = pop_ref["pop_loss_ah"]
    cusum_h = 74.6547807224

    # Precompute versioned envelopes across query floors
    env_by_q = {}
    for qf in (0.10, 0.25, 0.40, 0.60):
        env_by_q[qf] = compute_versioned_envelope(qf)
    env_var_comb = compute_versioned_envelope(0.25, pure_info_mode=True)
    print("Envelopes by query floor:", {k: tuple(round(x, 3) for x in v[:4]) for k, v in env_by_q.items()})

    # Warmup unified kernel
    u_he, u_ae, u_hf, u_af, l_he, l_ae = env_by_q[0.25]
    _ = run_unified_kernel(
        np.asarray([np.uint64(1)], dtype=np.uint64),
        1, 1.0, 250, 0.25, 0, 7.0, 0.0, 0, 5, c_default, c_default,
        -1.0, u_he, u_ae, u_hf, u_af, l_he, l_ae,
        ref["gain_h"], ref["gain_a"], ref["sd_h"], ref["sd_a"], ref_loss_ah, cusum_h,
    )
    print(f"Kernel compiled in {time.time() - t0:.2f}s")

    def make_seeds(tag: str, n: int, code: int = 1) -> np.ndarray:
        ns = sim.stable_namespace(tag)
        return np.asarray([sim.seed_for(code, i, ns) for i in range(n)], dtype=np.uint64)

    # =========================================================================
    # SUITE A: Mechanism Isolation (R2.2) — 5,000 streams per cell
    # =========================================================================
    t_a = time.time()
    rows_a = []
    suite_a_specs = [
        ("A0_stationary_null", 0, -0.65, False, "No drift (stationary healthy null)"),
        ("A1_pure_info_redundancy", 2, 1.00, True, "Pure informational redundancy drift (adapted oracle fusion, zero fusion misspecification)"),
        ("A2_pure_fusion_misspec", 3, 1.00, True, "Pure fusion-rule misspecification (intact r=-0.65 complementarity, drifting combiner)"),
        ("A3_combined_frozen_drift", 1, 1.00, False, "Combined operational drift (declining complementarity + frozen reference fusion)"),
    ]
    for cell_id, r_code, p_val, var_c, desc in suite_a_specs:
        pop = exact_population_metrics(r_code, p_val)
        uh, ua, uhf, uaf, lh, la = env_var_comb if var_c else env_by_q[0.25]
        raw = run_unified_kernel(
            make_seeds(cell_id, 5000, r_code),
            r_code, p_val, 250, 0.25, 0, 7.0, 0.0, 0, 5, c_default, c_default,
            -1.0, uh, ua, uhf, uaf, lh, la,
            ref["gain_h"], ref["gain_a"], ref["sd_h"], ref["sd_a"], ref_loss_ah, cusum_h,
        )
        rows_a.extend(summarize_kernel_output(raw, {"cell_id": cell_id, "description": desc, **pop}, [0, 2, 5, 7, 8]))
    pd.DataFrame(rows_a).to_csv(HERE / "rev_suite_A_mechanisms.csv", index=False)
    print(f"Suite A done ({time.time() - t_a:.1f}s)")

    # =========================================================================
    # SUITE B: Fair Same-Null Comparators, Restarts, Deadlines & Cumulative Loss (R2.3, R2.4, R1.B, R1.C)
    # =========================================================================
    t_b = time.time()
    rows_b = []
    uh, ua, uhf, uaf, lh, la = env_by_q[0.25]
    for d_label, r_code, d_val in [
        ("B0_null", 0, -0.65),
        ("B1_benign_d025", 1, 0.25),
        ("B2_moderate_d050", 1, 0.50),
        ("B3_strong_d075", 1, 0.75),
        ("B4_primary_d100", 1, 1.00),
    ]:
        pop = exact_population_metrics(r_code, d_val)
        raw = run_unified_kernel(
            make_seeds(d_label, 5000, r_code),
            r_code, d_val, 250, 0.25, 0, 7.0, 0.0, 0, 5, c_default, c_default,
            -1.0, uh, ua, uhf, uaf, lh, la,
            ref["gain_h"], ref["gain_a"], ref["sd_h"], ref["sd_a"], ref_loss_ah, cusum_h,
        )
        rows_b.extend(summarize_kernel_output(raw, {"cell_id": d_label, "drift_param": d_val, **pop}))
    pd.DataFrame(rows_b).to_csv(HERE / "rev_suite_B_comparators_deadlines.csv", index=False)
    print(f"Suite B done ({time.time() - t_b:.1f}s)")

    # =========================================================================
    # SUITE C: Specificity & Data-Generating Diversity (R2.5, R1.D) — 3,000 streams/cell
    # =========================================================================
    t_c = time.time()
    rows_c = []
    # Find stationary r values for boundary-proximate nulls: min(theta) - c in {+0.015, +0.005, +0.001}
    from scipy.optimize import brentq
    r_plus015 = float(brentq(lambda r: exact_population_metrics(0, r)["pop_gain_h"] - (c_default + 0.015), -0.65, 0.2))
    r_plus005 = float(brentq(lambda r: exact_population_metrics(0, r)["pop_gain_h"] - (c_default + 0.005), -0.65, 0.2))
    r_plus001 = float(brentq(lambda r: exact_population_metrics(0, r)["pop_gain_h"] - (c_default + 0.001), -0.65, 0.2))

    suite_c_specs = [
        ("C1_boundary_null_015", 0, r_plus015, "Boundary null: human gain +0.015 nats above threshold"),
        ("C2_boundary_null_005", 0, r_plus005, "Boundary null: human gain +0.005 nats above threshold"),
        ("C3_boundary_null_001", 0, r_plus001, "Razor-close boundary null: human gain +0.001 nats above threshold"),
        ("C4_ai_comp_degrade", 4, 0.18, "AI competence degradation alone (+0.18 error shift)"),
        ("C5_ai_comp_improve", 4, -0.08, "AI competence improvement alone (-0.08 error shift; team loss drops while human increment falls)"),
        ("C6_human_comp_degrade", 5, 0.18, "Human competence degradation alone (+0.18 error shift)"),
        ("C7_prevalence_benign", 6, 0.65, "Benign outcome-prevalence shift (+0.65 logit shift; null still holds)"),
        ("C8_prevalence_extreme", 6, 2.20, "Extreme outcome-prevalence shift (+2.20 logit shift; gains drop below c)"),
        ("C9_temporary_dip", 7, 1.00, "Temporary complementarity dip on [1400, 1850] with full recovery"),
        ("C10_multi_changepoint", 8, 1.00, "Multi-changepoint drift (t=1000 moderate, t=1700 recovery, t=2100 severe)"),
    ]
    for cell_id, r_code, p_val, desc in suite_c_specs:
        pop = exact_population_metrics(r_code if r_code <= 6 else 1, p_val)
        raw = run_unified_kernel(
            make_seeds(cell_id, 3000, r_code),
            r_code, p_val, 250, 0.25, 0, 7.0, 0.0, 0, 5, c_default, c_default,
            -1.0, uh, ua, uhf, uaf, lh, la,
            ref["gain_h"], ref["gain_a"], ref["sd_h"], ref["sd_a"], ref_loss_ah, cusum_h,
        )
        rows_c.extend(summarize_kernel_output(raw, {"cell_id": cell_id, "description": desc, "param_val": p_val, **pop}, [0, 2, 5, 7, 8]))
    pd.DataFrame(rows_c).to_csv(HERE / "rev_suite_C_specificity_regimes.csv", index=False)
    print(f"Suite C done ({time.time() - t_c:.1f}s)")

    # =========================================================================
    # SUITE D: Minimum-Useful-Gain Threshold Sensitivity (R2.7) — 3,000 streams/cell
    # =========================================================================
    t_d = time.time()
    rows_d = []
    thresh_pairs = [
        ("T_zero_0_0", 0.00, 0.00),
        ("T_sym_004", 0.04, 0.04),
        ("T_sym_008", 0.08, 0.08),
        ("T_sym_default_0121", c_default, c_default),
        ("T_sym_tight_014", 0.14, 0.14),
        ("T_asym_0121_000", c_default, 0.00),
        ("T_asym_004_0121", 0.04, c_default),
    ]
    for t_id, ch_v, ca_v in thresh_pairs:
        for dm in (0.0, 0.25, 0.50, 0.75, 1.00):
            rc = 0 if dm == 0.0 else 1
            pv = -0.65 if dm == 0.0 else dm
            pop = exact_population_metrics(rc, pv)
            null_holds = (pop["pop_gain_h"] >= ch_v) and (pop["pop_gain_a"] >= ca_v)
            raw = run_unified_kernel(
                make_seeds(f"{t_id}_d{dm}", 3000, rc),
                rc, pv, 250, 0.25, 0, 7.0, 0.0, 0, 5, ch_v, ca_v,
                -1.0, uh, ua, uhf, uaf, lh, la,
                ref["gain_h"], ref["gain_a"], ref["sd_h"], ref["sd_a"], ref_loss_ah, cusum_h,
            )
            rows_d.extend(summarize_kernel_output(
                raw,
                {"thresh_id": t_id, "c_H": ch_v, "c_A": ca_v, "drift_magnitude": dm, "null_satisfied": null_holds, **pop},
                [0, 2, 5],
            ))
    pd.DataFrame(rows_d).to_csv(HERE / "rev_suite_D_thresholds.csv", index=False)
    print(f"Suite D done ({time.time() - t_d:.1f}s)")

    # =========================================================================
    # SUITE E: Query-Floor Mechanism & Nuisance Regression Ablations (R2.8, R1.B.1)
    # =========================================================================
    t_e = time.time()
    rows_e = []
    B_clip = math.log(49.0)
    M_common_010 = B_clip * (2.0 / 0.10 - 1.0)  # 73.9446
    M_common_025 = B_clip * (2.0 / 0.25 - 1.0)  # 27.2427
    uh010, ua010, uhf010, uaf010, lh010, la010 = env_by_q[0.10]

    # E1: Floor-specific bound vs Common conservative bound (locked at q=0.10 and locked at q=0.25)
    for qf in (0.10, 0.25, 0.40, 0.60):
        uh_q, ua_q, uhf_q, uaf_q, lh_q, la_q = env_by_q[qf]
        # (a) Floor-specific bound, AIPW (5 features)
        raw_spec = run_unified_kernel(
            make_seeds(f"E_spec_q{qf}", 3000, 1),
            1, 1.0, 250, qf, 0, 7.0, 0.0, 0, 5, c_default, c_default,
            -1.0, uh_q, ua_q, uhf_q, uaf_q, lh_q, la_q,
            ref["gain_h"], ref["gain_a"], ref["sd_h"], ref["sd_a"], ref_loss_ah, cusum_h,
        )
        rows_e.extend(summarize_kernel_output(raw_spec, {"ablation": "floor_specific_AIPW", "query_floor": qf, "reg_mode": 5}, [0, 1, 5]))

        # (b) Common conservative bound locked at q_floor = 0.10 across ALL query floors!
        raw_c010 = run_unified_kernel(
            make_seeds(f"E_spec_q{qf}", 3000, 1),  # paired seeds!
            1, 1.0, 250, qf, 0, 7.0, 0.0, 0, 5, c_default, c_default,
            M_common_010, uh010, ua010, uhf010, uaf010, lh010, la010,
            ref["gain_h"], ref["gain_a"], ref["sd_h"], ref["sd_a"], ref_loss_ah, cusum_h,
        )
        rows_e.extend(summarize_kernel_output(raw_c010, {"ablation": "common_bound_q010_AIPW", "query_floor": qf, "reg_mode": 5}, [0, 1, 5]))

        # (c) Common bound locked at q_floor = 0.25 for qf >= 0.25
        if qf >= 0.25:
            raw_c025 = run_unified_kernel(
                make_seeds(f"E_spec_q{qf}", 3000, 1),
                1, 1.0, 250, qf, 0, 7.0, 0.0, 0, 5, c_default, c_default,
                M_common_025, uh, ua, uhf, uaf, lh, la,
                ref["gain_h"], ref["gain_a"], ref["sd_h"], ref["sd_a"], ref_loss_ah, cusum_h,
            )
            rows_e.extend(summarize_kernel_output(raw_c025, {"ablation": "common_bound_q025_AIPW", "query_floor": qf, "reg_mode": 5}, [0, 1, 5]))

        # (d) Pure IPW (reg_mode == 0) under MATCHED bound vs IPW's own tighter bound B/qf!
        raw_ipw_matched = run_unified_kernel(
            make_seeds(f"E_spec_q{qf}", 3000, 1),
            1, 1.0, 250, qf, 0, 7.0, 0.0, 0, 0, c_default, c_default,
            B_clip * (2.0 / qf - 1.0), uh_q, ua_q, uhf_q, uaf_q, lh_q, la_q,
            ref["gain_h"], ref["gain_a"], ref["sd_h"], ref["sd_a"], ref_loss_ah, cusum_h,
        )
        rows_e.extend(summarize_kernel_output(raw_ipw_matched, {"ablation": "IPW_matched_bound", "query_floor": qf, "reg_mode": 0}, [0, 1, 5]))

        uh_ipw, ua_ipw, uhf_ipw, uaf_ipw, lh_ipw, la_ipw = compute_versioned_envelope(qf, l_m=0.0, u_m=0.0)
        raw_ipw_own = run_unified_kernel(
            make_seeds(f"E_spec_q{qf}", 3000, 1),
            1, 1.0, 250, qf, 0, 7.0, 0.0, 0, 0, c_default, c_default,
            B_clip / qf, uh_ipw, ua_ipw, uhf_ipw, uaf_ipw, lh_ipw, la_ipw,
            ref["gain_h"], ref["gain_a"], ref["sd_h"], ref["sd_a"], ref_loss_ah, cusum_h,
        )
        rows_e.extend(summarize_kernel_output(raw_ipw_own, {"ablation": "IPW_own_tighter_bound", "query_floor": qf, "reg_mode": 0}, [0, 1, 5]))

    # E2: Alternative gain-regression specifications at q_floor = 0.25 (Null + Primary Change)
    for r_mode, r_label in [(0, "IPW_zero"), (1, "Intercept_1f"), (2, "Linear_context_2f"), (5, "Default_ridge_5f"), (9, "Nonlinear_inter_9f")]:
        for sc_c, sc_tag, pv in [(0, "null", -0.65), (1, "primary", 1.0)]:
            raw_reg = run_unified_kernel(
                make_seeds(f"E_reg_{sc_tag}", 3000, sc_c),
                sc_c, pv, 250, 0.25, 0, 7.0, 0.0, 0, r_mode, c_default, c_default,
                -1.0, uh, ua, uhf, uaf, lh, la,
                ref["gain_h"], ref["gain_a"], ref["sd_h"], ref["sd_a"], ref_loss_ah, cusum_h,
            )
            rows_e.extend(summarize_kernel_output(raw_reg, {"ablation": f"reg_spec_{r_label}_{sc_tag}", "query_floor": 0.25, "reg_mode": r_mode}, [0, 5]))
    pd.DataFrame(rows_e).to_csv(HERE / "rev_suite_E_query_ablations.csv", index=False)
    print(f"Suite E done ({time.time() - t_e:.1f}s)")

    # =========================================================================
    # SUITE F: Fixed Calendar Deadlines, Blocking Buffers, Heavy-Tailed Delays & Permanent Missingness (R2.9)
    # =========================================================================
    t_f = time.time()
    rows_f = []
    delay_specs = [
        ("F1_geom_0", 0, 0.0, 0.0, 0, "Immediate feedback (D=0)"),
        ("F2_geom_7", 0, 7.0, 0.0, 0, "Geometric delay mean 7"),
        ("F3_geom_20", 0, 20.0, 0.0, 0, "Geometric delay mean 20"),
        ("F4_geom_40", 0, 40.0, 0.0, 0, "Geometric delay mean 40"),
        ("F5_geom_80", 0, 80.0, 0.0, 0, "Geometric delay mean 80"),
        ("F6_pareto_a22", 1, 2.2, 0.0, 0, "Heavy-tailed Pareto delay (alpha_tail=2.2, finite mean)"),
        ("F7_pareto_a15", 1, 1.5, 0.0, 0, "Severe heavy-tailed Pareto delay (alpha_tail=1.5, infinite variance)"),
        ("F8_permmiss_001_strict", 0, 7.0, 0.001, 0, "Failure stress: 0.1% permanent missingness, strict prefix"),
        ("F9_permmiss_005_strict", 0, 7.0, 0.005, 0, "Failure stress: 0.5% permanent missingness, strict prefix"),
        ("F10_permmiss_020_strict", 0, 7.0, 0.020, 0, "Failure stress: 2.0% permanent missingness, strict prefix"),
        ("F11_permmiss_005_timeout120_alt", 0, 7.0, 0.005, 120, "Heuristic recovery: 0.5% permanent missingness, timeout skip D_max=120 (Primary)"),
        ("F12_permmiss_020_timeout120_alt", 0, 7.0, 0.020, 120, "Heuristic recovery: 2.0% permanent missingness, timeout skip D_max=120 (Primary)"),
        ("F13_permmiss_020_timeout120_null", 0, 7.0, 0.020, 120, "Heuristic null check: 2.0% permanent missingness, timeout skip D_max=120 (Null)"),
    ]
    for f_id, d_mode, d_par, m_prob, t_skip, desc in delay_specs:
        rc = 0 if f_id.endswith("_null") else 1
        pv = -0.65 if rc == 0 else 1.0
        raw_f = run_unified_kernel(
            make_seeds(f_id, 3000, rc),
            rc, pv, 250, 0.25, d_mode, d_par, m_prob, t_skip, 5, c_default, c_default,
            -1.0, uh, ua, uhf, uaf, lh, la,
            ref["gain_h"], ref["gain_a"], ref["sd_h"], ref["sd_a"], ref_loss_ah, cusum_h,
        )
        rows_f.extend(summarize_kernel_output(
            raw_f,
            {"delay_id": f_id, "description": desc, "delay_mode": d_mode, "delay_param": d_par, "miss_prob": m_prob, "timeout_skip": t_skip},
            [0, 2, 5],
        ))
    pd.DataFrame(rows_f).to_csv(HERE / "rev_suite_F_delays_blocking.csv", index=False)
    print(f"Suite F done ({time.time() - t_f:.1f}s)")

    # =========================================================================
    # COMPLETE EVENT-LEVEL TRACES (R2.10)
    # =========================================================================
    export_single_event_trace(TRACE_DIR / "trace_null_rep0.csv", sim.seed_for(0, 0, 0), 0, -0.65, 0, 7.0, c_default, c_default, uh, ua)
    export_single_event_trace(TRACE_DIR / "trace_primary_change_rep0.csv", sim.seed_for(1, 0, 0), 1, 1.0, 0, 7.0, c_default, c_default, uh, ua)
    export_single_event_trace(TRACE_DIR / "trace_heavy_pareto_delay_rep0.csv", sim.seed_for(1, 0, 99), 1, 1.0, 1, 1.5, c_default, c_default, uh, ua)
    print(f"Exported event-level traces to {TRACE_DIR}. Total runtime: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
