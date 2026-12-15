#!/usr/bin/env python3
"""Real-data paired human-AI replay study on CIFAR-10H + ResNet-110/DenseNet-BC.

Addresses Reviewer 2 Comment 6 and Reviewer 1 Weakness D by evaluating AVIC-Monitor
on actual human categorization judgments from 2,571 annotators (Peterson et al.,
2019; Battleday et al., 2020) paired with neural classifier probabilities
(Kerrigan, Smyth, & Steyvers, 2021), including finite-sample Phase-I fusion-model
estimation, human calibration error, and empirical inter-annotator heterogeneity.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RAW_DIR = ROOT / "data" / "raw_cifar10h"
TRACE_DIR = HERE / "event_traces"
TRACE_DIR.mkdir(parents=True, exist_ok=True)


def prepare_compact_real_dataset(rebuild: bool = False) -> Path:
    """Load bundled paired CIFAR-10H + ResNet-110 matrices, or rebuild from raw CSVs if requested."""
    npz_path = HERE / "cifar10h_paired_real.npz"
    if npz_path.exists() and not rebuild:
        return npz_path
    if not (RAW_DIR / "resnet-110.csv").exists():
        raise FileNotFoundError(
            f"Raw CIFAR-10H files not found in {RAW_DIR}. Run `python scripts/download_cifar10h_raw.py` first "
            "or omit `--rebuild-npz` to use the bundled `analysis/cifar10h_paired_real.npz`."
        )
    rn_df = pd.read_csv(RAW_DIR / "resnet-110.csv", header=None)
    dn_df = pd.read_csv(RAW_DIR / "densenet-bc-L190-k40.csv", header=None)
    raw_df = pd.read_csv(RAW_DIR / "cifar10h-raw.csv")

    # Verify structure of Kerrigan et al. (2021) CSVs:
    # cols 0..9: human counts across 10 classes; cols 10..19: model probs; col 20: true label (Wait: let's check col 20 vs true_label from raw_df!)
    raw_valid = raw_df[raw_df["is_attn_check"] == 0].copy()
    raw_valid = raw_valid[raw_valid["cifar10_test_test_idx"] >= 0].copy()
    raw_valid["item_idx"] = raw_valid["cifar10_test_test_idx"].astype(int)

    # Extract exact ground-truth label per CIFAR-10 test index 0..9999
    truth_series = raw_valid.groupby("item_idx")["true_label"].first()
    y_true = np.zeros(10000, dtype=np.int64)
    y_true[truth_series.index.to_numpy()] = truth_series.to_numpy(dtype=np.int64)

    # Check model probability columns in resnet-110.csv and densenet-bc-L190-k40.csv
    # Note: Kerrigan et al. CSV has 21 cols: let's check which 10 cols sum to ~51 (counts) and which 10 sum to ~1.0 (model probs) and which col is integer truth!
    c0_10 = rn_df.iloc[:, 0:10].to_numpy(dtype=np.float64)
    c10_20 = rn_df.iloc[:, 10:20].to_numpy(dtype=np.float64)
    c11_21 = rn_df.iloc[:, 11:21].to_numpy(dtype=np.float64)
    if np.allclose(c10_20.sum(axis=1), 1.0, atol=1e-2):
        p_resnet = c10_20
        p_densenet = dn_df.iloc[:, 10:20].to_numpy(dtype=np.float64)
    elif np.allclose(c11_21.sum(axis=1), 1.0, atol=1e-2):
        p_resnet = c11_21
        p_densenet = dn_df.iloc[:, 11:21].to_numpy(dtype=np.float64)
    else:
        # Check human_model_truth_cifar10h.csv alignment or column sums
        col_sums = rn_df.sum(axis=0).to_numpy()
        raise RuntimeError(f"Unexpected column sums in resnet-110.csv: {col_sums}")

    p_resnet = np.clip(p_resnet, 1e-12, 1.0)
    p_resnet = p_resnet / p_resnet.sum(axis=1, keepdims=True)
    p_densenet = np.clip(p_densenet, 1e-12, 1.0)
    p_densenet = p_densenet / p_densenet.sum(axis=1, keepdims=True)

    counts_all = np.load(RAW_DIR / "cifar10h-counts.npy").astype(np.int32)

    # Compute empirical worker-level accuracy across all 2,571 real human annotators!
    worker_stats = raw_valid.groupby("annotator_id").agg(
        n_trials=("correct_guess", "count"),
        acc=("correct_guess", "mean"),
        mean_rt=("reaction_time", "mean"),
    )
    # Stratify annotators into bottom-30% accuracy ("novice/fatigued" pool) vs top-70% ("experienced" pool)
    q30 = float(worker_stats["acc"].quantile(0.30))
    q70 = float(worker_stats["acc"].quantile(0.70))
    low_workers = set(worker_stats[worker_stats["acc"] <= q30].index.tolist())
    high_workers = set(worker_stats[worker_stats["acc"] > q30].index.tolist())

    raw_valid["is_low"] = raw_valid["annotator_id"].isin(low_workers)
    counts_low = np.zeros((10000, 10), dtype=np.int32)
    counts_high = np.zeros((10000, 10), dtype=np.int32)

    low_grp = raw_valid[raw_valid["is_low"]].groupby(["item_idx", "chosen_label"]).size()
    for (i_idx, c_lbl), cnt in low_grp.items():
        if 0 <= i_idx < 10000 and 0 <= int(c_lbl) < 10:
            counts_low[i_idx, int(c_lbl)] = int(cnt)

    high_grp = raw_valid[~raw_valid["is_low"]].groupby(["item_idx", "chosen_label"]).size()
    for (i_idx, c_lbl), cnt in high_grp.items():
        if 0 <= i_idx < 10000 and 0 <= int(c_lbl) < 10:
            counts_high[i_idx, int(c_lbl)] = int(cnt)

    np.savez_compressed(
        npz_path,
        y_true=y_true,
        p_resnet=p_resnet.astype(np.float32),
        p_densenet=p_densenet.astype(np.float32),
        counts_all=counts_all,
        counts_high=counts_high,
        counts_low=counts_low,
        worker_acc_q30=np.array([q30, q70, float(worker_stats["acc"].mean()), float(len(worker_stats))]),
    )
    return npz_path


@njit(inline="always")
def _rng_step(state):
    state = state ^ (state >> np.uint64(12))
    state = state ^ (state << np.uint64(25))
    state = state ^ (state >> np.uint64(27))
    val = state * np.uint64(2685821657736338717)
    return state, float(val >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit(inline="always")
def _logaddexp(a, b):
    if math.isinf(a) and a < 0.0:
        return b
    if math.isinf(b) and b < 0.0:
        return a
    if a < b:
        a, b = b, a
    return a + math.log1p(math.exp(b - a))


@njit(inline="always")
def _sample_human_panel_probs(state, counts_row, fallback_row, k_raters, smoothing):
    """Draw k_raters real human judgments without replacement (or empirical multinomial) and form smoothed 10-class probability judgment."""
    total = 0
    for c in range(10):
        total += int(counts_row[c])
    use_fallback = total < k_raters
    if use_fallback:
        total = 0
        for c in range(10):
            total += int(fallback_row[c])

    drawn = np.zeros(10, dtype=np.float64)
    for _ in range(k_raters):
        state, u = _rng_step(state)
        target = u * float(total)
        cum = 0.0
        chosen = 9
        for c in range(10):
            cnt = float(fallback_row[c] if use_fallback else counts_row[c])
            cum += cnt
            if target <= cum:
                chosen = c
                break
        drawn[chosen] += 1.0

    probs = np.empty(10, dtype=np.float64)
    denom = float(k_raters) + 10.0 * smoothing
    for c in range(10):
        probs[c] = (drawn[c] + smoothing) / denom
    return state, probs


@njit
def _fit_phase1_temperatures_and_weights(y_cal, log_pa_cal, log_ph_cal, eps):
    """Finite-sample Phase-I calibration on N_cal items via grid/coordinate minimization of 10-class log-loss!
    Fits:
      1) Standalone AI temperature T_A: q^A(c) propto p_A(c)^(1/T_A)
      2) Standalone Human temperature T_H: q^H(c) propto p_H(c)^(1/T_H)
      3) Log-linear pooling weights (w_A, w_H): q^{AH}(c) propto p_A(c)^w_A * p_H(c)^w_H
         (Kerrigan, Smyth, & Steyvers, 2021 confusion/log-linear combination)
    """
    n_cal = len(y_cal)
    # 1. Fit alpha_A = 1/T_A on grid
    best_a = 1.0
    best_loss_a = 1e18
    for idx_a in range(1, 33):
        a_val = 0.10 * float(idx_a)
        loss = 0.0
        for i in range(n_cal):
            mx = -1e18
            for c in range(10):
                v = a_val * log_pa_cal[i, c]
                if v > mx:
                    mx = v
            s = 0.0
            for c in range(10):
                s += math.exp(a_val * log_pa_cal[i, c] - mx)
            lse = mx + math.log(s)
            p_y = math.exp(a_val * log_pa_cal[i, y_cal[i]] - lse)
            p_y = min(1.0 - eps, max(eps, p_y))
            loss -= math.log(p_y)
        if loss < best_loss_a:
            best_loss_a = loss
            best_a = a_val

    # 2. Fit alpha_H = 1/T_H on grid
    best_h = 1.0
    best_loss_h = 1e18
    for idx_h in range(1, 33):
        h_val = 0.10 * float(idx_h)
        loss = 0.0
        for i in range(n_cal):
            mx = -1e18
            for c in range(10):
                v = h_val * log_ph_cal[i, c]
                if v > mx:
                    mx = v
            s = 0.0
            for c in range(10):
                s += math.exp(h_val * log_ph_cal[i, c] - mx)
            lse = mx + math.log(s)
            p_y = math.exp(h_val * log_ph_cal[i, y_cal[i]] - lse)
            p_y = min(1.0 - eps, max(eps, p_y))
            loss -= math.log(p_y)
        if loss < best_loss_h:
            best_loss_h = loss
            best_h = h_val

    # 3. Fit joint pooling weights (w_A, w_H) on 2D grid around (best_a, best_h)
    best_wa = best_a
    best_wh = best_h
    best_loss_ah = 1e18
    for ia in range(1, 21):
        wa = best_a * (0.15 * float(ia))
        for ih in range(1, 21):
            wh = best_h * (0.15 * float(ih))
            loss = 0.0
            for i in range(n_cal):
                mx = -1e18
                for c in range(10):
                    v = wa * log_pa_cal[i, c] + wh * log_ph_cal[i, c]
                    if v > mx:
                        mx = v
                s = 0.0
                for c in range(10):
                    s += math.exp(wa * log_pa_cal[i, c] + wh * log_ph_cal[i, c] - mx)
                lse = mx + math.log(s)
                p_y = math.exp(wa * log_pa_cal[i, y_cal[i]] + wh * log_ph_cal[i, y_cal[i]] - lse)
                p_y = min(1.0 - eps, max(eps, p_y))
                loss -= math.log(p_y)
            if loss < best_loss_ah:
                best_loss_ah = loss
                best_wa = wa
                best_wh = wh

    return best_a, best_h, best_wa, best_wh, best_loss_a / n_cal, best_loss_h / n_cal, best_loss_ah / n_cal


@njit(inline="always")
def _eval_10class_scorers(y, log_pa, log_ph, alpha_a, alpha_h, wa, wh, eps):
    mx_a = -1e18
    mx_h = -1e18
    mx_ah = -1e18
    for c in range(10):
        va = alpha_a * log_pa[c]
        vh = alpha_h * log_ph[c]
        vah = wa * log_pa[c] + wh * log_ph[c]
        if va > mx_a: mx_a = va
        if vh > mx_h: mx_h = vh
        if vah > mx_ah: mx_ah = vah
    sa = 0.0; sh = 0.0; sah = 0.0
    max_pa = 0.0
    for c in range(10):
        ea = math.exp(alpha_a * log_pa[c] - mx_a)
        sa += ea
        sh += math.exp(alpha_h * log_ph[c] - mx_h)
        sah += math.exp(wa * log_pa[c] + wh * log_ph[c] - mx_ah)
    for c in range(10):
        pc = math.exp(alpha_a * log_pa[c] - mx_a) / sa
        if pc > max_pa:
            max_pa = pc

    py_a = math.exp(alpha_a * log_pa[y] - mx_a) / sa
    py_h = math.exp(alpha_h * log_ph[y] - mx_h) / sh
    py_ah = math.exp(wa * log_pa[y] + wh * log_ph[y] - mx_ah) / sah

    # Clip assigned class probability to [eps, 1-eps] for bounded proper log-score
    py_a = min(1.0 - eps, max(eps, py_a))
    py_h = min(1.0 - eps, max(eps, py_h))
    py_ah = min(1.0 - eps, max(eps, py_ah))

    loss_a = -math.log(py_a)
    loss_h = -math.log(py_h)
    loss_ah = -math.log(py_ah)
    entropy_a = 0.0
    for c in range(10):
        pc = max(1e-12, math.exp(alpha_a * log_pa[c] - mx_a) / sa)
        entropy_a -= pc * math.log(pc)
    norm_unc = min(1.0, max(0.0, entropy_a / math.log(10.0)))
    return loss_a, loss_h, loss_ah, max_pa, norm_unc


@njit(inline="always")
def _compute_deterministic_upper_cap(alpha_a, alpha_h, wa, wh, eps):
    """Exact deterministic upper bound on Z^H = log(q^{AH}(y)/q^A(y)) and Z^A = log(q^{AH}(y)/q^H(y))
    for fixed fitted Phase-I parameters (alpha_a, alpha_h, wa, wh) and clipping eps!
    Notice:
      1) Unclipped log(q^{AH}(y) / q^A(y)):
         Let p_A in simplex, p_H in [s_min, 1-9*s_min] (with human Laplace smoothing s_min = 0.03 / 3.30 = 0.0090909).
         Even over ALL arbitrary probability vectors p_A, p_H in [eps_raw, 1], since q^A(y), q^H(y), q^{AH}(y) are clipped to [eps, 1-eps],
         B_clip = log((1 - eps) / eps) is always valid; AND if human smoothing guarantees log_ph[c] - log_ph[y] >= -Delta_H,
         we can compute an even tighter analytical bound!
    """
    # For smoothed k-rater human panel: max count is k, min count is 0, so max ratio of human probs is (k + s)/s:
    # For k=3, s=0.05: (3.05 / 0.05) = 61 -> max |log p_H(c) - log p_H(y)| = log(61) = 4.11087!
    # Wait: when wa == alpha_a, log(q^{AH}(y)/q^A(y)) = wh * log p_H(y) + log(sum_c p_A(c)^alpha_a) - log(sum_c p_A(c)^wa p_H(c)^wh)
    # By weighted average, if wa == alpha_a, q^{AH}(y)/q^A(y) <= max_c (p_H(y)/p_H(c))^wh <= 61^wh!
    # More generally, min(B_clip, exact analytical simplex bound):
    B_clip = math.log((1.0 - eps) / eps)
    # Exact simplex bound on log(q^{AH}(y)/q^A(y)):
    # Write q^{AH}(y) / q^A(y) = [ sum_c exp(alpha_a*(lA_c - lA_y)) ] / [ sum_c exp(wa*(lA_c - lA_y) + wh*(lH_c - lH_y)) ]
    # With lH_y - lH_c <= log(61) = 4.110874 and |lA_c - lA_y| <= log(1e6) = 13.8155 (since model probs clipped at 1e-6):
    dH_max = math.log(61.0)
    dA_max = math.log(1e6)
    bound_zh = wh * dH_max + abs(wa - alpha_a) * dA_max
    bound_za = wa * dA_max + abs(wh - alpha_h) * dH_max
    return min(B_clip, bound_zh), min(B_clip, bound_za)


@njit(parallel=True)
def run_real_replay_suite(
    seeds,
    regime_code,
    y_pool,
    p_ai_pool,
    counts_high_pool,
    counts_low_pool,
    counts_all_pool,
    n_cal,
    n_events,
    change_point,
    q_floor,
    mean_delay,
    c_margin,
):
    """Run paired human-AI replay streams on real CIFAR-10H + ResNet-110 records.
    Regimes:
      0: Stationary Real Human (high/standard 3-rater panel) + ResNet-110 (Healthy Null)
      1: Annotator-Pool Shift at t=1400 (from top-70% experienced workers to noisy 1-rater bottom-30% workers in cifar10h-raw.csv!)
      2: Human-AI Redundancy / Anchoring Shift at t=1400 (human judgment becomes strongly AI-anchored single-rater echo)
      3: Unannounced AI Calibration/Temperature Drift (Frozen Phase-I fusion becomes misspecified while raw human+AI signals remain informative!)
    Monitors compared (all at alpha = 0.05 on identical completed-prefix sequences):
      0: AVIC-Orig (generic M = B*(2/q_floor - 1), 6 fixed fractions, 35-step restarts)
      1: AVIC-Env-VA (one-sided score cap + predictable EWMA-aGRAPA variance-adaptive betting, all-event restarts)
      2: EB-SameNull (Empirical-Bernstein variance-adaptive same-null comparator)
      3: TeamLoss-AV (anytime-valid monitor of joint loss R_t^{AH} <= R_0^{AH} + c_margin, Podkopaev & Ramdas 2022)
    """
    n_reps = len(seeds)
    n_items = len(y_pool)
    eps = 0.02
    B = math.log((1.0 - eps) / eps)
    M_old = B * (2.0 / q_floor - 1.0)
    boundary = math.log(2.0 / 0.05)
    boundary_tl = math.log(1.0 / 0.05)
    fractions = np.array([0.01, 0.03, 0.08, 0.18, 0.35, 0.60])
    gammas = np.array([0.985, 0.995, 0.9985])
    K0 = (n_events + 34) // 35
    log_K_all_3 = math.log(float(n_events * 3))

    # Outputs per stream:
    # 0..3: FA(0..3), 4..7: Det(0..3), 8..11: EventDelay(0..3), 12..15: Det<=500(0..3), 16..19: Det<=1000(0..3),
    # 20..23: CumExcessLossBeforeAlarm(0..3),
    # 24: ref_gain_h, 25: ref_gain_a, 26: post_true_gain_h, 27: post_true_gain_a,
    # 28: post_loss_a, 29: post_loss_h, 30: post_loss_ah_frozen, 31: bound_viol
    out = np.zeros((n_reps, 32), dtype=np.float64)

    for r_idx in prange(n_reps):
        state = seeds[r_idx]
        if state == np.uint64(0):
            state = np.uint64(88172645463393265)

        # 1. Sample Phase-I finite calibration dataset of size n_cal (without overlap with stream pool via random permutation of 10,000 items!)
        perm = np.arange(n_items, dtype=np.int64)
        for i in range(n_items - 1, 0, -1):
            state, u = _rng_step(state)
            j = int(u * float(i + 1))
            if j > i:
                j = i
            tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp

        cal_idx = perm[:n_cal]
        stream_pool = perm[n_cal:]  # 8,000 distinct held-out real CIFAR-10H test items!
        n_stream_pool = len(stream_pool)

        y_cal = np.empty(n_cal, dtype=np.int64)
        log_pa_cal = np.empty((n_cal, 10), dtype=np.float64)
        log_ph_cal = np.empty((n_cal, 10), dtype=np.float64)
        for i in range(n_cal):
            idx_item = cal_idx[i]
            y_cal[i] = y_pool[idx_item]
            state, ph_vec = _sample_human_panel_probs(state, counts_high_pool[idx_item], counts_all_pool[idx_item], 3, 0.05)
            for c in range(10):
                p_ai_c = min(1.0, max(1e-6, float(p_ai_pool[idx_item, c])))
                log_pa_cal[i, c] = math.log(p_ai_c)
                log_ph_cal[i, c] = math.log(ph_vec[c])

        # Fit finite-sample Phase-I calibration & fusion parameters on first n_cal // 2 = 1,000 items,
        # and evaluate clean out-of-fold reference gains on second n_cal // 2 = 1,000 items (avoiding in-sample overfitting bias in c_j!)
        n_fit = n_cal // 2
        alpha_a, alpha_h, wa, wh, _, _, _ = _fit_phase1_temperatures_and_weights(
            y_cal[:n_fit], log_pa_cal[:n_fit], log_ph_cal[:n_fit], eps
        )
        ref_gh = 0.0; ref_ga = 0.0; ref_lah = 0.0
        n_val = n_cal - n_fit
        for i in range(n_fit, n_cal):
            la, lh, lah, _, _ = _eval_10class_scorers(y_cal[i], log_pa_cal[i], log_ph_cal[i], alpha_a, alpha_h, wa, wh, eps)
            ref_gh += (la - lah)
            ref_ga += (lh - lah)
            ref_lah += lah
        ref_gh /= float(n_val)
        ref_ga /= float(n_val)
        ref_lah /= float(n_val)

        c_h = max(0.0, ref_gh - c_margin)
        c_a = max(0.0, ref_ga - c_margin)
        r_tl_thresh = ref_lah + c_margin

        bh_cap, ba_cap = _compute_deterministic_upper_cap(alpha_a, alpha_h, wa, wh, eps)
        # Tight one-sided upper bound with m_hat clipped to [-0.25, 1.0]:
        U_h_env = max(1.0, -0.25 + (bh_cap + 0.25) / q_floor)
        U_a_env = max(1.0, -0.25 + (ba_cap + 0.25) / q_floor)
        L_h_env = min(-1.0, 1.0 + (-B - 1.0) / q_floor)
        L_a_env = min(-1.0, 1.0 + (-B - 1.0) / q_floor)
        W_h_eb = U_h_env - L_h_env
        W_a_eb = U_a_env - L_a_env
        L_loss = 0.0
        U_loss = -math.log(eps)
        W_tl = U_loss - L_loss

        # 2. Generate 3,000-event stream from held-out 8,000 real items
        unc_arr = np.empty(n_events, dtype=np.float64)
        maxp_arr = np.empty(n_events, dtype=np.float64)
        zh_arr = np.empty(n_events, dtype=np.float64)
        za_arr = np.empty(n_events, dtype=np.float64)
        la_arr = np.empty(n_events, dtype=np.float64)
        lh_arr = np.empty(n_events, dtype=np.float64)
        lah_arr = np.empty(n_events, dtype=np.float64)
        pi_arr = np.empty(n_events, dtype=np.float64)
        q_arr = np.empty(n_events, dtype=np.int8)
        arr_arr = np.empty(n_events, dtype=np.int64)

        post_gh = 0.0; post_ga = 0.0; post_la = 0.0; post_lh = 0.0; post_lah = 0.0; post_cnt = 0

        for t in range(n_events):
            idx_item = stream_pool[t % n_stream_pool]
            y = y_pool[idx_item]
            prog = min(1.0, max(0.0, float(t - change_point) / 250.0)) if regime_code != 0 else 0.0

            log_pa = np.empty(10, dtype=np.float64)
            for c in range(10):
                p_c = min(1.0, max(1e-6, float(p_ai_pool[idx_item, c])))
                log_pa[c] = math.log(p_c)

            # Default 3-rater high-acuity real human panel
            state, ph_high = _sample_human_panel_probs(state, counts_high_pool[idx_item], counts_all_pool[idx_item], 3, 0.05)

            if regime_code == 0:
                ph_vec = ph_high
            elif regime_code == 1:
                # Transition to noisy single-rater bottom-30% annotators from cifar10h-raw.csv!
                state, u_mix = _rng_step(state)
                if u_mix < prog:
                    state, ph_low = _sample_human_panel_probs(state, counts_low_pool[idx_item], counts_all_pool[idx_item], 1, 0.02)
                    ph_vec = ph_low
                else:
                    ph_vec = ph_high
            elif regime_code == 2:
                # Transition to AI-anchored human judgment (automation bias / redundancy drift: human echoes AI's argmax with probability prog!)
                state, u_mix = _rng_step(state)
                if u_mix < prog:
                    ai_top = 0
                    best_lp = log_pa[0]
                    for c in range(1, 10):
                        if log_pa[c] > best_lp:
                            best_lp = log_pa[c]; ai_top = c
                    ph_vec = np.empty(10, dtype=np.float64)
                    for c in range(10):
                        ph_vec[c] = 0.80 * (0.91 if c == ai_top else 0.01) + 0.20 * ph_high[c]
                else:
                    ph_vec = ph_high
            else:
                # Regime 3: Unannounced AI calibration/logit inversion or temperature overconfidence shift while human stays high-acuity!
                ph_vec = ph_high
                if prog > 0.0:
                    # Overconfident miscalibrated AI logit scaling (inflates AI logits by 1 + 2.6*prog, making frozen wa*log_pa dominate and hurting fusion on uncertain items!)
                    scale_ai = 1.0 + 2.8 * prog
                    for c in range(10):
                        log_pa[c] = scale_ai * log_pa[c]

            log_ph = np.empty(10, dtype=np.float64)
            for c in range(10):
                log_ph[c] = math.log(max(1e-6, ph_vec[c]))

            la, lh, lah, max_pa, norm_unc = _eval_10class_scorers(y, log_pa, log_ph, alpha_a, alpha_h, wa, wh, eps)
            zh_arr[t] = la - lah
            za_arr[t] = lh - lah
            la_arr[t] = la; lh_arr[t] = lh; lah_arr[t] = lah
            unc_arr[t] = norm_unc
            maxp_arr[t] = max_pa

            if t >= change_point + 250:
                post_gh += (la - lah); post_ga += (lh - lah)
                post_la += la; post_lh += lh; post_lah += lah
                post_cnt += 1

            pi = min(0.80, max(q_floor, q_floor + (0.80 - q_floor) * min(1.0, 2.0 * (1.0 - max_pa))))
            pi_arr[t] = pi
            state, u = _rng_step(state)
            q = 1 if u < pi else 0
            q_arr[t] = q
            if mean_delay <= 0.0:
                delay = 0
            else:
                state, u = _rng_step(state)
                ud = max(1e-15, min(1.0 - 1e-15, u))
                delay = int(math.ceil(math.log1p(-ud) / math.log1p(-1.0 / mean_delay)))
            arr_arr[t] = t if q == 0 else t + delay

        max_arr = 0
        for t in range(n_events):
            if arr_arr[t] > max_arr: max_arr = int(arr_arr[t])
        head = np.full(max_arr + 1, -1, dtype=np.int64)
        nxt = np.full(n_events, -1, dtype=np.int64)
        for t in range(n_events):
            r = int(arr_arr[t]); nxt[t] = head[r]; head[r] = t
        avail = np.zeros(n_events, dtype=np.uint8)

        # Online ridge nuisance regression (4 features: 1, max_pa, norm_unc, max_pa^2)
        bh = np.zeros(4); ba = np.zeros(4); bl = np.zeros(4)
        ph_mat = np.eye(4) / 5.0; pa_mat = np.eye(4) / 5.0; pl_mat = np.eye(4) / 5.0
        mh_old = np.empty(n_events); ma_old = np.empty(n_events)
        mh_env = np.empty(n_events); ma_env = np.empty(n_events)
        ml_env = np.empty(n_events)

        la_h0 = np.full(6, -math.inf); la_a0 = np.full(6, -math.inf)
        la_h1 = np.full(3, -math.inf); la_a1 = np.full(3, -math.inf)
        la_h2 = np.full(3, -math.inf); la_a2 = np.full(3, -math.inf)
        la_tl = np.full(3, -math.inf)

        ew_mh = np.zeros(3); ew_vh = np.full(3, 0.25)
        ew_ma = np.zeros(3); ew_va = np.full(3, 0.25)
        ew_mtl = np.zeros(3); ew_vtl = np.full(3, 0.25)

        alarms = np.full(4, -1, dtype=np.int64)
        b_viol = 0
        next_p = 0

        # Also mind selective observation for TeamLoss-AV: lah is observed ONLY when Q_t = 1 (since q^{AH} uses H_t*)!
        # So TeamLoss-AV also uses exact AIPW on lah_t with bound U_tl_lower!
        L_tl_aipw = 0.0 - (U_loss - 0.0) / q_floor  # lah_hat >= 0, lah <= U_loss -> dr_lah >= U_loss*(1 - 1/q_floor)? Wait: dr_lah = m_l + (lah - m_l)/pi.
        # TeamLoss tests E[dr_lah] <= r_tl_thresh (so xi_tl = dr_lah - r_tl_thresh, E[xi_tl] <= 0 under null!).
        # Lower bound of dr_lah when m_l in [0, U_loss] and lah >= 0: m_l*(1 - 1/pi) >= U_loss*(1 - 1/q_floor)!
        # Upper bound of dr_lah: U_loss / q_floor!
        L_dr_tl = U_loss * (1.0 - 1.0 / q_floor)
        U_dr_tl = U_loss / q_floor
        W_dr_tl = U_dr_tl - L_dr_tl

        for clock in range(max_arr + 1):
            if clock < n_events:
                mp = maxp_arr[clock]; nu = unc_arr[clock]
                f0 = 1.0; f1 = mp; f2 = nu; f3 = mp * mp
                vh_v = bh[0]*f0 + bh[1]*f1 + bh[2]*f2 + bh[3]*f3
                va_v = ba[0]*f0 + ba[1]*f1 + ba[2]*f2 + ba[3]*f3
                vl_v = bl[0]*f0 + bl[1]*f1 + bl[2]*f2 + bl[3]*f3
                mh_old[clock] = min(B, max(-B, vh_v))
                ma_old[clock] = min(B, max(-B, va_v))
                mh_env[clock] = min(1.0, max(-0.25, vh_v))
                ma_env[clock] = min(1.0, max(-0.25, va_v))
                ml_env[clock] = min(U_loss, max(0.0, vl_v))

            idx = head[clock]
            while idx >= 0:
                avail[idx] = 1; idx = nxt[idx]

            while next_p < n_events and avail[next_p] != 0:
                idx = next_p
                q = q_arr[idx]; pi = pi_arr[idx]
                if q == 1:
                    dr_h_old = mh_old[idx] + (zh_arr[idx] - mh_old[idx]) / pi
                    dr_a_old = ma_old[idx] + (za_arr[idx] - ma_old[idx]) / pi
                    dr_h_env = mh_env[idx] + (zh_arr[idx] - mh_env[idx]) / pi
                    dr_a_env = ma_env[idx] + (za_arr[idx] - ma_env[idx]) / pi
                    dr_tl = ml_env[idx] + (lah_arr[idx] - ml_env[idx]) / pi
                else:
                    dr_h_old = mh_old[idx]; dr_a_old = ma_old[idx]
                    dr_h_env = mh_env[idx]; dr_a_env = ma_env[idx]
                    dr_tl = ml_env[idx]

                if dr_h_env > U_h_env + 1e-8 or dr_a_env > U_a_env + 1e-8:
                    b_viol += 1

                # 0: AVIC-Orig
                ns0 = 1 if (idx % 35 == 0) else 0
                in0 = K0 - (idx // 35 + 1)
                lin0 = -math.inf if in0 == 0 else math.log(float(in0))
                lmh0 = -math.inf; lma0 = -math.inf
                for f in range(6):
                    if ns0 == 1:
                        la_h0[f] = _logaddexp(la_h0[f], 0.0)
                        la_a0[f] = _logaddexp(la_a0[f], 0.0)
                    lf_h = fractions[f] / max(1e-6, M_old - c_h)
                    lf_a = fractions[f] / max(1e-6, M_old - c_a)
                    la_h0[f] += math.log(max(1e-15, 1.0 + lf_h * (c_h - dr_h_old)))
                    la_a0[f] += math.log(max(1e-15, 1.0 + lf_a * (c_a - dr_a_old)))
                    lmh0 = _logaddexp(lmh0, _logaddexp(la_h0[f], lin0) - math.log(float(K0 * 6)))
                    lma0 = _logaddexp(lma0, _logaddexp(la_a0[f], lin0) - math.log(float(K0 * 6)))
                if alarms[0] < 0 and (lmh0 >= boundary or lma0 >= boundary):
                    alarms[0] = idx

                in_all = n_events - (idx + 1)
                lin_all = -math.inf if in_all == 0 else math.log(float(in_all))
                xi_h = c_h - dr_h_env
                xi_a = c_a - dr_a_env
                xi_tl = dr_tl - r_tl_thresh  # >0 when team loss exceeds reference + margin!

                lmh1 = -math.inf; lma1 = -math.inf
                lmh2 = -math.inf; lma2 = -math.inf
                lmtl = -math.inf

                for g in range(3):
                    mhg = max(0.0, ew_mh[g]); mag = max(0.0, ew_ma[g]); mtlg = max(0.0, ew_mtl[g])
                    # 1: AVIC-Env-VA
                    lh1 = min(0.90 / max(1e-6, U_h_env - c_h), mhg / max(1e-4, ew_vh[g]))
                    la1 = min(0.90 / max(1e-6, U_a_env - c_a), mag / max(1e-4, ew_va[g]))
                    la_h1[g] = _logaddexp(la_h1[g], 0.0) + math.log(max(1e-15, 1.0 + lh1 * xi_h))
                    la_a1[g] = _logaddexp(la_a1[g], 0.0) + math.log(max(1e-15, 1.0 + la1 * xi_a))
                    lmh1 = _logaddexp(lmh1, _logaddexp(la_h1[g], lin_all) - log_K_all_3)
                    lma1 = _logaddexp(lma1, _logaddexp(la_a1[g], lin_all) - log_K_all_3)

                    # 2: EB-SameNull
                    vh_eb = max(0.04, ew_vh[g] - ew_mh[g]**2)
                    va_eb = max(0.04, ew_va[g] - ew_ma[g]**2)
                    lh2 = min(0.85 / W_h_eb, mhg / vh_eb)
                    la2 = min(0.85 / W_a_eb, mag / va_eb)
                    uh2 = W_h_eb * lh2; psih2 = -math.log(1.0 - uh2) - uh2
                    ua2 = W_a_eb * la2; psia2 = -math.log(1.0 - ua2) - ua2
                    etah = min(U_h_env, max(L_h_env, c_h - ew_mh[g]))
                    etaa = min(U_a_env, max(L_a_env, c_a - ew_ma[g]))
                    la_h2[g] = _logaddexp(la_h2[g], 0.0) + (lh2 * xi_h - (psih2 / (W_h_eb * W_h_eb)) * (dr_h_env - etah)**2)
                    la_a2[g] = _logaddexp(la_a2[g], 0.0) + (la2 * xi_a - (psia2 / (W_a_eb * W_a_eb)) * (dr_a_env - etaa)**2)
                    lmh2 = _logaddexp(lmh2, _logaddexp(la_h2[g], lin_all) - log_K_all_3)
                    lma2 = _logaddexp(lma2, _logaddexp(la_a2[g], lin_all) - log_K_all_3)

                    # 3: TeamLoss-AV (one-sided lower bound on dr_tl is L_dr_tl, so r_tl_thresh - L_dr_tl is max negative excursion of xi_tl!)
                    denom_tl = max(1e-6, r_tl_thresh - L_dr_tl)
                    ltl = min(0.90 / denom_tl, mtlg / max(1e-4, ew_vtl[g]))
                    la_tl[g] = _logaddexp(la_tl[g], 0.0) + math.log(max(1e-15, 1.0 + ltl * xi_tl))
                    lmtl = _logaddexp(lmtl, _logaddexp(la_tl[g], lin_all) - log_K_all_3)

                    gm = gammas[g]
                    ew_mh[g] = gm * ew_mh[g] + (1.0 - gm) * xi_h
                    ew_vh[g] = gm * ew_vh[g] + (1.0 - gm) * (xi_h * xi_h)
                    ew_ma[g] = gm * ew_ma[g] + (1.0 - gm) * xi_a
                    ew_va[g] = gm * ew_va[g] + (1.0 - gm) * (xi_a * xi_a)
                    ew_mtl[g] = gm * ew_mtl[g] + (1.0 - gm) * xi_tl
                    ew_vtl[g] = gm * ew_vtl[g] + (1.0 - gm) * (xi_tl * xi_tl)

                if alarms[1] < 0 and (lmh1 >= boundary or lma1 >= boundary):
                    alarms[1] = idx
                if alarms[2] < 0 and (lmh2 >= boundary or lma2 >= boundary):
                    alarms[2] = idx
                if alarms[3] < 0 and (lmtl >= boundary_tl):
                    alarms[3] = idx

                if q == 1:
                    phi_v = np.empty(4)
                    mp = maxp_arr[idx]; nu = unc_arr[idx]
                    phi_v[0] = 1.0; phi_v[1] = mp; phi_v[2] = nu; phi_v[3] = mp * mp
                    # Ridge updates (4x4 Sherman-Morrison)
                    for target_val, beta_v, pmat in (
                        (zh_arr[idx], bh, ph_mat),
                        (za_arr[idx], ba, pa_mat),
                        (lah_arr[idx], bl, pl_mat),
                    ):
                        px = np.zeros(4)
                        for i1 in range(4):
                            tot = 0.0
                            for j1 in range(4):
                                tot += pmat[i1, j1] * phi_v[j1]
                            px[i1] = tot
                        den = 1.0
                        for i1 in range(4):
                            den += phi_v[i1] * px[i1]
                        res = target_val
                        for i1 in range(4):
                            res -= beta_v[i1] * phi_v[i1]
                        for i1 in range(4):
                            beta_v[i1] += (px[i1] / den) * res
                        for i1 in range(4):
                            for j1 in range(4):
                                pmat[i1, j1] -= px[i1] * px[j1] / den

                avail[idx] = 0; next_p += 1

        # Record summaries and cumulative post-change excess loss incurred before alarm
        for m_i in range(4):
            al = alarms[m_i]
            stop_idx = n_events - 1
            if al >= 0:
                if regime_code == 0 or al < change_point:
                    out[r_idx, m_i] = 1.0
                    stop_idx = change_point - 1
                else:
                    out[r_idx, 4 + m_i] = 1.0
                    dly = float(al - change_point)
                    out[r_idx, 8 + m_i] = dly
                    if dly <= 500.0:
                        out[r_idx, 12 + m_i] = 1.0
                    if dly <= 1000.0:
                        out[r_idx, 16 + m_i] = 1.0
                    stop_idx = al
            else:
                out[r_idx, 8 + m_i] = np.nan

            # Cumulative sub-threshold usefulness deficit incurred from change_point to min(alarm, end)
            cum_def = 0.0
            if regime_code != 0 and stop_idx >= change_point:
                for t in range(change_point, stop_idx + 1):
                    def_t = max(0.0, max(c_h - zh_arr[t], c_a - za_arr[t]))
                    cum_def += def_t
            out[r_idx, 20 + m_i] = cum_def

        out[r_idx, 24] = ref_gh
        out[r_idx, 25] = ref_ga
        out[r_idx, 26] = post_gh / max(1, post_cnt)
        out[r_idx, 27] = post_ga / max(1, post_cnt)
        out[r_idx, 28] = post_la / max(1, post_cnt)
        out[r_idx, 29] = post_lh / max(1, post_cnt)
        out[r_idx, 30] = post_lah / max(1, post_cnt)
        out[r_idx, 31] = float(b_viol)

    return out


def main():
    import sys as _sys
    t0 = time.time()
    rebuild = '--rebuild-npz' in _sys.argv
    npz_path = prepare_compact_real_dataset(rebuild=rebuild)
    data = np.load(npz_path)
    y_pool = data["y_true"].astype(np.int64)
    p_resnet = data["p_resnet"].astype(np.float64)
    counts_high = data["counts_high"].astype(np.int32)
    counts_low = data["counts_low"].astype(np.int32)
    counts_all = data["counts_all"].astype(np.int32)
    w_info = data["worker_acc_q30"]
    print(
        f"Loaded CIFAR-10H + ResNet-110: {len(y_pool)} items, "
        f"{int(w_info[3])} human workers (mean acc={w_info[2]:.4f}, Q30={w_info[0]:.4f}, Q70={w_info[1]:.4f})"
    )

    # Warmup
    _ = run_real_replay_suite(
        np.asarray([np.uint64(20260908)], dtype=np.uint64),
        0, y_pool, p_resnet, counts_high, counts_low, counts_all,
        2000, 300, 140, 0.25, 7.0, 0.035,
    )

    n_reps = 2000
    rows = []
    regimes = [
        (0, "R0_stationary_null", "Stationary 3-rater CIFAR-10H + ResNet-110"),
        (1, "R1_novice_rater_shift", "Shift to bottom-30% single annotators (cifar10h-raw)"),
        (2, "R2_anchoring_redundancy", "Human-AI anchoring / redundancy drift"),
        (3, "R3_ai_miscalibration_drift", "AI logit-scale drift with frozen Phase-I fusion"),
    ]
    monitors = ["AVIC-Orig", "AVIC-Env-VA", "EB-SameNull", "TeamLoss-AV"]

    for r_code, r_id, r_desc in regimes:
        seeds = np.asarray(
            [np.uint64(20260908 + 700000 + r_code * 100000 + i) for i in range(n_reps)],
            dtype=np.uint64,
        )
        res = run_real_replay_suite(
            seeds, r_code, y_pool, p_resnet, counts_high, counts_low, counts_all,
            2000, 3000, 1400, 0.25, 7.0, 0.035,
        )
        viol = int(res[:, 31].sum())
        print(
            f"\nRegime {r_id} ({n_reps} streams, viol={viol}): "
            f"Ref(gH={res[:,24].mean():.4f}, gA={res[:,25].mean():.4f}) -> "
            f"Post(gH={res[:,26].mean():.4f}, gA={res[:,27].mean():.4f}, "
            f"LA={res[:,28].mean():.4f}, LH={res[:,29].mean():.4f}, LAH={res[:,30].mean():.4f})"
        )
        for m_i, m_name in enumerate(monitors):
            fa_rate = float(res[:, m_i].mean())
            det_rate = float(res[:, 4 + m_i].mean())
            dlys = res[:, 8 + m_i]
            valid_d = dlys[~np.isnan(dlys)]
            med_d = float(np.median(valid_d)) if len(valid_d) else float("nan")
            d500 = float(res[:, 12 + m_i].mean())
            d1000 = float(res[:, 16 + m_i].mean())
            cum_loss = float(res[:, 20 + m_i].mean())
            print(
                f"  {m_name:14s} | FA={100*fa_rate:5.2f}% | Det={100*det_rate:6.2f}% | "
                f"MedDelay={med_d:6.1f} | <=500:{100*d500:5.1f}% | <=1000:{100*d1000:5.1f}% | CumDeficit={cum_loss:6.1f}"
            )
            rows.append({
                "regime_id": r_id,
                "regime_description": r_desc,
                "monitor": m_name,
                "replications": n_reps,
                "ref_gain_h_mean": float(res[:, 24].mean()),
                "ref_gain_a_mean": float(res[:, 25].mean()),
                "post_gain_h_mean": float(res[:, 26].mean()),
                "post_gain_a_mean": float(res[:, 27].mean()),
                "post_loss_a_mean": float(res[:, 28].mean()),
                "post_loss_h_mean": float(res[:, 29].mean()),
                "post_loss_ah_mean": float(res[:, 30].mean()),
                "false_alarm_rate": fa_rate,
                "detection_rate": det_rate,
                "median_event_delay": med_d,
                "detect_within_500": d500,
                "detect_within_1000": d1000,
                "mean_cum_deficit_before_alarm": cum_loss,
                "bound_violations": viol,
            })

    out_csv = HERE / "real_data_cifar10h_summary.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    (HERE / "real_data_cifar10h_report.json").write_text(
        json.dumps({
            "dataset": "CIFAR-10H (Peterson et al. 2019; Battleday et al. 2020) + ResNet-110 (Kerrigan et al. 2021)",
            "n_items_total": int(len(y_pool)),
            "n_human_annotators": int(w_info[3]),
            "mean_worker_accuracy": float(w_info[2]),
            "q30_worker_accuracy": float(w_info[0]),
            "q70_worker_accuracy": float(w_info[1]),
            "phase1_calibration_items": 2000,
            "stream_events": 3000,
            "replications_per_regime": n_reps,
            "elapsed_seconds": float(time.time() - t0),
        }, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved {out_csv} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
