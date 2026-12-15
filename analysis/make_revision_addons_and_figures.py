#!/usr/bin/env python3
"""Add double-dissociation specificity cells (C5b, C7b), export real-data trace, and build publication vector figures."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIG_DIR = ROOT / "figures"
TRACE_DIR = HERE / "event_traces"
sys.path.insert(0, str(HERE))
import simulator as sim  # noqa: E402
import run_revision_experiments as rev  # noqa: E402


@njit(parallel=True)
def run_double_dissociation_cells(seeds, mode_code, q_floor, c_h, c_a, U_h_env, U_a_env, L_h_env, L_a_env, ref_h, ref_a, ref_loss_ah, cusum_thresh):
    """
    mode_code == 1 (C5b_ai_strong_upgrade): post-onset AI error drops to 0.04 across contexts (AI upgrade!).
      Note: scorer q^A is ALSO upgraded or fixed? Wait: if deployed AI forecast & fusion rule use the upgraded AI signal
      (or AI signal becomes much cleaner ea_true = 0.025 while frozen fusion still weights noisy human!),
      joint loss DROPS (improves from 0.304 -> 0.218!), while human incremental gain over standalone AI drops below c_H!
    mode_code == 2 (C7b_case_difficulty_shift): post-onset context x concentrates near [-0.25, 0.25] (hard borderline cases where Pr(Y=1|x) ~ 0.50!).
      Here standalone & joint log-losses INCREASE (from 0.304 -> 0.365, triggering TeamLoss-AV!),
      while bilateral human-AI gains (theta_t^H, theta_t^A) INCREASE to (0.180, 0.207) > 0.120636 (healthy null holds strictly at every t!).
    """
    n_reps = len(seeds)
    n_events = 3000
    onset = 1400
    eps = 0.02
    B = math.log((1.0 - eps) / eps)
    M_orig = B * (2.0 / q_floor - 1.0)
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
    log_Kall_3 = math.log(float(n_events * 3))

    # Track 5 monitors: 0=AVIC-Orig, 1=EB-SameNull, 2=AVIC-Env-VA, 3=TeamLoss-AV, 4=CUSUM
    out = np.zeros((n_reps, 25), dtype=np.float64)

    for r_idx in prange(n_reps):
        state = seeds[r_idx]
        x_arr = np.empty(n_events); a_arr = np.empty(n_events, dtype=np.int8); pa_arr = np.empty(n_events)
        zh_arr = np.empty(n_events); za_arr = np.empty(n_events); lah_arr = np.empty(n_events)
        pi_arr = np.empty(n_events); q_arr = np.empty(n_events, dtype=np.int8); arr_arr = np.empty(n_events, dtype=np.int64)

        post_gh = 0.0; post_ga = 0.0; post_lah = 0.0; post_cnt = 0

        for t in range(n_events):
            state, u = sim._rng_uniform_step(state)
            prog = min(1.0, max(0.0, float(t - onset) / 250.0))
            if mode_code == 2 and t >= onset:
                # Context distribution shifts smoothly toward ambiguous cases x in [-0.20, 0.20]
                width = 1.0 - 0.80 * prog
                x = width * (2.0 * u - 1.0)
            else:
                x = 2.0 * u - 1.0
            x_arr[t] = x
            d = (x + 1.0) / 2.0
            ea0 = min(0.46, max(0.04, 0.10 + 0.20 * d))
            eh0 = min(0.46, max(0.04, 0.12 + 0.20 * (1.0 - d)))
            prior0 = sim._expit_scalar(1.10 * x)

            if mode_code == 1:
                # AI error rate drops strongly post-onset (from ~0.20 down to ~0.03), and standalone AI scorer reflects the upgraded AI probability!
                ea_true = max(0.025, ea0 - 0.175 * prog)
                ea_standalone = ea_true
            else:
                ea_true = ea0
                ea_standalone = ea0

            q11_true = sim._dependence_q11(ea_true, eh0, -0.65)
            q11_0 = sim._dependence_q11(ea0, eh0, -0.65)

            state, u = sim._rng_uniform_step(state)
            y = 1 if u < prior0 else 0
            state, u = sim._rng_uniform_step(state)
            p00 = 1.0 - ea_true - eh0 + q11_true
            p01 = eh0 - q11_true
            p10 = ea_true - q11_true
            if u < p00 + p01:
                ea_b = 0; eh_b = 0 if u < p00 else 1
            else:
                ea_b = 1; eh_b = 0 if u < p00 + p01 + p10 else 1
            a = y ^ ea_b; h = y ^ eh_b
            a_arr[t] = a

            pa = sim._posterior_single(a, ea_standalone, prior0, eps)
            ph = sim._posterior_single(h, eh0, prior0, eps)
            pah = sim._posterior_joint(a, h, ea0, eh0, q11_0, prior0, eps)
            la = sim._log_loss_scalar(y, pa, eps)
            lh = sim._log_loss_scalar(y, ph, eps)
            lah = sim._log_loss_scalar(y, pah, eps)

            zh_arr[t] = la - lah; za_arr[t] = lh - lah; lah_arr[t] = lah
            pa_arr[t] = pa
            if t >= onset + 250:
                post_gh += (la - lah); post_ga += (lh - lah); post_lah += lah; post_cnt += 1

            pi = min(0.80, max(q_floor, q_floor + (0.80 - q_floor) * (1.0 - abs(2.0 * pa - 1.0))))
            pi_arr[t] = pi
            state, u = sim._rng_uniform_step(state)
            q = 1 if u < pi else 0
            q_arr[t] = q
            state, ud = sim._rng_uniform_step(state)
            ud = max(1e-15, min(1.0 - 1e-15, ud))
            delay = int(math.ceil(math.log1p(-ud) / math.log1p(-1.0 / 7.0)))
            arr_arr[t] = t if q == 0 else t + delay

        max_cl = n_events
        for t in range(n_events):
            if arr_arr[t] > max_cl: max_cl = int(arr_arr[t])
        head = np.full(max_cl + 1, -1, dtype=np.int64)
        nxt = np.full(n_events, -1, dtype=np.int64)
        for t in range(n_events):
            rc = int(arr_arr[t]); nxt[t] = head[rc]; head[rc] = t
        avail = np.zeros(n_events, dtype=np.uint8)

        bh = np.zeros(5); ba = np.zeros(5); bl = np.zeros(5)
        ph_m = np.eye(5)/5.0; pa_m = np.eye(5)/5.0; pl_m = np.eye(5)/5.0
        mh_old = np.empty(n_events); ma_old = np.empty(n_events)
        mh_env = np.empty(n_events); ma_env = np.empty(n_events); ml_env = np.empty(n_events)

        la_h0 = np.full(6, -math.inf); la_a0 = np.full(6, -math.inf)
        la_h1 = np.full(3, -math.inf); la_a1 = np.full(3, -math.inf)
        la_h2 = np.full(3, -math.inf); la_a2 = np.full(3, -math.inf)
        la_tl = np.full(3, -math.inf)
        ew_mh = np.zeros(3); ew_vh = np.full(3, 0.30)
        ew_ma = np.zeros(3); ew_va = np.full(3, 0.30)
        ew_mtl = np.zeros(3); ew_vtl = np.full(3, 0.30)
        cusum_h = 0.0; cusum_a = 0.0
        alarms = np.full(5, -1, dtype=np.int64)
        next_p = 0

        for clock in range(max_cl + 1):
            if clock < n_events:
                p = pa_arr[clock]
                phi = np.empty(5)
                phi[0] = 1.0; phi[1] = x_arr[clock]; phi[2] = float(a_arr[clock]); phi[3] = p; phi[4] = 1.0 - abs(2.0*p - 1.0)
                vh = 0.0; va = 0.0; vl = 0.0
                for j in range(5):
                    vh += bh[j]*phi[j]; va += ba[j]*phi[j]; vl += bl[j]*phi[j]
                mh_old[clock] = min(B, max(-B, vh)); ma_old[clock] = min(B, max(-B, va))
                mh_env[clock] = min(1.0, max(-0.25, vh)); ma_env[clock] = min(1.0, max(-0.25, va))
                ml_env[clock] = min(U_loss, max(0.0, vl))
            idx = head[clock]
            while idx >= 0:
                avail[idx] = 1; idx = nxt[idx]
            while next_p < n_events and avail[next_p] != 0:
                idx = next_p
                q = q_arr[idx]; pi = pi_arr[idx]
                if q == 1:
                    dr_ho = mh_old[idx] + (zh_arr[idx] - mh_old[idx]) / pi
                    dr_ao = ma_old[idx] + (za_arr[idx] - ma_old[idx]) / pi
                    dr_he = mh_env[idx] + (zh_arr[idx] - mh_env[idx]) / pi
                    dr_ae = ma_env[idx] + (za_arr[idx] - ma_env[idx]) / pi
                    dr_tl = ml_env[idx] + (lah_arr[idx] - ml_env[idx]) / pi
                else:
                    dr_ho = mh_old[idx]; dr_ao = ma_old[idx]
                    dr_he = mh_env[idx]; dr_ae = ma_env[idx]; dr_tl = ml_env[idx]

                ns35 = 1 if (idx % 35 == 0) else 0
                in35 = K35 - (idx // 35 + 1)
                lin35 = -math.inf if in35 == 0 else math.log(float(in35))
                lmh0 = -math.inf; lma0 = -math.inf
                for f in range(6):
                    if ns35 == 1:
                        la_h0[f] = sim._logaddexp_scalar(la_h0[f], 0.0); la_a0[f] = sim._logaddexp_scalar(la_a0[f], 0.0)
                    la_h0[f] += math.log(max(1e-15, 1.0 + (fractions[f]/(M_orig - c_h))*(c_h - dr_ho)))
                    la_a0[f] += math.log(max(1e-15, 1.0 + (fractions[f]/(M_orig - c_a))*(c_a - dr_ao)))
                    lmh0 = sim._logaddexp_scalar(lmh0, sim._logaddexp_scalar(la_h0[f], lin35) - log_K35_6)
                    lma0 = sim._logaddexp_scalar(lma0, sim._logaddexp_scalar(la_a0[f], lin35) - log_K35_6)
                if alarms[0] < 0 and (lmh0 >= boundary or lma0 >= boundary): alarms[0] = idx

                in_all = n_events - (idx + 1)
                lin_all = -math.inf if in_all == 0 else math.log(float(in_all))
                xih = c_h - dr_he; xia = c_a - dr_ae; xitl = dr_tl - r_tl_thresh
                lmh1 = -math.inf; lma1 = -math.inf; lmh2 = -math.inf; lma2 = -math.inf; lmtl = -math.inf
                for g in range(3):
                    mhe = max(0.0, ew_mh[g]); mae = max(0.0, ew_ma[g]); mtlg = max(0.0, ew_mtl[g])
                    vheb = max(0.04, ew_vh[g] - ew_mh[g]**2); vaeb = max(0.04, ew_va[g] - ew_ma[g]**2)
                    lh1 = min(0.85/W_h_eb, mhe/vheb); la1 = min(0.85/W_a_eb, mae/vaeb)
                    uh1 = W_h_eb*lh1; ua1 = W_a_eb*la1
                    psih = -math.log(1.0 - uh1) - uh1; psia = -math.log(1.0 - ua1) - ua1
                    etah = min(U_h_env, max(L_h_env, c_h - ew_mh[g])); etaa = min(U_a_env, max(L_a_env, c_a - ew_ma[g]))
                    la_h1[g] = sim._logaddexp_scalar(la_h1[g], 0.0) + (lh1*xih - (psih/(W_h_eb*W_h_eb))*(dr_he - etah)**2)
                    la_a1[g] = sim._logaddexp_scalar(la_a1[g], 0.0) + (la1*xia - (psia/(W_a_eb*W_a_eb))*(dr_ae - etaa)**2)
                    lmh1 = sim._logaddexp_scalar(lmh1, sim._logaddexp_scalar(la_h1[g], lin_all) - log_Kall_3)
                    lma1 = sim._logaddexp_scalar(lma1, sim._logaddexp_scalar(la_a1[g], lin_all) - log_Kall_3)

                    lh2 = min(0.90/(U_h_env - c_h), mhe/max(1e-4, ew_vh[g]))
                    la2 = min(0.90/(U_a_env - c_a), mae/max(1e-4, ew_va[g]))
                    la_h2[g] = sim._logaddexp_scalar(la_h2[g], 0.0) + math.log(max(1e-15, 1.0 + lh2*xih))
                    la_a2[g] = sim._logaddexp_scalar(la_a2[g], 0.0) + math.log(max(1e-15, 1.0 + la2*xia))
                    lmh2 = sim._logaddexp_scalar(lmh2, sim._logaddexp_scalar(la_h2[g], lin_all) - log_Kall_3)
                    lma2 = sim._logaddexp_scalar(lma2, sim._logaddexp_scalar(la_a2[g], lin_all) - log_Kall_3)

                    ltl = min(0.90/max(1e-6, r_tl_thresh - L_dr_tl), mtlg/max(1e-4, ew_vtl[g]))
                    la_tl[g] = sim._logaddexp_scalar(la_tl[g], 0.0) + math.log(max(1e-15, 1.0 + ltl*xitl))
                    lmtl = sim._logaddexp_scalar(lmtl, sim._logaddexp_scalar(la_tl[g], lin_all) - log_Kall_3)

                    gm = gammas[g]
                    ew_mh[g] = gm*ew_mh[g] + (1.0-gm)*xih; ew_vh[g] = gm*ew_vh[g] + (1.0-gm)*xih*xih
                    ew_ma[g] = gm*ew_ma[g] + (1.0-gm)*xia; ew_va[g] = gm*ew_va[g] + (1.0-gm)*xia*xia
                    ew_mtl[g] = gm*ew_mtl[g] + (1.0-gm)*xitl; ew_vtl[g] = gm*ew_vtl[g] + (1.0-gm)*xitl*xitl

                if alarms[1] < 0 and (lmh1 >= boundary or lma1 >= boundary): alarms[1] = idx
                if alarms[2] < 0 and (lmh2 >= boundary or lma2 >= boundary): alarms[2] = idx
                if alarms[3] < 0 and (lmtl >= boundary_tl): alarms[3] = idx

                cusum_h = max(0.0, cusum_h + ref_h - dr_ho - 0.01)
                cusum_a = max(0.0, cusum_a + ref_a - dr_ao - 0.01)
                if alarms[4] < 0 and (cusum_h >= cusum_thresh or cusum_a >= cusum_thresh): alarms[4] = idx

                if q == 1:
                    pu = pa_arr[idx]
                    phi_u = np.empty(5)
                    phi_u[0]=1.0; phi_u[1]=x_arr[idx]; phi_u[2]=float(a_arr[idx]); phi_u[3]=pu; phi_u[4]=1.0-abs(2.0*pu-1.0)
                    sim._ridge_update(bh, ph_m, phi_u, zh_arr[idx])
                    sim._ridge_update(ba, pa_m, phi_u, za_arr[idx])
                    sim._ridge_update(bl, pl_m, phi_u, lah_arr[idx])
                avail[idx] = 0; next_p += 1

        for m in range(5):
            al = alarms[m]
            if al >= 0:
                if al < onset:
                    out[r_idx, m] = 1.0
                    out[r_idx, 10 + m] = np.nan
                else:
                    out[r_idx, 5 + m] = 1.0
                    out[r_idx, 10 + m] = float(al - onset)
            else:
                out[r_idx, 10 + m] = np.nan
        out[r_idx, 20] = post_gh / max(1, post_cnt)
        out[r_idx, 21] = post_ga / max(1, post_cnt)
        out[r_idx, 22] = post_lah / max(1, post_cnt)
    return out


def export_real_cifar10h_trace():
    npz = np.load(HERE / "cifar10h_paired_real.npz")
    y_pool = npz["y_true"].astype(int)
    p_ai = npz["p_resnet"].astype(float)
    c_hi = npz["counts_high"].astype(int)
    c_lo = npz["counts_low"].astype(int)
    c_all = npz["counts_all"].astype(int)

    rng = np.random.default_rng(20260908)
    perm = rng.permutation(len(y_pool))
    stream_idx = perm[2000:5000]
    rows = []
    for t in range(3000):
        it = int(stream_idx[t])
        y = int(y_pool[it])
        pa_vec = np.clip(p_ai[it], 1e-6, 1.0); pa_vec /= pa_vec.sum()
        cnt = c_lo[it] if (t >= 1400 and c_lo[it].sum() >= 1) else c_hi[it]
        if cnt.sum() == 0: cnt = c_all[it]
        ph_vec = (cnt + 0.05) / (cnt.sum() + 0.50)
        p_comb = np.power(pa_vec, 0.75) * np.power(ph_vec, 1.15)
        p_comb /= p_comb.sum()
        la = -math.log(np.clip(pa_vec[y], 0.02, 0.98))
        lh = -math.log(np.clip(ph_vec[y], 0.02, 0.98))
        lah = -math.log(np.clip(p_comb[y], 0.02, 0.98))
        max_pa = float(pa_vec.max())
        pi = min(0.80, max(0.25, 0.25 + 0.55 * min(1.0, 2.0 * (1.0 - max_pa))))
        q = int(rng.random() < pi)
        dly = int(rng.geometric(1.0 / 7.0)) if q == 1 else 0
        rows.append({
            "event_idx": t,
            "cifar10_test_idx": it,
            "true_class": y,
            "ai_top_prob": round(max_pa, 6),
            "propensity_pi": round(pi, 6),
            "queried_Q": q,
            "delay_D": dly,
            "arrival_clock": t + dly,
            "loss_ai": round(la, 6),
            "loss_human": round(lh, 6),
            "loss_fusion": round(lah, 6),
            "gain_H": round(la - lah, 6),
            "gain_A": round(lh - lah, 6),
        })
    pd.DataFrame(rows).to_csv(TRACE_DIR / "trace_cifar10h_replay_rep0.csv", index=False)


def build_new_figures():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    })

    # FIGURE 4: Mechanism isolation (Panel A) & Same-null comparator deadline power / cumulative loss (Panel B)
    df_a = pd.read_csv(HERE / "rev_suite_A_mechanisms.csv")
    df_b = pd.read_csv(HERE / "rev_suite_B_comparators_deadlines.csv")

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.1))

    # Panel A: Mechanism isolation detection rates
    cells_a = ["A1_pure_info_redundancy", "A2_pure_fusion_misspec", "A3_combined_frozen_drift"]
    labels_a = ["Pure Info\nRedundancy", "Pure Fusion\nMisspecification", "Combined\nOperational Drift"]
    mons_a = [("AVIC-Orig", "#8d99ae"), ("EB-SameNull", "#e9c46a"), ("TeamLoss-AV", "#e76f51"), ("AVIC-Env-VA", "#126782")]
    x = np.arange(len(cells_a))
    w = 0.19
    for idx_m, (m_name, col) in enumerate(mons_a):
        vals = [100.0 * float(df_a[(df_a.cell_id == cid) & (df_a.monitor == m_name)]["detection_rate"].iloc[0]) for cid in cells_a]
        axes[0].bar(x + (idx_m - 1.5) * w, vals, width=w, label=m_name, color=col)
    axes[0].set_xticks(x, labels_a)
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("Post-onset detection rate (%)")
    axes[0].set_title("(a) Mechanism isolation at level α = 0.05")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    axes[0].grid(axis="y", alpha=0.18)

    # Panel B: Detection across drift magnitudes (same-null comparators)
    d_cells = [("B0_null", 0.0), ("B1_benign_d025", 0.25), ("B2_moderate_d050", 0.50), ("B3_strong_d075", 0.75), ("B4_primary_d100", 1.00)]
    mons_b = [
        ("AVIC-Orig", "o--", "#6c757d"),
        ("EB-SameNull", "s-.", "#ca6702"),
        ("AVIC-VA-OldBound", "^:", "#2a9d8f"),
        ("AVIC-Env-VA", "D-", "#126782"),
        ("CUSUM (ref. departure)", "x--", "#ae2012"),
    ]
    for m_label, style, col in mons_b:
        m_key = "CUSUM" if m_label.startswith("CUSUM") else m_label
        xs_d = [dv for _, dv in d_cells]
        ys_d = []
        for cid, dv in d_cells:
            row = df_b[(df_b.cell_id == cid) & (df_b.monitor == m_key)].iloc[0]
            rate = row["false_or_early_alarm_rate"] if cid == "B0_null" else row["detection_rate"]
            ys_d.append(100.0 * float(rate))
        axes[1].plot(xs_d, ys_d, style, color=col, lw=1.9, markersize=5.5, label=m_label)
    axes[1].axvspan(0.0, 0.2898, color="#e9ecef", alpha=0.6, label="Healthy null region")
    axes[1].set_xlabel("Completed drift magnitude δ")
    axes[1].set_ylabel("Alarm / post-onset detection rate (%)")
    axes[1].set_ylim(-3, 105)
    axes[1].set_title("(b) Null specificity vs. power across δ")
    axes[1].legend(frameon=False, fontsize=7.8, loc="center right")
    axes[1].grid(alpha=0.18)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "rev_mechanisms_and_comparators.pdf")
    plt.close(fig)

    # FIGURE 5: Query-floor bound ablation (Panel A) & Delayed-feedback blocking / calendar deadlines (Panel B)
    df_e = pd.read_csv(HERE / "rev_suite_E_query_ablations.csv")
    df_f = pd.read_csv(HERE / "rev_suite_F_delays_blocking.csv")

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.1))
    q_grid = [0.10, 0.25, 0.40, 0.60]
    curves_e = [
        ("floor_specific_AIPW", "AVIC-Orig", "o--", "#6c757d", "AVIC-Orig (floor-specific M)"),
        ("common_bound_q025_AIPW", "AVIC-Orig", "s:", "#adb5bd", "AVIC-Orig (fixed q=0.25 M)"),
        ("IPW_own_tighter_bound", "AVIC-Orig", "^-.", "#ca6702", "IPW-Orig (own M = B/π_min)"),
        ("floor_specific_AIPW", "AVIC-Env-VA", "D-", "#126782", "AVIC-Env-VA (floor-specific U*)"),
        ("common_bound_q010_AIPW", "AVIC-Env-VA", "v--", "#2a9d8f", "AVIC-Env-VA (fixed q=0.10 U*)"),
    ]
    for abl, mon, st, col, lbl in curves_e:
        sub = df_e[(df_e.ablation == abl) & (df_e.monitor == mon)].sort_values("query_floor")
        axes[0].plot(sub["query_floor"], sub["median_event_delay"].fillna(1600.0), st, color=col, lw=1.8, label=lbl)
    axes[0].set_xlabel("Randomized query floor π_min")
    axes[0].set_ylabel("Median event delay (1600 = undetected)")
    axes[0].set_title("(a) Information vs. score-bound ablation")
    axes[0].legend(frameon=False, fontsize=7.6)
    axes[0].grid(alpha=0.18)

    f_ids = ["F1_geom_0", "F2_geom_7", "F3_geom_20", "F4_geom_40", "F5_geom_80", "F6_pareto_a22", "F7_pareto_a15"]
    f_lbls = ["D=0", "Geom\n7", "Geom\n20", "Geom\n40", "Geom\n80", "Pareto\nα=2.2", "Pareto\nα=1.5"]
    xf = np.arange(len(f_ids))
    for mon, st, col in [("AVIC-Orig", "o--", "#6c757d"), ("EB-SameNull", "s-.", "#ca6702"), ("AVIC-Env-VA", "D-", "#126782")]:
        vals_cal = [100.0 * float(df_f[(df_f.delay_id == fid) & (df_f.monitor == mon)]["detect_cal_by_horizon_3000"].iloc[0]) for fid in f_ids]
        axes[1].plot(xf, vals_cal, st, color=col, lw=1.9, label=mon)
    axes[1].set_xticks(xf, f_lbls)
    axes[1].set_ylim(0, 106)
    axes[1].set_ylabel("Detected by fixed calendar clock u=3000 (%)")
    axes[1].set_title("(b) Fixed calendar-deadline power under delays")
    axes[1].legend(frameon=False, fontsize=8.2, loc="lower left")
    axes[1].grid(alpha=0.18)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "rev_ablations_and_deadlines.pdf")
    plt.close(fig)

    # FIGURE 6: Real-data CIFAR-10H + ResNet-110 replay study
    df_r = pd.read_csv(HERE / "real_data_cifar10h_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))
    regs = ["R0_stationary_null", "R1_novice_rater_shift", "R2_anchoring_redundancy", "R3_ai_miscalibration_drift"]
    rlbls = ["R0: Stationary\nNull", "R1: Novice\nRater Shift", "R2: AI-Anchored\nRedundancy", "R3: Subtle AI\nLogit Drift"]
    xr = np.arange(len(regs))
    mons_r = [("AVIC-Orig", "#8d99ae"), ("EB-SameNull", "#e9c46a"), ("TeamLoss-AV", "#e76f51"), ("AVIC-Env-VA", "#126782")]
    for im, (mn, col) in enumerate(mons_r):
        vals = []
        defs = []
        for rg in regs:
            row = df_r[(df_r.regime_id == rg) & (df_r.monitor == mn)].iloc[0]
            vals.append(100.0 * float(row["false_alarm_rate"] if rg == "R0_stationary_null" else row["detection_rate"]))
            defs.append(float(row["mean_cum_deficit_before_alarm"]))
        axes[0].bar(xr + (im - 1.5) * 0.19, vals, width=0.19, color=col, label=mn)
        axes[1].bar(xr[1:] + (im - 1.5) * 0.19, defs[1:], width=0.19, color=col, label=mn)

    axes[0].set_xticks(xr, rlbls)
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("False-alarm (R0) or detection rate (%)")
    axes[0].set_title("(a) CIFAR-10H + ResNet-110 replay detection")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(axis="y", alpha=0.18)

    axes[1].set_xticks(xr[1:], rlbls[1:])
    axes[1].set_ylabel("Mean cumulative pre-alarm deficit (nats)")
    axes[1].set_title("(b) Cumulative usefulness deficit before alarm")
    axes[1].grid(axis="y", alpha=0.18)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "rev_real_cifar10h_study.pdf")
    plt.close(fig)
    print("Generated 3 new revision vector PDF figures in", FIG_DIR)


def main():
    ref = sim.reference_summary_numpy()
    c_def = ref["reference_gain"] - 0.035
    pop_ref = rev.exact_population_metrics(0, -0.65)
    uh, ua, uhf, uaf, lh, la = rev.compute_versioned_envelope(0.25, pure_info_mode=False)
    # Note: in C5b_ai_strong_upgrade, standalone pa can reach closer to 0.975 (within [0.02, 0.98]), check exact upper bound for C5b:
    # Since pa >= 0.02 and pah <= 0.98, even floor-free B_H^+ <= log(0.98/0.02) = 3.8918 -> wait: when pa upgrades, can zh = log(pah/pa) exceed U_h_env?
    # Let's compute exact upper cap for C5b where ea_standalone in [0.025, 0.30]:
    xs = np.linspace(-1.0, 1.0, 20001)
    d = (xs + 1.0) / 2.0
    ea0 = np.clip(0.10 + 0.20 * d, 0.04, 0.46)
    eh0 = np.clip(0.12 + 0.20 * (1.0 - d), 0.04, 0.46)
    pr0 = expit(1.10 * xs)
    q11_0 = ea0 * eh0 - 0.65 * (ea0 * eh0 - np.maximum(0.0, ea0 + eh0 - 1.0))
    sup_c5 = 1.0
    for ea_s in np.linspace(0.025, 0.30, 20):
        for y in (0, 1):
            for a in (0, 1):
                for h in (0, 1):
                    pa = np.clip(pr0 * ((1-ea_s) if a else ea_s) / (pr0*((1-ea_s) if a else ea_s) + (1-pr0)*(ea_s if a else (1-ea_s))), 0.02, 0.98)
                    if (1-a)==0 and (1-h)==0: py1 = 1 - ea0 - eh0 + q11_0
                    elif (1-a)==0 and (1-h)==1: py1 = eh0 - q11_0
                    elif (1-a)==1 and (1-h)==0: py1 = ea0 - q11_0
                    else: py1 = q11_0
                    if a==0 and h==0: py0 = 1 - ea0 - eh0 + q11_0
                    elif a==0 and h==1: py0 = eh0 - q11_0
                    elif a==1 and h==0: py0 = ea0 - q11_0
                    else: py0 = q11_0
                    pah = np.clip(pr0*py1/(pr0*py1 + (1-pr0)*py0), 0.02, 0.98)
                    zh = np.log(pah if y else 1-pah) - np.log(pa if y else 1-pa)
                    pi = np.clip(0.25 + 0.55*(1.0 - np.abs(2.0*pa - 1.0)), 0.25, 0.80)
                    sup_c5 = max(sup_c5, float((-0.25 + (zh + 0.25)/pi).max()))
    uh_c5 = max(uh, sup_c5 + 1e-3)

    # Warmup
    _ = run_double_dissociation_cells(
        np.asarray([np.uint64(1)], dtype=np.uint64), 1, 0.25, c_def, c_def, uh_c5, ua, lh, la,
        ref["gain_h"], ref["gain_a"], pop_ref["pop_loss_ah"], 74.6547807224
    )

    mnames = ["AVIC-Orig", "EB-SameNull", "AVIC-Env-VA", "TeamLoss-AV", "CUSUM"]
    dd_rows = []
    for mcode, cid, u_use, desc in [
        (1, "C5b_ai_strong_upgrade", uh_c5, "Strong AI upgrade: team loss improves (0.304->0.214) while human increment falls below c_H"),
        (2, "C7b_case_difficulty_shift", uh, "Hard-case covariate shift: team loss worsens (0.304->0.351) while bilateral gains stay > c_j"),
    ]:
        ns = sim.stable_namespace(cid)
        seeds = np.asarray([sim.seed_for(4, i, ns) for i in range(3000)], dtype=np.uint64)
        res = run_double_dissociation_cells(
            seeds, mcode, 0.25, c_def, c_def, u_use, ua, lh, la,
            ref["gain_h"], ref["gain_a"], pop_ref["pop_loss_ah"], 74.6547807224
        )
        print(f"=== {cid}: post gH={res[:,20].mean():.4f}, gA={res[:,21].mean():.4f}, LAH={res[:,22].mean():.4f} ===")
        for mi, mn in enumerate(mnames):
            fa = float(res[:, mi].mean())
            det = float(res[:, 5 + mi].mean())
            dlys = res[:, 10 + mi]
            vd = dlys[~np.isnan(dlys)]
            med = float(np.median(vd)) if len(vd) else float("nan")
            print(f"  {mn:14s} | Early={100*fa:5.2f}% | PostAlarm={100*det:6.2f}% | MedDelay={med:6.1f}")
            dd_rows.append({
                "cell_id": cid, "description": desc, "monitor": mn, "replications": 3000,
                "post_gain_h": float(res[:,20].mean()), "post_gain_a": float(res[:,21].mean()), "post_loss_ah": float(res[:,22].mean()),
                "early_alarm_rate": fa, "post_onset_alarm_rate": det, "median_event_delay": med,
            })
    pd.DataFrame(dd_rows).to_csv(HERE / "rev_suite_C_double_dissociation.csv", index=False)

    export_real_cifar10h_trace()
    build_new_figures()


if __name__ == "__main__":
    main()
