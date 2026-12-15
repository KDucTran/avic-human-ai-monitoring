# %% [markdown]
# # AVIC: extended Monte Carlo design with 200,000-repetition primary cells
#
# This file is a Google Colab-ready, checkpointed implementation of the AVIC
# simulation used in the accompanying manuscript.  The default run performs
# 200,000 repetitions for a null cell and 200,000 for the primary
# `complementarity` cell.  It then adds lower-cost sensitivity cells for weak
# drift, long transitions, query floors, and outcome delays.  Set
# `FULL_SENSITIVITY = True` to use 200,000 repetitions in every sensitivity
# cell.
#
# The event-level data-generating mechanism, logged query propensities,
# delayed outcome release, predictable ridge nuisance updates, bounded DR
# pseudo-outcomes, and finite-horizon mixture e-process follow the definitions
# in `AVIC_Colab_v1_source.py`.  CUSUM and a repeated rolling z-test receive the
# same completed-prefix DR scores as AVIC.  The inner kernel is compiled with
# Numba to make the paper-scale loop practical.

# %% [markdown]
# ## Colab setup
#
# Run this cell once in a fresh Colab runtime.  NumPy, pandas, matplotlib and
# tqdm are normally preinstalled; Numba is installed explicitly because the
# compiled kernel is the part that makes 200,000 repetitions feasible.

# %%
# !pip -q install numba tqdm

# %%
from __future__ import annotations

import json
import math
import os
import platform
import statistics
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover - tqdm is installed in the Colab cell
    def tqdm(iterable, **kwargs):
        return iterable

try:
    from numba import get_num_threads, njit, prange, set_num_threads
    NUMBA_AVAILABLE = True
except Exception as exc:  # pragma: no cover
    NUMBA_AVAILABLE = False
    NUMBA_IMPORT_ERROR = repr(exc)


# %% [markdown]
# ## Configuration
#
# `N_REPS` is the number of independent streams in each primary cell.  The
# extended design uses `SENSITIVITY_REPS` per sensitivity cell by default so
# that the notebook does not silently launch millions of streams.  Set
# `FULL_SENSITIVITY = True` when 200,000 repetitions are required for every
# sensitivity cell.  The primary null cell is essential for a genuine
# false-alarm estimate; the complementarity cell measures post-change power.
# `RUN_EXTENDED_DESIGN` adds weak-drift/long-transition and query/delay grids.

# %%
N_REPS = 200_000
CHUNK_SIZE = 512
BASE_SEED = 20260908

N_EVENTS = 3_000
CHANGE_POINT = 1_400
TRANSITION = 250
DRIFT_MAGNITUDE = 1.0

ALPHA = 0.05
PROB_EPS = 0.02
QUERY_FLOOR = 0.25
QUERY_CEILING = 0.80
MEAN_DELAY = 7.0
NUMBA_THREADS = int(os.environ.get("AVIC_NUMBA_THREADS", "0"))

PRIMARY_SCENARIO = "complementarity"
RUN_PRIMARY_NULL = True
RUN_PRIMARY_COMPLEMENTARITY = True
RUN_EXTENDED_DESIGN = True
FULL_SENSITIVITY = False
SENSITIVITY_REPS = 5_000

# Weaker complementarity drifts and longer transitions.  The primary
# (1.0, 250) cell is run separately at N_REPS.
DRIFT_MAGNITUDE_GRID = (0.25, 0.50, 0.75)
TRANSITION_GRID = (250, 500, 1_000)

# Query floors and geometric outcome-delay means for the feedback-sensitivity
# table.  The query ceiling remains fixed at 0.80.
QUERY_FLOOR_GRID = (0.10, 0.25, 0.40, 0.60)
MEAN_DELAY_GRID = (0.0, 7.0, 20.0, 40.0)

# Optional comparison cells from the original notebook.
RUN_ALL_SCENARIOS = False
ALL_SCENARIOS = [
    "null",
    "complementarity",
    "ai_competence",
    "human_competence",
    "task",
]
# Kept as a compatibility hint for users of the earlier notebook; the
# extended design is assembled by `build_experiment_specs()` below.
SCENARIOS = ALL_SCENARIOS if RUN_ALL_SCENARIOS else [PRIMARY_SCENARIO]

# Use a Drive directory when a long run must survive a runtime reset.  If this
# is False, files are written under /content and can be downloaded at the end.
USE_GOOGLE_DRIVE = False
DRIVE_SUBDIR = "AVIC_200k"

# Resume completed chunks.  Set this to False only when deliberately starting
# a new run; the output directory is never deleted by this script.
RESUME = True

# The manuscript uses these fixed, predeclared betting fractions and restart
# spacing.  They are part of the monitor, not tuned on the Monte Carlo output.
RESTART_EVERY = 35
BETTING_FRACTIONS = np.asarray(
    (0.01, 0.03, 0.08, 0.18, 0.35, 0.60), dtype=np.float64
)
SAFETY_MARGIN = 0.035
REFERENCE_SEED = 91
REFERENCE_EVENTS = 30_000

# Baseline comparators.  CUSUM is calibrated on an independent null batch;
# repeated rolling z-tests use a fixed normal cutoff and are intentionally not
# anytime-valid.  Both baselines receive the same completed-prefix DR scores
# as AVIC.
BASELINE_CALIBRATION_REPS = 2_000
CUSUM_SLACK = 0.01
ROLLING_WINDOW = 120
NAIVE_Z_ALPHA = ALPHA / 2.0  # Bonferroni across the two gain components


def configure_root() -> Path:
    """Choose a writable Colab path and create the result directory."""
    local_override = os.environ.get("AVIC_OUTPUT_DIR")
    if local_override:
        root = Path(local_override).expanduser().resolve()
    elif USE_GOOGLE_DRIVE:
        try:
            from google.colab import drive
            drive.mount("/content/drive")
            root = Path("/content/drive/MyDrive") / DRIVE_SUBDIR
        except Exception as exc:  # pragma: no cover - only used in Colab
            raise RuntimeError(
                "Google Drive mounting failed. Set USE_GOOGLE_DRIVE=False "
                "or mount Drive manually before running."
            ) from exc
    else:
        root = Path("/content/avic_200k") if Path("/content").exists() else Path.cwd() / "avic_200k"
    root.mkdir(parents=True, exist_ok=True)
    (root / "results").mkdir(exist_ok=True)
    (root / "figures").mkdir(exist_ok=True)
    return root


ROOT = configure_root()
RESULT_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"


# %% [markdown]
# ## Reference calibration and scalar helpers

# %%
def clip_prob_np(p, eps=PROB_EPS):
    return np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)


def log_loss_np(y, p):
    p = clip_prob_np(p)
    y = np.asarray(y, dtype=np.float64)
    return -(y * np.log(p) + (1.0 - y) * np.log1p(-p))


def dependence_to_q11_np(ea, eh, dependence):
    ea, eh, dependence = np.broadcast_arrays(ea, eh, dependence)
    q_ind = ea * eh
    q_low = np.maximum(0.0, ea + eh - 1.0)
    q_high = np.minimum(ea, eh)
    return np.where(
        dependence >= 0.0,
        q_ind + dependence * (q_high - q_ind),
        q_ind + dependence * (q_ind - q_low),
    )


def joint_error_probability_np(ba, bh, ea, eh, q11):
    p11 = q11
    p10 = ea - q11
    p01 = eh - q11
    p00 = 1.0 - ea - eh + q11
    return np.select(
        [
            (ba == 0) & (bh == 0),
            (ba == 0) & (bh == 1),
            (ba == 1) & (bh == 0),
            (ba == 1) & (bh == 1),
        ],
        [p00, p01, p10, p11],
    )


def posterior_single_np(signal, error_rate, prior):
    signal = np.asarray(signal)
    like_y1 = np.where(signal == 1, 1.0 - error_rate, error_rate)
    like_y0 = np.where(signal == 1, error_rate, 1.0 - error_rate)
    return clip_prob_np(prior * like_y1 / (prior * like_y1 + (1.0 - prior) * like_y0))


def posterior_joint_np(a, h, ea, eh, q11, prior):
    like_y1 = joint_error_probability_np(1 - a, 1 - h, ea, eh, q11)
    like_y0 = joint_error_probability_np(a, h, ea, eh, q11)
    return clip_prob_np(prior * like_y1 / (prior * like_y1 + (1.0 - prior) * like_y0))


def reference_summary_numpy(seed=REFERENCE_SEED, n=REFERENCE_EVENTS):
    """Return component-wise null gains and score scales for calibration."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, size=n)
    dependence0 = -0.65
    difficulty = (x + 1.0) / 2.0
    ea = np.clip(0.10 + 0.20 * difficulty, 0.04, 0.46)
    eh = np.clip(0.12 + 0.20 * (1.0 - difficulty), 0.04, 0.46)
    prior = 1.0 / (1.0 + np.exp(-1.10 * x))
    q11 = dependence_to_q11_np(ea, eh, np.full(n, dependence0))
    y = rng.binomial(1, prior)
    u = rng.random(n)
    p00 = 1.0 - ea - eh + q11
    p01 = eh - q11
    p10 = ea - q11
    e_a = np.where(u < p00 + p01, 0, 1)
    e_h = np.where(
        u < p00,
        0,
        np.where(u < p00 + p01, 1, np.where(u < p00 + p01 + p10, 0, 1)),
    )
    a = np.bitwise_xor(y, e_a)
    h = np.bitwise_xor(y, e_h)
    p_a = posterior_single_np(a, ea, prior)
    p_h = posterior_single_np(h, eh, prior)
    p_ah = posterior_joint_np(a, h, ea, eh, q11, prior)
    loss_a = log_loss_np(y, p_a)
    loss_h = log_loss_np(y, p_h)
    loss_ah = log_loss_np(y, p_ah)
    z_h = loss_a - loss_ah
    z_a = loss_h - loss_ah
    gain_h = float(np.mean(z_h))
    gain_a = float(np.mean(z_a))
    return {
        "gain_h": gain_h,
        "gain_a": gain_a,
        "reference_gain": float(min(gain_h, gain_a)),
        "sd_h": float(np.std(z_h, ddof=1)),
        "sd_a": float(np.std(z_a, ddof=1)),
    }


def reference_gain_numpy(seed=REFERENCE_SEED, n=REFERENCE_EVENTS):
    """Backward-compatible helper returning the conservative reference gain."""
    return reference_summary_numpy(seed=seed, n=n)["reference_gain"]


# %% [markdown]
# ## Numba kernel and baseline comparators
#
# The kernel uses a deterministic xorshift generator initialized separately for
# each replicate.  This makes results independent of chunk size and allows a
# stopped run to resume at the next replicate.  Delayed queried cases are held
# in event-time buckets; the monitor releases only the largest completed
# prefix, exactly as in the single-stream implementation.  The restart mixture
# is updated in O(number of betting fractions) using the identity
#
# `sum_s prod_{i=s}^t f_i = f_t (previous_sum + new_restart)`.
#
# The CUSUM threshold is estimated from an independent null calibration batch.
# The rolling z-test uses a pointwise normal cutoff at every completed prefix;
# it is included as a deliberately non-anytime-valid baseline.

# %%
if not NUMBA_AVAILABLE:  # pragma: no cover - Colab setup installs Numba
    raise ImportError(
        "Numba is required for the 200,000-repetition kernel. Run the setup "
        "cell first. Original import error: " + globals().get("NUMBA_IMPORT_ERROR", "unknown")
    )


SCENARIO_CODES = {
    "null": 0,
    "complementarity": 1,
    "ai_competence": 2,
    "human_competence": 3,
    "task": 4,
    "recurring": 5,
}


@njit(inline="always")
def _rng_next(state):
    """One xorshift64* step; returns uint64 and mutates the local state."""
    state ^= state >> np.uint64(12)
    state ^= state << np.uint64(25)
    state ^= state >> np.uint64(27)
    return state * np.uint64(2685821657736338717)


@njit(inline="always")
def _rng_uniform_step(state):
    """Advance the local generator and return (new_state, U[0,1))."""
    state = state ^ (state >> np.uint64(12))
    state = state ^ (state << np.uint64(25))
    state = state ^ (state >> np.uint64(27))
    value = state * np.uint64(2685821657736338717)
    return state, float(value >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit(inline="always")
def _expit_scalar(x):
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


@njit(inline="always")
def _clip_scalar(p, eps):
    if p < eps:
        return eps
    if p > 1.0 - eps:
        return 1.0 - eps
    return p


@njit(inline="always")
def _log_loss_scalar(y, p, eps):
    p = _clip_scalar(p, eps)
    return -(y * math.log(p) + (1.0 - y) * math.log1p(-p))


@njit(inline="always")
def _dependence_q11(ea, eh, dependence):
    q_ind = ea * eh
    q_low = max(0.0, ea + eh - 1.0)
    q_high = min(ea, eh)
    if dependence >= 0.0:
        return q_ind + dependence * (q_high - q_ind)
    return q_ind + dependence * (q_ind - q_low)


@njit(inline="always")
def _joint_error_prob(ba, bh, ea, eh, q11):
    if ba == 0 and bh == 0:
        return 1.0 - ea - eh + q11
    if ba == 0 and bh == 1:
        return eh - q11
    if ba == 1 and bh == 0:
        return ea - q11
    return q11


@njit(inline="always")
def _posterior_single(signal, error_rate, prior, eps):
    if signal == 1:
        like_y1 = 1.0 - error_rate
        like_y0 = error_rate
    else:
        like_y1 = error_rate
        like_y0 = 1.0 - error_rate
    return _clip_scalar(
        prior * like_y1 / (prior * like_y1 + (1.0 - prior) * like_y0), eps
    )


@njit(inline="always")
def _posterior_joint(a, h, ea, eh, q11, prior, eps):
    like_y1 = _joint_error_prob(1 - a, 1 - h, ea, eh, q11)
    like_y0 = _joint_error_prob(a, h, ea, eh, q11)
    return _clip_scalar(
        prior * like_y1 / (prior * like_y1 + (1.0 - prior) * like_y0), eps
    )


@njit(inline="always")
def _logaddexp_scalar(a, b):
    if math.isinf(a) and a < 0.0:
        return b
    if math.isinf(b) and b < 0.0:
        return a
    if a < b:
        a, b = b, a
    return a + math.log1p(math.exp(b - a))


@njit(inline="always")
def _ridge_predict(beta, phi, z_bound):
    value = 0.0
    for j in range(5):
        value += beta[j] * phi[j]
    return min(z_bound, max(-z_bound, value))


@njit(inline="always")
def _ridge_update(beta, precision_inverse, phi, target):
    px = np.zeros(5, dtype=np.float64)
    for i in range(5):
        total = 0.0
        for j in range(5):
            total += precision_inverse[i, j] * phi[j]
        px[i] = total
    denominator = 1.0
    for i in range(5):
        denominator += phi[i] * px[i]
    residual = target
    for i in range(5):
        residual -= beta[i] * phi[i]
    for i in range(5):
        gain = px[i] / denominator
        beta[i] += gain * residual
    for i in range(5):
        for j in range(5):
            precision_inverse[i, j] -= px[i] * px[j] / denominator


@njit(cache=False)
def _simulate_one(
    seed,
    scenario_code,
    n_events,
    change_point,
    transition,
    drift_magnitude,
    query_floor,
    query_ceiling,
    mean_delay,
    probability_eps,
    alpha,
    c_min,
    reference_h,
    reference_a,
    reference_sd_h,
    reference_sd_a,
    cusum_slack,
    cusum_threshold,
    rolling_window,
    naive_z_threshold,
    restart_every,
    fractions,
):
    """Return scalar metrics for one complete AVIC stream."""
    if seed == np.uint64(0):
        seed = np.uint64(88172645463393265)
    state = np.uint64(seed)

    # Event-level arrays are local to one replicate and released after return.
    x_arr = np.empty(n_events, dtype=np.float64)
    a_arr = np.empty(n_events, dtype=np.int8)
    p_a_arr = np.empty(n_events, dtype=np.float64)
    z_h_arr = np.empty(n_events, dtype=np.float64)
    z_a_arr = np.empty(n_events, dtype=np.float64)
    propensity_arr = np.empty(n_events, dtype=np.float64)
    queried_arr = np.empty(n_events, dtype=np.int8)
    arrival_arr = np.empty(n_events, dtype=np.int64)
    m_h_arr = np.empty(n_events, dtype=np.float64)
    m_a_arr = np.empty(n_events, dtype=np.float64)

    query_count = 0
    max_weight = 0.0
    dependence0 = -0.65

    # Generate the stream.  The formulas mirror simulate_stream in the source
    # notebook; only scalar operations are used inside the compiled loop.
    for t in range(n_events):
        state, random_u = _rng_uniform_step(state)
        x = 2.0 * random_u - 1.0
        x_arr[t] = x
        progress = (t - change_point) / max(1.0, float(transition))
        progress = min(1.0, max(0.0, progress))

        dependence = dependence0
        ea_shift = 0.0
        eh_shift = 0.0
        prior_shift = 0.0
        if scenario_code == 1:  # complementarity
            dependence = dependence0 + drift_magnitude * progress * (0.82 - dependence0)
        elif scenario_code == 2:  # AI competence
            ea_shift = drift_magnitude * 0.18 * progress
        elif scenario_code == 3:  # human competence
            eh_shift = drift_magnitude * 0.18 * progress
        elif scenario_code == 4:  # task/prior drift
            prior_shift = drift_magnitude * 1.10 * progress
        elif scenario_code == 5:  # recurring complementarity drift
            post = max(0.0, float(t - change_point))
            gate = 1.0 if t >= change_point else 0.0
            dependence = dependence0 + gate * drift_magnitude * 0.72 * (1.0 + math.sin(post / 120.0))
            dependence = min(0.90, max(-0.95, dependence))

        difficulty = (x + 1.0) / 2.0
        ea0 = min(0.46, max(0.04, 0.10 + 0.20 * difficulty))
        eh0 = min(0.46, max(0.04, 0.12 + 0.20 * (1.0 - difficulty)))
        ea = min(0.47, max(0.04, ea0 + ea_shift))
        eh = min(0.47, max(0.04, eh0 + eh_shift))
        prior0 = _expit_scalar(1.10 * x)
        prior = _expit_scalar(1.10 * x + prior_shift)
        q11 = _dependence_q11(ea, eh, dependence)
        q11_0 = _dependence_q11(ea0, eh0, dependence0)

        state, random_u = _rng_uniform_step(state)
        y = 1 if random_u < prior else 0
        state, u = _rng_uniform_step(state)
        p00 = 1.0 - ea - eh + q11
        p01 = eh - q11
        p10 = ea - q11
        if u < p00 + p01:
            e_a = 0
            e_h = 0 if u < p00 else 1
        else:
            e_a = 1
            e_h = 0 if u < p00 + p01 + p10 else 1
        a = y ^ e_a
        h = y ^ e_h
        a_arr[t] = a

        p_a = _posterior_single(a, ea0, prior0, probability_eps)
        p_h = _posterior_single(h, eh0, prior0, probability_eps)
        p_ah = _posterior_joint(a, h, ea0, eh0, q11_0, prior0, probability_eps)
        loss_a = _log_loss_scalar(y, p_a, probability_eps)
        loss_h = _log_loss_scalar(y, p_h, probability_eps)
        loss_ah = _log_loss_scalar(y, p_ah, probability_eps)
        z_h_arr[t] = loss_a - loss_ah
        z_a_arr[t] = loss_h - loss_ah
        p_a_arr[t] = p_a

        uncertainty = 1.0 - abs(2.0 * p_a - 1.0)
        propensity = query_floor + (query_ceiling - query_floor) * uncertainty
        propensity = min(query_ceiling, max(query_floor, propensity))
        propensity_arr[t] = propensity
        state, random_u = _rng_uniform_step(state)
        queried = 1 if random_u < propensity else 0
        queried_arr[t] = queried
        query_count += queried
        weight = 1.0 / propensity
        if weight > max_weight:
            max_weight = weight

        # Draw the delay for every event, as in numpy.random.Generator.geometric
        # in the reference implementation; unqueried cases simply ignore it.
        if mean_delay <= 0.0:
            delay = 0
        elif mean_delay <= 1.0:
            delay = 1
        else:
            state, random_u = _rng_uniform_step(state)
            u_delay = max(1e-15, min(1.0 - 1e-15, random_u))
            delay = int(math.ceil(math.log1p(-u_delay) / math.log1p(-1.0 / mean_delay)))
        arrival_arr[t] = t if queried == 0 else t + delay

    # Build event-time arrival buckets without an O(n^2) scan.
    max_arrival = 0
    for t in range(n_events):
        if arrival_arr[t] > max_arrival:
            max_arrival = int(arrival_arr[t])
    head = np.full(max_arrival + 1, -1, dtype=np.int64)
    next_link = np.full(n_events, -1, dtype=np.int64)
    for t in range(n_events):
        ready = int(arrival_arr[t])
        next_link[t] = head[ready]
        head[ready] = t
    available = np.zeros(n_events, dtype=np.uint8)

    # Predictable ridge state for the two incremental gains.
    beta_h = np.zeros(5, dtype=np.float64)
    beta_a = np.zeros(5, dtype=np.float64)
    precision_h = np.eye(5, dtype=np.float64) / 5.0
    precision_a = np.eye(5, dtype=np.float64) / 5.0
    z_bound = math.log((1.0 - probability_eps) / probability_eps)
    global_dr_bound = z_bound * (2.0 / query_floor - 1.0)
    denominator = global_dr_bound - c_min
    if denominator <= 0.0:
        denominator = 1e-12

    n_restarts = (n_events + restart_every - 1) // restart_every
    n_fractions = len(fractions)
    log_active_h = np.full(n_fractions, -math.inf, dtype=np.float64)
    log_active_a = np.full(n_fractions, -math.inf, dtype=np.float64)
    log_n_restarts = math.log(float(n_restarts))
    log_n_fractions = math.log(float(n_fractions))
    alarm_boundary = math.log(2.0 / alpha)
    alarm_event = -1
    alarm_arrival = -1
    next_prefix = 0
    sum_dr_h = 0.0
    sum_dr_a = 0.0
    sum_pre_h = 0.0
    sum_post_h = 0.0
    sum_pre_a = 0.0
    sum_post_a = 0.0
    count_pre = 0
    count_post = 0
    bound_violation = 0

    # Baseline state.  Both comparators see the same completed-prefix DR
    # sequence as AVIC; neither receives future outcomes.
    cusum_h = 0.0
    cusum_a = 0.0
    max_cusum_h = 0.0
    max_cusum_a = 0.0
    cusum_alarm_event = -1
    cusum_alarm_arrival = -1
    naive_alarm_event = -1
    naive_alarm_arrival = -1
    rolling_h = np.empty(max(1, rolling_window), dtype=np.float64)
    rolling_a = np.empty(max(1, rolling_window), dtype=np.float64)
    rolling_sum_h = 0.0
    rolling_sum_a = 0.0
    rolling_count = 0
    min_rolling_z_h = math.inf
    min_rolling_z_a = math.inf

    # The clock loop stores the current event's nuisance prediction before
    # releasing arrivals at that clock, matching predict-before-update order.
    for clock in range(max_arrival + 1):
        if clock < n_events:
            phi = np.empty(5, dtype=np.float64)
            p = p_a_arr[clock]
            phi[0] = 1.0
            phi[1] = x_arr[clock]
            phi[2] = float(a_arr[clock])
            phi[3] = p
            phi[4] = 1.0 - abs(2.0 * p - 1.0)
            m_h_arr[clock] = _ridge_predict(beta_h, phi, z_bound)
            m_a_arr[clock] = _ridge_predict(beta_a, phi, z_bound)

        idx = head[clock]
        while idx >= 0:
            available[idx] = 1
            idx = next_link[idx]

        while next_prefix < n_events and available[next_prefix] != 0:
            idx = next_prefix
            q = queried_arr[idx]
            pi = propensity_arr[idx]
            m_h = m_h_arr[idx]
            m_a = m_a_arr[idx]
            if q == 1:
                z_h = z_h_arr[idx]
                z_a = z_a_arr[idx]
                dr_h = m_h + (z_h - m_h) / pi
                dr_a = m_a + (z_a - m_a) / pi
            else:
                z_h = 0.0
                z_a = 0.0
                dr_h = m_h
                dr_a = m_a
            if abs(dr_h) > global_dr_bound + 1e-10 or abs(dr_a) > global_dr_bound + 1e-10:
                bound_violation = 1
            sum_dr_h += dr_h
            sum_dr_a += dr_a
            if idx < change_point:
                sum_pre_h += dr_h
                sum_pre_a += dr_a
                count_pre += 1
            else:
                sum_post_h += dr_h
                sum_post_a += dr_a
                count_post += 1

            # Update the exact finite-horizon restart mixture in log space.
            new_start = 1 if (next_prefix % restart_every == 0) else 0
            active_count = next_prefix // restart_every + 1
            inactive_count = n_restarts - active_count
            log_inactive = -math.inf if inactive_count == 0 else math.log(float(inactive_count))
            log_mix_h = -math.inf
            log_mix_a = -math.inf
            for f in range(n_fractions):
                if new_start == 1:
                    log_active_h[f] = _logaddexp_scalar(log_active_h[f], 0.0)
                    log_active_a[f] = _logaddexp_scalar(log_active_a[f], 0.0)
                lambda_f = fractions[f] / denominator
                factor_h = 1.0 + lambda_f * (c_min - dr_h)
                factor_a = 1.0 + lambda_f * (c_min - dr_a)
                if factor_h <= 0.0 or factor_a <= 0.0:
                    bound_violation = 1
                    factor_h = max(factor_h, 1e-15)
                    factor_a = max(factor_a, 1e-15)
                log_active_h[f] += math.log(factor_h)
                log_active_a[f] += math.log(factor_a)
                log_total_h = _logaddexp_scalar(log_active_h[f], log_inactive)
                log_total_a = _logaddexp_scalar(log_active_a[f], log_inactive)
                log_mix_h = _logaddexp_scalar(log_mix_h, log_total_h - log_n_restarts - log_n_fractions)
                log_mix_a = _logaddexp_scalar(log_mix_a, log_total_a - log_n_restarts - log_n_fractions)

            if alarm_event < 0 and (log_mix_h >= alarm_boundary or log_mix_a >= alarm_boundary):
                alarm_event = idx
                alarm_arrival = clock

            # Comparator 1: downward two-sided-component CUSUM.  The
            # threshold is calibrated once on an independent null batch and
            # then held fixed for every reported cell.
            cusum_h = max(0.0, cusum_h + reference_h - dr_h - cusum_slack)
            cusum_a = max(0.0, cusum_a + reference_a - dr_a - cusum_slack)
            max_cusum_h = max(max_cusum_h, cusum_h)
            max_cusum_a = max(max_cusum_a, cusum_a)
            if cusum_alarm_event < 0 and (cusum_h >= cusum_threshold or cusum_a >= cusum_threshold):
                cusum_alarm_event = idx
                cusum_alarm_arrival = clock

            # Comparator 2: repeated rolling z-test.  This deliberately
            # reuses a pointwise normal cutoff at every prefix and therefore
            # does not inherit AVIC's anytime-valid guarantee.
            roll_pos = next_prefix % max(1, rolling_window)
            if rolling_count >= rolling_window:
                rolling_sum_h -= rolling_h[roll_pos]
                rolling_sum_a -= rolling_a[roll_pos]
            else:
                rolling_count += 1
            rolling_h[roll_pos] = dr_h
            rolling_a[roll_pos] = dr_a
            rolling_sum_h += dr_h
            rolling_sum_a += dr_a
            if rolling_count >= rolling_window:
                denom_h = max(1e-12, reference_sd_h / math.sqrt(float(rolling_window)))
                denom_a = max(1e-12, reference_sd_a / math.sqrt(float(rolling_window)))
                rolling_z_h = (rolling_sum_h / rolling_window - reference_h) / denom_h
                rolling_z_a = (rolling_sum_a / rolling_window - reference_a) / denom_a
                min_rolling_z_h = min(min_rolling_z_h, rolling_z_h)
                min_rolling_z_a = min(min_rolling_z_a, rolling_z_a)
                if naive_alarm_event < 0 and (rolling_z_h <= naive_z_threshold or rolling_z_a <= naive_z_threshold):
                    naive_alarm_event = idx
                    naive_alarm_arrival = clock

            # The nuisance state is updated only after the current pseudo-
            # outcome has been formed.
            if q == 1:
                phi_update = np.empty(5, dtype=np.float64)
                p_update = p_a_arr[idx]
                phi_update[0] = 1.0
                phi_update[1] = x_arr[idx]
                phi_update[2] = float(a_arr[idx])
                phi_update[3] = p_update
                phi_update[4] = 1.0 - abs(2.0 * p_update - 1.0)
                _ridge_update(beta_h, precision_h, phi_update, z_h)
                _ridge_update(beta_a, precision_a, phi_update, z_a)

            available[idx] = 0
            next_prefix += 1

    if alarm_event < 0:
        event_delay = np.nan
        wall_delay = np.nan
        false_alarm = 0.0
        detected = 0.0
    else:
        is_post_change = alarm_event >= change_point
        detected = 1.0 if scenario_code != 0 and is_post_change else 0.0
        false_alarm = 1.0 if (scenario_code == 0 or not is_post_change) else 0.0
        event_delay = float(alarm_event - change_point) if detected else np.nan
        wall_delay = float(alarm_arrival - change_point) if detected else np.nan

    if cusum_alarm_event < 0:
        cusum_event_delay = np.nan
        cusum_wall_delay = np.nan
        cusum_false_alarm = 0.0
        cusum_detected = 0.0
    else:
        cusum_post_change = cusum_alarm_event >= change_point
        cusum_detected = 1.0 if scenario_code != 0 and cusum_post_change else 0.0
        cusum_false_alarm = 1.0 if (scenario_code == 0 or not cusum_post_change) else 0.0
        cusum_event_delay = float(cusum_alarm_event - change_point) if cusum_detected else np.nan
        cusum_wall_delay = float(cusum_alarm_arrival - change_point) if cusum_detected else np.nan

    if naive_alarm_event < 0:
        naive_event_delay = np.nan
        naive_wall_delay = np.nan
        naive_false_alarm = 0.0
        naive_detected = 0.0
    else:
        naive_post_change = naive_alarm_event >= change_point
        naive_detected = 1.0 if scenario_code != 0 and naive_post_change else 0.0
        naive_false_alarm = 1.0 if (scenario_code == 0 or not naive_post_change) else 0.0
        naive_event_delay = float(naive_alarm_event - change_point) if naive_detected else np.nan
        naive_wall_delay = float(naive_alarm_arrival - change_point) if naive_detected else np.nan

    return np.asarray(
        [
            float(alarm_event) if alarm_event >= 0 else np.nan,
            float(alarm_arrival) if alarm_arrival >= 0 else np.nan,
            false_alarm,
            detected,
            event_delay,
            wall_delay,
            float(query_count) / float(n_events),
            float(query_count),
            max_weight,
            sum_dr_h / float(n_events),
            sum_dr_a / float(n_events),
            sum_pre_h / max(1.0, float(count_pre)),
            sum_post_h / max(1.0, float(count_post)),
            sum_pre_a / max(1.0, float(count_pre)),
            sum_post_a / max(1.0, float(count_post)),
            float(bound_violation),
            float(cusum_alarm_event) if cusum_alarm_event >= 0 else np.nan,
            float(cusum_alarm_arrival) if cusum_alarm_arrival >= 0 else np.nan,
            cusum_false_alarm,
            cusum_detected,
            cusum_event_delay,
            cusum_wall_delay,
            float(naive_alarm_event) if naive_alarm_event >= 0 else np.nan,
            float(naive_alarm_arrival) if naive_alarm_arrival >= 0 else np.nan,
            naive_false_alarm,
            naive_detected,
            naive_event_delay,
            naive_wall_delay,
            max_cusum_h,
            max_cusum_a,
            min_rolling_z_h if math.isfinite(min_rolling_z_h) else np.nan,
            min_rolling_z_a if math.isfinite(min_rolling_z_a) else np.nan,
        ],
        dtype=np.float64,
    )


@njit(parallel=True, cache=False)
def _run_chunk(
    seeds,
    scenario_code,
    n_events,
    change_point,
    transition,
    drift_magnitude,
    query_floor,
    query_ceiling,
    mean_delay,
    probability_eps,
    alpha,
    c_min,
    reference_h,
    reference_a,
    reference_sd_h,
    reference_sd_a,
    cusum_slack,
    cusum_threshold,
    rolling_window,
    naive_z_threshold,
    restart_every,
    fractions,
):
    out = np.empty((len(seeds), 32), dtype=np.float64)
    for i in prange(len(seeds)):
        out[i, :] = _simulate_one(
            seeds[i],
            scenario_code,
            n_events,
            change_point,
            transition,
            drift_magnitude,
            query_floor,
            query_ceiling,
            mean_delay,
            probability_eps,
            alpha,
            c_min,
            reference_h,
            reference_a,
            reference_sd_h,
            reference_sd_a,
            cusum_slack,
            cusum_threshold,
            rolling_window,
            naive_z_threshold,
            restart_every,
            fractions,
        )
    return out


METRIC_COLUMNS = [
    "event_alarm",
    "arrival_alarm",
    "false_alarm",
    "detected_after_change",
    "event_delay",
    "wall_clock_delay",
    "query_rate",
    "queries",
    "max_weight",
    "mean_dr_h",
    "mean_dr_a",
    "mean_dr_h_pre",
    "mean_dr_h_post",
    "mean_dr_a_pre",
    "mean_dr_a_post",
    "bound_violation",
    "cusum_event_alarm",
    "cusum_arrival_alarm",
    "cusum_false_alarm",
    "cusum_detected_after_change",
    "cusum_event_delay",
    "cusum_wall_clock_delay",
    "naive_event_alarm",
    "naive_arrival_alarm",
    "naive_false_alarm",
    "naive_detected_after_change",
    "naive_event_delay",
    "naive_wall_clock_delay",
    "max_cusum_h",
    "max_cusum_a",
    "min_rolling_z_h",
    "min_rolling_z_a",
]


def run_kernel(
    seeds,
    scenario_code,
    *,
    n_events,
    change_point,
    transition,
    drift_magnitude,
    query_floor,
    query_ceiling,
    mean_delay,
    probability_eps,
    alpha,
    c_min,
    reference_h,
    reference_a,
    reference_sd_h,
    reference_sd_a,
    cusum_slack,
    cusum_threshold,
    rolling_window,
    naive_z_threshold,
    restart_every,
    fractions,
):
    """Python-level wrapper that keeps the Numba argument order readable."""
    return _run_chunk(
        seeds,
        scenario_code,
        n_events,
        change_point,
        transition,
        drift_magnitude,
        query_floor,
        query_ceiling,
        mean_delay,
        probability_eps,
        alpha,
        c_min,
        reference_h,
        reference_a,
        reference_sd_h,
        reference_sd_a,
        cusum_slack,
        cusum_threshold,
        rolling_window,
        naive_z_threshold,
        restart_every,
        fractions,
    )


def warm_up_numba(
    c_min: float,
    reference_h: float,
    reference_a: float,
    reference_sd_h: float,
    reference_sd_a: float,
    cusum_threshold: float,
    naive_z_threshold: float,
    rolling_window: int = ROLLING_WINDOW,
) -> None:
    """Compile the kernel on a tiny stream before starting the long run."""
    seeds = np.asarray([np.uint64(BASE_SEED)], dtype=np.uint64)
    run_kernel(
        seeds,
        SCENARIO_CODES[PRIMARY_SCENARIO],
        n_events=64,
        change_point=32,
        transition=TRANSITION,
        drift_magnitude=DRIFT_MAGNITUDE,
        query_floor=QUERY_FLOOR,
        query_ceiling=QUERY_CEILING,
        mean_delay=MEAN_DELAY,
        probability_eps=PROB_EPS,
        alpha=ALPHA,
        c_min=c_min,
        reference_h=reference_h,
        reference_a=reference_a,
        reference_sd_h=reference_sd_h,
        reference_sd_a=reference_sd_a,
        cusum_slack=CUSUM_SLACK,
        cusum_threshold=cusum_threshold,
        rolling_window=rolling_window,
        naive_z_threshold=naive_z_threshold,
        restart_every=RESTART_EVERY,
        fractions=BETTING_FRACTIONS,
    )


# %% [markdown]
# ## Chunked execution, checkpointing, and summaries

# %%
def stable_namespace(label: str) -> int:
    """Stable integer namespace; unlike Python hash(), it survives restarts."""
    return int(zlib.crc32(label.encode("utf-8")) & 0x7FFFFFFF)


def seed_for(scenario_code: int, replicate: int, namespace: int = 0) -> np.uint64:
    # A fixed namespace avoids collisions while preserving paired replicate
    # indices across cells and across resumed chunks.
    value = (
        int(BASE_SEED)
        + 100_000
        + int(replicate)
        + int(scenario_code) * 10_000_000_000
        + int(namespace) * 1_000_000_000
    ) & ((1 << 63) - 1)
    if value == 0:
        value = 88172645463393265
    return np.uint64(value)


def scenario_path(scenario: str) -> Path:
    return RESULT_DIR / f"replicate_metrics_{scenario}_{N_REPS // 1000}k.csv"


def checkpoint_path(scenario: str) -> Path:
    return RESULT_DIR / f"checkpoint_{scenario}_{N_REPS // 1000}k.json"


def completed_rows(path: Path) -> int:
    if not path.exists() or path.stat().st_size == 0:
        return 0
    # Counting lines avoids loading a potentially large 200k-row file just to
    # resume.  The first line is the header.
    with path.open("rb") as handle:
        return max(0, sum(1 for _ in handle) - 1)


def run_scenario(
    scenario: str,
    n_reps: int = N_REPS,
    chunk_size: int = CHUNK_SIZE,
    *,
    n_events: int = N_EVENTS,
    change_point: int = CHANGE_POINT,
    transition: int = TRANSITION,
    drift_magnitude: float = DRIFT_MAGNITUDE,
    query_floor: float = QUERY_FLOOR,
    query_ceiling: float = QUERY_CEILING,
    mean_delay: float = MEAN_DELAY,
    c_min: float,
    reference_h: float,
    reference_a: float,
    reference_sd_h: float,
    reference_sd_a: float,
    cusum_threshold: float,
    naive_z_threshold: float,
    rolling_window: int = ROLLING_WINDOW,
    run_id: str | None = None,
    experiment_kind: str = "primary",
    namespace: int = 0,
    run_tag: str | None = None,
) -> Path:
    """Run one scenario and append only scalar metrics to a checkpointed CSV."""
    if scenario not in SCENARIO_CODES:
        raise ValueError(f"Unknown scenario: {scenario}")
    if not (0.0 < query_floor <= query_ceiling <= 1.0):
        raise ValueError("Require 0 < query_floor <= query_ceiling <= 1.")
    if n_reps <= 0 or chunk_size <= 0 or n_events <= 0:
        raise ValueError("n_reps, chunk_size, and n_events must be positive.")
    if transition <= 0 or rolling_window <= 0:
        raise ValueError("transition and rolling window must be positive.")

    label = run_id or scenario
    suffix = run_tag or f"{n_reps // 1000}k"
    out_path = RESULT_DIR / f"replicate_metrics_{label}_{suffix}.csv"
    ckpt_path = RESULT_DIR / f"checkpoint_{label}_{suffix}.json"
    done = completed_rows(out_path) if RESUME else 0
    if done > n_reps:
        raise RuntimeError(f"{out_path} already has {done} rows, more than requested {n_reps}.")
    if done and ckpt_path.exists():
        previous = json.loads(ckpt_path.read_text(encoding="utf-8"))
        expected = {
            "run_id": label,
            "scenario": scenario,
            "experiment_kind": experiment_kind,
            "n_events": int(n_events),
            "change_point": int(change_point),
            "transition": int(transition),
            "drift_magnitude": float(drift_magnitude),
            "query_floor": float(query_floor),
            "query_ceiling": float(query_ceiling),
            "mean_delay": float(mean_delay),
            "base_seed": int(BASE_SEED),
            "rolling_window": int(rolling_window),
        }
        mismatches = [
            key for key, value in expected.items()
            if key in previous and previous[key] != value
        ]
        if mismatches:
            raise RuntimeError(
                f"Existing checkpoint {ckpt_path} was created with different "
                f"settings ({mismatches}). Use a new run_tag."
            )
    if not RESUME and out_path.exists():
        raise FileExistsError(
            f"{out_path} exists. Set RESUME=True to continue or choose a new run_tag."
        )

    code = SCENARIO_CODES[scenario]
    start_time = time.time()
    starts = range(done, n_reps, chunk_size)
    for start in tqdm(starts, total=max(0, math.ceil((n_reps - done) / chunk_size)), desc=f"{scenario}"):
        stop = min(n_reps, start + chunk_size)
        seeds = np.asarray(
            [seed_for(code, rep, namespace) for rep in range(start, stop)],
            dtype=np.uint64,
        )
        raw = run_kernel(
            seeds,
            code,
            n_events=n_events,
            change_point=change_point,
            transition=transition,
            drift_magnitude=drift_magnitude,
            query_floor=query_floor,
            query_ceiling=query_ceiling,
            mean_delay=mean_delay,
            probability_eps=PROB_EPS,
            alpha=ALPHA,
            c_min=c_min,
            reference_h=reference_h,
            reference_a=reference_a,
            reference_sd_h=reference_sd_h,
            reference_sd_a=reference_sd_a,
            cusum_slack=CUSUM_SLACK,
            cusum_threshold=cusum_threshold,
            rolling_window=rolling_window,
            naive_z_threshold=naive_z_threshold,
            restart_every=RESTART_EVERY,
            fractions=BETTING_FRACTIONS,
        )
        if np.any(raw[:, METRIC_COLUMNS.index("bound_violation")] != 0.0):
            raise AssertionError("A predictable score bound was violated; chunk not written.")
        frame = pd.DataFrame(raw, columns=METRIC_COLUMNS)
        frame.insert(0, "replicate", np.arange(start, stop, dtype=np.int64))
        frame.insert(1, "run_id", label)
        frame.insert(2, "scenario", scenario)
        frame.insert(3, "experiment_kind", experiment_kind)
        frame.insert(4, "drift_magnitude_config", float(drift_magnitude))
        frame.insert(5, "transition_config", int(transition))
        frame.insert(6, "query_floor_config", float(query_floor))
        frame.insert(7, "mean_delay_config", float(mean_delay))
        frame.to_csv(out_path, mode="a", header=not out_path.exists(), index=False)
        checkpoint = {
            "run_id": label,
            "scenario": scenario,
            "experiment_kind": experiment_kind,
            "completed_reps": int(stop),
            "requested_reps": int(n_reps),
            "n_events": int(n_events),
            "change_point": int(change_point),
            "transition": int(transition),
            "drift_magnitude": float(drift_magnitude),
            "query_floor": float(query_floor),
            "query_ceiling": float(query_ceiling),
            "mean_delay": float(mean_delay),
            "base_seed": int(BASE_SEED),
            "reference_gain": float(REFERENCE_GAIN),
            "c_min": float(c_min),
            "reference_h": float(reference_h),
            "reference_a": float(reference_a),
            "reference_sd_h": float(reference_sd_h),
            "reference_sd_a": float(reference_sd_a),
            "cusum_threshold": float(cusum_threshold),
            "naive_z_threshold": float(naive_z_threshold),
            "rolling_window": int(rolling_window),
            "elapsed_seconds": float(time.time() - start_time),
        }
        ckpt_path.write_text(json.dumps(checkpoint, indent=2), encoding="utf-8")
    return out_path


def wilson_interval(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = float(k) / float(n)
    denominator = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denominator
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def summarize_file(path: Path) -> pd.DataFrame:
    # Keep the literal scenario label ``null``; pandas otherwise interprets it
    # as a missing value while reading the CSV.
    frame = pd.read_csv(path, keep_default_na=False, na_values=[""])
    n = len(frame)
    row = {
        "run_id": str(frame.run_id.iloc[0]) if "run_id" in frame else path.stem,
        "scenario": str(frame.scenario.iloc[0]),
        "experiment_kind": str(frame.experiment_kind.iloc[0]) if "experiment_kind" in frame else "primary",
        "replications": n,
        "drift_magnitude": float(frame.drift_magnitude_config.iloc[0]) if "drift_magnitude_config" in frame else np.nan,
        "transition": float(frame.transition_config.iloc[0]) if "transition_config" in frame else np.nan,
        "query_floor": float(frame.query_floor_config.iloc[0]) if "query_floor_config" in frame else np.nan,
        "mean_delay": float(frame.mean_delay_config.iloc[0]) if "mean_delay_config" in frame else np.nan,
        "mean_query_rate": float(frame.query_rate.mean()),
        "mean_queries": float(frame.queries.mean()),
        "mean_max_weight": float(frame.max_weight.mean()),
        "mean_dr_h": float(frame.mean_dr_h.mean()),
        "mean_dr_a": float(frame.mean_dr_a.mean()),
        "bound_violations": int(frame.bound_violation.sum()),
    }

    detector_specs = {
        "avic": ("false_alarm", "detected_after_change", "event_delay", "wall_clock_delay"),
        "cusum": ("cusum_false_alarm", "cusum_detected_after_change", "cusum_event_delay", "cusum_wall_clock_delay"),
        "naive": ("naive_false_alarm", "naive_detected_after_change", "naive_event_delay", "naive_wall_clock_delay"),
    }
    for name, (fa_col, det_col, event_col, wall_col) in detector_specs.items():
        fa_lo, fa_hi = wilson_interval(frame[fa_col].sum(), n)
        det_lo, det_hi = wilson_interval(frame[det_col].sum(), n)
        event_delays = frame[event_col].dropna()
        wall_delays = frame[wall_col].dropna()
        row.update({
            f"{name}_false_alarm_rate": float(frame[fa_col].mean()),
            f"{name}_false_alarm_ci95_low": fa_lo,
            f"{name}_false_alarm_ci95_high": fa_hi,
            f"{name}_detection_rate": float(frame[det_col].mean()),
            f"{name}_detection_ci95_low": det_lo,
            f"{name}_detection_ci95_high": det_hi,
            f"{name}_median_event_delay": float(event_delays.median()) if len(event_delays) else np.nan,
            f"{name}_median_wall_clock_delay": float(wall_delays.median()) if len(wall_delays) else np.nan,
        })

    # Backward-compatible aliases for the AVIC columns used by the original
    # summary plot and earlier result readers.
    row.update({
        "false_alarm_rate": row["avic_false_alarm_rate"],
        "false_alarm_ci95_low": row["avic_false_alarm_ci95_low"],
        "false_alarm_ci95_high": row["avic_false_alarm_ci95_high"],
        "detection_rate": row["avic_detection_rate"],
        "detection_ci95_low": row["avic_detection_ci95_low"],
        "detection_ci95_high": row["avic_detection_ci95_high"],
        "median_event_delay": row["avic_median_event_delay"],
        "median_wall_clock_delay": row["avic_median_wall_clock_delay"],
    })
    return pd.DataFrame([row])


def save_summary(summary: pd.DataFrame, manifest: dict) -> None:
    # Keep the historical filenames and add design-oriented aliases.
    summary.to_csv(RESULT_DIR / "monte_carlo_200k_summary.csv", index=False)
    summary.to_csv(RESULT_DIR / "monte_carlo_design_summary.csv", index=False)
    (RESULT_DIR / "monte_carlo_200k_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    (RESULT_DIR / "monte_carlo_design_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    try:
        import matplotlib.pyplot as plt

        plot_df = summary.head(30).copy()
        labels = plot_df.run_id.astype(str).to_numpy()
        x = np.arange(len(plot_df))
        fig, axes = plt.subplots(1, 2, figsize=(max(12, 0.42 * len(plot_df)), 4.8))
        axes[0].bar(x - 0.24, plot_df.avic_detection_rate, width=0.24, label="AVIC")
        axes[0].bar(x, plot_df.cusum_detection_rate, width=0.24, label="CUSUM")
        axes[0].bar(x + 0.24, plot_df.naive_detection_rate, width=0.24, label="Rolling z")
        axes[0].set_ylim(0, 1.02)
        axes[0].set_ylabel("Detection rate")
        axes[0].set_xticks(x, labels, rotation=70, ha="right", fontsize=8)
        axes[0].legend(fontsize=8)
        axes[1].bar(x - 0.24, plot_df.avic_false_alarm_rate, width=0.24, label="AVIC")
        axes[1].bar(x, plot_df.cusum_false_alarm_rate, width=0.24, label="CUSUM")
        axes[1].bar(x + 0.24, plot_df.naive_false_alarm_rate, width=0.24, label="Rolling z")
        axes[1].axhline(ALPHA, color="tab:red", linestyle=":", label="nominal alpha")
        axes[1].set_ylim(0, 1.02)
        axes[1].set_ylabel("False-alarm rate")
        axes[1].set_xticks(x, labels, rotation=70, ha="right", fontsize=8)
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "monte_carlo_design_summary.png", dpi=180, bbox_inches="tight")
        fig.savefig(FIG_DIR / "monte_carlo_200k_summary.png", dpi=180, bbox_inches="tight")
        plt.show()

        qd = summary[summary.experiment_kind == "query_delay"].copy()
        if not qd.empty:
            pivot = qd.pivot_table(index="query_floor", columns="mean_delay", values="avic_detection_rate")
            fig2, ax2 = plt.subplots(figsize=(7, 4.8))
            image = ax2.imshow(pivot.to_numpy(), aspect="auto", cmap="viridis", vmin=0, vmax=1)
            ax2.set_xticks(range(len(pivot.columns)), [str(v) for v in pivot.columns])
            ax2.set_yticks(range(len(pivot.index)), [str(v) for v in pivot.index])
            ax2.set_xlabel("Mean outcome delay")
            ax2.set_ylabel("Query floor")
            ax2.set_title("AVIC detection rate: query--delay sensitivity")
            fig2.colorbar(image, ax=ax2, label="Detection rate")
            fig2.tight_layout()
            fig2.savefig(FIG_DIR / "avic_query_delay_heatmap.png", dpi=180, bbox_inches="tight")
            plt.show()

        dt = summary[summary.experiment_kind == "drift_transition"].copy()
        if not dt.empty:
            pivot = dt.pivot_table(index="drift_magnitude", columns="transition", values="avic_detection_rate")
            fig3, ax3 = plt.subplots(figsize=(7, 4.8))
            image = ax3.imshow(pivot.to_numpy(), aspect="auto", cmap="magma", vmin=0, vmax=1)
            ax3.set_xticks(range(len(pivot.columns)), [str(v) for v in pivot.columns])
            ax3.set_yticks(range(len(pivot.index)), [str(v) for v in pivot.index])
            ax3.set_xlabel("Transition length")
            ax3.set_ylabel("Drift magnitude")
            ax3.set_title("AVIC detection rate: drift--transition sensitivity")
            fig3.colorbar(image, ax=ax3, label="Detection rate")
            fig3.tight_layout()
            fig3.savefig(FIG_DIR / "avic_drift_transition_heatmap.png", dpi=180, bbox_inches="tight")
            plt.show()
    except Exception as exc:  # plotting is not needed for the CSV result
        print("Plot skipped:", repr(exc))


def calibrate_baseline_threshold(
    c_min: float,
    reference_h: float,
    reference_a: float,
    reference_sd_h: float,
    reference_sd_a: float,
    naive_z_threshold: float,
) -> tuple[float, dict]:
    """Calibrate the CUSUM threshold on an independent null batch."""
    seeds = np.asarray(
        [seed_for(SCENARIO_CODES["null"], i, stable_namespace("baseline_calibration"))
         for i in range(BASELINE_CALIBRATION_REPS)],
        dtype=np.uint64,
    )
    raw = run_kernel(
        seeds,
        SCENARIO_CODES["null"],
        n_events=N_EVENTS,
        change_point=CHANGE_POINT,
        transition=TRANSITION,
        drift_magnitude=0.0,
        query_floor=QUERY_FLOOR,
        query_ceiling=QUERY_CEILING,
        mean_delay=MEAN_DELAY,
        probability_eps=PROB_EPS,
        alpha=ALPHA,
        c_min=c_min,
        reference_h=reference_h,
        reference_a=reference_a,
        reference_sd_h=reference_sd_h,
        reference_sd_a=reference_sd_a,
        cusum_slack=CUSUM_SLACK,
        cusum_threshold=1e12,
        rolling_window=ROLLING_WINDOW,
        naive_z_threshold=-1e12,
        restart_every=RESTART_EVERY,
        fractions=BETTING_FRACTIONS,
    )
    max_cusum = np.maximum(
        raw[:, METRIC_COLUMNS.index("max_cusum_h")],
        raw[:, METRIC_COLUMNS.index("max_cusum_a")],
    )
    threshold = float(np.quantile(max_cusum, 1.0 - ALPHA))
    threshold = max(threshold, 1e-8)
    calibration = {
        "calibration_reps": int(BASELINE_CALIBRATION_REPS),
        "calibration_query_floor": float(QUERY_FLOOR),
        "calibration_mean_delay": float(MEAN_DELAY),
        "cusum_slack": float(CUSUM_SLACK),
        "cusum_threshold_quantile": float(1.0 - ALPHA),
        "cusum_threshold": threshold,
        "null_max_cusum_mean": float(np.mean(max_cusum)),
        "null_max_cusum_q95": float(np.quantile(max_cusum, 0.95)),
        "null_max_cusum_q99": float(np.quantile(max_cusum, 0.99)),
        "naive_z_threshold": float(naive_z_threshold),
    }
    pd.DataFrame({"max_cusum": max_cusum}).to_csv(
        RESULT_DIR / "baseline_null_calibration.csv", index=False
    )
    (RESULT_DIR / "baseline_calibration.json").write_text(
        json.dumps(calibration, indent=2), encoding="utf-8"
    )
    return threshold, calibration


def _number_tag(value: float) -> str:
    return f"{value:g}".replace("-", "m").replace(".", "p")


def build_experiment_specs() -> list[dict]:
    """Build primary, drift/transition, query/delay, and optional scenario cells."""
    specs = []
    if RUN_PRIMARY_NULL:
        specs.append({
            "run_id": "primary_null",
            "scenario": "null",
            "experiment_kind": "primary",
            "n_reps": N_REPS,
            "drift_magnitude": 0.0,
            "transition": TRANSITION,
            "query_floor": QUERY_FLOOR,
            "mean_delay": MEAN_DELAY,
        })
    if RUN_PRIMARY_COMPLEMENTARITY:
        specs.append({
            "run_id": "primary_complementarity",
            "scenario": "complementarity",
            "experiment_kind": "primary",
            "n_reps": N_REPS,
            "drift_magnitude": DRIFT_MAGNITUDE,
            "transition": TRANSITION,
            "query_floor": QUERY_FLOOR,
            "mean_delay": MEAN_DELAY,
        })

    if RUN_EXTENDED_DESIGN:
        reps = N_REPS if FULL_SENSITIVITY else SENSITIVITY_REPS
        for magnitude in DRIFT_MAGNITUDE_GRID:
            for transition in TRANSITION_GRID:
                specs.append({
                    "run_id": f"drift_d{_number_tag(magnitude)}_t{transition}",
                    "scenario": "complementarity",
                    "experiment_kind": "drift_transition",
                    "n_reps": reps,
                    "drift_magnitude": float(magnitude),
                    "transition": int(transition),
                    "query_floor": QUERY_FLOOR,
                    "mean_delay": MEAN_DELAY,
                })
        for query_floor in QUERY_FLOOR_GRID:
            for mean_delay in MEAN_DELAY_GRID:
                specs.append({
                    "run_id": f"query_q{_number_tag(query_floor)}_delay{_number_tag(mean_delay)}",
                    "scenario": "complementarity",
                    "experiment_kind": "query_delay",
                    "n_reps": reps,
                    "drift_magnitude": DRIFT_MAGNITUDE,
                    "transition": TRANSITION,
                    "query_floor": float(query_floor),
                    "mean_delay": float(mean_delay),
                })

    if RUN_ALL_SCENARIOS:
        for scenario in ALL_SCENARIOS:
            if scenario in {"null", "complementarity"}:
                continue
            specs.append({
                "run_id": f"primary_{scenario}",
                "scenario": scenario,
                "experiment_kind": "alternative_scenario",
                "n_reps": N_REPS,
                "drift_magnitude": DRIFT_MAGNITUDE,
                "transition": TRANSITION,
                "query_floor": QUERY_FLOOR,
                "mean_delay": MEAN_DELAY,
            })
    return specs


def run_design_checks(
    c_min: float,
    reference_h: float,
    reference_a: float,
    reference_sd_h: float,
    reference_sd_a: float,
    cusum_threshold: float,
    naive_z_threshold: float,
) -> None:
    """Small deterministic checks before committing to the long run."""
    seeds = np.asarray([np.uint64(BASE_SEED + i) for i in range(8)], dtype=np.uint64)
    out = run_kernel(
        seeds,
        SCENARIO_CODES["null"],
        n_events=120,
        change_point=80,
        transition=TRANSITION,
        drift_magnitude=0.0,
        query_floor=1.0,
        query_ceiling=1.0,
        mean_delay=0.0,
        probability_eps=PROB_EPS,
        alpha=ALPHA,
        c_min=c_min,
        reference_h=reference_h,
        reference_a=reference_a,
        reference_sd_h=reference_sd_h,
        reference_sd_a=reference_sd_a,
        cusum_slack=CUSUM_SLACK,
        cusum_threshold=cusum_threshold,
        rolling_window=ROLLING_WINDOW,
        naive_z_threshold=naive_z_threshold,
        restart_every=RESTART_EVERY,
        fractions=BETTING_FRACTIONS,
    )
    finite_names = [
        "query_rate", "queries", "max_weight", "mean_dr_h", "mean_dr_a",
        "mean_dr_h_pre", "mean_dr_h_post", "mean_dr_a_pre", "mean_dr_a_post",
        "max_cusum_h", "max_cusum_a", "min_rolling_z_h", "min_rolling_z_a",
    ]
    finite_idx = [METRIC_COLUMNS.index(name) for name in finite_names]
    assert np.all(np.isfinite(out[:, finite_idx]))
    assert np.allclose(out[:, 6], 1.0)
    assert np.allclose(out[:, 8], 1.0)
    assert np.all(out[:, 2] >= 0.0)
    assert np.all(out[:, METRIC_COLUMNS.index("bound_violation")] == 0.0)
    print("Design checks passed (full-feedback, baselines, zero-delay, bounded metrics).")


def main() -> None:
    global REFERENCE_GAIN, REFERENCE_H, REFERENCE_A, REFERENCE_SD_H, REFERENCE_SD_A
    global CUSUM_THRESHOLD, NAIVE_Z_THRESHOLD
    if N_EVENTS <= CHANGE_POINT:
        raise ValueError("N_EVENTS must exceed CHANGE_POINT for post-change detection metrics.")
    if QUERY_FLOOR <= 0.0 or QUERY_CEILING > 1.0:
        raise ValueError("Require 0 < QUERY_FLOOR <= QUERY_CEILING <= 1.")
    if ROLLING_WINDOW <= 0 or ROLLING_WINDOW > N_EVENTS:
        raise ValueError("ROLLING_WINDOW must be in [1, N_EVENTS].")
    for value in QUERY_FLOOR_GRID:
        if not (0.0 < value <= QUERY_CEILING <= 1.0):
            raise ValueError("Every query-floor grid value must be in (0, QUERY_CEILING].")
    if any(float(value) < 0.0 for value in MEAN_DELAY_GRID):
        raise ValueError("Mean outcome delays must be nonnegative.")
    if not NUMBA_AVAILABLE:
        raise RuntimeError("Run the Colab setup cell to install Numba.")

    if NUMBA_THREADS > 0:
        set_num_threads(NUMBA_THREADS)

    reference = reference_summary_numpy()
    REFERENCE_H = reference["gain_h"]
    REFERENCE_A = reference["gain_a"]
    REFERENCE_SD_H = reference["sd_h"]
    REFERENCE_SD_A = reference["sd_a"]
    REFERENCE_GAIN = reference["reference_gain"]
    c_min = REFERENCE_GAIN - SAFETY_MARGIN
    NAIVE_Z_THRESHOLD = statistics.NormalDist().inv_cdf(NAIVE_Z_ALPHA)
    warm_up_numba(
        c_min,
        REFERENCE_H,
        REFERENCE_A,
        REFERENCE_SD_H,
        REFERENCE_SD_A,
        1e12,
        NAIVE_Z_THRESHOLD,
    )
    CUSUM_THRESHOLD, calibration = calibrate_baseline_threshold(
        c_min,
        REFERENCE_H,
        REFERENCE_A,
        REFERENCE_SD_H,
        REFERENCE_SD_A,
        NAIVE_Z_THRESHOLD,
    )
    run_design_checks(
        c_min,
        REFERENCE_H,
        REFERENCE_A,
        REFERENCE_SD_H,
        REFERENCE_SD_A,
        CUSUM_THRESHOLD,
        NAIVE_Z_THRESHOLD,
    )

    specs = build_experiment_specs()
    if not specs:
        raise ValueError("No experiment cells were enabled.")

    print({
        "python": platform.python_version(),
        "numpy": np.__version__,
        "numba_threads": get_num_threads(),
        "primary_reps": N_REPS,
        "sensitivity_reps": N_REPS if FULL_SENSITIVITY else SENSITIVITY_REPS,
        "experiment_cells": len(specs),
        "n_events": N_EVENTS,
        "change_point": CHANGE_POINT,
        "primary_query_floor": QUERY_FLOOR,
        "primary_mean_delay": MEAN_DELAY,
        "reference_gain": REFERENCE_GAIN,
        "reference_h": REFERENCE_H,
        "reference_a": REFERENCE_A,
        "reference_sd_h": REFERENCE_SD_H,
        "reference_sd_a": REFERENCE_SD_A,
        "c_min": c_min,
        "cusum_threshold": CUSUM_THRESHOLD,
        "naive_z_threshold": NAIVE_Z_THRESHOLD,
        "root": str(ROOT),
    })

    paths = []
    for spec in specs:
        paths.append(run_scenario(
            spec["scenario"],
            n_reps=spec["n_reps"],
            chunk_size=CHUNK_SIZE,
            n_events=N_EVENTS,
            change_point=CHANGE_POINT,
            transition=spec["transition"],
            drift_magnitude=spec["drift_magnitude"],
            query_floor=spec["query_floor"],
            query_ceiling=QUERY_CEILING,
            mean_delay=spec["mean_delay"],
            c_min=c_min,
            reference_h=REFERENCE_H,
            reference_a=REFERENCE_A,
            reference_sd_h=REFERENCE_SD_H,
            reference_sd_a=REFERENCE_SD_A,
            cusum_threshold=CUSUM_THRESHOLD,
            naive_z_threshold=NAIVE_Z_THRESHOLD,
            run_id=spec["run_id"],
            experiment_kind=spec["experiment_kind"],
            namespace=stable_namespace(spec["run_id"]),
        ))
    summary = pd.concat([summarize_file(path) for path in paths], ignore_index=True)
    manifest = {
        "title": "AVIC extended Monte Carlo design",
        "base_seed": BASE_SEED,
        "primary_reps": N_REPS,
        "sensitivity_reps": N_REPS if FULL_SENSITIVITY else SENSITIVITY_REPS,
        "full_sensitivity": FULL_SENSITIVITY,
        "run_primary_null": RUN_PRIMARY_NULL,
        "run_primary_complementarity": RUN_PRIMARY_COMPLEMENTARITY,
        "run_extended_design": RUN_EXTENDED_DESIGN,
        "run_all_scenarios": RUN_ALL_SCENARIOS,
        "experiment_cells": specs,
        "n_events": N_EVENTS,
        "change_point": CHANGE_POINT,
        "alpha": ALPHA,
        "probability_clip": PROB_EPS,
        "query_ceiling": QUERY_CEILING,
        "drift_magnitude_grid": list(DRIFT_MAGNITUDE_GRID),
        "transition_grid": list(TRANSITION_GRID),
        "query_floor_grid": list(QUERY_FLOOR_GRID),
        "mean_delay_grid": list(MEAN_DELAY_GRID),
        "reference_gain": REFERENCE_GAIN,
        "reference_h": REFERENCE_H,
        "reference_a": REFERENCE_A,
        "reference_sd_h": REFERENCE_SD_H,
        "reference_sd_a": REFERENCE_SD_A,
        "operational_threshold": c_min,
        "cusum_calibration": calibration,
        "restart_every": RESTART_EVERY,
        "betting_fractions": BETTING_FRACTIONS.tolist(),
        "rolling_window": ROLLING_WINDOW,
        "naive_z_alpha": NAIVE_Z_ALPHA,
        "naive_z_threshold": NAIVE_Z_THRESHOLD,
        "chunk_size": CHUNK_SIZE,
        "numba_threads": get_num_threads(),
        "resume": RESUME,
        "result_files": [str(path) for path in paths],
    }
    save_summary(summary, manifest)
    display_columns = [
        "run_id", "scenario", "experiment_kind", "replications",
        "avic_false_alarm_rate", "avic_detection_rate", "avic_median_wall_clock_delay",
        "cusum_false_alarm_rate", "cusum_detection_rate", "cusum_median_wall_clock_delay",
        "naive_false_alarm_rate", "naive_detection_rate", "naive_median_wall_clock_delay",
    ]
    print("\nMonte Carlo summary:\n" + summary[display_columns].round(4).to_string(index=False))
    print(f"\nSaved results under: {ROOT}")


if __name__ == "__main__":
    main()
