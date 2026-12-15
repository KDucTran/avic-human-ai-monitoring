# AVIC-Monitor: Monitoring Human–AI Forecast Value Under Selective and Delayed Feedback

Official reproducibility repository ([`KDucTran/avic-human-ai-monitoring`](https://github.com/KDucTran/avic-human-ai-monitoring)) for the manuscript:

> **When complementarity drifts: Monitoring human–AI forecast value under selective feedback**  
> **Kim Duc Tran** (Dong A University & Univ. Lille, ENSAIT, GEMTEX; `ductk@donga.edu.vn`) and **Kim Phuc Tran** (Univ. Lille, ENSAIT, GEMTEX)

---

## 1. Overview

Hybrid human–AI probabilistic forecasting systems can lose collaborative value even when each standalone predictor maintains stable marginal accuracy. Monitoring this incremental value during live operation faces three coupled statistical obstacles:
1. **Selective human elicitation:** Costly domain-expert probability judgments are queried primarily on uncertain or high-stakes cases ($Q_t \sim \text{Bernoulli}(\pi_t)$).
2. **Delayed, out-of-order outcomes:** Ground-truth labels resolve asynchronously after variable adjudication delays, creating look-ahead leakage if nuisance models update out of order.
3. **Continuous optional stopping:** Operational dashboards inspect accumulating evidence after every resolved prefix.

This repository implements **AVIC-Monitor** (both the baseline symmetric-bound **`AVIC-Orig`** construction and our minimax envelope-calibrated, variance-adaptive **`AVIC-Env-VA`** protocol from Proposition 3), along with all fair same-null comparators (**`EB-SameNull`**, **`AVIC-VA-OldBound`**, **`AVIC-FloorEnv-VA`**, **`AVIC-Env-VA-Open`**, **`AVIC-IPW`**), deployed-model risk monitoring (**`TeamLoss-AV`**), **`CUSUM`**, all **723,000 synthetic evaluation streams** (Tier 1 + Tier 2 Suites A–F), the **8,000-stream paired human–AI replay benchmark on CIFAR-10H (511,000 human classifications from 2,571 annotators) + ResNet-110**, and **four complete 3,000-row event-level execution traces**.

---

## 2. Quickstart for Reviewers (10-Second Audit vs. Full Reproduction)

### Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```
*(Alternatively, with Conda: `conda env create -f environment.yml && conda activate avic-monitor`.)*

### Option A: Fast Reviewer Verification (< 10 seconds)

To verify all 76 baseline manuscript endpoints, 162 Wilson 95% confidence intervals, deterministic population numerical integration, 362 Tier-2/Tier-3 summary rows (confirming zero pseudo-outcome bound violations across all 731,000 streams), a live pure-Python scalar stream replay against the compiled kernel, and all four 3,000-row event-level execution traces:

```bash
python3 scripts/verify_all.py
```

### Option B: Re-run Tier-2 Mechanism/Comparator/Ablation/Stress Suites & Tier-3 CIFAR-10H Replay (~2–4 minutes on an 8-core CPU)

All preprocessed paired human–AI forecast matrices (`analysis/cifar10h_paired_real.npz`, derived from 511,000 raw CIFAR-10H human trials and out-of-sample ResNet-110 probabilities) are bundled directly in this repository so no external network access is needed during execution:

```bash
bash reproduce_all.sh
```

*(Optional)* If you wish to re-download the raw upstream `cifar10h-raw.zip` (511,000 human trials) and `resnet-110.csv` files from their original public GitHub releases and rebuild `cifar10h_paired_real.npz` from scratch:

```bash
python3 scripts/download_cifar10h_raw.py
python3 analysis/real_data_cifar10h_study.py --rebuild-npz
```

### Option C: Full 525,000-Stream Tier-1 Monte Carlo Study

To regenerate all 525,000 Tier-1 replicate streams from scratch (`RUN_EXTENDED_DESIGN = True` enabled in `analysis/simulator.py`):

```bash
python3 analysis/run_study.py
python3 analysis/verify_results.py
python3 analysis/make_figures.py
```
An interactive notebook version is also available at `analysis/AVIC_525k_Colab.ipynb`.

---

## 3. Mapping Between Manuscript Tables/Figures and Repository Scripts

| Manuscript Element | Description | Generating Script | Output Summary / Figure |
| :--- | :--- | :--- | :--- |
| **Table 2 & Fig. 1** | Exact population log-score gains, CMI & KL decomposition (Proposition 1) | `analysis/population_analysis.py` | `analysis/population_gains.csv`, `figures/population_gains.pdf` |
| **Tables 3–7 & Figs. 2–3** | Tier-1 525,000-stream null, primary drift, transition & query-delay grids | `analysis/run_study.py`, `analysis/make_figures.py` | `analysis/verified_summary.csv`, `figures/primary_cumulative_detection.pdf`, `figures/verified_query_sensitivity.pdf` |
| **Table 9 & Fig. 4(a)** | **Suite A:** Isolation of pure informational redundancy (`A1`) vs. pure frozen-fusion misspecification (`A2`) | `analysis/run_revision_experiments.py`, `analysis/make_revision_addons_and_figures.py` | `analysis/rev_suite_A_mechanisms.csv`, `figures/rev_mechanisms_and_comparators.pdf` |
| **Table 10 & Fig. 4(b)** | **Suite B:** Same-null variance-adaptive comparators (`AVIC-Env-VA`, `EB-SameNull`, etc.), deadlines (`<=500`, `<=1000`), and cumulative pre-alarm excess loss | `analysis/run_revision_experiments.py` | `analysis/rev_suite_B_comparators_deadlines.csv`, `figures/rev_mechanisms_and_comparators.pdf` |
| **Table 11** | **Suite C:** Boundary-proximate nulls (`+0.015`, `+0.005`, `+0.001` nats), competence/prevalence shifts, **double dissociation** (`C5b` AI upgrade vs. `C7b` hard-case shift), temporary dip (`C9`), multi-changepoint (`C10`) | `analysis/run_revision_experiments.py`, `analysis/make_revision_addons_and_figures.py` | `analysis/rev_suite_C_specificity_regimes.csv`, `analysis/rev_suite_C_double_dissociation.csv` |
| **Table 12** | **Suite D:** Zero-gain, positive, and cost-asymmetric threshold grid $(c_H, c_A)$ | `analysis/run_revision_experiments.py` | `analysis/rev_suite_D_thresholds.csv` |
| **Table 13 & Fig. 5(a)** | **Suite E:** Query-floor ablations under locked conservative bound ($\pi_{\min}=0.10$), IPW vs. AIPW, and 4 nuisance regression bases | `analysis/run_revision_experiments.py` | `analysis/rev_suite_E_query_ablations.csv`, `figures/rev_ablations_and_deadlines.pdf` |
| **Table 14 & Fig. 5(b)** | **Suite F:** Fixed calendar deadlines ($u \le 3,000$), P95 blocked buffers, heavy-tailed $\text{Pareto}(2.2, 1.5)$ delays, and permanent missingness with $D_{\max}=120$ timeout recovery | `analysis/run_revision_experiments.py` | `analysis/rev_suite_F_delays_blocking.csv`, `figures/rev_ablations_and_deadlines.pdf` |
| **Table 15 & Fig. 6** | **Tier 3:** Paired human–AI replay on **CIFAR-10H** (2,571 annotators, 511,000 labels) + **ResNet-110** with finite-sample Phase-I calibration ($N_{\text{cal}}=2,000$) across `R0`–`R3` | `analysis/real_data_cifar10h_study.py` | `analysis/real_data_cifar10h_summary.csv`, `figures/rev_real_cifar10h_study.pdf` |

---

## 4. Event-Level Execution Traces for Step-by-Step Inspection

To allow reviewers to audit the exact sequential ordering of Algorithm 1 (`issuance nuisance cache -> delayed arrival -> completed-prefix release -> AIPW pseudo-outcome -> e-process update -> post-evaluation online ridge update`) rather than only aggregate Monte Carlo tables, four complete **3,000-event execution traces** are provided in `analysis/event_traces/`:

1. `trace_null_rep0.csv` — Stationary reference regime ($H_0$), showing bounded AIPW scores and non-crossing log-evidence trajectories.
2. `trace_primary_change_rep0.csv` — Primary complementarity drift ($\delta=1.0, L=250$), contrasting `AVIC-Orig` against `AVIC-Env-VA` step by step.
3. `trace_heavy_pareto_delay_rep0.csv` — Heavy-tailed $\text{Pareto}(1.5)$ adjudication delays, recording unresolved buffer backlogs and completed-prefix release jumps.
4. `trace_cifar10h_replay_rep0.csv` — Real-data CIFAR-10H + ResNet-110 replay trace (`R1` novice-rater shift) with finite-sample Phase-I calibration.

---

## 5. License & Data Credits

- Source code and synthetic generators in this repository are released under the **MIT License** (`LICENSE`).
- The **CIFAR-10H** human annotation dataset is due to Peterson et al. (ICCV 2019) and Battleday et al. (*Nature Communications* 2020), publicly available at [`jcpeterson/cifar-10h`](https://github.com/jcpeterson/cifar-10h).
- Paired out-of-sample **ResNet-110** and **DenseNet-BC** probability records are due to Kerrigan, Smyth, and Steyvers (NeurIPS 2021), publicly available at [`GavinKerrigan/conf_matrix_and_calibration`](https://github.com/GavinKerrigan/conf_matrix_and_calibration).
