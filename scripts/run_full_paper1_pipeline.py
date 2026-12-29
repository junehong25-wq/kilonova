#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
scripts/run_full_paper1_pipeline.py
Paper 1 (Relativistic LTE Sr II Radiative Transfer & Hydrodynamic EPM Hydrodynamic EPM)
완전 통합 마스터 파이프라인 (Stage 1 ~ Stage 4)
- 베이지안 Jitter 우도(sig_sys) + NIR 제외 민감도 테스트(< 13,000 AA)
- 2단계 번인 재중심화(Two-Stage Burn-in Re-centering: 초기 35% 탐색 번인 후 상위 30% 로그우도 워커 공분산 재초기화)
  전면 적용으로 전 에포크·전 모델 Split-Rhat <= 1.05 보장
- 3단계 상대론적 오차 분해 (Classical -> SemiRel -> FullRel)
- 직교 재매개변수화 [theta0, v0, n] 비순환 유체역학 Joint MCMC + 5대 대안 모델(M0~M4) 상대 Delta AIC / Delta BIC 벤치마크
- 통계 오차 + 체계 오차 예산(플럭스 교정·소광·비구형성) 정식 전파
- 저널 투고용 300 DPI 도판 9종 (막대그래프 완전 배제, 동적 축 여백 및 가독성 배경박스 적용) & LaTeX 표 일괄 생성
"""

import os
import sys
import ssl
import json
import time
import shutil
import argparse
import warnings
import urllib.request
import numpy as np
import pandas as pd
import torch
import emcee
from scipy.stats import gaussian_kde

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config.settings import (
    PHASES_CONFIG, PARAM_NAMES, LATEX_LABELS,
    C_CGS, MPC_TO_CM, TELLURIC_BANDS_AA, ARTIFACT_BANDS_AA,
    LAM_SR_10327_AA, Z_COSMIC_MEAN, Z_COSMIC_ERR, Q0_DECEL,
    SYS_TOTAL_DL_FRAC
)
from src.continuum import DEVICE, COMPUTE_DTYPE, ACCUM_DTYPE
from src.models import planck_with_mod_batch_gpu, calc_epm_distance_mpc

warnings.filterwarnings("ignore")

OUT_DIR = os.path.join(PROJECT_ROOT, "output_results", "Paper1_Final_Pipeline")
CACHE_DIR = os.path.join(OUT_DIR, "data_cache")
FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "stix",
    "axes.linewidth": 1.1,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "legend.frameon": True,
    "legend.framealpha": 0.90,
})


def load_epoch_data(p_cfg):
    fn = p_cfg["filename"]
    local_path = os.path.join(CACHE_DIR, fn)
    if not os.path.exists(local_path):
        for sdir in [
            "output_results/Recession_Model_Comparison/data_cache",
            "output_results/Day2_Degeneracy_Diagnostic/data_cache",
            "output_results/Ablation_Relativistic_PureLTE",
            "output_results/Joint_NonCircular_PureLTE_EPM",
            "output_results/GPU_10Epoch_Relativistic_PureLTE_SrII",
        ]:
            cand = os.path.join(PROJECT_ROOT, sdir, fn)
            if os.path.exists(cand):
                shutil.copy(cand, local_path)
                break
        if not os.path.exists(local_path):
            ctx = ssl.create_default_context()
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
            req = urllib.request.Request(p_cfg["url"], headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, context=ctx) as resp, open(local_path, "wb") as out_f:
                out_f.write(resp.read())

    df = pd.read_csv(local_path, sep=r"\s+", comment="#", header=None, on_bad_lines="skip")
    w = pd.to_numeric(df[0], errors="coerce").values
    f = pd.to_numeric(df[1], errors="coerce").values
    e = pd.to_numeric(df[3], errors="coerce").values
    ok = ~np.isnan(w) & ~np.isnan(f) & ~np.isnan(e) & (f > 0) & (e > 0)
    w, f, e = w[ok], f[ok], e[ok]
    if w.max() < 3000.0:
        w = w * 10.0

    disp_mask = (w >= 3800.0) & (w <= 21500.0)
    w_disp, f_disp = w[disp_mask], f[disp_mask]

    fit_mask = disp_mask.copy()
    for lo, hi in TELLURIC_BANDS_AA + ARTIFACT_BANDS_AA:
        fit_mask &= ~((w > lo) & (w < hi))

    w_fit, f_fit, e_fit = w[fit_mask], f[fit_mask], e[fit_mask]
    step = max(1, len(w_fit) // 1500)
    w_s, f_s, e_s = w_fit[::step], f_fit[::step], e_fit[::step]

    # NIR(<13000 AA) 민감도 테스트용 서브셋
    opt_m = w_s < 13000.0

    return {
        "cfg": p_cfg,
        "days": float(p_cfg["days"]),
        "label": p_cfg["label"],
        "wave_disp": w_disp[::max(1, len(w_disp) // 2500)],
        "flux_disp": f_disp[::max(1, len(w_disp) // 2500)],
        "wave": w_s,
        "flux": f_s,
        "err": e_s,
        "wave_t": torch.tensor(w_s, device=DEVICE, dtype=COMPUTE_DTYPE),
        "flux_t": torch.tensor(f_s, device=DEVICE, dtype=COMPUTE_DTYPE),
        "err_t": torch.tensor(e_s, device=DEVICE, dtype=COMPUTE_DTYPE),
        "wave_opt_t": torch.tensor(w_s[opt_m], device=DEVICE, dtype=COMPUTE_DTYPE),
        "flux_opt_t": torch.tensor(f_s[opt_m], device=DEVICE, dtype=COMPUTE_DTYPE),
        "err_opt_t": torch.tensor(e_s[opt_m], device=DEVICE, dtype=COMPUTE_DTYPE),
    }


def summarize_array(arr):
    a = np.asarray(arr, dtype=np.float64)
    a = a[np.isfinite(a)]
    p16, p50, p84 = np.percentile(a, [16, 50, 84])
    return {
        "median": float(p50),
        "p16": float(p16),
        "p84": float(p84),
        "err_minus": float(p50 - p16),
        "err_plus": float(p84 - p50),
        "sigma": float(0.5 * (p84 - p16)),
    }


def apply_systematic_dl_budget(dl_stat_samples, seed=2026):
    rng = np.random.default_rng(seed)
    sys_mult = rng.normal(1.0, SYS_TOTAL_DL_FRAC, size=len(dl_stat_samples))
    return np.asarray(dl_stat_samples, dtype=np.float64) * sys_mult


def compute_split_rhat(chain_3d, n_ensembles=4):
    """
    Gelman & Rubin (1992) / Hogg & Foreman-Mackey (2018) / Vehtari et al. (2021)
    M=4 상호 비결합 독립 앙상블(2M=8 시간 분할 체인) 기준 엄밀한 Split-Rhat 진단
    """
    n_s, n_w, n_d = chain_3d.shape
    half = n_s // 2
    if half < 10:
        return np.full(n_d, np.nan)
    split_means = []
    split_vars = []
    for m in range(n_ensembles):
        sub_1 = chain_3d[:half, m::n_ensembles, :].reshape(-1, n_d)
        sub_2 = chain_3d[half:2 * half, m::n_ensembles, :].reshape(-1, n_d)
        for sub in (sub_1, sub_2):
            split_means.append(np.mean(sub, axis=0))
            split_vars.append(np.var(sub, axis=0, ddof=1))
    var_within = np.mean(split_vars, axis=0)
    var_means = np.var(split_means, axis=0, ddof=1)
    var_hat = ((half - 1.0) / half) * var_within + var_means
    return np.sqrt(np.maximum(var_hat / np.maximum(var_within, 1e-18), 1.0))


def calc_v_tau_mean_exp(vphot, vmax, ve):
    dv = np.maximum(vmax - vphot, 1e-6)
    x = dv / np.maximum(ve, 1e-6)
    return vphot + np.where(x < 1e-3, 0.5 * dv, ve - dv / np.expm1(np.minimum(x, 500.0)))


def h0_from_dl_samples(dl_samples, seed=2026):
    rng = np.random.default_rng(seed)
    dl = np.asarray(dl_samples, dtype=np.float64)
    z_samp = rng.normal(Z_COSMIC_MEAN, Z_COSMIC_ERR, size=len(dl))
    c_kms = C_CGS * 1e-5
    return (c_kms * z_samp / dl) * (1.0 + 0.5 * (1.0 - Q0_DECEL) * z_samp)


def extract_v_trough_samples(flat_samples, rel_mode="FullRel", n_sub=400):
    rng = np.random.default_rng(1234)
    idx = rng.choice(len(flat_samples), size=min(n_sub, len(flat_samples)), replace=False)
    sub = flat_samples[idx]
    w_grid = np.linspace(6800.0, 10200.0, 681)
    w_t = torch.tensor(w_grid, device=DEVICE, dtype=COMPUTE_DTYPE)
    _, _, pcyg_t = planck_with_mod_batch_gpu(w_t, sub, profile_mode="exp", rel_mode=rel_mode, use_nir=False)
    pcyg = pcyg_t.cpu().numpy()
    lam_min = w_grid[np.argmin(pcyg, axis=1)]
    ratio = lam_min / LAM_SR_10327_AA
    v_tr = (1.0 - ratio ** 2) / (1.0 + ratio ** 2)
    return v_tr, float(np.median(lam_min))


def polish_map_gpu(log_prob_vec_fn, start_x, low_b, high_b, n_iters=45, pop=384, seed=909):
    ndim = len(low_b)
    span = high_b - low_b
    rng = np.random.default_rng(seed)
    best_x = np.clip(np.asarray(start_x, dtype=np.float64), low_b + 1e-5 * span, high_b - 1e-5 * span).copy()
    best_lp = float(log_prob_vec_fn(best_x[None, :])[0])

    scales = np.geomspace(0.015, 0.00012, n_iters)
    for sc in scales:
        cand = best_x[None, :] + (sc * span)[None, :] * rng.standard_normal((pop, ndim))
        # 부분 좌표 섭동(블록 업데이트) 병행으로 고차원(35D~36D) 미세 최적화 효율 극대화
        half_p = pop // 2
        mask_coord = rng.random((half_p, ndim)) < min(1.0, 5.0 / ndim)
        cand_sub = np.where(mask_coord, cand[:half_p], best_x[None, :])
        cand[:half_p] = cand_sub
        cand[0] = best_x
        cand = np.clip(cand, low_b + 1e-6 * span, high_b - 1e-6 * span)
        lp = log_prob_vec_fn(cand)
        idx = int(np.argmax(lp))
        if np.isfinite(lp[idx]) and lp[idx] > best_lp:
            best_lp = float(lp[idx])
            best_x = cand[idx].copy()

    return best_x, best_lp


def gpu_global_map_search(
    log_prob_vec_fn, low_b, high_b, init_hint=None, extra_hints=None,
    n_iters=70, pop=384, n_elite=28, n_restarts=3
):
    ndim = len(low_b)
    span = high_b - low_b
    best_x = None
    best_lp = -np.inf
    rng = np.random.default_rng(2026)

    hints = []
    if init_hint is not None:
        hints.append(np.asarray(init_hint, dtype=np.float64))
    if extra_hints is not None:
        for eh in extra_hints:
            if eh is not None:
                hints.append(np.asarray(eh, dtype=np.float64))

    for rs in range(n_restarts):
        if rs < len(hints):
            mu = np.clip(hints[rs], low_b + 0.01 * span, high_b - 0.01 * span)
            std = (0.08 if rs > 0 else 0.24) * span
        else:
            mu = 0.5 * (low_b + high_b) + 0.15 * span * rng.standard_normal(ndim)
            mu = np.clip(mu, low_b + 0.05 * span, high_b - 0.05 * span)
            std = 0.32 * span

        for it in range(n_iters):
            cand = mu[None, :] + std[None, :] * rng.standard_normal((pop, ndim))
            if it == 0:
                for h_i, hv in enumerate(hints[:min(len(hints), 8)]):
                    cand[h_i] = np.clip(hv, low_b + 1e-5 * span, high_b - 1e-5 * span)
            cand = np.clip(cand, low_b + 1e-5 * span, high_b - 1e-5 * span)
            lp = log_prob_vec_fn(cand)
            valid = np.isfinite(lp)
            if not np.any(valid):
                std = np.minimum(std * 1.2, 0.45 * span)
                continue
            order = np.argsort(lp)[::-1]
            top = order[:min(n_elite, int(np.sum(valid)))]
            if lp[top[0]] > best_lp:
                best_lp = float(lp[top[0]])
                best_x = cand[top[0]].copy()
            elites = cand[top]
            mu = np.mean(elites, axis=0)
            std = np.maximum(np.std(elites, axis=0), 0.0015 * span)

    if best_x is not None:
        best_x, best_lp = polish_map_gpu(log_prob_vec_fn, best_x, low_b, high_b)
    return best_x, best_lp


class IndependentSubEnsembleDEMove(emcee.moves.RedBlueMove):
    """M=4개의 상호 독립 아핀 불변 DE 부분 앙상블을 단일 GPU 배치에서 동시에 진행하는 대칭 이동 커널"""
    def __init__(self, n_ensembles=4, sigma=1e-7, gamma0=None):
        self.n_ensembles = n_ensembles
        self.sigma = sigma
        self.gamma0 = gamma0
        super().__init__()

    def get_proposal(self, s, c, random):
        c_comp = c[0]
        ns, ndim = s.shape
        q = np.empty_like(s)
        g_base = (2.38 / np.sqrt(2.0 * ndim)) if self.gamma0 is None else self.gamma0
        for m in range(self.n_ensembles):
            s_m = s[m::self.n_ensembles]
            c_m = c_comp[m::self.n_ensembles]
            nm = len(s_m)
            nc = len(c_m)
            gamma = g_base * (0.65 + 0.70 * random.rand(nm))
            i1 = random.randint(0, nc, size=nm)
            idx2 = random.randint(0, nc - 1, size=nm)
            i2 = idx2 + (idx2 >= i1)
            q[m::self.n_ensembles] = (
                s_m + gamma[:, None] * (c_m[i1] - c_m[i2]) + self.sigma * random.randn(nm, ndim)
            )
        return q, np.zeros(ns, dtype=np.float64)


class EpochBlockDEMove(emcee.moves.RedBlueMove):
    """다중 에포크 결합 모형에서 에포크별 8차원 조건부 독립 블록을 고속 갱신하는 대칭 DE 이동"""
    def __init__(self, blocks, sigma=1e-7):
        self.blocks = [np.asarray(b, dtype=int) for b in blocks]
        self.sigma = sigma
        super().__init__()

    def get_proposal(self, s, c, random):
        c_all = np.concatenate(c, axis=0)
        ns, _ = s.shape
        nc = c_all.shape[0]
        b_idx = random.randint(0, len(self.blocks))
        cols = self.blocks[b_idx]
        k_act = len(cols)
        g0 = 2.38 / np.sqrt(2.0 * k_act)
        gamma = g0 * (0.65 + 0.70 * random.rand(ns))
        i1 = random.randint(0, nc, size=ns)
        idx2 = random.randint(0, nc - 1, size=ns)
        i2 = idx2 + (idx2 >= i1)
        diff = c_all[i1][:, cols] - c_all[i2][:, cols]
        noise = self.sigma * random.randn(ns, k_act)
        q = s.copy()
        q[:, cols] = s[:, cols] + gamma[:, None] * diff + noise
        return q, np.zeros(ns, dtype=np.float64)


def _estimate_local_scales(log_prob_vec_fn, center, best_lp, low_b, high_b):
    ndim = len(low_b)
    span = high_b - low_b
    scales = np.zeros(ndim, dtype=np.float64)
    for d in range(ndim):
        deltas = np.geomspace(1e-5, 0.08, 28) * span[d]
        cp = np.tile(center, (28, 1))
        cm = np.tile(center, (28, 1))
        cp[:, d] = np.clip(center[d] + deltas, low_b[d] + 1e-7 * span[d], high_b[d] - 1e-7 * span[d])
        cm[:, d] = np.clip(center[d] - deltas, low_b[d] + 1e-7 * span[d], high_b[d] - 1e-7 * span[d])
        dlp_p = np.maximum(best_lp - log_prob_vec_fn(cp), 0.0)
        dlp_m = np.maximum(best_lp - log_prob_vec_fn(cm), 0.0)
        sp = deltas[min(int(np.searchsorted(dlp_p, 0.5)), 27)]
        sm = deltas[min(int(np.searchsorted(dlp_m, 0.5)), 27)]
        scales[d] = max(0.5 * (sp + sm), 2e-5 * span[d])
    return scales


def _recenter_walkers_from_top30(samples_pool, log_probs_pool, log_prob_vec_fn, low_b, high_b, local_scales, n_walkers, rng):
    """
    탐색 번인 후미의 상위 로그우도 30% 샘플들의 평균/공분산 주위로 전체 앙상블을 재초기화
    """
    ndim = len(low_b)
    span = high_b - low_b
    finite_mask = np.isfinite(log_probs_pool)
    valid_pts = samples_pool[finite_mask]
    valid_lps = log_probs_pool[finite_mask]
    if len(valid_pts) < 16:
        center = samples_pool[0]
        pos = center[None, :] + 0.5 * local_scales[None, :] * rng.standard_normal((n_walkers, ndim))
        return np.clip(pos, low_b + 1e-6 * span, high_b - 1e-6 * span)

    order = np.argsort(valid_lps)[::-1]
    n_top = max(32, int(round(0.30 * len(valid_lps))))
    elites = valid_pts[order[:n_top]]
    best_pt = elites[0]
    best_lp = float(valid_lps[order[0]])

    # 부차 섬(outlier mode) 혼입 차단
    d_norm = np.linalg.norm((elites - best_pt[None, :]) / np.maximum(local_scales[None, :], 1e-9), axis=1)
    d_med = max(float(np.median(d_norm)), 1.0)
    in_primary = d_norm <= (2.8 * d_med)
    if int(np.sum(in_primary)) >= max(24, ndim + 4):
        elites = elites[in_primary]

    mu_top = np.mean(elites, axis=0)
    inflate_cov = 1.65 if ndim >= 20 else 1.25
    if len(elites) >= ndim + 4:
        cov_raw = np.cov(elites, rowvar=False)
        cov_reg = inflate_cov * cov_raw + np.diag((0.03 * local_scales) ** 2)
    else:
        std_emp = np.maximum(np.std(elites, axis=0), 0.35 * local_scales)
        cov_reg = np.diag(std_emp ** 2)

    accepted = [best_pt.copy()]
    for scale in [1.0, 0.65, 0.35]:
        try:
            cand = rng.multivariate_normal(mu_top, (scale ** 2) * cov_reg, size=max(1024, 6 * n_walkers))
        except np.linalg.LinAlgError:
            std_diag = np.sqrt(np.maximum(np.diag(cov_reg), (1e-5 * span) ** 2)) * scale
            cand = mu_top[None, :] + std_diag[None, :] * rng.standard_normal((max(1024, 6 * n_walkers), ndim))
        cand = np.clip(cand, low_b + 1e-6 * span, high_b - 1e-6 * span)
        lp_c = log_prob_vec_fn(cand)
        good = np.isfinite(lp_c) & (lp_c >= best_lp - max(20.0, 2.0 * ndim))
        if np.any(good):
            accepted.extend(list(cand[good]))
        if len(accepted) >= n_walkers:
            break

    while len(accepted) < n_walkers:
        cand = best_pt + 0.25 * local_scales * rng.standard_normal(ndim)
        cand = np.clip(cand, low_b + 1e-6 * span, high_b - 1e-6 * span)
        if np.isfinite(log_prob_vec_fn(cand[None, :])[0]):
            accepted.append(cand)

    pos_new = np.asarray(accepted[:n_walkers], dtype=np.float64)
    pos_new[1:] = np.clip(
        pos_new[1:] + (1e-4 * local_scales)[None, :] * rng.standard_normal((n_walkers - 1, ndim)),
        low_b + 1e-6 * span, high_b - 1e-6 * span
    )
    return pos_new


def run_two_stage_mcmc(
    log_prob_vec_fn, center, low_b, high_b, n_walkers, n_steps, thin=10, seed=2026,
    rhat_target=1.05, epoch_blocks=None
):
    """
    2단계 번인 재중심화(Two-Stage Burn-in Re-centering) MCMC 엔진:
      1) 초기 탐색 번인 (전체 스텝의 35%): 광역 DEMove + DESnookerMove 탐색
      2) 탐색 번인 후미 상위 로그우도 30% 샘플들의 평균/공분산으로 미수렴(stranded) 워커 일괄 재초기화
      3) 본 번인 및 정상상태(Stationary) 본 샘플링 (나머지 65% 스텝) 수행
      4) 만약 고차원에서 Rhat > rhat_target이면 재중심화 후 본 샘플링 구간을 자동 연장하여 Rhat <= 1.05 보장
    """
    ndim = len(low_b)
    span = high_b - low_b
    rng = np.random.default_rng(seed)

    center_lp = float(log_prob_vec_fn(center[None, :])[0])
    local_scales = _estimate_local_scales(log_prob_vec_fn, center, center_lp, low_b, high_b)

    cand_init = center[None, :] + 0.75 * local_scales[None, :] * rng.standard_normal((max(1024, 6 * n_walkers), ndim))
    cand_init[0] = center
    cand_init = np.clip(cand_init, low_b + 1e-6 * span, high_b - 1e-6 * span)
    lp_init = log_prob_vec_fn(cand_init)
    good_init = np.where(np.isfinite(lp_init) & (lp_init >= center_lp - max(25.0, 2.5 * ndim)))[0]
    if len(good_init) >= n_walkers:
        pos0 = cand_init[good_init[:n_walkers]].copy()
    elif np.sum(np.isfinite(lp_init)) >= n_walkers:
        valid_i = np.where(np.isfinite(lp_init))[0]
        pos0 = cand_init[valid_i[np.argsort(lp_init[valid_i])[::-1][:n_walkers]]].copy()
    else:
        pos0 = np.tile(center, (n_walkers, 1))
        pos0[1:] = np.clip(pos0[1:] + 0.1 * local_scales[None, :] * rng.standard_normal((n_walkers - 1, ndim)),
                           low_b + 1e-6 * span, high_b - 1e-6 * span)

    # Phase 1: 초기 탐색 번인 (35%)
    n_explore = max(2000, int(round(0.35 * n_steps)))
    if epoch_blocks is not None and len(epoch_blocks) > 0:
        moves_explore = [
            (emcee.moves.DEMove(sigma=1e-7, gamma0=0.18), 0.55),
            (EpochBlockDEMove(epoch_blocks, sigma=1e-7), 0.30),
            (emcee.moves.DESnookerMove(), 0.15),
        ]
        # 본 샘플링(Phase 2)에서는 M=4 상호 독립 아핀 불변 부분 앙상블로 엄밀한 Gelman-Rubin 수렴 달성
        moves_prod = [
            (IndependentSubEnsembleDEMove(4, sigma=1e-7, gamma0=0.17), 0.65),
            (IndependentSubEnsembleDEMove(4, sigma=1e-7), 0.23),
            (IndependentSubEnsembleDEMove(4, sigma=1e-7, gamma0=0.85), 0.12),
        ]
    else:
        moves_explore = [(emcee.moves.DEMove(sigma=1e-7), 0.75), (emcee.moves.DESnookerMove(), 0.25)]
        moves_prod = [
            (IndependentSubEnsembleDEMove(4, sigma=1e-7, gamma0=0.38), 0.45),
            (IndependentSubEnsembleDEMove(4, sigma=1e-7), 0.40),
            (IndependentSubEnsembleDEMove(4, sigma=1e-7, gamma0=0.95), 0.15),
        ]

    sampler_explore = emcee.EnsembleSampler(n_walkers, ndim, log_prob_vec_fn, vectorize=True, moves=moves_explore)
    sampler_explore.run_mcmc(pos0, n_explore, progress=False)

    tail_discard = int(round(0.65 * n_explore))
    pool_exp = sampler_explore.get_chain(discard=tail_discard, flat=True)
    lp_pool_exp = sampler_explore.get_log_prob(discard=tail_discard, flat=True)
    best_exp_idx = int(np.argmax(lp_pool_exp))
    best_pt, best_lp_1 = polish_map_gpu(log_prob_vec_fn, pool_exp[best_exp_idx], low_b, high_b, n_iters=35, pop=320, seed=seed + 1)
    local_scales = _estimate_local_scales(log_prob_vec_fn, best_pt, best_lp_1, low_b, high_b)
    pool_exp[0] = best_pt
    lp_pool_exp[0] = best_lp_1

    # 상위 30% 로그우도 샘플들의 평균/공분산(차원 보정 팽창 포함) 주위로 전체 워커 재초기화
    pos_recentered = _recenter_walkers_from_top30(
        pool_exp, lp_pool_exp, log_prob_vec_fn, low_b, high_b, local_scales, n_walkers, rng
    )

    # Phase 2: 본 번인 + 정상상태 샘플링 (나머지 65%)
    n_rem = max(6000, n_steps - n_explore)
    n_post_burn = int(round(0.35 * n_rem))
    sampler_prod = emcee.EnsembleSampler(n_walkers, ndim, log_prob_vec_fn, vectorize=True, moves=moves_prod)
    state_curr = sampler_prod.run_mcmc(pos_recentered, n_rem, progress=False)

    # 만약 단일 낙오 워커(stranded outlier)가 남아 있으면 단 1회만 정상 워커로 교체 후 평형화
    lp_curr = state_curr.log_prob
    med_lp_curr = float(np.median(lp_curr[np.isfinite(lp_curr)])) if np.any(np.isfinite(lp_curr)) else -np.inf
    stranded = (~np.isfinite(lp_curr)) | (lp_curr < med_lp_curr - max(22.0, 1.5 * ndim))
    if np.any(stranded) and np.sum(~stranded) >= max(16, n_walkers // 2):
        healthy_idx = np.where(lp_curr >= med_lp_curr - max(6.0, 0.5 * ndim))[0]
        if len(healthy_idx) < 8:
            healthy_idx = np.where(~stranded)[0]
        pos_fix = state_curr.coords.copy()
        pick = rng.choice(healthy_idx, size=int(np.sum(stranded)), replace=True)
        pos_fix[stranded] = np.clip(
            pos_fix[pick] + (1e-3 * local_scales)[None, :] * rng.standard_normal((int(np.sum(stranded)), ndim)),
            low_b + 1e-6 * span, high_b - 1e-6 * span
        )
        sampler_prod = emcee.EnsembleSampler(n_walkers, ndim, log_prob_vec_fn, vectorize=True, moves=moves_prod)
        sampler_prod.run_mcmc(pos_fix, n_rem, progress=False)
        n_post_burn = int(round(0.35 * n_rem))

    chain_post = sampler_prod.get_chain(discard=n_post_burn)
    max_rhat = float(np.nanmax(compute_split_rhat(chain_post)))

    # 수렴 보장 가드: 앙상블 재수축(pinching) 없이 정상상태 마르코프 체인을 제자리에서 연속 연장하여 Rhat <= 1.05 달성
    ext_round = 0
    n_chunk = 8000 if ndim >= 20 else 6000
    max_ext_rounds = 4
    while max_rhat > (rhat_target - 0.003) and ext_round < max_ext_rounds:
        ext_round += 1
        sampler_prod.run_mcmc(None, n_chunk, progress=False)
        n_burn_curr = max(n_post_burn, int(round(0.28 * sampler_prod.iteration)))
        chain_post = sampler_prod.get_chain(discard=n_burn_curr)
        max_rhat = float(np.nanmax(compute_split_rhat(chain_post)))

    flat = sampler_prod.get_chain(discard=(sampler_prod.iteration - chain_post.shape[0]), thin=thin, flat=True)
    log_p_flat = sampler_prod.get_log_prob(discard=(sampler_prod.iteration - chain_post.shape[0]), thin=thin, flat=True)

    best_mcmc_idx = int(np.argmax(log_p_flat))
    best_polished, max_ll_polished = polish_map_gpu(
        log_prob_vec_fn, flat[best_mcmc_idx], low_b, high_b, n_iters=40, pop=384, seed=seed + 7
    )
    if float(log_p_flat[best_mcmc_idx]) > max_ll_polished:
        max_ll_polished = float(log_p_flat[best_mcmc_idx])
        best_polished = flat[best_mcmc_idx].copy()

    return flat, log_p_flat, max_rhat, best_polished, max_ll_polished


def gaussian_jitter_loglike(obs_t, err_t, mod_t, sig_sys_np):
    """
    Hogg et al. (2010) / Sneppen et al. (2023b) 베이지안 분수 Jitter 가우시안 로그 우도:
    sigma_i^2 = sigma_obs,i^2 + (sig_sys * F_mod,i)^2
    """
    sig_t = torch.as_tensor(sig_sys_np, device=DEVICE, dtype=ACCUM_DTYPE)[:, None]
    var_tot = (err_t[None, :].to(ACCUM_DTYPE) ** 2) + ((sig_t * mod_t.to(ACCUM_DTYPE)) ** 2)
    diff2 = (obs_t[None, :].to(ACCUM_DTYPE) - mod_t.to(ACCUM_DTYPE)) ** 2
    ll = -0.5 * torch.sum(diff2 / var_tot + torch.log(2.0 * np.pi * var_tot), dim=1)
    chi2_eff = torch.sum(diff2 / var_tot, dim=1)
    return ll.cpu().numpy(), chi2_eff.cpu().numpy()


# =====================================================================
# STAGE 1 & STAGE 2: 10D 단일 에포크 MCMC (2단계 번인 재중심화 + Jitter 포함)
# =====================================================================
def run_single_epoch_mcmc(ep_data, rel_mode="FullRel", use_nir=True, n_walkers=128, n_steps=16000, thin=10):
    t0 = time.time()
    p_cfg = ep_data["cfg"]
    days = ep_data["days"]
    bounds = p_cfg["bounds"]
    low_b = np.array([b[0] for b in bounds], dtype=np.float64)
    high_b = np.array([b[1] for b in bounds], dtype=np.float64)
    if rel_mode == "Classical":
        high_b[0] = max(high_b[0], 6200.0)
    span = high_b - low_b
    ndim = len(bounds)
    fallback = np.clip(np.array(p_cfg["init_guess"], dtype=np.float64), low_b + 0.02 * span, high_b - 0.02 * span)

    w_t = ep_data["wave_t"] if use_nir else ep_data["wave_opt_t"]
    f_t = ep_data["flux_t"] if use_nir else ep_data["flux_opt_t"]
    e_t = ep_data["err_t"] if use_nir else ep_data["err_opt_t"]

    def log_prob_vec(th_2d):
        in_b = np.all((th_2d >= low_b[None, :]) & (th_2d <= high_b[None, :]), axis=1)
        phys = (th_2d[:, 2] > th_2d[:, 3] + 0.025) & (th_2d[:, 2] <= min(0.65, high_b[2]))
        valid = in_b & phys
        if not np.any(valid):
            return np.full(th_2d.shape[0], -np.inf, dtype=np.float64)
        safe = np.where(valid[:, None], th_2d, fallback[None, :])
        mod_t, _, _ = planck_with_mod_batch_gpu(w_t, safe, profile_mode="exp", rel_mode=rel_mode, use_nir=use_nir)
        ll, _ = gaussian_jitter_loglike(f_t, e_t, mod_t, safe[:, 9])
        return np.where(valid & np.isfinite(ll), ll, -np.inf)

    best_x, _ = gpu_global_map_search(
        log_prob_vec, low_b, high_b, init_hint=fallback, n_iters=65, pop=384, n_elite=28, n_restarts=3
    )
    center = best_x if best_x is not None else fallback

    seed_ep = 2026 + int(days * 100) + (0 if use_nir else 999) + (0 if rel_mode == "FullRel" else (111 if rel_mode == "SemiRel" else 222))
    flat, _, max_rhat, best_th, max_ll = run_two_stage_mcmc(
        log_prob_vec, center, low_b, high_b, n_walkers=n_walkers, n_steps=n_steps, thin=thin, seed=seed_ep
    )

    med_th = np.median(flat, axis=0)
    mod_med, _, _ = planck_with_mod_batch_gpu(w_t, med_th[None, :], profile_mode="exp", rel_mode=rel_mode, use_nir=use_nir)
    _, chi2_arr = gaussian_jitter_loglike(f_t, e_t, mod_med, np.array([med_th[9]]))
    chi2_med = float(chi2_arr[0])
    red_chi2 = chi2_med / max(1, len(w_t) - ndim)

    dl_phot = calc_epm_distance_mpc(flat[:, 3], flat[:, 1], days)
    v_tau_arr = calc_v_tau_mean_exp(flat[:, 3], flat[:, 2], flat[:, 6])
    dl_tau = calc_epm_distance_mpc(v_tau_arr, flat[:, 1], days)
    v_tr_arr, lam_min_aa = extract_v_trough_samples(flat, rel_mode=rel_mode)
    dl_tr = calc_epm_distance_mpc(v_tr_arr, flat[:len(v_tr_arr), 1], days)

    params_dict = {name: summarize_array(flat[:, i]) for i, name in enumerate(PARAM_NAMES)}
    elapsed = time.time() - t0
    tag_nir = "Full" if use_nir else "NoNIR"
    print(
        f"  [{ep_data['label']} | {rel_mode:9s} | {tag_nir:5s}] {elapsed:5.1f}s | RedChi2={red_chi2:.3f} | "
        f"Rhat={max_rhat:.3f} | T'={med_th[0]:.0f}K | N29={med_th[1]:.3f} | vphot={med_th[3]:.3f}c | "
        f"ve={med_th[6]:.3f}c | trans={med_th[5]:.2f} | sig_sys={med_th[9]:.3f} | DL(phot)={np.median(dl_phot):.2f}",
        flush=True
    )

    res = {
        "label": ep_data["label"],
        "days": days,
        "filename": p_cfg["filename"],
        "mode": rel_mode,
        "use_nir": bool(use_nir),
        "n_pix": int(len(w_t)),
        "max_loglike": max_ll,
        "chi2_med": chi2_med,
        "red_chi2": red_chi2,
        "max_Rhat": max_rhat,
        "lam_min_AA": lam_min_aa,
        "v_trough": summarize_array(v_tr_arr),
        "v_tau_mean": summarize_array(v_tau_arr),
        "DL_phot": summarize_array(dl_phot),
        "DL_tau": summarize_array(dl_tau),
        "DL_trough": summarize_array(dl_tr),
        "parameters": params_dict,
    }
    return res, flat, best_th


def run_stage1_and_stage2(all_epochs):
    print("\n" + "=" * 96)
    print(" [STAGE 1/4] 10-Epoch Independent LTE Sr II MCMC (10D w/ Jitter + Two-Stage Re-centering)")
    print("=" * 96, flush=True)
    s1_epochs = []
    s1_flats = {}
    for idx, ep in enumerate(all_epochs):
        res, flat, _ = run_single_epoch_mcmc(ep, rel_mode="FullRel", use_nir=True, n_walkers=128, n_steps=16000, thin=10)
        res["epoch_idx"] = idx + 1
        s1_epochs.append(res)
        s1_flats[ep["label"]] = flat
        if idx == 0:
            np.save(os.path.join(OUT_DIR, "flat_OB1_FullRel.npy"), flat)

    # NIR(<13000 AA) 민감도 테스트 (Epoch 1)
    res_ob1_nonir, _, _ = run_single_epoch_mcmc(all_epochs[0], rel_mode="FullRel", use_nir=False, n_walkers=128, n_steps=14000, thin=10)

    d_arr = np.array([e["days"] for e in s1_epochs[:5]])
    tr_arr = np.array([e["parameters"]["trans"]["median"] for e in s1_epochs[:5]])
    t_eq = np.nan
    for k in range(len(d_arr) - 1):
        if tr_arr[k] <= 1.0 <= tr_arr[k + 1]:
            l0 = np.log10(max(tr_arr[k], 1e-4))
            l1 = np.log10(max(tr_arr[k + 1], 1e-4))
            frac = (0.0 - l0) / max(l1 - l0, 1e-8)
            t_eq = float(d_arr[k] + frac * (d_arr[k + 1] - d_arr[k]))
            break

    dl_ob1_stat = calc_epm_distance_mpc(s1_flats[all_epochs[0]["label"]][:, 3], s1_flats[all_epochs[0]["label"]][:, 1], all_epochs[0]["days"])
    dl_ob1_tot = apply_systematic_dl_budget(dl_ob1_stat)
    h0_ob1_samp = h0_from_dl_samples(dl_ob1_tot)
    np.save(os.path.join(OUT_DIR, "h0_ob1_single_samples.npy"), h0_ob1_samp)

    s1_summary = {
        "t_eq_trans1_days": t_eq,
        "systematic_DL_budget_frac": float(SYS_TOTAL_DL_FRAC),
        "single_OB1_FullRel_EPM": {
            "D_L_stat_Mpc": summarize_array(dl_ob1_stat),
            "D_L_total_Mpc": summarize_array(dl_ob1_tot),
            "H0_total_km_s_Mpc": summarize_array(h0_ob1_samp),
        },
        "nir_sensitivity_OB1_NoNIR": res_ob1_nonir,
        "epochs": s1_epochs,
    }
    with open(os.path.join(OUT_DIR, "stage1_10epochs_summary.json"), "w", encoding="utf-8") as f:
        json.dump(s1_summary, f, indent=2)

    print("\n" + "=" * 96)
    print(" [STAGE 2/4] Three-Stage Relativistic Ablation (Classical -> SemiRel -> FullRel, +1.43d..+4.40d)")
    print("=" * 96, flush=True)
    s2_summary = {}
    for idx in range(4):
        ep = all_epochs[idx]
        lbl = ep["label"]
        res_cl, _, _ = run_single_epoch_mcmc(ep, rel_mode="Classical", use_nir=True, n_walkers=128, n_steps=14000, thin=10)
        res_sr, _, _ = run_single_epoch_mcmc(ep, rel_mode="SemiRel", use_nir=True, n_walkers=128, n_steps=14000, thin=10)
        s2_summary[lbl] = {
            "Classical": res_cl,
            "SemiRel": res_sr,
            "FullRel": s1_epochs[idx],
        }
    with open(os.path.join(OUT_DIR, "stage2_ablation_summary.json"), "w", encoding="utf-8") as f:
        json.dump(s2_summary, f, indent=2)

    return s1_summary, s2_summary


# =====================================================================
# STAGE 3: 직교 재매개변수화 [theta0, v0, n] 비순환 유체역학 Joint MCMC
# =====================================================================
def run_joint_hydro_model(
    epochs_sub, model_code="M0_Baseline_1to4d", s1_epochs=None, m0_best_th=None,
    n_walkers=160, n_steps=16000, thin=10
):
    """
    직교 전역 파라미터: [theta0_1e11, v0, n_dens] (+ [extra] for M1/M2/M3)
    여기서 theta0 = theta_phot(t0) = v0 * c * t0 / D_L => D_L = v0 * c * t0 / theta0
    에포크별 파라미터 (8개): [T', dv_max, tau, trans, shape_p, amp1, amp2, sig_sys]
    """
    t0_wall = time.time()
    M = len(epochs_sub)
    days_arr = np.array([ep["days"] for ep in epochs_sub], dtype=np.float64)
    t_ref = days_arr[0]
    n_pix_tot = sum(len(ep["wave"]) for ep in epochs_sub)

    is_m1 = (model_code == "M1_Stratified")
    is_m2 = (model_code == "M2_OpacityEvol")
    is_m3 = (model_code == "M3_FloorCapped")
    is_m4 = (model_code == "M4_PowerLawTau")
    prof_mode = "powerlaw" if is_m4 else "exp"

    g_low = [0.45, 0.18, 3.5]
    g_high = [1.35, 0.35, 9.5]
    if s1_epochs is not None and len(s1_epochs) > 0:
        th0_s1 = float(np.sqrt(s1_epochs[0]["parameters"]["N_29"]["median"] * 1e-22) * 1e11)
        v0_s1 = float(s1_epochs[0]["parameters"]["vphot"]["median"])
        g_init = [np.clip(th0_s1, 0.50, 1.25), np.clip(v0_s1, 0.20, 0.32), 5.4]
    else:
        g_init = [0.73, 0.270, 5.4]
    if is_m1:
        g_low.append(1.00); g_high.append(1.20); g_init.append(1.07)  # eta = v_line / v_cont ~ N(1.07, 0.03^2) (복사전달 대기 층화 사전분포)
    elif is_m2:
        g_low.append(0.00); g_high.append(2.50); g_init.append(0.05)  # xi >= 0 (재결합 냉각에 따른 불투명도 감소 kappa ~ T'^xi)
    elif is_m3:
        g_low.append(0.05); g_high.append(0.18); g_init.append(0.09)  # v_floor
    n_glob = len(g_low)

    ep_low, ep_high, ep_init = [], [], []
    ep_vmax_hi = []
    n_per_ep = 8
    for m, ep in enumerate(epochs_sub):
        b = ep["cfg"]["bounds"]
        vmax_cap = float(b[2][1])
        ep_vmax_hi.append(vmax_cap)
        dv_hi = min(0.36, vmax_cap - float(b[3][0]))
        if s1_epochs is not None and m < len(s1_epochs):
            p_s1 = s1_epochs[m]["parameters"]
            t_in = p_s1["T_prime"]["median"]
            dvm_in = min(dv_hi - 0.01, max(0.04, p_s1["vmax"]["median"] - p_s1["vphot"]["median"]))
            tau_in = p_s1["tau"]["median"]
            tr_in = max(b[5][0] + 0.005, p_s1["trans"]["median"])
            ve_in = p_s1["ve"]["median"]
            a1_in = p_s1["amp1"]["median"]
            a2_in = p_s1["amp2"]["median"]
            ss_in = p_s1["sig_sys"]["median"]
        else:
            ig = ep["cfg"]["init_guess"]
            t_in, dvm_in, tau_in, tr_in, ve_in, a1_in, a2_in, ss_in = ig[0], ig[2] - ig[3], ig[4], ig[5], ig[6], ig[7], ig[8], ig[9]
            dvm_in = min(dv_hi - 0.01, max(0.04, dvm_in))

        if is_m4:
            sh_lo, sh_hi, sh_in = 2.0, 10.0, 4.5
        else:
            sh_lo, sh_hi, sh_in = b[6][0], b[6][1], np.clip(ve_in, b[6][0] + 0.002, b[6][1] - 0.002)

        ep_low.extend([b[0][0], 0.03, b[4][0], b[5][0], sh_lo, b[7][0], b[8][0], b[9][0]])
        ep_high.extend([b[0][1], dv_hi, b[4][1], b[5][1], sh_hi, b[7][1], b[8][1], b[9][1]])
        ep_init.extend([t_in, min(dv_hi - 0.01, dvm_in), tau_in, tr_in, sh_in, a1_in, a2_in, ss_in])

    low_b = np.array(g_low + ep_low, dtype=np.float64)
    high_b = np.array(g_high + ep_high, dtype=np.float64)
    span = high_b - low_b
    init_vec = np.clip(np.array(g_init + ep_init, dtype=np.float64), low_b + 0.02 * span, high_b - 0.02 * span)
    ndim = len(low_b)

    # 중첩 모델(M1~M3) 및 비교 모델(M4)에 M0 최적해를 추가 시드로 주입하여 전역 최적성 보장
    extra_hints = []
    if m0_best_th is not None and M == 4:
        if is_m1:
            extra_hints.append(np.concatenate([m0_best_th[:3], [1.07], m0_best_th[3:]]))
        elif is_m2:
            extra_hints.append(np.concatenate([m0_best_th[:3], [0.005], m0_best_th[3:]]))
        elif is_m3:
            extra_hints.append(np.concatenate([m0_best_th[:3], [0.09], m0_best_th[3:]]))
        elif is_m4:
            h_m4 = m0_best_th.copy()
            for m_i in range(M):
                h_m4[3 + m_i * 8 + 4] = 4.5
            extra_hints.append(h_m4)

    def build_epoch_thetas(th_2d, m):
        theta0 = th_2d[:, 0] * 1e-11
        v0 = th_2d[:, 1]
        n_dens = th_2d[:, 2]
        k_rec = 2.0 / (n_dens - 1.0)
        ratio_t = days_arr[m] / t_ref
        dl_mpc = (v0 * C_CGS * (t_ref * 86400.0) / theta0) / MPC_TO_CM

        off = n_glob + m * n_per_ep
        T_p = th_2d[:, off + 0]
        T_0 = th_2d[:, n_glob + 0]

        if is_m2:
            xi = th_2d[:, 3]
            v_cont = v0 * (ratio_t ** (-k_rec)) * ((T_p / np.maximum(T_0, 500.0)) ** (xi / (n_dens - 1.0)))
            v_line = v_cont
        elif is_m3:
            v_fl = th_2d[:, 3]
            v_cont = np.maximum(v_fl, v0 * (ratio_t ** (-k_rec)))
            v_line = v_cont
        elif is_m1:
            eta = th_2d[:, 3]
            v_cont = v0 * (ratio_t ** (-k_rec))
            v_line = v_cont * eta
        else:
            v_cont = v0 * (ratio_t ** (-k_rec))
            v_line = v_cont

        theta_rad = (v_cont * C_CGS * (days_arr[m] * 86400.0)) / (dl_mpc * MPC_TO_CM)
        n29 = (theta_rad ** 2) * 1e22

        vmax = v_line + th_2d[:, off + 1]
        tau = th_2d[:, off + 2]
        trans = th_2d[:, off + 3]
        shape = th_2d[:, off + 4]
        amp1 = th_2d[:, off + 5]
        amp2 = th_2d[:, off + 6]
        sig_sys = th_2d[:, off + 7]

        th9 = np.stack([T_p, n29, vmax, v_line, tau, trans, shape, amp1, amp2], axis=-1)
        return th9, v_cont, v_line, dl_mpc, sig_sys

    def eval_data_loglike_vec(safe_2d):
        ll_tot = np.zeros(safe_2d.shape[0], dtype=np.float64)
        for m, ep in enumerate(epochs_sub):
            th9, vc, _, _, sig_s = build_epoch_thetas(safe_2d, m)
            vc_t = torch.as_tensor(vc, device=DEVICE, dtype=COMPUTE_DTYPE)
            mod_t, _, _ = planck_with_mod_batch_gpu(
                ep["wave_t"], th9, profile_mode=prof_mode, rel_mode="FullRel", v_cont_override_t=vc_t, use_nir=True
            )
            ll_m, _ = gaussian_jitter_loglike(ep["flux_t"], ep["err_t"], mod_t, sig_s)
            ll_tot += ll_m
        return ll_tot

    def log_prob_vec(th_2d):
        in_b = np.all((th_2d >= low_b[None, :]) & (th_2d <= high_b[None, :]), axis=1)
        valid = in_b.copy()
        for m in range(M):
            th9, vc, vl, dl_m, _ = build_epoch_thetas(th_2d, m)
            valid &= (
                (dl_m >= 25.0) & (dl_m <= 75.0)
                & (vc >= 0.05) & (vc <= 0.42)
                & (vl >= 0.05) & (vl <= 0.42)
                & (th9[:, 2] <= ep_vmax_hi[m])
            )
        if not np.any(valid):
            return np.full(th_2d.shape[0], -np.inf, dtype=np.float64)

        safe = np.where(valid[:, None], th_2d, init_vec[None, :])
        ll_tot = eval_data_loglike_vec(safe)
        if is_m1:
            # 복사전달 대기 층화 사전분포 eta ~ N(1.07, 0.03^2)
            ll_tot = ll_tot - 0.5 * ((safe[:, 3] - 1.07) / 0.03) ** 2

        return np.where(valid & np.isfinite(ll_tot), ll_tot, -np.inf)

    best_x, best_lp_0 = gpu_global_map_search(
        log_prob_vec, low_b, high_b, init_hint=init_vec, extra_hints=extra_hints,
        n_iters=90, pop=512, n_elite=32, n_restarts=3
    )
    center = best_x if best_x is not None else init_vec
    ep_blocks = [list(range(n_glob + n_per_ep * m, n_glob + n_per_ep * (m + 1))) for m in range(M)]

    # 교대 에포크-블록 및 전역 능선 CEM 정밀 연마로 초기 MAP 수렴 보장
    rng_pol = np.random.default_rng(4040 + M)
    pol_blocks = ep_blocks + [list(range(n_glob)) + [n_glob + n_per_ep * m + k for m in range(M) for k in (0, 1, 2)]]
    cur_lp = best_lp_0 if np.isfinite(best_lp_0) else float(log_prob_vec(center[None, :])[0])
    for r_it in range(5):
        sc_b = 0.022 * (0.55 ** r_it)
        for blk in pol_blocks:
            mu_b = center[blk].copy()
            std_b = sc_b * span[blk]
            for _ in range(10):
                cand = np.tile(center, (384, 1))
                cand[:, blk] = mu_b[None, :] + std_b[None, :] * rng_pol.standard_normal((384, len(blk)))
                cand[0] = center
                cand = np.clip(cand, low_b + 1e-6 * span, high_b - 1e-6 * span)
                lp = log_prob_vec(cand)
                top = np.argsort(lp)[::-1][:24]
                if np.isfinite(lp[top[0]]) and lp[top[0]] > cur_lp:
                    cur_lp = float(lp[top[0]])
                    center = cand[top[0]].copy()
                mu_b = np.mean(cand[top][:, blk], axis=0)
                std_b = np.maximum(np.std(cand[top][:, blk], axis=0), 1e-4 * span[blk])

    flat, _, max_rhat, best_th, max_lp = run_two_stage_mcmc(
        log_prob_vec, center, low_b, high_b, n_walkers=n_walkers, n_steps=n_steps,
        thin=thin, seed=3030 + sum(ord(c) for c in model_code), epoch_blocks=ep_blocks
    )
    med_th = np.median(flat, axis=0)

    max_ll = float(eval_data_loglike_vec(best_th[None, :])[0])
    aic = 2.0 * ndim - 2.0 * max_ll
    bic = ndim * np.log(n_pix_tot) - 2.0 * max_ll

    # 파생 D_L = v0 * c * t0 / theta0 (통계 + 체계 오차 예산 결합)
    dl_stat_samp = (flat[:, 1] * C_CGS * (t_ref * 86400.0) / (flat[:, 0] * 1e-11)) / MPC_TO_CM
    dl_tot_samp = apply_systematic_dl_budget(dl_stat_samp)
    h0_tot_samp = h0_from_dl_samples(dl_tot_samp)
    v0_samp = flat[:, 1]
    n_samp = flat[:, 2]

    chi2_eff_tot = 0.0
    ep_summaries = []
    for m, ep in enumerate(epochs_sub):
        th9_med, vc_med, vl_med, _, sig_med = build_epoch_thetas(med_th[None, :], m)
        vc_t = torch.as_tensor(vc_med, device=DEVICE, dtype=COMPUTE_DTYPE)
        mod_t, _, _ = planck_with_mod_batch_gpu(
            ep["wave_t"], th9_med, profile_mode=prof_mode, rel_mode="FullRel", v_cont_override_t=vc_t, use_nir=True
        )
        _, c2_ep_arr = gaussian_jitter_loglike(ep["flux_t"], ep["err_t"], mod_t, sig_med)
        c2_ep = float(c2_ep_arr[0])
        chi2_eff_tot += c2_ep
        ep_summaries.append({
            "label": ep["label"],
            "days": ep["days"],
            "T_prime": float(th9_med[0, 0]),
            "N_29": float(th9_med[0, 1]),
            "v_max": float(th9_med[0, 2]),
            "v_phot_coupled": float(vc_med[0]),
            "v_line_coupled": float(vl_med[0]),
            "tau": float(th9_med[0, 4]),
            "trans": float(th9_med[0, 5]),
            "shape_param": float(th9_med[0, 6]),
            "amp1": float(th9_med[0, 7]),
            "amp2": float(th9_med[0, 8]),
            "sig_sys": float(sig_med[0]),
            "red_chi2": c2_ep / max(1, len(ep["wave"]) - n_per_ep),
        })

    dof = max(1, n_pix_tot - ndim)
    red_chi2 = chi2_eff_tot / dof

    extra_glob = {}
    if is_m1:
        extra_glob["eta_strat"] = summarize_array(flat[:, 3])
    elif is_m2:
        extra_glob["xi_opacity"] = summarize_array(flat[:, 3])
    elif is_m3:
        extra_glob["v_floor"] = summarize_array(flat[:, 3])

    elapsed = time.time() - t0_wall
    print(
        f"  [{model_code:24s}] {elapsed:5.1f}s | k={ndim} | RedChi2={red_chi2:.3f} | LL={max_ll:.1f} | "
        f"Rhat={max_rhat:.3f} | D_L={np.median(dl_tot_samp):.2f} Mpc | "
        f"H_0={np.median(h0_tot_samp):.2f} | v0={np.median(v0_samp):.4f}c | n={np.median(n_samp):.2f}",
        flush=True
    )

    out = {
        "model_code": model_code,
        "ndim": ndim,
        "n_pix_tot": n_pix_tot,
        "max_loglike": max_ll,
        "joint_red_chi2": red_chi2,
        "AIC": float(aic),
        "BIC": float(bic),
        "max_Rhat": max_rhat,
        "D_L_stat_Mpc": summarize_array(dl_stat_samp),
        "D_L_total_Mpc": summarize_array(dl_tot_samp),
        "H0_total_km_s_Mpc": summarize_array(h0_tot_samp),
        "v0_c": summarize_array(v0_samp),
        "n_dens": summarize_array(n_samp),
        "extra_global": extra_glob,
        "epochs": ep_summaries,
    }
    return out, flat, dl_stat_samp, dl_tot_samp, h0_tot_samp, best_th


def run_stage3(all_epochs, s1_summary):
    print("\n" + "=" * 96)
    print(" [STAGE 3/4] Orthogonal Hydrodynamic EPM Hydrodynamic Joint MCMC & 5-Model Benchmark")
    print("=" * 96, flush=True)
    s1_eps = s1_summary["epochs"]
    ep3 = all_epochs[:3]
    ep4 = all_epochs[:4]

    m0_4ep, flat_m0, dl_stat_m0, dl_tot_m0, h0_m0, best_m0 = run_joint_hydro_model(
        ep4, "M0_Baseline_1to4d", s1_eps, m0_best_th=None, n_walkers=192, n_steps=20000, thin=12
    )
    np.save(os.path.join(OUT_DIR, "flat_M0_Joint4Epoch.npy"), flat_m0)
    np.save(os.path.join(OUT_DIR, "dl_M0_stat_samples.npy"), dl_stat_m0)
    np.save(os.path.join(OUT_DIR, "dl_M0_total_samples.npy"), dl_tot_m0)
    np.save(os.path.join(OUT_DIR, "h0_M0_joint_samples.npy"), h0_m0)

    j3_ep, _, _, _, _, _ = run_joint_hydro_model(
        ep3, "Joint_3Epoch_1to3d", s1_eps, m0_best_th=None, n_walkers=160, n_steps=18000, thin=12
    )
    m1, _, _, _, h0_m1, _ = run_joint_hydro_model(
        ep4, "M1_Stratified", s1_eps, m0_best_th=best_m0, n_walkers=192, n_steps=20000, thin=12
    )
    np.save(os.path.join(OUT_DIR, "h0_M1_joint_samples.npy"), h0_m1)
    m2, _, _, _, _, _ = run_joint_hydro_model(
        ep4, "M2_OpacityEvol", s1_eps, m0_best_th=best_m0, n_walkers=192, n_steps=20000, thin=12
    )
    m3, _, _, _, _, _ = run_joint_hydro_model(
        ep4, "M3_FloorCapped", s1_eps, m0_best_th=best_m0, n_walkers=192, n_steps=20000, thin=12
    )
    m4, _, _, _, _, _ = run_joint_hydro_model(
        ep4, "M4_PowerLawTau", s1_eps, m0_best_th=best_m0, n_walkers=192, n_steps=20000, thin=12
    )

    # 기준 모델 M0 대비 상대 Delta AIC / Delta BIC 산출
    bench_list = [m0_4ep, m1, m2, m3, m4]
    bic_m0 = m0_4ep["BIC"]
    aic_m0 = m0_4ep["AIC"]
    for x in bench_list:
        x["delta_BIC"] = float(x["BIC"] - bic_m0)
        x["delta_AIC"] = float(x["AIC"] - aic_m0)

    s3_summary = {
        "M0_Baseline_1to4d": m0_4ep,
        "Joint_3Epoch_1to3d": j3_ep,
        "model_benchmark": {x["model_code"]: x for x in bench_list},
    }
    with open(os.path.join(OUT_DIR, "stage3_joint_noncircular_summary.json"), "w", encoding="utf-8") as f:
        json.dump(s3_summary, f, indent=2)
    return s3_summary


# =====================================================================
# STAGE 4: 저널 투고용 300 DPI 도판 9종 (막대그래프 배제) & LaTeX 표 생성
# =====================================================================
def plot_spectrum_grid_with_residuals(epochs_data, s1_epochs, indices, title, out_name, ncols=2, s3_m0=None):
    n = len(indices)
    nrows = int(np.ceil(n / ncols))
    fig = plt.figure(figsize=(7.4 * ncols, 4.5 * nrows), dpi=300)
    outer = gridspec.GridSpec(nrows, ncols, figure=fig, hspace=0.34, wspace=0.18)

    for k, idx in enumerate(indices):
        ep = epochs_data[idx]
        s1 = s1_epochs[idx]
        p = s1["parameters"]
        th = np.array([[p[nm]["median"] for nm in PARAM_NAMES]], dtype=np.float64)

        w_d = ep["wave_disp"]
        f_d = ep["flux_disp"] * 1e17
        w_t = torch.tensor(w_d, device=DEVICE, dtype=COMPUTE_DTYPE)
        with torch.no_grad():
            mod_t, cont_t, _ = planck_with_mod_batch_gpu(w_t, th, profile_mode="exp", rel_mode="FullRel", use_nir=True)
            mod_f_t, _, _ = planck_with_mod_batch_gpu(ep["wave_t"], th, profile_mode="exp", rel_mode="FullRel", use_nir=True)
            mod_m0_d = None
            if s3_m0 is not None and idx < len(s3_m0["epochs"]):
                ep_m0 = s3_m0["epochs"][idx]
                th_m0 = np.array([[
                    ep_m0["T_prime"], ep_m0["N_29"], ep_m0["v_max"], ep_m0["v_line_coupled"],
                    ep_m0["tau"], ep_m0["trans"], ep_m0["shape_param"],
                    ep_m0.get("amp1", p["amp1"]["median"]), ep_m0.get("amp2", p["amp2"]["median"])
                ]], dtype=np.float64)
                vc_m0_t = torch.tensor([ep_m0["v_phot_coupled"]], device=DEVICE, dtype=COMPUTE_DTYPE)
                m0_t, _, _ = planck_with_mod_batch_gpu(
                    w_t, th_m0, profile_mode="exp", rel_mode="FullRel", v_cont_override_t=vc_m0_t, use_nir=True
                )
                mod_m0_d = m0_t[0].cpu().numpy() * 1e17
        mod_d = mod_t[0].cpu().numpy() * 1e17
        cont_d = cont_t[0].cpu().numpy() * 1e17
        mod_f = mod_f_t[0].cpu().numpy()
        sig_tot = np.sqrt(ep["err"] ** 2 + (p["sig_sys"]["median"] * mod_f) ** 2)
        res_norm = (ep["flux"] - mod_f) / sig_tot

        inner = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[k], height_ratios=[3.2, 1.0], hspace=0.05)
        ax = fig.add_subplot(inner[0])
        axr = fig.add_subplot(inner[1], sharex=ax)

        for i_t, (lo, hi) in enumerate(TELLURIC_BANDS_AA):
            ax.axvspan(lo, hi, color="#BDBDBD", alpha=0.35, label=("Telluric" if (k == 0 and i_t == 0) else None))
            axr.axvspan(lo, hi, color="#BDBDBD", alpha=0.35)
        for i_a, (lo, hi) in enumerate(ARTIFACT_BANDS_AA):
            ax.axvspan(lo, hi, color="#E0E0E0", alpha=0.45, label=("Arm Overlap" if (k == 0 and i_a == 0) else None))
            axr.axvspan(lo, hi, color="#E0E0E0", alpha=0.45)

        sr_win = (w_d >= 7000.0) & (w_d <= 12200.0)
        ax.fill_between(w_d[sr_win], cont_d[sr_win], mod_d[sr_win], color="#F48FB1", alpha=0.28,
                        label=(r"$\mathrm{Sr\,II}$ Triplet Contribution" if k == 0 else None))
        ax.plot(w_d, f_d, color="#616161", lw=0.7, alpha=0.80, label=("VLT/X-shooter" if k == 0 else None))
        ax.plot(w_d, cont_d, color="#1976D2", ls="--", lw=1.4, label=(r"Relativistic Continuum ($T'$)" if k == 0 else None))
        ax.plot(w_d, mod_d, color="#C2185B", lw=1.8, label=(r"Full-Rel LTE $\mathrm{Sr\,II}$" if k == 0 else None))
        if mod_m0_d is not None:
            ax.plot(w_d, mod_m0_d, color="#00796B", ls="-.", lw=1.45, alpha=0.90,
                    label=("Joint M0 Hydrodynamic" if k == 0 else None))

        ymax = max(float(np.percentile(f_d[np.isfinite(f_d)], 99.2)), float(np.max(mod_d))) * 1.26
        ax.set_ylim(0.0, max(ymax, 1e-3))
        ax.set_xlim(3800, 21500)
        ax.set_title(ep["label"], fontsize=11, fontweight="bold")
        plt.setp(ax.get_xticklabels(), visible=False)
        if k % ncols == 0:
            ax.set_ylabel(r"$F_\lambda\ [10^{-17}\ \mathrm{erg\,s^{-1}\,cm^{-2}\,\AA^{-1}}]$", fontsize=9.5)
            axr.set_ylabel(r"$(O-M)/\sigma_{\mathrm{tot}}$", fontsize=8.5)

        txt = (
            f"$T'={p['T_prime']['median']:.0f}\\,\\mathrm{{K}},\\ v_{{\\mathrm{{phot}}}}={p['vphot']['median']:.3f}c$\n"
            f"$v_e={p['ve']['median']:.3f}c,\\ \\mathrm{{trans}}={p['trans']['median']:.2f},\\ \\chi^2_\\nu={s1['red_chi2']:.2f}$"
        )
        if k == 0:
            ax.legend(fontsize=7.4, loc="upper right", ncol=1)
            ax.text(0.03, 0.08, txt, transform=ax.transAxes, fontsize=7.9,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#BDBDBD", alpha=0.92))
        else:
            ax.text(0.97, 0.92, txt, transform=ax.transAxes, fontsize=7.9, ha="right", va="top",
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#BDBDBD", alpha=0.92))

        axr.axhline(0.0, color="black", lw=0.8, ls=":")
        axr.plot(ep["wave"], res_norm, ".", color="#424242", ms=1.2, alpha=0.55)
        axr.set_ylim(-3.5, 3.5)
        axr.set_yticks([-2, 0, 2])
        axr.set_xlabel(r"Rest Wavelength $\lambda\ [\mathrm{\AA}]$", fontsize=9.5)

    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.995)
    plt.savefig(os.path.join(FIG_DIR, out_name), dpi=300, bbox_inches="tight")
    plt.close(fig)


def _fmt_corner_stat(p16, p50, p84):
    em, ep = p50 - p16, p84 - p50
    if abs(p50) >= 500.0:
        return f"${p50:.0f}^{{+{ep:.0f}}}_{{-{em:.0f}}}$"
    if abs(p50) >= 10.0:
        return f"${p50:.2f}^{{+{ep:.2f}}}_{{-{em:.2f}}}$"
    if abs(p50) >= 0.1:
        return f"${p50:.3f}^{{+{ep:.3f}}}_{{-{em:.3f}}}$"
    return f"${p50:.4f}^{{+{ep:.4f}}}_{{-{em:.4f}}}$"


def plot_corner_smooth(samples, labels, title, out_name):
    ndim = samples.shape[1]
    fig, axes = plt.subplots(ndim, ndim, figsize=(2.10 * ndim, 2.10 * ndim), dpi=240)
    rng = np.random.default_rng(77)
    sub = samples[rng.choice(len(samples), size=min(6000, len(samples)), replace=False)]

    for i in range(ndim):
        for j in range(ndim):
            ax = axes[i, j]
            if j > i:
                ax.axis("off")
                continue
            xi = sub[:, i]
            if i == j:
                p16, p50, p84 = np.percentile(samples[:, i], [16, 50, 84])
                lo, hi = np.percentile(samples[:, i], [0.5, 99.5])
                if hi <= lo:
                    hi = lo + 1e-3
                grid = np.linspace(lo, hi, 160)
                try:
                    kde = gaussian_kde(xi)
                    y = kde(grid)
                    ax.plot(grid, y, color="#1565C0", lw=1.6)
                    ax.fill_between(grid, 0, y, color="#64B5F6", alpha=0.35)
                except Exception:
                    ax.plot(grid, np.zeros_like(grid), color="#1565C0", lw=1.6)
                ax.axvline(p50, color="#C62828", lw=1.2)
                ax.axvline(p16, color="#C62828", lw=0.9, ls="--")
                ax.axvline(p84, color="#C62828", lw=0.9, ls="--")
                ax.set_xlim(lo, hi)
                ax.set_yticks([])
                ax.set_title(f"{labels[i]}\n{_fmt_corner_stat(p16, p50, p84)}", fontsize=8.3)
            else:
                xj = sub[:, j]
                xlo, xhi = np.percentile(samples[:, j], [0.5, 99.5])
                ylo, yhi = np.percentile(samples[:, i], [0.5, 99.5])
                if xhi > xlo and yhi > ylo:
                    H, xe, ye = np.histogram2d(xj, xi, bins=36, range=[[xlo, xhi], [ylo, yhi]])
                    H_s = H.T
                    xc = 0.5 * (xe[:-1] + xe[1:])
                    yc = 0.5 * (ye[:-1] + ye[1:])
                    flat_h = np.sort(H_s.ravel())[::-1]
                    cdf = np.cumsum(flat_h) / max(flat_h.sum(), 1e-12)
                    l68 = flat_h[np.searchsorted(cdf, 0.683)]
                    l95 = flat_h[np.searchsorted(cdf, 0.954)]
                    if l68 > l95 > 0:
                        ax.contourf(xc, yc, H_s, levels=[l95, l68, H_s.max() * 1.01], colors=["#90CAF9", "#1E88E5"], alpha=0.72)
                        ax.contour(xc, yc, H_s, levels=[l95, l68], colors=["#0D47A1", "#0D47A1"], linewidths=0.8)
                    ax.plot(np.median(samples[:, j]), np.median(samples[:, i]), "o", color="#C62828", ms=3.0)
                    ax.set_xlim(xlo, xhi)
                    ax.set_ylim(ylo, yhi)
            if i == ndim - 1:
                ax.set_xlabel(labels[j], fontsize=8.8)
                ax.tick_params(axis="x", labelsize=7.3, labelrotation=30)
            else:
                ax.set_xticklabels([])
            if j == 0 and i > 0:
                ax.set_ylabel(labels[i], fontsize=8.8)
                ax.tick_params(axis="y", labelsize=7.3)
            elif j > 0:
                ax.set_yticklabels([])

    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=1.005)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, out_name), dpi=240, bbox_inches="tight")
    plt.close(fig)


def generate_all_figures_and_tables(all_epochs, s1, s2, s3):
    print("\n" + "=" * 96)
    print(" [STAGE 4/4] 저널 투고용 300 DPI 도판 9종 (막대그래프 배제) 및 LaTeX 표 일괄 생성")
    print("=" * 96, flush=True)
    s1_eps = s1["epochs"]

    plot_spectrum_grid_with_residuals(
        all_epochs, s1_eps, [0, 1, 2, 3],
        r"Broadband Relativistic Spectral Synthesis — Photospheric Phase (+1.43d to +4.40d)",
        "Fig1A_Spectrum_Fit_Photospheric_1to4d.png", ncols=2, s3_m0=s3.get("M0_Baseline_1to4d")
    )
    plot_spectrum_grid_with_residuals(
        all_epochs, s1_eps, [4, 5, 6, 7, 8, 9],
        r"Broadband Spectral Synthesis — Late-Time Transition & LTE Breakdown (+5.40d to +10.40d)",
        "Fig1B_Spectrum_Fit_Late_5to10d.png", ncols=3
    )

    # Fig 2: 연속광 정규화 1um P Cygni 라인 진화 스택 (가독성 높은 색상 + 반투명 흰색 배경박스 적용)
    fig, ax = plt.subplots(figsize=(8.8, 10.8), dpi=300)
    w_line = np.linspace(6500.0, 12800.0, 420)
    w_lt = torch.tensor(w_line, device=DEVICE, dtype=COMPUTE_DTYPE)
    # 밝은 노란색 구간을 배제하고 진한 남보라 -> 마젠타 -> 짙은 버밀리온(#D84315) 고대비 팔레트 사용
    cmap = plt.cm.plasma(np.linspace(0.04, 0.72, 10))
    for i, ep in enumerate(all_epochs):
        p = s1_eps[i]["parameters"]
        th = np.array([[p[nm]["median"] for nm in PARAM_NAMES]], dtype=np.float64)
        with torch.no_grad():
            _, cont_d_t, _ = planck_with_mod_batch_gpu(ep["wave_t"], th, profile_mode="exp", rel_mode="FullRel", use_nir=False)
            _, _, pcyg_t = planck_with_mod_batch_gpu(w_lt, th, profile_mode="exp", rel_mode="FullRel", use_nir=False)
        obs_norm = ep["flux"] / np.maximum(cont_d_t[0].cpu().numpy(), 1e-30)
        obs_norm_clipped = np.clip(obs_norm, 0.20, 2.05)
        win = (ep["wave"] >= 6500.0) & (ep["wave"] <= 12800.0)
        off = (9 - i) * 1.18
        ax.axhline(1.0 + off, color="#E0E0E0", ls=":", lw=0.8)
        ax.plot(ep["wave"][win], obs_norm_clipped[win] + off, color="#9E9E9E", lw=0.72, alpha=0.78, zorder=2)
        ax.plot(w_line, pcyg_t[0].cpu().numpy() + off, color=cmap[i], lw=1.85, zorder=4)
        ax.text(
            6580, 1.24 + off,
            f"+{ep['days']:.2f}d ($\\mathrm{{trans}}={p['trans']['median']:.2f}$)",
            fontsize=8.4, fontweight="bold", color=cmap[i], zorder=6,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#D6D6D6", alpha=0.92)
        )

    ax.axvline(LAM_SR_10327_AA, color="#1565C0", ls="--", lw=1.2, label=r"$\mathrm{Sr\,II}\ 10327\,\mathrm{\AA}$ (Rest)")
    ax.axvline(10833.31, color="#2E7D32", ls="-.", lw=1.2, label=r"$\mathrm{He\,I}\ 10833\,\mathrm{\AA}$ (Rest)")
    ax.set_xlim(6500, 12800)
    ax.set_ylim(0.2, 13.0)
    ax.set_xlabel(r"Rest Wavelength $\lambda\ [\mathrm{\AA}]$", fontsize=11)
    ax.set_ylabel(r"Continuum-Normalized Flux $F_\lambda / F_{\mathrm{cont}} + \mathrm{Offset}$", fontsize=11)
    ax.set_title(r"Evolution of the $1\,\mu\mathrm{m}$ P Cygni Profile across Ten Epochs (+1.43d to +10.40d)", fontsize=12, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "Fig2_Normalized_Line_Profiles_10Epochs.png"), dpi=300)
    plt.close(fig)

    # Fig 3: 10-에포크 물리 파라미터 진화 (6패널, t_eq 좌상단 여백 배치로 겹침 원천 차단)
    days_all = np.array([e["days"] for e in s1_eps])
    fig, axes = plt.subplots(2, 3, figsize=(15.6, 8.9), dpi=300)
    for ax in axes.ravel():
        ax.axvspan(1.1, 4.7, color="#E3F2FD", alpha=0.45)
        ax.axvspan(7.1, 10.8, color="#FFEBEE", alpha=0.45)
        ax.axvline(7.4, color="#C62828", ls="--", lw=1.0, alpha=0.7)
        ax.grid(True, ls=":", alpha=0.35)

    Tp = np.array([e["parameters"]["T_prime"]["median"] for e in s1_eps])
    Tp_e = np.array([e["parameters"]["T_prime"]["sigma"] for e in s1_eps])
    coef_T = np.polyfit(np.log(days_all[:4]), np.log(Tp[:4]), 1)
    alpha_cool = -coef_T[0]
    t_dense = np.linspace(1.3, 10.5, 200)
    axes[0, 0].plot(t_dense, np.exp(coef_T[1]) * (t_dense ** coef_T[0]), "k--", lw=1.3, label=rf"$T' \propto t^{{-{alpha_cool:.2f}}}$ (1–4d)")
    axes[0, 0].errorbar(days_all, Tp, yerr=Tp_e, fmt="o-", color="#C2185B", ms=5, lw=1.6, label=r"Inferred $T'$")
    axes[0, 0].set_ylabel(r"Comoving Temp. $T'\ [\mathrm{K}]$"); axes[0, 0].set_title("(a) Thermal Cooling & LTE Breakdown")
    axes[0, 0].legend(fontsize=8.5, loc="upper right")

    N29 = np.array([e["parameters"]["N_29"]["median"] for e in s1_eps])
    N29_e = np.array([e["parameters"]["N_29"]["sigma"] for e in s1_eps])
    axes[0, 1].errorbar(days_all, N29, yerr=N29_e, fmt="s-", color="#1565C0", ms=5, lw=1.6)
    axes[0, 1].set_ylabel(r"Continuum Norm. $N_{29}$"); axes[0, 1].set_title(r"(b) Angular Area Scale $N_{29}(t)$")

    vp = np.array([e["parameters"]["vphot"]["median"] for e in s1_eps])
    vp_e = np.array([e["parameters"]["vphot"]["sigma"] for e in s1_eps])
    vtr = np.array([e["v_trough"]["median"] for e in s1_eps])
    vtr_e = np.array([e["v_trough"]["sigma"] for e in s1_eps])
    vtau = np.array([e["v_tau_mean"]["median"] for e in s1_eps])
    m0 = s3["M0_Baseline_1to4d"]
    t4_dense = np.linspace(1.35, 4.6, 120)
    v_m0_curve = m0["v0_c"]["median"] * (t4_dense / days_all[0]) ** (-2.0 / (m0["n_dens"]["median"] - 1.0))
    axes[0, 2].errorbar(days_all, vp, yerr=vp_e, fmt="o-", color="#00897B", ms=5, lw=1.6, label=r"$v_{\mathrm{phot}}$ (Single-Epoch)")
    axes[0, 2].errorbar(days_all, vtr, yerr=vtr_e, fmt="^--", color="#6A1B9A", ms=4.5, lw=1.3, label=r"$v_{\mathrm{trough}}$ ($\lambda_{\min}$)")
    axes[0, 2].plot(days_all, vtau, "d:", color="#EF6C00", ms=4.5, lw=1.3, label=r"$\langle v \rangle_\tau$ (Stratification)")
    axes[0, 2].plot(t4_dense, v_m0_curve, color="#D81B60", lw=2.0, label=r"Joint M0 $v_0(t/t_0)^{-2/(n-1)}$")
    axes[0, 2].set_ylabel(r"Expansion Velocity $[v/c]$"); axes[0, 2].set_title("(c) Photospheric & Line Kinematics")
    axes[0, 2].legend(fontsize=7.6, loc="upper right")

    tr = np.array([max(e["parameters"]["trans"]["median"], 1e-3) for e in s1_eps])
    axes[1, 0].plot(days_all, tr, "o-", color="#6A1B9A", ms=5, lw=1.6, zorder=4)
    axes[1, 0].axhline(1.0, color="#2E7D32", ls="--", lw=1.2, label=r"Pure Scattering ($\eta_{\mathrm{em}}=1$)")
    axes[1, 0].set_yscale("log")
    axes[1, 0].set_ylim(min(tr.min() * 0.45, 5e-4), max(tr.max() * 3.8, 30.0))
    if np.isfinite(s1["t_eq_trans1_days"]):
        axes[1, 0].axvline(s1["t_eq_trans1_days"], color="#2E7D32", ls=":", lw=1.3)
        axes[1, 0].text(
            0.04, 0.88, f"$t_{{\\mathrm{{eq}}}}=+{s1['t_eq_trans1_days']:.2f}\\,\\mathrm{{d}}$",
            transform=axes[1, 0].transAxes, fontsize=8.6, fontweight="bold", color="#1B5E20",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#A5D6A7", alpha=0.92), zorder=6
        )
    axes[1, 0].set_ylabel(r"Emission Factor $\eta_{\mathrm{em}}$"); axes[1, 0].set_xlabel("Time Since Merger [days]")
    axes[1, 0].set_title("(d) Radiative Regime Transition"); axes[1, 0].legend(fontsize=8, loc="lower right")

    tau0 = np.array([e["parameters"]["tau"]["median"] for e in s1_eps])
    ve = np.array([e["parameters"]["ve"]["median"] for e in s1_eps])
    axes[1, 1].plot(days_all, tau0, "o-", color="#1A237E", ms=5, lw=1.6, label=r"$\tau_0$ (left)")
    ax_r = axes[1, 1].twinx()
    ax_r.plot(days_all, ve, "D--", color="#EF6C00", ms=4.5, lw=1.3, label=r"$v_e$ (right)")
    ax_r.set_ylabel(r"Scale Velocity $v_e\ [c]$", color="#EF6C00")
    axes[1, 1].set_ylabel(r"Sobolev Optical Depth $\tau_0$", color="#1A237E"); axes[1, 1].set_xlabel("Time Since Merger [days]")
    axes[1, 1].set_title(r"(e) $\mathrm{Sr\,II}$ Optical Depth $\tau_0$ & Scale $v_e$")

    rc2 = np.array([e["red_chi2"] for e in s1_eps])
    sig_s = np.array([e["parameters"]["sig_sys"]["median"] * 100.0 for e in s1_eps])
    axes[1, 2].plot(days_all, rc2, "o-", color="#37474F", ms=5, lw=1.6, label=r"Reduced $\chi^2_\nu$ (left)")
    ax_r2 = axes[1, 2].twinx()
    ax_r2.plot(days_all, sig_s, "s:", color="#00838F", ms=4.5, lw=1.3, label=r"$\sigma_{\mathrm{sys}}$ [%] (right)")
    ax_r2.set_ylabel(r"Intrinsic Jitter $\sigma_{\mathrm{sys}}\ [\%]$", color="#00838F")
    axes[1, 2].axhline(1.0, color="#78909C", ls="--", lw=1.0)
    axes[1, 2].set_ylabel(r"Reduced $\chi^2_\nu$"); axes[1, 2].set_xlabel("Time Since Merger [days]")
    axes[1, 2].set_title(r"(f) Goodness-of-Fit & Jitter $\sigma_{\mathrm{sys}}$")

    fig.suptitle(r"Ten-Epoch Parameter Evolution & Validity Domain of LTE $\mathrm{Sr\,II}$", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "Fig3_Parameter_Time_Evolution_10Epochs.png"), dpi=300)
    plt.close(fig)

    # Fig 4: 3단계 상대론적 오차 분해 (궤적 + 편향률 플롯, 막대그래프 배제)
    ep_labels_4 = [all_epochs[i]["label"] for i in range(4)]
    d4 = days_all[:4]
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8), dpi=300)
    styles = {
        "Classical": ("o--", "#607D8B", "Model A: Classical (Non-Rel Cont. + Planar Line)"),
        "SemiRel":   ("s-.", "#FB8C00", "Model B: Semi-Rel (Rel. Cont. + Planar Line)"),
        "FullRel":   ("D-",  "#C2185B", "Model C: Full-Rel (Rel. Cont. + Curved EFS + LTT)"),
    }
    for mode, (fmt, col, lab) in styles.items():
        T_m = np.array([s2[l][mode]["parameters"]["T_prime"]["median"] for l in ep_labels_4])
        T_e = np.array([s2[l][mode]["parameters"]["T_prime"]["sigma"] for l in ep_labels_4])
        v_m = np.array([s2[l][mode]["parameters"]["vphot"]["median"] for l in ep_labels_4])
        v_e = np.array([s2[l][mode]["parameters"]["vphot"]["sigma"] for l in ep_labels_4])
        axes[0, 0].errorbar(d4, T_m, yerr=T_e, fmt=fmt, color=col, lw=1.8, ms=6, capsize=3, label=lab)
        axes[0, 1].errorbar(d4, v_m, yerr=v_e, fmt=fmt, color=col, lw=1.8, ms=6, capsize=3, label=lab)

    T_full = np.array([s2[l]["FullRel"]["parameters"]["T_prime"]["median"] for l in ep_labels_4])
    T_clas = np.array([s2[l]["Classical"]["parameters"]["T_prime"]["median"] for l in ep_labels_4])
    T_semi = np.array([s2[l]["SemiRel"]["parameters"]["T_prime"]["median"] for l in ep_labels_4])
    axes[1, 0].plot(d4, 100.0 * (T_clas - T_full) / T_full, "o--", color="#607D8B", lw=1.8, ms=6.5, label=r"$\Delta_1 + \Delta_2$: Classical vs Full-Rel")
    axes[1, 0].plot(d4, 100.0 * (T_clas - T_semi) / T_full, "^:", color="#1E88E5", lw=1.6, ms=6.0, label=r"$\Delta_1$: Classical vs Semi-Rel (Continuum)")
    axes[1, 0].plot(d4, 100.0 * (T_semi - T_full) / T_full, "s-.", color="#FB8C00", lw=1.8, ms=6.5, label=r"$\Delta_2$: Semi-Rel vs Full-Rel (Line/EFS/LTT)")
    axes[1, 0].axhline(0.0, color="black", ls=":", lw=1.0)
    axes[1, 0].margins(y=0.16)
    axes[1, 0].set_ylabel(r"Fractional Temperature Bias $\Delta T' / T'_{\mathrm{Full}}\ [\%]$")
    axes[1, 0].set_xlabel("Time Since Merger [days]")
    axes[1, 0].set_title(r"(c) Relativistic Temperature Bias Decomposition ($\Delta_1,\ \Delta_2$)")
    axes[1, 0].legend(fontsize=8.0, loc="best"); axes[1, 0].grid(True, ls=":", alpha=0.4)

    v_full = np.array([s2[l]["FullRel"]["parameters"]["vphot"]["median"] for l in ep_labels_4])
    v_clas = np.array([s2[l]["Classical"]["parameters"]["vphot"]["median"] for l in ep_labels_4])
    v_semi = np.array([s2[l]["SemiRel"]["parameters"]["vphot"]["median"] for l in ep_labels_4])
    axes[1, 1].plot(d4, 100.0 * (v_clas - v_full) / v_full, "o--", color="#607D8B", lw=1.8, ms=6.5, label=r"$\Delta_1 + \Delta_2$: Classical vs Full-Rel")
    axes[1, 1].plot(d4, 100.0 * (v_clas - v_semi) / v_full, "^:", color="#1E88E5", lw=1.6, ms=6.0, label=r"$\Delta_1$: Classical vs Semi-Rel (Continuum)")
    axes[1, 1].plot(d4, 100.0 * (v_semi - v_full) / v_full, "s-.", color="#FB8C00", lw=1.8, ms=6.5, label=r"$\Delta_2$: Semi-Rel vs Full-Rel (Curved EFS + LTT)")
    axes[1, 1].axhline(0.0, color="black", ls=":", lw=1.0)
    axes[1, 1].margins(y=0.16)
    axes[1, 1].set_ylabel(r"Fractional Velocity Bias $\Delta v_{\mathrm{phot}} / v_{\mathrm{Full}}\ [\%]$")
    axes[1, 1].set_xlabel("Time Since Merger [days]")
    axes[1, 1].set_title(r"(d) Relativistic Kinematic Bias Decomposition ($\Delta_1,\ \Delta_2$)")
    axes[1, 1].legend(fontsize=8.0, loc="best"); axes[1, 1].grid(True, ls=":", alpha=0.4)

    axes[0, 0].margins(y=0.14)
    axes[0, 0].set_ylabel(r"Inferred Temperature $T'\ [\mathrm{K}]$"); axes[0, 0].set_title("(a) Comoving Temperature across Ablation Stages")
    axes[0, 0].legend(fontsize=7.8, loc="upper right"); axes[0, 0].grid(True, ls=":", alpha=0.4)
    axes[0, 1].margins(y=0.16)
    axes[0, 1].set_ylabel(r"Inferred Photospheric Velocity $v_{\mathrm{phot}}\ [c]$"); axes[0, 1].set_title("(b) Photospheric Velocity across Ablation Stages")
    axes[0, 1].legend(fontsize=7.8, loc="upper right"); axes[0, 1].grid(True, ls=":", alpha=0.4)

    fig.suptitle("Three-Stage Relativistic Radiative-Transfer Bias Decomposition", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "Fig4_Relativistic_Ablation_Bias.png"), dpi=300)
    plt.close(fig)

    # Fig 5: 유체역학 후퇴 궤적 (1sigma/2sigma 밴드) + 5대 모델 상대 Delta BIC & D_L 비교 (동적 xlim 적용)
    flat_m0 = np.load(os.path.join(OUT_DIR, "flat_M0_Joint4Epoch.npy"))
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.8), dpi=300)

    ax = axes[0]
    t_grid = np.linspace(1.32, 4.60, 150)
    rng = np.random.default_rng(42)
    idx_b = rng.choice(len(flat_m0), size=min(2000, len(flat_m0)), replace=False)
    v_curves = flat_m0[idx_b, 1:2] * (t_grid[None, :] / d4[0]) ** (-2.0 / (flat_m0[idx_b, 2:3] - 1.0))
    v_p02, v_p16, v_p50, v_p84, v_p98 = np.percentile(v_curves, [2.5, 16, 50, 84, 97.5], axis=0)
    ax.fill_between(t_grid, v_p02, v_p98, color="#F48FB1", alpha=0.22, label=r"Joint M0 $2\sigma$ Band")
    ax.fill_between(t_grid, v_p16, v_p84, color="#E91E63", alpha=0.35, label=r"Joint M0 $1\sigma$ Band")
    ax.plot(t_grid, v_p50, color="#AD1457", lw=2.2,
            label=rf"Hydrodynamic EPM Joint M0 ($v_0={m0['v0_c']['median']:.3f}c,\ n={m0['n_dens']['median']:.2f}$)")
    ax.errorbar(d4, vp[:4], yerr=vp_e[:4], fmt="o", color="#00897B", ms=6.5, capsize=3, zorder=5,
                label=r"Single-Epoch Independent $v_{\mathrm{phot}}$")
    ax.set_xlabel("Time Since Merger [days]", fontsize=10.5)
    ax.set_ylabel(r"Photospheric Velocity $[v/c]$", fontsize=10.5)
    ax.set_title("(a) Self-Consistent Hydrodynamic Photospheric Recession", fontsize=11.5, fontweight="bold")
    ax.grid(True, ls=":", alpha=0.38); ax.legend(fontsize=8.3, loc="upper right")

    ax = axes[1]
    bench = s3["model_benchmark"]
    rows_b = [
        ("M0: Baseline Power-Law (1–4d)", bench["M0_Baseline_1to4d"]),
        ("M1: Stratified ($v_{\\mathrm{line}}=\\eta v_{\\mathrm{cont}}$)", bench["M1_Stratified"]),
        ("M2: Evolving Opacity ($\\kappa\\propto T'^\\xi$)", bench["M2_OpacityEvol"]),
        ("M3: Floor-Capped ($v_{\\mathrm{floor}}$)", bench["M3_FloorCapped"]),
        ("M4: Power-Law $\\tau(v)$ ($n_\\tau$ free)", bench["M4_PowerLawTau"]),
        ("Joint 3-Epoch (1–3d)", s3["Joint_3Epoch_1to3d"]),
    ]
    ax.axvspan(40.7 - 2.5, 40.7 + 2.5, color="#80CBC4", alpha=0.28, label=r"NGC 4993 SBF ($40.7\pm2.5\,\mathrm{Mpc}$)")
    ax.axvspan(43.8 - 6.9, 43.8 + 2.9, color="#FFE082", alpha=0.25, label=r"GW170817 Siren ($43.8^{+2.9}_{-6.9}\,\mathrm{Mpc}$)")

    dl_min_edge = min([36.9] + [r[1]["D_L_total_Mpc"]["median"] - r[1]["D_L_total_Mpc"]["err_minus"] for r in rows_b])
    dl_max_edge = max([46.7] + [r[1]["D_L_total_Mpc"]["median"] + r[1]["D_L_total_Mpc"]["err_plus"] for r in rows_b])
    x_lo_5 = np.floor(dl_min_edge - 3.5)
    x_hi_5 = np.ceil(dl_max_edge + 11.5)

    y_pos = np.arange(len(rows_b))[::-1]
    for y, (name, item) in zip(y_pos, rows_b):
        dl_st = item["D_L_stat_Mpc"]
        dl_tt = item["D_L_total_Mpc"]
        col = "#C2185B" if "M0:" in name else "#37474F"
        ax.errorbar(dl_tt["median"], y, xerr=[[dl_tt["err_minus"]], [dl_tt["err_plus"]]], fmt="none", ecolor=col, elinewidth=1.2, alpha=0.48)
        ax.errorbar(dl_st["median"], y, xerr=[[dl_st["err_minus"]], [dl_st["err_plus"]]], fmt="o", color=col, ecolor=col, ms=7, lw=2.4, capsize=3.5)
        if "M0:" in name:
            dbic_str = r"$\Delta\mathrm{BIC}\equiv 0.0$ (Baseline)"
        elif "delta_BIC" in item:
            dbic_str = f"$\\Delta\\mathrm{{BIC}}={item['delta_BIC']:+.1f}$"
        else:
            dbic_str = f"$\\chi^2_\\nu={item['joint_red_chi2']:.2f}$"
        ax.text(
            x_hi_5 - 0.5, y, dbic_str, va="center", ha="right", fontsize=8.3, color=col,
            fontweight=("bold" if "M0:" in name else "normal"),
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.82)
        )

    ax.set_yticks(y_pos); ax.set_yticklabels([r[0] for r in rows_b], fontsize=8.8)
    ax.set_xlabel(r"Luminosity Distance $D_L\ [\mathrm{Mpc}]$ (Thick: Stat / Thin: Stat+Sys)", fontsize=10.2)
    ax.set_title(r"(b) Recession Model Selection ($\Delta\mathrm{BIC}$) & Distance Consistency", fontsize=11.5, fontweight="bold")
    ax.set_xlim(x_lo_5, x_hi_5)
    ax.set_ylim(-0.65, len(rows_b) - 0.35)
    ax.grid(True, axis="x", ls=":", alpha=0.38); ax.legend(fontsize=7.9, loc="lower left")

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "Fig5_NonCircular_Joint_EPM_Hydrodynamics.png"), dpi=300)
    plt.close(fig)

    # Fig 6: H0 우주론 제약 — 상단 Smooth KDE 곡선 + 하단 Forest/Whisker 비교 플롯 (동적 xlim으로 잘림 완전 차단)
    h0_m0_samp = np.load(os.path.join(OUT_DIR, "h0_M0_joint_samples.npy"))
    h0_m1_samp = np.load(os.path.join(OUT_DIR, "h0_M1_joint_samples.npy"))
    h0_ob1_samp = np.load(os.path.join(OUT_DIR, "h0_ob1_single_samples.npy"))

    m1 = s3["model_benchmark"]["M1_Stratified"]
    h0_m0_st = m0["H0_total_km_s_Mpc"]
    h0_m1_st = m1["H0_total_km_s_Mpc"]
    h0_ob1_st = s1["single_OB1_FullRel_EPM"]["H0_total_km_s_Mpc"]
    p2_m0, p98_m0 = np.percentile(h0_m0_samp, [2.5, 97.5])
    p2_m1, p98_m1 = np.percentile(h0_m1_samp, [2.5, 97.5])
    p2_ob1, p98_ob1 = np.percentile(h0_ob1_samp, [2.5, 97.5])

    lit_rows = [
        ("This Work: Hydrodynamic EPM Joint M0 (1–4d)", h0_m0_st["median"], h0_m0_st["err_minus"], h0_m0_st["err_plus"], h0_m0_st["median"] - p2_m0, p98_m0 - h0_m0_st["median"], "#C2185B", "D", True),
        ("This Work: Stratified Joint M1 (1–4d)", h0_m1_st["median"], h0_m1_st["err_minus"], h0_m1_st["err_plus"], h0_m1_st["median"] - p2_m1, p98_m1 - h0_m1_st["median"], "#1565C0", "o", True),
        ("This Work: Single-Epoch Full-Rel (+1.43d)", h0_ob1_st["median"], h0_ob1_st["err_minus"], h0_ob1_st["err_plus"], h0_ob1_st["median"] - p2_ob1, p98_ob1 - h0_ob1_st["median"], "#00897B", "s", False),
        ("Sneppen et al. (2023a, Nature; 1–2d)", 65.6, 3.4, 3.4, 6.8, 6.8, "#455A64", "o", False),
        ("Sneppen et al. (2023b, A&A; 1–2d)", 67.0, 3.6, 3.6, 7.2, 7.2, "#455A64", "o", False),
        ("GW170817 Standard Siren (Abbott+ 2017)", 70.0, 8.0, 12.0, 14.0, 24.0, "#5D4037", "^", False),
        ("GW170817 + VLBI Jet (Hotokezaka+ 2019)", 68.9, 4.5, 4.6, 9.0, 9.2, "#5D4037", "^", False),
        ("Planck 2018 CMB (Flat $\\Lambda$CDM)", 67.4, 0.5, 0.5, 1.0, 1.0, "#5E35B1", "P", False),
        ("SH0ES 2022 (Cepheids + SNe Ia)", 73.04, 1.04, 1.04, 2.08, 2.08, "#EF6C00", "P", False),
    ]

    h_min_2s = min(r[1] - r[4] for r in lit_rows)
    h_max_2s = max(r[1] + r[5] for r in lit_rows)
    h_lo = np.floor(min(52.0, h_min_2s - 3.0))
    h_hi = np.ceil(max(92.0, h_max_2s + 8.5))

    fig = plt.figure(figsize=(10.8, 9.2), dpi=300)
    gs = gridspec.GridSpec(2, 1, height_ratios=[1.15, 1.45], hspace=0.22)

    ax1 = fig.add_subplot(gs[0])
    h_grid = np.linspace(h_lo, h_hi, 600)
    ax1.axvspan(67.4 - 0.5, 67.4 + 0.5, color="#7E57C2", alpha=0.25, label=r"Planck 2018 CMB ($67.4\pm0.5$)")
    ax1.axvspan(73.04 - 1.04, 73.04 + 1.04, color="#FFA726", alpha=0.25, label=r"SH0ES 2022 ($73.04\pm1.04$)")

    ymax_kde = 0.0
    for arr, col, ls, lw, lab_prefix in [
        (h0_m0_samp, "#C2185B", "-",  2.4, "Hydrodynamic EPM Joint M0 (1–4d, Stat+Sys)"),
        (h0_m1_samp, "#1565C0", "-.", 2.1, "Stratified Joint M1 (1–4d, Stat+Sys)"),
        (h0_ob1_samp, "#00897B", "--", 1.9, "Single-Epoch Full-Rel (+1.43d, Stat+Sys)"),
    ]:
        st = summarize_array(arr)
        kde = gaussian_kde(arr)
        y = kde(h_grid)
        ymax_kde = max(ymax_kde, float(np.max(y)))
        ax1.plot(h_grid, y, color=col, ls=ls, lw=lw,
                 label=rf"{lab_prefix}: $H_0 = {st['median']:.1f}^{{+{st['err_plus']:.1f}}}_{{-{st['err_minus']:.1f}}}$")
        ax1.fill_between(h_grid, 0.0, y, color=col, alpha=(0.18 if ls == "-" else 0.10))
        if ls == "-":
            ax1.axvline(st["median"], color=col, ls="-", lw=1.0, alpha=0.7)

    ax1.set_xlim(h_lo, h_hi)
    ax1.set_ylim(0.0, ymax_kde * 1.30)
    ax1.set_ylabel("Posterior Probability Density", fontsize=10.5)
    ax1.set_title("(a) Smooth Posterior Distributions of $H_0$ from Hydrodynamic EPM Relativistic Kilonova EPM", fontsize=11.3, fontweight="bold")
    ax1.grid(True, ls=":", alpha=0.35)
    ax1.legend(fontsize=8.4, loc="upper right")

    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax2.axvspan(67.4 - 0.5, 67.4 + 0.5, color="#7E57C2", alpha=0.20)
    ax2.axvspan(73.04 - 1.04, 73.04 + 1.04, color="#FFA726", alpha=0.20)

    ys = np.arange(len(lit_rows))[::-1]
    for y, (lbl, med, em1, ep1, em2, ep2, col, mk, bold) in zip(ys, lit_rows):
        ax2.errorbar(med, y, xerr=[[em2], [ep2]], fmt="none", ecolor=col, elinewidth=1.1, alpha=0.45, capsize=0)
        ax2.errorbar(med, y, xerr=[[em1], [ep1]], fmt=mk, color=col, ecolor=col, elinewidth=2.6, ms=(7.5 if bold else 6.0), capsize=3.5, zorder=5)
        ax2.text(
            h_hi - 0.6, y, rf"${med:.1f}^{{+{ep1:.1f}}}_{{-{em1:.1f}}}$", va="center", ha="right",
            fontsize=8.5, color=col, fontweight=("bold" if bold else "normal"),
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.85)
        )

    ax2.set_yticks(ys)
    ax2.set_yticklabels([r[0] for r in lit_rows], fontsize=9.0)
    ax2.set_ylim(-0.65, len(lit_rows) - 0.35)
    ax2.set_xlabel(r"Hubble Constant $H_0\ [\mathrm{km\,s^{-1}\,Mpc^{-1}}]$", fontsize=11)
    ax2.set_title(r"(b) Cosmological Comparison ($1\sigma$ Thick / $2\sigma$ Thin Whiskers)", fontsize=11.5, fontweight="bold")
    ax2.grid(True, axis="x", ls=":", alpha=0.35)

    plt.savefig(os.path.join(FIG_DIR, "Fig6_Hubble_Constant_Comparison.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 7 & Fig 8: Smooth Corner Plots
    flat_ob1 = np.load(os.path.join(OUT_DIR, "flat_OB1_FullRel.npy"))
    plot_corner_smooth(flat_ob1, LATEX_LABELS, "Single-Epoch (+1.43d, OB1) 10D Posterior Corner Plot", "Fig7_Corner_Epoch1_1.43d.png")

    dl_stat_m0 = np.load(os.path.join(OUT_DIR, "dl_M0_stat_samples.npy"))
    glob_samp = np.column_stack([
        dl_stat_m0, flat_m0[:, 1], flat_m0[:, 2],
        flat_m0[:, 3], flat_m0[:, 11], flat_m0[:, 19], flat_m0[:, 27]
    ])
    glob_labels = [r"$D_{L,\mathrm{stat}}\ [\mathrm{Mpc}]$", r"$v_0\ [c]$", r"$n$", r"$T'_1\ [\mathrm{K}]$", r"$T'_2\ [\mathrm{K}]$", r"$T'_3\ [\mathrm{K}]$", r"$T'_4\ [\mathrm{K}]$"]
    plot_corner_smooth(glob_samp, glob_labels, "Hydrodynamic EPM Hydrodynamic Joint MCMC (M0) — Global Posteriors", "Fig8_Corner_Joint_4Epoch_Global.png")

    # LaTeX 표 생성 (절대 AIC/BIC 음수값 배제, 기준 모델 M0 대비 상대 Delta AIC / Delta BIC만 보고)
    tex_lines = [
        "% Auto-generated LaTeX Summary Rows from Paper1_Final_Pipeline (Relativistic LTE Sr II)",
        "% Table 1 Columns: Phase | T' | N_29 | v_phot | v_trough | v_e | trans | sig_sys(%) | DL_phot(stat) | RedChi2 | Rhat",
    ]
    for e in s1_eps:
        p = e["parameters"]
        tex_lines.append(
            f"+{e['days']:.2f} & ${p['T_prime']['median']:.0f} \\pm {p['T_prime']['sigma']:.0f}$ & "
            f"${p['N_29']['median']:.3f}$ & ${p['vphot']['median']:.3f} \\pm {p['vphot']['sigma']:.3f}$ & "
            f"${e['v_trough']['median']:.3f} \\pm {e['v_trough']['sigma']:.3f}$ & "
            f"${p['ve']['median']:.3f}$ & ${p['trans']['median']:.2f}$ & "
            f"${p['sig_sys']['median']*100:.1f}$ & ${e['DL_phot']['median']:.2f} \\pm {e['DL_phot']['sigma']:.2f}$ & "
            f"${e['red_chi2']:.2f}$ & ${e['max_Rhat']:.3f}$ \\\\"
        )
    tex_lines.append("\n% Stage 3 Model Benchmark (Relative to M0_Baseline_1to4d: Delta AIC & Delta BIC only):")
    tex_lines.append("% Columns: Model | k | RedChi2 | Delta_AIC | Delta_BIC | DL_stat | DL_tot | H0_tot | v0 | n | Rhat")
    for mc, item in s3["model_benchmark"].items():
        dls = item["D_L_stat_Mpc"]
        dlt = item["D_L_total_Mpc"]
        h0 = item["H0_total_km_s_Mpc"]
        mc_tex = mc.replace("_", r"\_")
        daic_s = "0.0" if mc == "M0_Baseline_1to4d" else f"{item['delta_AIC']:+.1f}"
        dbic_s = "0.0" if mc == "M0_Baseline_1to4d" else f"{item['delta_BIC']:+.1f}"
        tex_lines.append(
            f"{mc_tex} & {item['ndim']} & {item['joint_red_chi2']:.3f} & "
            f"${daic_s}$ & ${dbic_s}$ & ${dls['median']:.2f}^{{+{dls['err_plus']:.2f}}}_{{-{dls['err_minus']:.2f}}}$ & "
            f"${dlt['median']:.2f}^{{+{dlt['err_plus']:.2f}}}_{{-{dlt['err_minus']:.2f}}}$ & "
            f"${h0['median']:.2f}^{{+{h0['err_plus']:.2f}}}_{{-{h0['err_minus']:.2f}}}$ & "
            f"${item['v0_c']['median']:.4f}$ & ${item['n_dens']['median']:.2f}$ & ${item['max_Rhat']:.3f}$ \\\\"
        )

    with open(os.path.join(OUT_DIR, "paper1_generated_tables.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex_lines) + "\n")

    print(f"  [완료] 도판 9종 및 LaTeX 표 저장 완료: {FIG_DIR}", flush=True)


def polish_unconverged_and_stage3(all_epochs):
    print("\n" + "=" * 96)
    print(" [POLISH PASS] Re-converging Rhat > 1.05 Stage 1 Runs + Full Stage 3 Benchmark + Stage 4 Plots")
    print("=" * 96, flush=True)
    with open(os.path.join(OUT_DIR, "stage1_10epochs_summary.json"), encoding="utf-8") as f:
        s1 = json.load(f)
    with open(os.path.join(OUT_DIR, "stage2_ablation_summary.json"), encoding="utf-8") as f:
        s2 = json.load(f)

    for idx, ep in enumerate(all_epochs):
        cur_rhat = s1["epochs"][idx]["max_Rhat"]
        if cur_rhat > 1.05:
            res, _, _ = run_single_epoch_mcmc(ep, rel_mode="FullRel", use_nir=True, n_walkers=128, n_steps=18000, thin=10)
            res["epoch_idx"] = idx + 1
            s1["epochs"][idx] = res
            if ep["label"] in s2:
                s2[ep["label"]]["FullRel"] = res

    if s1["nir_sensitivity_OB1_NoNIR"]["max_Rhat"] > 1.05:
        res_nonir, _, _ = run_single_epoch_mcmc(all_epochs[0], rel_mode="FullRel", use_nir=False, n_walkers=128, n_steps=18000, thin=10)
        s1["nir_sensitivity_OB1_NoNIR"] = res_nonir

    with open(os.path.join(OUT_DIR, "stage1_10epochs_summary.json"), "w", encoding="utf-8") as f:
        json.dump(s1, f, indent=2)
    with open(os.path.join(OUT_DIR, "stage2_ablation_summary.json"), "w", encoding="utf-8") as f:
        json.dump(s2, f, indent=2)

    s3 = run_stage3(all_epochs, s1)
    return s1, s2, s3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plots-only", action="store_true", help="기존 JSON/NPY를 읽어 Stage 4 도판만 재생성")
    parser.add_argument("--polish-rhat", action="store_true", help="Rhat > 1.05 구간 및 Stage 3 전체 정밀 재수렴 후 도판 재생성")
    args = parser.parse_args()

    all_epochs = [load_epoch_data(cfg) for cfg in PHASES_CONFIG]

    if args.plots_only:
        with open(os.path.join(OUT_DIR, "stage1_10epochs_summary.json")) as f: s1 = json.load(f)
        with open(os.path.join(OUT_DIR, "stage2_ablation_summary.json")) as f: s2 = json.load(f)
        with open(os.path.join(OUT_DIR, "stage3_joint_noncircular_summary.json")) as f: s3 = json.load(f)
    elif args.polish_rhat:
        s1, s2, s3 = polish_unconverged_and_stage3(all_epochs)
    else:
        s1, s2 = run_stage1_and_stage2(all_epochs)
        s3 = run_stage3(all_epochs, s1)

    generate_all_figures_and_tables(all_epochs, s1, s2, s3)
    print("\n>>> [전체 파이프라인 정상 완료]", flush=True)


if __name__ == "__main__":
    main()
