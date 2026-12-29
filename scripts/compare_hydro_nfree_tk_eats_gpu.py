#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
compare_hydro_nfree_tk_eats_gpu.py
Hydro_nfree_p3fix (27D, p=3.0 고정, VLT/X-shooter OB1-OB4 동시 피팅)
  1) Current Relativistic BB (도플러 + 광행차, EATS 면적/냉각 미포함)
  2) TK-EATS-BB (정확한 후퇴 EATS 면적 + LTT 냉각 alpha_r = (1-k)/2 + ell/4)

실행 예:
  - 빠른 검증: python -u compare_hydro_nfree_tk_eats_gpu.py --quick
  - 본 실행  : python -u compare_hydro_nfree_tk_eats_gpu.py --mode both
  - 단일 모델: python -u compare_hydro_nfree_tk_eats_gpu.py --mode tk_eats --ell 1.0
"""

import argparse
import glob
import json
import os
import time
import numpy as np
import torch
import emcee
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import constants
from scipy.optimize import minimize

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float64

# 물리·우주론 상수
H_SI = float(constants.h)
C_SI = float(constants.c)
K_SI = float(constants.k)
HC_OVER_K = (H_SI * C_SI) / K_SI
TWO_HC2 = 2.0 * H_SI * (C_SI ** 2)
MPC_TO_CM = 3.085677581491367e24
MPC_TO_M = 3.085677581491367e22
DAY_TO_S = 86400.0
C_CGS = C_SI * 100.0
C_KM_S = C_SI * 1e-3

Z_COSMIC = 0.00986
SIG_Z_COSMIC = 0.00049
Q0 = -0.53
SIG_SYS_DL = 0.028
KAPPA_GRAY = 0.5  # cm^2 g^-1

# 에포크 및 Sr II 삼중항 설정
T_EPOCHS = np.array([1.427, 2.417, 3.413, 4.403], dtype=np.float64)
T0_D = float(T_EPOCHS[0])
EP_NAMES = ["OB1", "OB2", "OB3", "OB4"]
SRII_LAM = np.array([10036.65, 10327.311, 10914.887], dtype=np.float64)
SRII_WT  = np.array([0.16, 1.00, 0.72], dtype=np.float64)
P_FIXED = 3.0

# Gauss-Legendre 적분 노드 (연속광 32점, P Cygni 충격 매개변수 64점)
_xi32, _wi32 = np.polynomial.legendre.leggauss(32)
GL_X32 = torch.tensor(0.5 * (_xi32 + 1.0), device=DEVICE, dtype=DTYPE)
GL_W32 = torch.tensor(0.5 * _wi32, device=DEVICE, dtype=DTYPE)

_xi64, _wi64 = np.polynomial.legendre.leggauss(64)
GL_X64 = torch.tensor(0.5 * (_xi64 + 1.0), device=DEVICE, dtype=DTYPE)
GL_W64 = torch.tensor(0.5 * _wi64, device=DEVICE, dtype=DTYPE)

# 27D 파라미터 이름 및 Flat Prior 범위
# 전역 3개: [theta0_11, v0, n]
# 에포크별 6개 x 4: [T'_m, vmax_m, tau0_m, eta_m, A1_m, A2_m]
PARAM_NAMES = ["theta0_11", "v0", "n"]
for ep in EP_NAMES:
    PARAM_NAMES.extend([f"T_{ep}", f"vmax_{ep}", f"tau0_{ep}", f"eta_{ep}", f"A1_{ep}", f"A2_{ep}"])

PRIOR_LO = np.array([
    0.35, 0.18, 2.5,
    3800.0, 0.30, 0.20, 0.00, 0.00, 0.00,  # OB1
    2700.0, 0.24, 0.15, 0.00, 0.00, 0.00,  # OB2
    2200.0, 0.20, 0.10, 0.50, 0.00, 0.00,  # OB3
    2000.0, 0.18, 0.10, 2.00, 0.00, 0.00,  # OB4
], dtype=np.float64)

PRIOR_HI = np.array([
    1.50, 0.34, 14.0,
    5600.0, 0.54, 4.50, 1.50, 0.50, 0.80,  # OB1
    4200.0, 0.50, 4.50, 8.00, 0.60, 0.90,  # OB2
    3500.0, 0.45, 4.00, 18.0, 0.70, 1.00,  # OB3
    3200.0, 0.42, 4.00, 28.0, 0.80, 1.00,  # OB4
], dtype=np.float64)

INIT_THETA = np.array([
    0.72, 0.277, 5.32,
    4342.0, 0.45, 1.20, 0.25, 0.04, 0.04,  # OB1
    3323.0, 0.42, 1.00, 2.80, 0.18, 0.15,  # OB2
    2850.0, 0.34, 0.80, 8.50, 0.25, 0.22,  # OB3
    2600.0, 0.28, 0.55, 18.0, 0.28, 0.28,  # OB4
], dtype=np.float64)


# =====================================================================
# 1. X-shooter 데이터 로드 & 마스킹
# =====================================================================
def find_ob_paths():
    defaults = [
        "output/OB1_1.43d.dat",
        "output/OB2_2.42d.dat",
        "output/OB3_3.41d.dat",
        "output/OB4_4.40d.dat",
    ]
    paths = []
    for i, d in enumerate(defaults, start=1):
        if os.path.exists(d):
            paths.append(d)
        else:
            hits = sorted(glob.glob(f"**/*OB{i}*.dat", recursive=True))
            hits = [h for h in hits if "output_results" not in h and "venv" not in h]
            if not hits:
                raise FileNotFoundError(f"OB{i} 스펙트럼 파일을 찾을 수 없습니다: {d}")
            paths.append(hits[0])
    return paths


def load_xshooter_epoch(path, stride=10):
    arr = np.loadtxt(path)
    w = arr[:, 0].astype(np.float64)
    f = arr[:, 1].astype(np.float64)
    if np.nanmedian(w) < 3000.0:
        w *= 10.0

    err_obs = arr[:, 3].astype(np.float64) if arr.shape[1] >= 4 else np.zeros_like(f)
    mask = np.isfinite(w) & np.isfinite(f) & (w >= 4000.0) & (w <= 21500.0) & (f > 0.0)
    mask &= ~((w >= 5330.0) & (w <= 5740.0))    # 검출기 접합부
    mask &= ~((w >= 13100.0) & (w <= 14450.0))  # 텔루릭 1.4 um
    mask &= ~((w >= 17500.0) & (w <= 19250.0))  # 텔루릭 1.9 um

    w, f, err_obs = w[mask], f[mask], err_obs[mask]
    idx = np.argsort(w)
    w, f, err_obs = w[idx][::stride], f[idx][::stride], err_obs[idx][::stride]
    sig_eff = np.maximum(np.where(np.isfinite(err_obs), err_obs, 0.0), 0.05 * np.abs(f))
    return {
        "path": path,
        "w": w,
        "f": f,
        "sig": sig_eff,
        "w_aa_t": torch.tensor(w, device=DEVICE, dtype=DTYPE),
        "w_m_t": torch.tensor(w * 1e-10, device=DEVICE, dtype=DTYPE),
        "f_t": torch.tensor(f, device=DEVICE, dtype=DTYPE),
        "sig_t": torch.tensor(sig_eff, device=DEVICE, dtype=DTYPE),
    }


# =====================================================================
# 2. 연속광 모델 (Current BB vs. TK-EATS-BB)
# =====================================================================
@torch.no_grad()
def f_surf_current(wave_m_t, T_p, beta):
    bt = torch.tensor(float(np.clip(beta, 1e-5, 0.85)), device=DEVICE, dtype=DTYPE)
    gamma = torch.rsqrt(1.0 - bt ** 2)
    delta = gamma * (1.0 + bt * GL_X32)
    ang_w = gamma * ((GL_X32 + bt) / (delta ** 3)) * GL_W32
    x = torch.clamp(HC_OVER_K / (wave_m_t[:, None] * delta[None, :] * T_p), 1e-6, 700.0)
    b_lam = TWO_HC2 / ((wave_m_t[:, None] ** 5) * torch.expm1(x))
    return 2.0 * np.pi * torch.sum(b_lam * ang_w[None, :], dim=-1)


def solve_t_limb_bisect(b0, k, t_obs_d, t0_d=T0_D):
    lo, hi = float(t_obs_d), float(6.0 * t_obs_d)
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        bt = min(0.95, b0 * ((mid / t0_d) ** (-k)))
        if mid * (1.0 - (1.0 - k) * (bt ** 2)) - t_obs_d < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@torch.no_grad()
def f_surf_tk_eats(wave_m_t, T_loc_ep, beta0, t_obs_d, k, ell=1.0, t0_d=T0_D):
    """
    정확한 후퇴 동시도달면(EATS) 흑체복사:
      t_obs = t * [1 - mu * beta(t)],  beta(t) = beta0 * (t/t0)^(-k)
      alpha_r = (1 - k)/2 + ell/4
      T_loc_ep는 해당 에포크 t_obs_d에서의 고유 광구 온도(비교 일관성 유지)
    """
    b0 = float(np.clip(beta0, 1e-5, 0.80))
    k_c = float(np.clip(k, 0.0, 0.85))
    t_limb = solve_t_limb_bisect(b0, k_c, t_obs_d, t0_d)
    b_limb = min(0.95, b0 * ((t_limb / t0_d) ** (-k_c)))
    mu_min = (1.0 - k_c) * b_limb

    mu = mu_min + (1.0 - mu_min) * GL_X32
    dmu_w = (1.0 - mu_min) * GL_W32

    t_arr = t_obs_d / torch.clamp(1.0 - mu * b_limb, min=0.05)
    for _ in range(18):
        bt = torch.clamp(b0 * ((t_arr / t0_d) ** (-k_c)), 1e-6, 0.95)
        g_val = t_arr * (1.0 - mu * bt) - t_obs_d
        g_der = 1.0 - mu * (1.0 - k_c) * bt
        step = torch.clamp(g_val / torch.clamp(g_der, min=1e-4), -0.3 * t_arr, 0.3 * t_arr)
        t_arr = torch.clamp(t_arr - step, min=0.05 * t_obs_d)

    bt = torch.clamp(b0 * ((t_arr / t0_d) ** (-k_c)), 1e-6, 0.95)
    gamma = torch.rsqrt(1.0 - bt ** 2)
    delta = 1.0 / (gamma * (1.0 - mu * bt))

    alpha_r = 0.5 * (1.0 - k_c) + 0.25 * ell
    t_rat = t_arr / t_obs_d
    T_loc = T_loc_ep * (t_rat ** (-alpha_r))

    area_fac = (t_rat ** (2.0 * (1.0 - k_c))) * ((mu - (1.0 - k_c) * bt) / (1.0 - mu * (1.0 - k_c) * bt))
    ang_w = torch.clamp(area_fac, min=0.0) * dmu_w

    x = torch.clamp(HC_OVER_K / (wave_m_t[:, None] * delta[None, :] * T_loc[None, :]), 1e-6, 700.0)
    b_lam = TWO_HC2 / ((wave_m_t[:, None] ** 5) * torch.expm1(x))
    return 2.0 * np.pi * torch.sum(b_lam * ang_w[None, :], dim=-1)


# =====================================================================
# 3. Sr II 삼중항 소볼레프 P Cygni 선윤곽 (p=3.0 고정, 64점 GL)
# =====================================================================
@torch.no_grad()
def srii_pcygni_factor(wave_aa_t, v_phot, v_max, tau0, eta_em, p_idx=P_FIXED):
    vp = float(v_phot)
    vm = max(vp + 0.02, float(v_max))
    prof_abs = torch.zeros_like(wave_aa_t)
    prof_em = torch.zeros_like(wave_aa_t)

    b_grid = GL_X64 * vm
    bw_fac = (2.0 * b_grid * (GL_W64 * vm)) / (vp ** 2)

    for lam0, wt in zip(SRII_LAM, SRII_WT):
        vz = 1.0 - (wave_aa_t / lam0)
        r_sq = b_grid[None, :] ** 2 + vz[:, None] ** 2
        r_val = torch.sqrt(r_sq)

        in_disk = (b_grid[None, :] <= vp)
        valid_a = in_disk & (vz[:, None] > 0.0) & (r_val >= vp) & (r_val <= vm)
        tau_a = torch.where(valid_a, (tau0 * wt) * ((r_val / vp) ** (-p_idx)), torch.zeros_like(r_val))
        trans_a = torch.where(in_disk, torch.exp(-tau_a), torch.zeros_like(tau_a))
        prof_abs += torch.sum(trans_a * bw_fac[None, :], dim=-1) - 1.0

        occluded = (b_grid[None, :] < vp) & (vz[:, None] < 0.0)
        valid_e = (~occluded) & (r_val >= vp) & (r_val <= vm)
        tau_e = torch.where(valid_e, (tau0 * wt) * ((r_val / vp) ** (-p_idx)), torch.zeros_like(r_val))
        ratio_sq = torch.clamp((vp / torch.clamp(r_val, min=vp)) ** 2, 0.0, 1.0)
        W_r = 0.5 * (1.0 - torch.sqrt(1.0 - ratio_sq))
        em_term = W_r * (1.0 - torch.exp(-tau_e)) * bw_fac[None, :]
        prof_em += torch.sum(torch.where(valid_e, em_term, torch.zeros_like(em_term)), dim=-1)

    return torch.clamp(1.0 + prof_abs + eta_em * prof_em, min=0.05)


# =====================================================================
# 4. 27D Hydro_nfree_p3fix 우도 및 사전분포
# =====================================================================
def compute_model_epoch(ep_data, theta, m_idx, mode="current", ell=1.0):
    theta0_11, v0, n_idx = float(theta[0]), float(theta[1]), float(theta[2])
    k_idx = 2.0 / (n_idx - 1.0)
    t_m = float(T_EPOCHS[m_idx])
    t_rat = t_m / T0_D

    vp_m = v0 * (t_rat ** (-k_idx))
    N29_m = (theta0_11 ** 2) * (t_rat ** (2.0 * (1.0 - k_idx)))

    base = 3 + 6 * m_idx
    T_m, vmax_m, tau0_m, eta_m, A1_m, A2_m = [float(x) for x in theta[base:base + 6]]

    if mode == "current":
        f_surf = f_surf_current(ep_data["w_m_t"], T_m, vp_m)
    else:
        f_surf = f_surf_tk_eats(ep_data["w_m_t"], T_m, v0, t_obs_d=t_m, k=k_idx, ell=ell)

    f_cont = (N29_m * 1e-29) * f_surf
    pc_fac = srii_pcygni_factor(ep_data["w_aa_t"], vp_m, vmax_m, tau0_m, eta_m, p_idx=P_FIXED)

    w_aa_t = ep_data["w_aa_t"]
    g1 = A1_m * 1e-16 * torch.exp(-0.5 * ((w_aa_t - 15500.0) / 580.0) ** 2)
    g2 = A2_m * 1e-16 * torch.exp(-0.5 * ((w_aa_t - 20200.0) / 800.0) ** 2)
    return f_cont * pc_fac + g1 + g2


def make_log_prob(datasets, mode="current", ell=1.0):
    def log_prob(theta):
        if np.any(theta < PRIOR_LO) or np.any(theta > PRIOR_HI):
            return -np.inf

        theta0_11, v0, n_idx = float(theta[0]), float(theta[1]), float(theta[2])
        k_idx = 2.0 / (n_idx - 1.0)
        DL_mpc = (v0 * C_SI * (T0_D * DAY_TO_S)) / ((theta0_11 * 1e-11) * MPC_TO_M)
        if not (20.0 <= DL_mpc <= 75.0):
            return -np.inf

        chi2_tot = 0.0
        for m_idx, ep_data in enumerate(datasets):
            t_rat = float(T_EPOCHS[m_idx]) / T0_D
            vp_m = v0 * (t_rat ** (-k_idx))
            vmax_m = float(theta[3 + 6 * m_idx + 1])
            if vp_m < 0.05 or vp_m > 0.42 or vmax_m <= vp_m + 0.02:
                return -np.inf
            mod_t = compute_model_epoch(ep_data, theta, m_idx, mode=mode, ell=ell)
            r = (ep_data["f_t"] - mod_t) / ep_data["sig_t"]
            chi2_tot += float(torch.sum(r * r).item())

        return -0.5 * chi2_tot
    return log_prob


def split_rhat(chain_flat):
    """chain_flat shape: (n_steps, n_walkers, ndim)"""
    n_steps, n_walkers, ndim = chain_flat.shape
    half = n_steps // 2
    if half < 10:
        return np.full(ndim, np.nan)
    c1 = chain_flat[:half]
    c2 = chain_flat[half:2 * half]
    chains = np.concatenate([c1, c2], axis=1)  # (half, 2*n_walkers, ndim)
    m = chains.shape[1]
    n = chains.shape[0]
    means = chains.mean(axis=0)
    vars_ = chains.var(axis=0, ddof=1)
    W = vars_.mean(axis=0)
    B = n * means.var(axis=0, ddof=1)
    var_hat = ((n - 1.0) / n) * W + (1.0 / n) * B
    return np.sqrt(np.where(W > 0, var_hat / W, 1.0))


def run_two_phase_mcmc(datasets, mode, ell, n_walkers, n_p1, n_p2, burn_p2, thin):
    t_start = time.time()
    ndim = len(PARAM_NAMES)
    span = PRIOR_HI - PRIOR_LO
    log_prob = make_log_prob(datasets, mode=mode, ell=ell)

    print(f"\n==================================================================")
    print(f" [{mode.upper()}] 27D Hydro_nfree_p3fix | walkers={n_walkers}, p1={n_p1}, p2={n_p2}")
    print(f"==================================================================")

    # 1) Powell 초기 탐색 (간단히 80 iter 제한)
    res_opt = minimize(
        lambda x: -log_prob(x),
        INIT_THETA.copy(),
        method="Powell",
        options={"maxiter": 60, "maxfev": 400},
    )
    best0 = res_opt.x if np.isfinite(log_prob(res_opt.x)) else INIT_THETA.copy()
    print(f"  초기 MAP logP = {log_prob(best0):.2f} (v0={best0[1]:.3f}, n={best0[2]:.3f})")

    rng = np.random.default_rng(2026)
    gamma0 = 0.65 * 2.38 / np.sqrt(2.0 * ndim)
    moves = [
        (emcee.moves.DEMove(gamma0=gamma0), 0.7),
        (emcee.moves.StretchMove(a=1.5), 0.3),
    ]

    # 2) Phase 1 탐색 워밍업
    p1_init = np.clip(best0 + 0.004 * span * rng.standard_normal((n_walkers, ndim)), PRIOR_LO + 1e-6, PRIOR_HI - 1e-6)
    sampler1 = emcee.EnsembleSampler(n_walkers, ndim, log_prob, moves=moves)
    sampler1.run_mcmc(p1_init, n_p1, progress=False)

    lp1 = sampler1.get_log_prob()[n_p1 // 2:].reshape(-1)
    ch1 = sampler1.get_chain()[n_p1 // 2:].reshape(-1, ndim)
    keep = lp1 >= np.median(lp1)
    emp_std = np.maximum(ch1[keep].std(axis=0), 1e-4 * span)
    best_p1 = ch1[np.argmax(lp1)]
    print(f"  Phase 1 완료: Acc={sampler1.acceptance_fraction.mean():.3f} | best logP={lp1.max():.2f} | v0={best_p1[1]:.3f}, n={best_p1[2]:.3f}")

    # 3) Phase 2 재정렬 본 샘플링
    p2_init = np.clip(best_p1 + 0.55 * emp_std * rng.standard_normal((n_walkers, ndim)), PRIOR_LO + 1e-6, PRIOR_HI - 1e-6)
    sampler2 = emcee.EnsembleSampler(n_walkers, ndim, log_prob, moves=moves)
    sampler2.run_mcmc(p2_init, n_p2, progress=False)

    chain_post = sampler2.get_chain()[burn_p2:]
    rhat = split_rhat(chain_post)
    acc = float(sampler2.acceptance_fraction.mean())

    samples = sampler2.get_chain(discard=burn_p2, thin=thin, flat=True)
    lps = sampler2.get_log_prob(discard=burn_p2, thin=thin, flat=True)
    theta_best = samples[np.argmax(lps)]

    # 사후 물리량 환산
    th0, v0_s, n_s = samples[:, 0], samples[:, 1], samples[:, 2]
    k_s = 2.0 / (n_s - 1.0)
    DL_stat = (v0_s * C_SI * (T0_D * DAY_TO_S)) / ((th0 * 1e-11) * MPC_TO_M)
    rho0_s = (n_s - 1.0) / (KAPPA_GRAY * v0_s * C_CGS * (T0_D * DAY_TO_S))

    DL_tot = DL_stat * (1.0 + SIG_SYS_DL * rng.standard_normal(len(DL_stat)))
    zc = np.clip(Z_COSMIC + SIG_Z_COSMIC * rng.standard_normal(len(DL_stat)), 1e-4, None)
    H0_s = (C_KM_S * zc / DL_tot) * (1.0 + 0.5 * (1.0 - Q0) * zc)

    N_pix = sum(len(d["w"]) for d in datasets)
    chi2_best = -2.0 * float(lps.max())
    chi2_r = chi2_best / max(1, N_pix - ndim)
    bic = chi2_best + ndim * np.log(N_pix)

    def pct(arr):
        p16, p50, p84 = np.percentile(arr, [16, 50, 84])
        return float(p50), float(p84 - p50), float(p50 - p16)

    vp_ep = [pct(v0_s * ((float(t) / T0_D) ** (-k_s)))[0] for t in T_EPOCHS]
    T_ep = [pct(samples[:, 3 + 6 * m])[0] for m in range(4)]

    elapsed = time.time() - t_start
    summary = {
        "mode": mode,
        "ell": ell if mode == "tk_eats" else None,
        "elapsed_s": elapsed,
        "N_pix": N_pix,
        "ndim": ndim,
        "acc": acc,
        "rhat_med": float(np.nanmedian(rhat)),
        "rhat_max": float(np.nanmax(rhat)),
        "chi2": chi2_best,
        "chi2_r": chi2_r,
        "bic": bic,
        "DL_stat": pct(DL_stat),
        "DL_tot": pct(DL_tot),
        "H0": pct(H0_s),
        "n": pct(n_s),
        "k": pct(k_s),
        "v0": pct(v0_s),
        "rho0": pct(rho0_s),
        "v_phot_epochs": vp_ep,
        "T_epochs": T_ep,
        "theta_best": theta_best.tolist(),
    }

    print(f"  Phase 2 완료 ({elapsed/60:.1f} min): Acc={acc:.3f} | Rhat med={summary['rhat_med']:.3f}, max={summary['rhat_max']:.3f}")
    print(f"  chi2={chi2_best:.1f} (red={chi2_r:.3f}) | BIC={bic:.1f}")
    print(f"  D_L,tot = {summary['DL_tot'][0]:.2f} +{summary['DL_tot'][1]:.2f}/-{summary['DL_tot'][2]:.2f} Mpc")
    print(f"  H0      = {summary['H0'][0]:.1f} +{summary['H0'][1]:.1f}/-{summary['H0'][2]:.1f} km/s/Mpc")
    print(f"  n       = {summary['n'][0]:.3f} +{summary['n'][1]:.3f}/-{summary['n'][2]:.3f} | k={summary['k'][0]:.3f} | rho0={summary['rho0'][0]:.2e} g/cm^3")
    print(f"  v_phot  = {[round(x, 3) for x in vp_ep]}")
    print(f"  T' [K]  = {[round(x, 0) for x in T_ep]}")
    return summary, samples


def make_comparison_plot(datasets, results, out_png):
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), dpi=220)
    axes = axes.ravel()
    colors = {"current": "#B71C1C", "tk_eats": "#1B365D"}
    labels = {"current": "Current BB (no EATS)", "tk_eats": "TK-EATS-BB"}

    for m_idx, (ax, ep_data) in enumerate(zip(axes, datasets)):
        ax.plot(ep_data["w"], ep_data["f"] * 1e16, color="#78909C", lw=0.6, alpha=0.85, label="VLT/X-shooter")
        for res in results:
            mode = res["mode"]
            th = np.array(res["theta_best"], dtype=np.float64)
            ell = res["ell"] if res["ell"] is not None else 1.0
            mod = compute_model_epoch(ep_data, th, m_idx, mode=mode, ell=ell).cpu().numpy()
            ls = "--" if mode == "current" else "-"
            lbl = f"{labels[mode]} ($D_L={res['DL_tot'][0]:.1f}$, $T'={res['T_epochs'][m_idx]:.0f}$ K)"
            ax.plot(ep_data["w"], mod * 1e16, color=colors[mode], lw=1.6, ls=ls, label=lbl)

        ax.set_title(f"{EP_NAMES[m_idx]} (+{T_EPOCHS[m_idx]:.2f} d)", fontweight="bold")
        ax.set_xlim(4000, 21500)
        ax.set_xlabel(r"Rest Wavelength [$\mathrm{\AA}$]")
        ax.set_ylabel(r"$F_\lambda$ [$10^{-16}\ \mathrm{erg\,s^{-1}\,cm^{-2}\,\AA^{-1}}$]")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7.6, loc="upper right")

    plt.tight_layout()
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["both", "current", "tk_eats"], default="both")
    parser.add_argument("--ell", type=float, default=1.0, help="L_bol ~ t^-ell 감쇠 지수 (기본 1.0)")
    parser.add_argument("--stride", type=int, default=10, help="스펙트럼 서브샘플링 간격")
    parser.add_argument("--quick", action="store_true", help="빠른 동작 확인 모드")
    args = parser.parse_args()

    out_dir = os.path.join(os.getcwd(), "output_results", "Hydro_TK_EATS_Compare")
    os.makedirs(out_dir, exist_ok=True)

    ob_paths = find_ob_paths()
    datasets = [load_xshooter_epoch(p, stride=args.stride) for p in ob_paths]
    print(f"=== Device={DEVICE} | Loaded {[len(d['w']) for d in datasets]} pts (total={sum(len(d['w']) for d in datasets)}) ===")

    if args.quick:
        n_walkers, n_p1, n_p2, burn_p2, thin = 64, 250, 600, 200, 2
    else:
        n_walkers, n_p1, n_p2, burn_p2, thin = 128, 2500, 7500, 2500, 5

    modes = ["current", "tk_eats"] if args.mode == "both" else [args.mode]
    results = []
    for m in modes:
        summary, samples = run_two_phase_mcmc(datasets, m, args.ell, n_walkers, n_p1, n_p2, burn_p2, thin)
        results.append(summary)
        np.save(os.path.join(out_dir, f"samples_{m}.npy"), samples)

    with open(os.path.join(out_dir, "summary_compare.json"), "w", encoding="utf-8") as fp:
        json.dump(results, fp, indent=2)

    if len(results) == 2:
        r0, r1 = results[0], results[1]
        print("\n=== [최종 비교: TK-EATS-BB - Current BB] ===")
        print(f"  ΔD_L,tot = {r1['DL_tot'][0] - r0['DL_tot'][0]:+.2f} Mpc  ({r0['DL_tot'][0]:.2f} -> {r1['DL_tot'][0]:.2f})")
        print(f"  ΔH0      = {r1['H0'][0] - r0['H0'][0]:+.1f} km/s/Mpc  ({r0['H0'][0]:.1f} -> {r1['H0'][0]:.1f})")
        print(f"  Δn       = {r1['n'][0] - r0['n'][0]:+.3f}  ({r0['n'][0]:.3f} -> {r1['n'][0]:.3f})")
        print(f"  ΔBIC     = {r1['bic'] - r0['bic']:+.1f}  ({r0['bic']:.1f} -> {r1['bic']:.1f})")
        print(f"  ΔT' [K]  = {[round(t1 - t0, 0) for t0, t1 in zip(r0['T_epochs'], r1['T_epochs'])]}")

    out_png = os.path.join(out_dir, "Fig_Hydro_Current_vs_TKEATS.png")
    make_comparison_plot(datasets, results, out_png)
    print(f"\n--> 완료! 결과 저장: {out_dir}")


if __name__ == "__main__":
    main()
