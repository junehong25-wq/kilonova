#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_conv_p_tests_gpu.py
AT2017gfo 조인트 MCMC 수렴 안정화 & p 사전분포/고정 민감도 비교 (100% PyTorch CUDA GPU)
- 64점 GL 충격 매개변수 적분 + 24점 연속광 적분 + n_grid=320 고해상도 격자
- 2단계 샘플링 (Phase 1 탐색 2500 -> 최상위 우도 기반 공분산 재정렬 -> Phase 2 본 샘플링 7500)
- 6종 대조 실험:
  1) Hydro_n5_p3fix       (26D, n=5.0 fixed, p=3.0 fixed)
  2) Hydro_nfree_p3fix    (27D, n free,      p=3.0 fixed)
  3) Hydro_nfree_pprior   (28D, n free,      p ~ N(3.0, 0.5^2))
  4) Hydro_nfree_pfree    (28D, n free,      p in [1.5, 8.0] flat)
  5) SharedDL_1to3d_p3fix (22D, Days 1-3,    p=3.0 fixed)
  6) SharedDL_1to4d_p3fix (29D, Days 1-4,    p=3.0 fixed)
"""

import os
import ssl
import json
import time
import shutil
import warnings
import urllib.request

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import constants
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
import emcee

warnings.filterwarnings("ignore")

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU를 찾을 수 없습니다. GPU 서버 환경을 확인하세요.")

DEVICE = torch.device("cuda")
DTYPE = torch.float64
TRAPZ = np.trapezoid

# =====================================================================
# 1. 물리·우주론 상수 및 고해상도 Gauss-Legendre 노드
# =====================================================================
H_SI = float(constants.h)
C_SI = float(constants.c)
K_SI = float(constants.k)
HC_OVER_K = (H_SI * C_SI) / K_SI
TWO_HC2 = 2.0 * H_SI * (C_SI ** 2)
C_CGS = 29979245800.0
MPC_TO_CM = 3.085677581491367e24

T0_DAYS = 1.427
T0_SEC = T0_DAYS * 86400.0
KAPPA_FIDUCIAL = 0.5  # [cm^2 g^-1]

SR_LINES_AA = (10036.65, 10327.311, 10914.887)
SR_GF_WEIGHTS = (1.0 / 13.8, 8.1 / 13.8, 4.7 / 13.8)
SR_EMIT_WEIGHTS = (0.12, 1.00, 0.15)
NIR_C1, NIR_S1 = 15500.0, 580.0
NIR_C2, NIR_S2 = 20200.0, 800.0

SIGMA_SYS_DL = 0.0280
Z_COSMIC_MEAN = 0.00986
Z_COSMIC_ERR = 0.00049
Q0_DECEL = -0.53

# 수렴 안정화 파라미터
SUBSAMPLE_STEP = 5
N_WALKERS = 128          # >= 4 * ndim (29D 기준 4.4배)
PHASE1_STEPS = 2500      # 탐색 워밍업
PHASE2_STEPS = 15000      # 본 샘플링
PHASE2_BURN = 2500       # 본 샘플링 번인
THIN_STEP = 5
N_LINE_GRID = 640        # dlam ~ 29 AA

# 24점 연속광 / 64점 선 복사전달 구적 노드 (미세 계단식 요동 완화)
_xi24, _wi24 = np.polynomial.legendre.leggauss(24)
GL_MU_N = torch.tensor(0.5 * (_xi24 + 1.0), device=DEVICE, dtype=DTYPE)
GL_MU_W = torch.tensor(0.5 * _wi24, device=DEVICE, dtype=DTYPE)

_xi64, _wi64 = np.polynomial.legendre.leggauss(128)
GL_P_N = torch.tensor(0.5 * (_xi64 + 1.0), device=DEVICE, dtype=DTYPE)
GL_P_W = torch.tensor(0.5 * _wi64, device=DEVICE, dtype=DTYPE)

NIR_M_T = torch.tensor([NIR_C1 * 1e-10, NIR_C2 * 1e-10], device=DEVICE, dtype=DTYPE)

PHASES = [
    {
        "label": "Phase +1.43d (OB1)",
        "short": "OB1",
        "days": 1.427,
        "url": "https://sid.erda.dk/share_redirect/df1fMhon6Z/dereddened%2Bderedshifted_spectra/AT2017gfo_ENGRAVE_v1.0_XSHOOTER_MJD-57983.969_Phase%2B1.43d_deredz.dat",
        "file": "OB1_1.43d.dat",
        # [T', v_phot, v_max, tau0, eta_em, A1, A2]
        "p_init_ep": [4430.0, 0.258, 0.435, 1.15, 0.02, 0.10, 0.36],
        "bounds_ep": [
            (3800.0, 5600.0),
            (0.18, 0.34),
            (0.30, 0.54),
            (0.20, 4.50),
            (0.00, 1.50),
            (0.00, 0.50),
            (0.00, 0.80),
        ],
    },
    {
        "label": "Phase +2.42d (OB2)",
        "short": "OB2",
        "days": 2.417,
        "url": "https://sid.erda.dk/share_redirect/df1fMhon6Z/dereddened%2Bderedshifted_spectra/AT2017gfo_ENGRAVE_v1.0_XSHOOTER_MJD-57984.969_Phase%2B2.42d_deredz.dat",
        "file": "OB2_2.42d.dat",
        "p_init_ep": [3360.0, 0.205, 0.380, 1.00, 2.50, 0.22, 0.35],
        "bounds_ep": [
            (2700.0, 4200.0),
            (0.14, 0.29),
            (0.26, 0.65),
            (0.20, 5.00),
            (0.00, 6.00),
            (0.00, 0.60),
            (0.00, 0.85),
        ],
    },
    {
        "label": "Phase +3.41d (OB3)",
        "short": "OB3",
        "days": 3.413,
        "url": "https://sid.erda.dk/share_redirect/df1fMhon6Z/dereddened%2Bderedshifted_spectra/AT2017gfo_ENGRAVE_v1.0_XSHOOTER_MJD-57985.974_Phase%2B3.41d_deredz.dat",
        "file": "OB3_3.41d.dat",
        "p_init_ep": [2920.0, 0.172, 0.295, 0.90, 5.50, 0.28, 0.51],
        "bounds_ep": [
            (2200.0, 3500.0),
            (0.11, 0.25),
            (0.22, 0.65),
            (0.20, 6.00),
            (0.50, 12.0),
            (0.00, 0.70),
            (0.00, 0.90),
        ],
    },
    {
        "label": "Phase +4.40d (OB4)",
        "short": "OB4",
        "days": 4.403,
        "url": "https://sid.erda.dk/share_redirect/df1fMhon6Z/dereddened%2Bderedshifted_spectra/AT2017gfo_ENGRAVE_v1.0_XSHOOTER_MJD-57986.974_Phase%2B4.40d_deredz.dat",
        "file": "OB4_4.40d.dat",
        "p_init_ep": [2640.0, 0.152, 0.260, 0.45, 16.5, 0.26, 0.42],
        "bounds_ep": [
            (2000.0, 3200.0),
            (0.09, 0.22),
            (0.18, 0.42),
            (0.10, 4.00),
            (2.00, 28.0),
            (0.00, 0.80),
            (0.00, 1.00),
        ],
    },
]


def load_clean_spectrum(url, local_path):
    os.makedirs(os.path.dirname(os.path.abspath(local_path)), exist_ok=True)
    fname = os.path.basename(local_path)

    if not os.path.exists(local_path):
        for sdir in [os.getcwd(), os.path.join(os.getcwd(), "data"), os.path.join(os.getcwd(), "output_results")]:
            if not os.path.isdir(sdir):
                continue
            found = False
            for root, _, files in os.walk(sdir):
                if fname in files:
                    shutil.copy(os.path.join(root, fname), local_path)
                    found = True
                    break
            if found:
                break

        if not os.path.exists(local_path):
            ctx = ssl.create_default_context()
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, context=ctx, timeout=60) as resp, open(local_path, "wb") as out_f:
                out_f.write(resp.read())

    df = pd.read_csv(local_path, sep=r"\s+", comment="#", header=None, on_bad_lines="skip")
    wave_raw = pd.to_numeric(df[0], errors="coerce").values
    flux_raw = pd.to_numeric(df[1], errors="coerce").values
    err_raw = pd.to_numeric(df[3], errors="coerce").values

    valid = np.isfinite(wave_raw) & np.isfinite(flux_raw) & np.isfinite(err_raw) & (flux_raw > 0)
    wave, flux, err = wave_raw[valid], flux_raw[valid], err_raw[valid]
    if wave.max() < 3000.0:
        wave = wave * 10.0

    mask = (
        (wave >= 4000.0) & (wave <= 21500.0)
        & ~((wave > 13100.0) & (wave < 14450.0))
        & ~((wave > 17500.0) & (wave < 19250.0))
        & ~((wave > 5330.0) & (wave < 5740.0))
    )
    return wave[mask], flux[mask], err[mask], wave, flux


# =====================================================================
# 2. GPU 복사전달 엔진 (n_p=64, n_grid=320)
# =====================================================================
@torch.no_grad()
def calc_f_surf_batch_gpu(wave_m_t, T_p, beta_phot, k_eats=0.463, ell_eats=1.0):
    """TK-EATS-BB v2 GPU 배치 구현 (동적 k 텐서 + 정점 기준 정규화 u_rel = u / u_apex, 출력 shape: (K, W))"""
    b0 = torch.clamp(beta_phot, 1e-5, 0.85)
    if torch.is_tensor(k_eats):
        k_c = torch.clamp(k_eats, 0.05, 0.85)
    else:
        k_c = torch.full_like(b0, float(k_eats))
    k_col = k_c[:, None]
    one_m_k = 1.0 - k_c
    one_m_k_col = 1.0 - k_col

    # 1) 림 시점 u_limb (벡터화 이분법)
    lo = torch.ones_like(b0)
    hi = torch.full_like(b0, 6.0)
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        bt_mid = torch.clamp(b0 * (mid ** (-k_c)), 1e-6, 0.95)
        val = mid * (1.0 - one_m_k * (bt_mid ** 2)) - 1.0
        lo = torch.where(val < 0.0, mid, lo)
        hi = torch.where(val < 0.0, hi, mid)
    u_limb = 0.5 * (lo + hi)
    b_limb = torch.clamp(b0 * (u_limb ** (-k_c)), 1e-6, 0.95)
    mu_min = one_m_k * b_limb  # (K,)

    # 2) Gauss-Legendre 각도 격자 [mu_min, 1.0]
    gl_x = GL_MU_N
    gl_w = GL_MU_W

    mu = mu_min[:, None] + (1.0 - mu_min[:, None]) * gl_x[None, :]        # (K, M)
    dmu_w = (1.0 - mu_min[:, None]) * gl_w[None, :]                       # (K, M)

    # 3) Newton-Raphson: u * [1 - mu * b0 * u^(-k)] = 1
    u_arr = 1.0 / torch.clamp(1.0 - mu * b_limb[:, None], min=0.05)
    b0_col = b0[:, None]
    for _ in range(14):
        bt = torch.clamp(b0_col * (u_arr ** (-k_col)), 1e-6, 0.95)
        g_val = u_arr * (1.0 - mu * bt) - 1.0
        g_der = 1.0 - mu * one_m_k_col * bt
        step = torch.clamp(g_val / torch.clamp(g_der, min=1e-4), -0.3 * u_arr, 0.3 * u_arr)
        u_arr = torch.clamp(u_arr - step, min=0.05)

    # 4) 정점(mu = 1.0) 방출 시점 u_apex 계산 및 상대 시간 u_rel = u / u_apex 정규화
    u_apex = 1.0 / torch.clamp(1.0 - b_limb, min=0.05)
    for _ in range(14):
        bt_a = torch.clamp(b0 * (u_apex ** (-k_c)), 1e-6, 0.95)
        g_val_a = u_apex * (1.0 - bt_a) - 1.0
        g_der_a = 1.0 - one_m_k * bt_a
        step_a = torch.clamp(g_val_a / torch.clamp(g_der_a, min=1e-4), -0.3 * u_apex, 0.3 * u_apex)
        u_apex = torch.clamp(u_apex - step_a, min=0.05)

    u_rel = torch.clamp(u_arr / u_apex[:, None], min=0.05, max=1.05)      # (K, M): limb < 1, apex = 1

    bt = torch.clamp(b0_col * (u_arr ** (-k_col)), 1e-6, 0.95)
    gamma = torch.rsqrt(1.0 - bt ** 2)
    delta = 1.0 / (gamma * (1.0 - mu * bt))                               # (K, M)

    alpha_r = 0.5 * one_m_k_col + 0.25 * float(ell_eats)
    T_loc = T_p[:, None] * (u_rel ** (-alpha_r))                          # (K, M)

    area_fac = (u_arr ** (2.0 * one_m_k_col)) * ((mu - one_m_k_col * bt) / torch.clamp(1.0 - mu * one_m_k_col * bt, min=1e-4))
    ang_w = torch.clamp(area_fac, min=0.0) * dmu_w                        # (K, M)

    denom_t = delta[:, None, :] * T_loc[:, None, :]                       # (K, 1, M)
    x = torch.clamp(HC_OVER_K / (wave_m_t[None, :, None] * denom_t), 1e-6, 700.0)
    b_lam = TWO_HC2 / ((wave_m_t[None, :, None] ** 5) * torch.expm1(x))
    return 2.0 * np.pi * torch.sum(b_lam * ang_w[:, None, :], dim=-1)

@torch.no_grad()
def calc_single_line_powerlaw_gpu(wave_aa_t, lam0_aa, T_p, beta_phot, beta_max, tau0_k, p_idx, n_grid=N_LINE_GRID, k_eats=0.463):
    K = T_p.shape[0]
    lam0_m = lam0_aa * 1e-10
    lam_min = lam0_aa * 0.55
    lam_max = lam0_aa * 1.45
    lam_grid = torch.linspace(lam_min, lam_max, n_grid, device=DEVICE, dtype=DTYPE)
    dlam = (lam_max - lam_min) / (n_grid - 1)

    A = (lam_grid / lam0_aa) ** 2
    A_3d = A[None, :, None]

    f_surf_grid = calc_f_surf_batch_gpu(lam_grid * 1e-10, T_p, beta_phot, k_eats=k_eats)
    x0 = torch.clamp(HC_OVER_K / (lam0_m * T_p), 1e-6, 700.0)
    b_lam0 = TWO_HC2 / ((lam0_m ** 5) * torch.expm1(x0))
    D_beam = (A[None, :] ** (-2.5)) * b_lam0[:, None] / torch.clamp(f_surf_grid / np.pi, min=1e-35)

    bph_1d = beta_phot[:, None, None]
    bm_1d = beta_max[:, None, None]
    tau_1d = tau0_k[:, None, None]
    p_1d = p_idx[:, None, None]

    # 내부 광구 원반
    bp_in = bph_1d * GL_P_N[None, None, :]
    dp_in = bph_1d * GL_P_W[None, None, :]
    disc_in = 1.0 - (1.0 + A_3d) * (1.0 - A_3d * (1.0 - bp_in ** 2))
    bz_in = (1.0 - torch.sqrt(torch.clamp(disc_in, min=0.0))) / (1.0 + A_3d)
    br_in = torch.sqrt(bp_in ** 2 + bz_in ** 2)
    bz_front = torch.sqrt(torch.clamp(bph_1d ** 2 - bp_in ** 2, min=0.0))

    act_in = (disc_in >= 0.0) & (br_in >= bph_1d) & (br_in <= bm_1d) & (br_in < 0.999) & (bz_in >= bz_front)
    br_in_s = torch.where(act_in, br_in, bph_1d)
    mu_in = bz_in / br_in_s
    gam_in = torch.rsqrt(1.0 - br_in_s ** 2)
    tau_rad_in = tau_1d * ((br_in_s / bph_1d) ** (-p_1d))
    num_in = (1.0 - mu_in * br_in_s) ** 2
    den_in = gam_in * (1.0 - mu_in * br_in_s - (br_in_s ** 2) * (1.0 - mu_in ** 2))
    tau_sob_in = torch.where(den_in <= 1e-8, torch.full_like(den_in, 1e6), tau_rad_in * (num_in / torch.clamp(den_in, min=1e-8)))

    mu_ph_in = torch.sqrt(torch.clamp(1.0 - (bph_1d / br_in_s) ** 2, min=0.0))
    b_rel_in = (br_in_s - bph_1d) / (1.0 - br_in_s * bph_1d)
    W_in = torch.clamp(0.5 * (1.0 - (mu_ph_in - b_rel_in) / (1.0 - b_rel_in * mu_ph_in)), 0.0, 1.0)
    T_ltt_in = (1.0 + torch.clamp(bz_in - bz_front, min=0.0)) ** (-0.5)
    S_in = W_in * T_ltt_in * D_beam[:, :, None]

    ex_in = torch.exp(-torch.clamp(tau_sob_in, max=50.0))
    I_in = torch.where(act_in, ex_in + S_in * (1.0 - ex_in), torch.ones_like(ex_in))
    sum_in = torch.sum(I_in * bp_in * dp_in, dim=-1)

    # 외곽 림
    span_out = torch.clamp(bm_1d - bph_1d, min=1e-5)
    bp_out = bph_1d + span_out * GL_P_N[None, None, :]
    dp_out = span_out * GL_P_W[None, None, :]
    disc_out = 1.0 - (1.0 + A_3d) * (1.0 - A_3d * (1.0 - bp_out ** 2))
    bz_out = (1.0 - torch.sqrt(torch.clamp(disc_out, min=0.0))) / (1.0 + A_3d)
    br_out = torch.sqrt(bp_out ** 2 + bz_out ** 2)

    act_out = (disc_out >= 0.0) & (br_out >= bph_1d) & (br_out <= bm_1d) & (br_out < 0.999)
    br_out_s = torch.where(act_out, br_out, bph_1d)
    mu_out = bz_out / br_out_s
    gam_out = torch.rsqrt(1.0 - br_out_s ** 2)
    tau_rad_out = tau_1d * ((br_out_s / bph_1d) ** (-p_1d))
    num_out = (1.0 - mu_out * br_out_s) ** 2
    den_out = gam_out * (1.0 - mu_out * br_out_s - (br_out_s ** 2) * (1.0 - mu_out ** 2))
    tau_sob_out = torch.where(den_out <= 1e-8, torch.full_like(den_out, 1e6), tau_rad_out * (num_out / torch.clamp(den_out, min=1e-8)))

    mu_ph_out = torch.sqrt(torch.clamp(1.0 - (bph_1d / br_out_s) ** 2, min=0.0))
    b_rel_out = (br_out_s - bph_1d) / (1.0 - br_out_s * bph_1d)
    W_out = torch.clamp(0.5 * (1.0 - (mu_ph_out - b_rel_out) / (1.0 - b_rel_out * mu_ph_out)), 0.0, 1.0)
    T_ltt_out = (1.0 + torch.clamp(-bz_out, min=0.0)) ** (-0.5)
    S_out = W_out * T_ltt_out * D_beam[:, :, None]

    ex_out = torch.exp(-torch.clamp(tau_sob_out, max=50.0))
    I_out = torch.where(act_out, S_out * (1.0 - ex_out), torch.zeros_like(ex_out))
    sum_out = torch.sum(I_out * bp_out * dp_out, dim=-1)

    prof_grid = (sum_in + sum_out) / torch.clamp(0.5 * (beta_phot[:, None] ** 2), min=1e-12)

    u = (wave_aa_t[None, :] - lam_min) / dlam
    idx0 = torch.clamp(torch.floor(u).long(), 0, n_grid - 2)
    alpha = torch.clamp(u - idx0.to(DTYPE), 0.0, 1.0)
    idx0_exp = idx0.expand(K, -1)
    y0 = torch.gather(prof_grid, 1, idx0_exp)
    y1 = torch.gather(prof_grid, 1, idx0_exp + 1)
    return y0 + alpha * (y1 - y0)


@torch.no_grad()
def synthesize_batch_gpu(wave_aa_t, wave_m_t, T_p, N_29, v_phot, v_max, tau0, eta_em, p_idx, amp1, amp2, k_eats=0.463):
    W = wave_aa_t.shape[0]
    all_wave_m = torch.cat([wave_m_t, NIR_M_T], dim=0)
    f_surf_all = calc_f_surf_batch_gpu(all_wave_m, T_p, v_phot, k_eats=k_eats)
    scale = N_29[:, None] * 1e-29
    f_cont = scale * f_surf_all[:, :W]
    f_c1 = scale * f_surf_all[:, W:W + 1]
    f_c2 = scale * f_surf_all[:, W + 1:W + 2]

    beta_max = torch.clamp(v_max, max=0.95)
    abs_prod = torch.ones_like(f_cont)
    emit_sum = torch.zeros_like(f_cont)
    for k in range(3):
        f_k = calc_single_line_powerlaw_gpu(
            wave_aa_t, SR_LINES_AA[k], T_p, v_phot, beta_max,
            SR_GF_WEIGHTS[k] * tau0, p_idx, k_eats=k_eats
        )
        abs_prod = abs_prod * torch.clamp(f_k, max=1.0)
        emit_sum = emit_sum + SR_EMIT_WEIGHTS[k] * torch.clamp(f_k - 1.0, min=0.0)

    m_pcyg = abs_prod + eta_em[:, None] * emit_sum
    w_row = wave_aa_t[None, :]
    nir_add = (
        amp1[:, None] * f_c1 * torch.exp(-0.5 * ((w_row - NIR_C1) / NIR_S1) ** 2)
        + amp2[:, None] * f_c2 * torch.exp(-0.5 * ((w_row - NIR_C2) / NIR_S2) ** 2)
    )
    return f_cont * m_pcyg + nir_add, f_cont, m_pcyg


# =====================================================================
# 3. 모델 래퍼 (명시적 인덱스 self.n_col, self.p_col 사용)
# =====================================================================
class HydroJointGPUModel:
    def __init__(self, datasets, phase_indices, fixed_n=None, p_mode="fixed", fixed_p=3.0, p_prior_mean=3.0, p_prior_sig=0.5):
        self.datasets = [datasets[i] for i in phase_indices]
        self.phase_indices = phase_indices
        self.n_epochs = len(self.datasets)
        self.days_arr = np.array([d["days"] for d in self.datasets], dtype=np.float64)
        self.fixed_n = fixed_n
        self.p_mode = p_mode
        self.fixed_p = fixed_p
        self.p_prior_mean = p_prior_mean
        self.p_prior_sig = p_prior_sig

        bounds = [(0.35, 1.50), (0.18, 0.34)]
        param_names = ["theta0_11", "v0"]
        col = 2
        if fixed_n is None:
            self.n_col = col
            bounds.append((2.5, 14.0))
            param_names.append("n_idx")
            col += 1
        else:
            self.n_col = None

        if p_mode == "free":
            self.p_col = col
            bounds.append((1.5, 8.0))
            param_names.append("p_idx")
            col += 1
        elif p_mode == "prior":
            self.p_col = col
            bounds.append((1.5, 6.5))
            param_names.append("p_idx")
            col += 1
        else:
            self.p_col = None

        self.ep_offset = col
        for idx in phase_indices:
            sh = PHASES[idx]["short"]
            b = PHASES[idx]["bounds_ep"]
            bounds.extend([b[0], b[2], b[3], b[4], b[5], b[6]])
            param_names.extend([f"T_{sh}", f"vmax_{sh}", f"tau0_{sh}", f"eta_{sh}", f"A1_{sh}", f"A2_{sh}"])

        self.bounds = np.array(bounds, dtype=np.float64)
        self.low, self.high = self.bounds[:, 0], self.bounds[:, 1]
        self.ndim = len(self.bounds)
        self.param_names = param_names

        self.wave_aa_t = [torch.tensor(d["wave"], device=DEVICE, dtype=DTYPE) for d in self.datasets]
        self.wave_m_t = [torch.tensor(d["wave"] * 1e-10, device=DEVICE, dtype=DTYPE) for d in self.datasets]
        self.flux_t = [torch.tensor(d["flux"], device=DEVICE, dtype=DTYPE) for d in self.datasets]
        self.inv_var_t = [torch.tensor(1.0 / (d["err"] ** 2), device=DEVICE, dtype=DTYPE) for d in self.datasets]

    def log_prior_1d(self, th):
        if np.any(th < self.low) or np.any(th > self.high):
            return -np.inf
        th0_11, v0 = th[0], th[1]
        n_idx = th[self.n_col] if self.n_col is not None else float(self.fixed_n)
        k_exp = 2.0 / (n_idx - 1.0)
        t_rat = self.days_arr / T0_DAYS
        vp_arr = v0 * (t_rat ** (-k_exp))
        ep_all = th[self.ep_offset:].reshape(self.n_epochs, 6)
        if np.any(vp_arr < 0.05) or np.any(vp_arr > 0.42):
            return -np.inf
        if np.any(ep_all[:, 1] <= vp_arr + 0.02):
            return -np.inf
        dl_mpc = (v0 * C_CGS * T0_SEC) / (th0_11 * 1e-11) / MPC_TO_CM
        if not (20.0 <= dl_mpc <= 75.0):
            return -np.inf
        lp = 0.0
        if self.p_mode == "prior":
            p_val = th[self.p_col]
            lp += -0.5 * ((p_val - self.p_prior_mean) / self.p_prior_sig) ** 2
        return lp

    @torch.no_grad()
    def log_prob_batch(self, theta_2d):
        n_w = theta_2d.shape[0]
        out_lp = np.full(n_w, -np.inf, dtype=np.float64)
        valid_idx, valid_rows = [], []
        for i in range(n_w):
            lp = self.log_prior_1d(theta_2d[i])
            if np.isfinite(lp):
                out_lp[i] = lp
                valid_idx.append(i)
                valid_rows.append(theta_2d[i])
        if not valid_idx:
            return out_lp

        th = torch.tensor(np.asarray(valid_rows, dtype=np.float64), device=DEVICE, dtype=DTYPE)
        n_v = th.shape[0]
        th0_11, v0 = th[:, 0], th[:, 1]
        n_idx = th[:, self.n_col] if self.n_col is not None else torch.full((n_v,), float(self.fixed_n), device=DEVICE, dtype=DTYPE)
        p_idx = th[:, self.p_col] if self.p_col is not None else torch.full((n_v,), float(self.fixed_p), device=DEVICE, dtype=DTYPE)

        k_exp = 2.0 / (n_idx - 1.0)
        ep_all = th[:, self.ep_offset:].view(n_v, self.n_epochs, 6)
        total_ll = torch.zeros(n_v, device=DEVICE, dtype=DTYPE)

        for m in range(self.n_epochs):
            t_rat = float(self.days_arr[m] / T0_DAYS)
            vp_m = v0 * (t_rat ** (-k_exp))
            n29_m = (th0_11 ** 2) * (t_rat ** (2.0 * (1.0 - k_exp)))
            f_mod, _, _ = synthesize_batch_gpu(
                self.wave_aa_t[m], self.wave_m_t[m],
                ep_all[:, m, 0], n29_m, vp_m, ep_all[:, m, 1],
                ep_all[:, m, 2], ep_all[:, m, 3], p_idx,
                ep_all[:, m, 4], ep_all[:, m, 5], k_eats=k_exp)
            diff = self.flux_t[m][None, :] - f_mod
            w_m = torch.ones_like(self.wave_aa_t[m])
            w_m[(self.wave_aa_t[m] >= 9250.0) & (self.wave_aa_t[m] <= 10800.0)] = 3.0
            w_m = w_m / torch.mean(w_m)
            total_ll = total_ll - 0.5 * torch.sum((diff ** 2) * self.inv_var_t[m][None, :] * w_m[None, :], dim=1)

        ll_np = total_ll.cpu().numpy()
        for pos_i, orig_i in enumerate(valid_idx):
            out_lp[orig_i] = (out_lp[orig_i] + ll_np[pos_i]) if np.isfinite(ll_np[pos_i]) else -np.inf
        return out_lp

    def neg_log_post_1d(self, th):
        val = self.log_prob_batch(th[None, :])[0]
        return 1e30 if not np.isfinite(val) else float(-val)


class SharedDLJointGPUModel:
    def __init__(self, datasets, phase_indices, p_mode="fixed", fixed_p=3.0):
        self.datasets = [datasets[i] for i in phase_indices]
        self.phase_indices = phase_indices
        self.n_epochs = len(self.datasets)
        self.days_arr = np.array([d["days"] for d in self.datasets], dtype=np.float64)
        self.p_mode = p_mode
        self.fixed_p = fixed_p

        bounds = [(25.0, 65.0)]
        param_names = ["DL_stat"]
        col = 1
        if p_mode != "fixed":
            self.p_col = col
            bounds.append((1.5, 8.0))
            param_names.append("p_idx")
            col += 1
        else:
            self.p_col = None

        self.ep_offset = col
        for idx in phase_indices:
            sh = PHASES[idx]["short"]
            bounds.extend(PHASES[idx]["bounds_ep"])
            param_names.extend([f"T_{sh}", f"vp_{sh}", f"vmax_{sh}", f"tau0_{sh}", f"eta_{sh}", f"A1_{sh}", f"A2_{sh}"])

        self.bounds = np.array(bounds, dtype=np.float64)
        self.low, self.high = self.bounds[:, 0], self.bounds[:, 1]
        self.ndim = len(self.bounds)
        self.param_names = param_names

        self.wave_aa_t = [torch.tensor(d["wave"], device=DEVICE, dtype=DTYPE) for d in self.datasets]
        self.wave_m_t = [torch.tensor(d["wave"] * 1e-10, device=DEVICE, dtype=DTYPE) for d in self.datasets]
        self.flux_t = [torch.tensor(d["flux"], device=DEVICE, dtype=DTYPE) for d in self.datasets]
        self.inv_var_t = [torch.tensor(1.0 / (d["err"] ** 2), device=DEVICE, dtype=DTYPE) for d in self.datasets]

    def log_prior_1d(self, th):
        if np.any(th < self.low) or np.any(th > self.high):
            return -np.inf
        ep_all = th[self.ep_offset:].reshape(self.n_epochs, 7)
        vp_arr, vm_arr = ep_all[:, 1], ep_all[:, 2]
        if np.any(vm_arr <= vp_arr + 0.02):
            return -np.inf
        if self.n_epochs > 1 and np.any(np.diff(vp_arr) >= 0.0):
            return -np.inf
        return 0.0

    @torch.no_grad()
    def log_prob_batch(self, theta_2d):
        n_w = theta_2d.shape[0]
        out_lp = np.full(n_w, -np.inf, dtype=np.float64)
        valid_idx, valid_rows = [], []
        for i in range(n_w):
            lp = self.log_prior_1d(theta_2d[i])
            if np.isfinite(lp):
                out_lp[i] = lp
                valid_idx.append(i)
                valid_rows.append(theta_2d[i])
        if not valid_idx:
            return out_lp

        th = torch.tensor(np.asarray(valid_rows, dtype=np.float64), device=DEVICE, dtype=DTYPE)
        n_v = th.shape[0]
        dl_cm = th[:, 0] * MPC_TO_CM
        p_idx = th[:, self.p_col] if self.p_col is not None else torch.full((n_v,), float(self.fixed_p), device=DEVICE, dtype=DTYPE)
        ep_all = th[:, self.ep_offset:].view(n_v, self.n_epochs, 7)
        total_ll = torch.zeros(n_v, device=DEVICE, dtype=DTYPE)

        for m in range(self.n_epochs):
            t_sec = float(self.days_arr[m] * 86400.0)
            vp_m = ep_all[:, m, 1]
            n29_m = (((vp_m * C_CGS * t_sec) / dl_cm) ** 2) * 1e22
            f_mod, _, _ = synthesize_batch_gpu(
                self.wave_aa_t[m], self.wave_m_t[m],
                ep_all[:, m, 0], n29_m, vp_m, ep_all[:, m, 2],
                ep_all[:, m, 3], ep_all[:, m, 4], p_idx,
                ep_all[:, m, 5], ep_all[:, m, 6],
            )
            diff = self.flux_t[m][None, :] - f_mod
            w_m = torch.ones_like(self.wave_aa_t[m])
            w_m[(self.wave_aa_t[m] >= 9250.0) & (self.wave_aa_t[m] <= 10800.0)] = 3.0
            w_m = w_m / torch.mean(w_m)
            total_ll = total_ll - 0.5 * torch.sum((diff ** 2) * self.inv_var_t[m][None, :] * w_m[None, :], dim=1)

        ll_np = total_ll.cpu().numpy()
        for pos_i, orig_i in enumerate(valid_idx):
            out_lp[orig_i] = (out_lp[orig_i] + ll_np[pos_i]) if np.isfinite(ll_np[pos_i]) else -np.inf
        return out_lp

    def neg_log_post_1d(self, th):
        val = self.log_prob_batch(th[None, :])[0]
        return 1e30 if not np.isfinite(val) else float(-val)


# =====================================================================
# 4. 통계, 수렴 진단, 2단계 MCMC 엔진
# =====================================================================
def stat_1d(arr):
    q16, q50, q84 = np.percentile(arr, [16, 50, 84])
    q025, q975 = np.percentile(arr, [2.5, 97.5])
    return {
        "median": float(q50),
        "err_plus": float(q84 - q50),
        "err_minus": float(q50 - q16),
        "err2_plus": float(q975 - q50),
        "err2_minus": float(q50 - q025),
    }


def compute_split_rhat_detail(chain_3d, param_names):
    n_s, n_w, n_d = chain_3d.shape
    half = n_s // 2
    if half < 10:
        return 1.0, 1.0, param_names[0], {}
    split = np.concatenate([chain_3d[:half], chain_3d[half:2 * half]], axis=1)
    means = np.mean(split, axis=0)
    vars_ = np.var(split, axis=0, ddof=1)
    W = np.mean(vars_, axis=0)
    B = half * np.var(means, axis=0, ddof=1)
    var_hat = ((half - 1.0) / half) * W + (1.0 / half) * B
    rhat = np.sqrt(np.where(W > 1e-18, var_hat / np.maximum(W, 1e-18), 1.0))
    idx_max = int(np.argmax(rhat))
    rhat_dict = {param_names[k]: float(rhat[k]) for k in range(n_d)}
    return float(rhat[idx_max]), float(np.median(rhat)), param_names[idx_max], rhat_dict


def compute_h0_from_dl_stat(dl_stat_s, rng):
    dl_tot_s = dl_stat_s * (1.0 + SIGMA_SYS_DL * rng.standard_normal(len(dl_stat_s)))
    z_draws = Z_COSMIC_MEAN + Z_COSMIC_ERR * rng.standard_normal(len(dl_tot_s))
    h0_s = ((C_CGS * 1e-5) * z_draws / dl_tot_s) * (1.0 + 0.5 * (1.0 - Q0_DECEL) * z_draws)
    return dl_tot_s, h0_s


def compute_v_tau_numeric(vp, vm, p):
    v_grid = np.linspace(vp, max(vm, vp + 1e-4), 120)
    tau_w = (v_grid / vp) ** (-p)
    return float(TRAPZ(v_grid * tau_w, v_grid) / max(1e-12, TRAPZ(tau_w, v_grid)))


def init_ball(center, std_vec, model, n_walkers, rng):
    pos = []
    for _ in range(n_walkers):
        for _try in range(6000):
            cand = center + std_vec * rng.standard_normal(model.ndim)
            if np.isfinite(model.log_prior_1d(cand)):
                pos.append(cand)
                break
        else:
            pos.append(center.copy())
    return np.asarray(pos, dtype=np.float64)


def run_two_phase_mcmc(model, theta_init, desc):
    print(f"\n=== [GPU 2-Phase MCMC] {desc} | ndim={model.ndim}D | Walkers={N_WALKERS} ===")
    rng = np.random.default_rng(2026)
    spans = model.high - model.low

    # 초기 MAP 정밀화
    opt = minimize(model.neg_log_post_1d, theta_init, method="Powell", options={"maxiter": 500, "ftol": 1e-3})
    best0 = opt.x if np.isfinite(model.log_prior_1d(opt.x)) else theta_init
    print(f"    -> Powell MAP logP = {-model.neg_log_post_1d(best0):.2f}")

    # Phase 1: 탐색 워밍업
    t0 = time.time()
    gamma_tuned = 0.65 * 2.38 / np.sqrt(2.0 * model.ndim)
    moves = [
        (emcee.moves.DEMove(gamma0=gamma_tuned, sigma=1e-5), 0.70),
        (emcee.moves.StretchMove(a=1.5), 0.30),
    ]
    pos1 = init_ball(best0, 0.004 * spans, model, N_WALKERS, rng)
    s1 = emcee.EnsembleSampler(N_WALKERS, model.ndim, model.log_prob_batch, vectorize=True, moves=moves)
    s1.run_mcmc(pos1, PHASE1_STEPS, progress=True)

    flat1 = s1.get_chain(discard=PHASE1_STEPS // 2, flat=True)
    lp1 = s1.get_log_prob(discard=PHASE1_STEPS // 2, flat=True)
    lp_max1 = float(np.max(lp1))
    lp_med1 = float(np.median(lp1))
    best_p1 = flat1[int(np.argmax(lp1))]
    top_mask = lp1 >= lp_med1
    emp_std = np.std(flat1[top_mask], axis=0)
    emp_std = np.clip(emp_std, 1e-5 * spans, 0.015 * spans)
    print(f"    -> Phase 1 완료 | Acc={float(np.mean(s1.acceptance_fraction)):.3f} | dLogP(max-med)={lp_max1 - lp_med1:.2f}")

    # Phase 2: 재정렬 후 본 샘플링 (이탈 워커 제거)
    pos2 = init_ball(best_p1, 0.55 * emp_std, model, N_WALKERS, rng)
    s2 = emcee.EnsembleSampler(N_WALKERS, model.ndim, model.log_prob_batch, vectorize=True, moves=moves)
    s2.run_mcmc(pos2, PHASE2_STEPS, progress=True)
    elapsed = (time.time() - t0) / 60.0

    chain_post = s2.get_chain(discard=PHASE2_BURN, thin=THIN_STEP)
    rhat_max, rhat_med, worst_name, rhat_map = compute_split_rhat_detail(chain_post, model.param_names)
    acc_mean = float(np.mean(s2.acceptance_fraction))
    flat_samples = chain_post.reshape(-1, model.ndim)

    try:
        tau_arr = s2.get_autocorr_time(discard=PHASE2_BURN, quiet=True)
        tau_max = float(np.max(tau_arr))
    except Exception:
        tau_max = float("nan")

    diag = {
        "acc_phase1": float(np.mean(s1.acceptance_fraction)),
        "acc_mean": acc_mean,
        "dlogp_p1_spread": float(lp_max1 - lp_med1),
        "rhat_med": rhat_med,
        "rhat_max": rhat_max,
        "rhat_worst_param": worst_name,
        "rhat_per_param": rhat_map,
        "autocorr_max_steps": tau_max,
    }
    print(f"    -> Phase 2 완료 ({elapsed:.2f}m) | Acc={acc_mean:.3f} | Split-Rhat(med/max)={rhat_med:.3f}/{rhat_max:.3f} ({worst_name})")
    return flat_samples, chain_post, elapsed, diag


def render_corner_plot(samples, labels, out_path, title=""):
    n_dim = samples.shape[1]
    fig, axes = plt.subplots(n_dim, n_dim, figsize=(2.15 * n_dim, 2.15 * n_dim), dpi=200)
    plt.subplots_adjust(wspace=0.09, hspace=0.09)
    for i in range(n_dim):
        for j in range(n_dim):
            ax = axes[i, j]
            if j > i:
                ax.axis("off")
                continue
            if i == j:
                x = samples[:, i]
                q16, q50, q84 = np.percentile(x, [16, 50, 84])
                lo, hi = np.percentile(x, [0.5, 99.5])
                if hi <= lo:
                    lo, hi = x.min() - 1e-4, x.max() + 1e-4
                ax.hist(x, bins=30, range=(lo, hi), density=True, color="#1B365D", alpha=0.35, edgecolor="#1B365D", lw=0.8)
                ax.axvline(q16, color="#D32F2F", ls="--", lw=0.9)
                ax.axvline(q50, color="#111111", ls="-", lw=1.1)
                ax.axvline(q84, color="#D32F2F", ls="--", lw=0.9)
                ax.set_xlim(lo, hi)
                ax.set_yticks([])
                fmt = ".1f" if abs(q50) >= 100 else (".2f" if abs(q50) >= 10 else ".3f")
                ax.set_title(rf"{labels[i]} = ${q50:{fmt}}^{{+{q84-q50:{fmt}}}}_{{-{q50-q16:{fmt}}}}$", fontsize=8.0, pad=3)
            else:
                x, y = samples[:, j], samples[:, i]
                xlo, xhi = np.percentile(x, [0.5, 99.5])
                ylo, yhi = np.percentile(y, [0.5, 99.5])
                if xhi <= xlo:
                    xlo, xhi = x.min() - 1e-4, x.max() + 1e-4
                if yhi <= ylo:
                    ylo, yhi = y.min() - 1e-4, y.max() + 1e-4
                H, xedges, yedges = np.histogram2d(x, y, bins=28, range=[[xlo, xhi], [ylo, yhi]])
                H = gaussian_filter(H.T, sigma=1.1)
                xc = 0.5 * (xedges[:-1] + xedges[1:])
                yc = 0.5 * (yedges[:-1] + yedges[1:])
                ax.pcolormesh(xedges, yedges, H, cmap="Blues", shading="auto")
                H_flat = np.sort(H.ravel())[::-1]
                cdf = np.cumsum(H_flat) / max(1e-12, np.sum(H_flat))
                lev68 = float(H_flat[np.searchsorted(cdf, 0.68)])
                lev95 = float(H_flat[np.searchsorted(cdf, 0.95)])
                if lev95 < lev68:
                    ax.contour(xc, yc, H, levels=[lev95, lev68], colors=["#1B365D", "#0D1B2A"], linewidths=[0.8, 1.2])
                ax.set_xlim(xlo, xhi)
                ax.set_ylim(ylo, yhi)
            if i < n_dim - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(labels[j], fontsize=9.0)
                ax.tick_params(axis="x", labelsize=7.0, rotation=30)
            if j > 0 or i == 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(labels[i], fontsize=9.0)
                ax.tick_params(axis="y", labelsize=7.0)
    if title:
        fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.995)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# =====================================================================
# 5. 스마트 초기값 로더 & 요약/도판/표 생성
# =====================================================================
def load_prev_init():
    prev_path = os.path.join(os.getcwd(), "output_results", "Paper_Final_GPU", "final_summary.json")
    if os.path.exists(prev_path):
        try:
            with open(prev_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


def build_hydro_init(prev_fs, fixed_n, p_mode):
    th0, v0, n0 = 0.725, 0.265, 5.30
    ep_inits = [list([p["p_init_ep"][0], p["p_init_ep"][2], p["p_init_ep"][3], p["p_init_ep"][4], p["p_init_ep"][5], p["p_init_ep"][6]]) for p in PHASES]
    if prev_fs and "joint_hydro" in prev_fs and "Hydro_1to4d_nfree" in prev_fs["joint_hydro"]:
        mt = prev_fs["joint_hydro"]["Hydro_1to4d_nfree"]["med_theta"]
        th0, v0, n0 = float(mt[0]), float(mt[1]), float(mt[2])
        if p_mode == "fixed":
            v0 = min(0.285, v0 + 0.012)
        ep_inits = [list(mt[4 + m * 6: 4 + (m + 1) * 6]) for m in range(4)]

    p0 = [th0, v0]
    if fixed_n is None:
        p0.append(n0)
    if p_mode in ("free", "prior"):
        p0.append(3.0 if p_mode == "prior" else 2.2)
    for m in range(4):
        p0.extend(ep_inits[m])
    return np.array(p0, dtype=np.float64)


def build_shared_init(prev_fs, phase_indices):
    dl0 = 42.5
    ep_list = [list(PHASES[idx]["p_init_ep"]) for idx in phase_indices]
    if prev_fs and "joint_hydro" in prev_fs and "Hydro_1to4d_nfree" in prev_fs["joint_hydro"]:
        hy = prev_fs["joint_hydro"]["Hydro_1to4d_nfree"]
        dl0 = float(hy["D_L_stat_Mpc"]["median"])
        mt = hy["med_theta"]
        for k, idx in enumerate(phase_indices):
            ep_h = mt[4 + idx * 6: 4 + (idx + 1) * 6]
            vp_h = float(hy["epochs"][idx]["v_phot_c"]["median"])
            ep_list[k] = [float(ep_h[0]), vp_h, float(ep_h[1]), float(ep_h[2]), float(ep_h[3]), float(ep_h[4]), float(ep_h[5])]
    for k in range(1, len(ep_list)):
        if ep_list[k][1] >= ep_list[k - 1][1]:
            ep_list[k][1] = ep_list[k - 1][1] - 0.015
    p0 = [dl0]
    for e in ep_list:
        p0.extend(e)
    return np.array(p0, dtype=np.float64)


def clip_to_bounds(vec, model):
    return np.clip(vec, model.low + 1e-4 * (model.high - model.low), model.high - 1e-4 * (model.high - model.low))


def plot_comparisons(datasets, summaries, dl_store, h0_store, trace_store, out_dir):
    # 1) D_L & H_0 비교 (2패널)
    fig, (ax_dl, ax_h0) = plt.subplots(1, 2, figsize=(16.5, 6.8), dpi=300)
    colors = {
        "Hydro_n5_p3fix": "#D84315",
        "Hydro_nfree_p3fix": "#6A1B9A",
        "Hydro_nfree_pprior": "#1565C0",
        "Hydro_nfree_pfree": "#455A64",
        "SharedDL_1to3d_p3fix": "#00695C",
        "SharedDL_1to4d_p3fix": "#B71C1C",
    }
    labels = {
        "Hydro_n5_p3fix": r"Hydro ($n=5.0,\,p=3.0$)",
        "Hydro_nfree_p3fix": r"Hydro ($n\ \mathrm{free},\,p=3.0$)",
        "Hydro_nfree_pprior": r"Hydro ($n\ \mathrm{free},\,p\sim\mathcal{N}(3,0.5^2)$)",
        "Hydro_nfree_pfree": r"Hydro ($n\ \mathrm{free},\,p\ \mathrm{free}$)",
        "SharedDL_1to3d_p3fix": r"Shared-$D_L$ 1–3d ($p=3.0$)",
        "SharedDL_1to4d_p3fix": r"Shared-$D_L$ 1–4d ($p=3.0$)",
    }

    for tag in colors:
        arr = dl_store[tag]
        ax_dl.hist(arr, bins=55, density=True, histtype="step", lw=2.0, color=colors[tag], label=labels[tag])
        ax_dl.hist(arr, bins=55, density=True, alpha=0.10, color=colors[tag])
    ax_dl.axvspan(40.7 - 2.4, 40.7 + 2.4, color="#FFB300", alpha=0.16, label=r"NGC 4993 SBF ($40.7 \pm 2.4$)")
    ax_dl.axvspan(44.5 - 0.8, 44.5 + 0.8, color="#00838F", alpha=0.20, label=r"Sneppen+23b ($44.5 \pm 0.8$)")
    ax_dl.set_xlim(34, 52)
    ax_dl.set_xlabel(r"$D_{L,\mathrm{tot}}\ [\mathrm{Mpc}]$", fontsize=11, fontweight="bold")
    ax_dl.set_ylabel("Posterior Density", fontsize=10.5)
    ax_dl.set_title(r"Luminosity Distance ($D_{L,\mathrm{tot}}$) Sensitivity to $p$ & $n$", fontsize=11.5, fontweight="bold")
    ax_dl.grid(True, ls=":", alpha=0.4)
    ax_dl.legend(fontsize=8.0, loc="upper left")

    entries = [
        ("Planck 2018 (CMB)", 67.40, 0.50, 0.50, 1.00, 1.00, "#5E35B1", "s", False),
        ("SH0ES 2022 (Cepheid-SN Ia)", 73.04, 1.04, 1.04, 2.08, 2.08, "#EF6C00", "s", False),
        ("Sneppen et al. (2023a, Nature)", 65.60, 3.40, 3.40, 6.80, 6.80, "#2E7D32", "^", False),
        ("Sneppen et al. (2023b, A&A)", 67.00, 3.60, 3.60, 7.20, 7.20, "#00838F", "^", False),
    ]
    for tag in colors:
        h = summaries[tag]["H0_km_s_Mpc"]
        entries.append((labels[tag], h["median"], h["err_plus"], h["err_minus"], h["err2_plus"], h["err2_minus"], colors[tag], "o", True))

    ax_h0.axvspan(67.4 - 0.5, 67.4 + 0.5, color="#5E35B1", alpha=0.14, zorder=0)
    ax_h0.axvspan(73.04 - 1.04, 73.04 + 1.04, color="#EF6C00", alpha=0.14, zorder=0)
    ax_h0.axvline(67.4, color="#5E35B1", ls=":", lw=1.0)
    ax_h0.axvline(73.04, color="#EF6C00", ls=":", lw=1.0)
    y_pos = np.arange(len(entries))[::-1]
    for y, (lbl, med, ep1, em1, ep2, em2, col, mk, bold_f) in zip(y_pos, entries):
        ax_h0.hlines(y, med - em2, med + ep2, color=col, lw=1.2, alpha=0.45)
        ax_h0.errorbar(med, y, xerr=[[em1], [ep1]], fmt=mk, color=col, ecolor=col, elinewidth=2.3, capsize=4.0, markersize=7.0 if bold_f else 6.0)
        ax_h0.text(med + ep1 + 0.5, y, rf"${med:.1f}^{{+{ep1:.1f}}}_{{-{em1:.1f}}}$", va="center", fontsize=8.5, fontweight="bold" if bold_f else "normal", color=col)
    ax_h0.axhline(y_pos[3] - 0.5, color="gray", ls="--", lw=0.9, alpha=0.6)
    ax_h0.set_yticks(y_pos)
    ax_h0.set_yticklabels([e[0] for e in entries], fontsize=9.0)
    ax_h0.set_xlim(54, 86)
    ax_h0.set_xlabel(r"$H_0\ [\mathrm{km\ s^{-1}\ Mpc^{-1}}]$", fontsize=11, fontweight="bold")
    ax_h0.set_title(r"$H_0$ Forest Plot (Literature vs. Converged $p$-Test Models)", fontsize=11.5, fontweight="bold")
    ax_h0.grid(True, axis="x", ls=":", alpha=0.45)

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "Fig_Conv_DL_H0.png"), dpi=300)
    plt.close(fig)

    # 2) Sr II 줌인 스펙트럼 (미세 계단식 요동 개선 확인)
    fig2, axes2 = plt.subplots(2, 2, figsize=(14.5, 9.5), dpi=300)
    axes2 = axes2.flatten()
    wz = np.linspace(7000.0, 13000.0, 900)
    wz_aa = torch.tensor(wz, device=DEVICE, dtype=DTYPE)
    wz_m = torch.tensor(wz * 1e-10, device=DEVICE, dtype=DTYPE)

    for m, d in enumerate(datasets):
        ax = axes2[m]
        m_raw = (d["wave_raw"] >= 7000.0) & (d["wave_raw"] <= 13000.0)
        ax.plot(d["wave_raw"][m_raw], d["flux_raw"][m_raw], color="#9E9E9E", lw=0.8, label="VLT/X-Shooter")

        for tag, ls in [("Hydro_nfree_p3fix", "-"), ("Hydro_n5_p3fix", "--"), ("Hydro_nfree_pprior", ":"), ("SharedDL_1to4d_p3fix", "-.")]:
            s = summaries[tag]
            mt = np.array(s["med_theta"])
            if s["kind"] == "hydro":
                th0, v0 = mt[0], mt[1]
                n_v = mt[2] if s["fixed_n"] is None else float(s["fixed_n"])
                p_v = mt[s["p_col"]] if s["p_col"] is not None else float(s["fixed_p"])
                k_v = 2.0 / (n_v - 1.0)
                t_rat = d["days"] / T0_DAYS
                vp = v0 * (t_rat ** (-k_v))
                n29 = (th0 ** 2) * (t_rat ** (2.0 * (1.0 - k_v)))
                ep = mt[s["ep_offset"] + m * 6: s["ep_offset"] + (m + 1) * 6]
                T_p, vm, tau0, eta_em, a1, a2 = ep
            else:
                dl_v = mt[0]
                p_v = float(s["fixed_p"])
                ep = mt[s["ep_offset"] + m * 7: s["ep_offset"] + (m + 1) * 7]
                T_p, vp, vm, tau0, eta_em, a1, a2 = ep
                n29 = (((vp * C_CGS * d["days"] * 86400.0) / (dl_v * MPC_TO_CM)) ** 2) * 1e22
            f_t, _, _ = synthesize_batch_gpu(
                wz_aa, wz_m,
                *[torch.tensor([v], device=DEVICE, dtype=DTYPE) for v in (T_p, n29, vp, vm, tau0, eta_em, p_v, a1, a2)]
            )
            ax.plot(wz, f_t[0].cpu().numpy(), color=colors[tag], ls=ls, lw=1.7, label=f"{tag} ($v={vp:.3f}c$)")

        for lam0 in SR_LINES_AA:
            ax.axvline(lam0, color="gray", ls=":", lw=0.7, alpha=0.5)
        ax.set_title(rf"{d['label']} — $\mathrm{{Sr\,II}}$ Triplet Check (n\_p=64, n\_grid=320)", fontweight="bold")
        ax.set_xlim(7000, 13000)
        ax.set_xlabel(r"Rest Wavelength [$\mathrm{\AA}$]")
        ax.set_ylabel(r"$F_\lambda\ [\mathrm{erg\,s^{-1}\,cm^{-2}\,\AA^{-1}}]$")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7.6, loc="upper right")

    plt.tight_layout()
    fig2.savefig(os.path.join(out_dir, "Fig_Conv_SrII_Check.png"), dpi=300)
    plt.close(fig2)

    # 3) 수렴 트레이스 플롯 (Hydro_nfree_p3fix vs Hydro_n5_p3fix)
    fig3, axes3 = plt.subplots(2, 2, figsize=(13.5, 7.2), dpi=220)
    for row_i, tag in enumerate(("Hydro_nfree_p3fix", "Hydro_n5_p3fix")):
        ch = trace_store[tag]  # (steps_thinned, walkers, ndim)
        dl_ch = (ch[:, :, 1] * C_CGS * T0_SEC) / (ch[:, :, 0] * 1e-11) / MPC_TO_CM
        ax_a, ax_b = axes3[row_i, 0], axes3[row_i, 1]
        for w_i in range(0, ch.shape[1], 4):
            ax_a.plot(dl_ch[:, w_i], color="#1B365D", alpha=0.18, lw=0.6)
            ax_b.plot(ch[:, w_i, 1], color="#B71C1C", alpha=0.18, lw=0.6)
        r_max = summaries[tag]["diagnostics"]["rhat_max"]
        w_par = summaries[tag]["diagnostics"]["rhat_worst_param"]
        ax_a.set_title(rf"{tag}: $D_{{L,\mathrm{{stat}}}}$ trace ($\hat{{R}}_{{\max}}={r_max:.3f}$, worst={w_par})", fontsize=9.8, fontweight="bold")
        ax_a.set_ylabel(r"$D_{L,\mathrm{stat}}\ [\mathrm{Mpc}]$")
        ax_a.set_xlabel("Post-burnin thinned step")
        ax_b.set_title(rf"{tag}: $v_0$ trace (Acc={summaries[tag]['diagnostics']['acc_mean']:.3f})", fontsize=9.8, fontweight="bold")
        ax_b.set_ylabel(r"$v_0\ [c]$")
        ax_b.set_xlabel("Post-burnin thinned step")
        ax_a.grid(True, alpha=0.25)
        ax_b.grid(True, alpha=0.25)
    plt.tight_layout()
    fig3.savefig(os.path.join(out_dir, "Fig_Conv_Trace.png"), dpi=220)
    plt.close(fig3)


def export_latex_table(summaries, out_path):
    lines = [
        r"% Auto-generated ApJ deluxetable* for convergence & p-sensitivity tests",
        r"\begin{deluxetable*}{lccccccccc}",
        r"\tablecaption{Convergence Diagnostics and Opacity-Gradient ($p$) Sensitivity Tests for Joint Relativistic EPM Models of AT2017gfo. \label{tab:conv_p_tests}}",
        r"\tablehead{\colhead{Model} & \colhead{$N_{\mathrm{dim}}$} & \colhead{$\chi^2_\nu$} & \colhead{BIC} & \colhead{Acc / $\hat{R}_{\max}$} & \colhead{$p$} & \colhead{$n$} & \colhead{$\rho_0\ [10^{-15}]$} & \colhead{$D_{L,\mathrm{tot}}\ [\mathrm{Mpc}]$} & \colhead{$H_0$}}",
        r"\startdata",
    ]
    for tag, s in summaries.items():
        d = s["diagnostics"]
        p_s = s["p_index"]
        dl_s = s["D_L_tot_Mpc"]
        h0_s = s["H0_km_s_Mpc"]
        p_str = f"${p_s['median']:.1f}$ (fixed)" if s["p_mode"] == "fixed" else rf"${p_s['median']:.2f}^{{+{p_s['err_plus']:.2f}}}_{{-{p_s['err_minus']:.2f}}}$"
        if s["kind"] == "hydro":
            n_str = f"${s['n_index']['median']:.1f}$ (fixed)" if s["fixed_n"] is not None else rf"${s['n_index']['median']:.2f}^{{+{s['n_index']['err_plus']:.2f}}}_{{-{s['n_index']['err_minus']:.2f}}}$"
            rho_str = rf"${s['rho0_g_cm3_kappa0.5']['median']*1e15:.2f}^{{+{s['rho0_g_cm3_kappa0.5']['err_plus']*1e15:.2f}}}_{{-{s['rho0_g_cm3_kappa0.5']['err_minus']*1e15:.2f}}}$"
        else:
            n_str = f"${s['n_eff_from_vphot']:.2f}$ (eff.)"
            rho_str = f"${s['rho0_eff_g_cm3_kappa0.5']*1e15:.2f}$ (eff.)"
        safe_tag = tag.replace("_", r"\_")
        lines.append(
            f"{safe_tag} & {s['ndim']} & {s['global_reduced_chi2']:.3f} & {s['BIC']:.1f} & "
            f"{d['acc_mean']:.3f} / {d['rhat_max']:.2f} & {p_str} & {n_str} & {rho_str} & "
            rf"${dl_s['median']:.2f}^{{+{dl_s['err_plus']:.2f}}}_{{-{dl_s['err_minus']:.2f}}}$ & "
            rf"${h0_s['median']:.1f}^{{+{h0_s['err_plus']:.1f}}}_{{-{h0_s['err_minus']:.1f}}}$ \\"
        )
    lines.extend([r"\enddata", r"\end{deluxetable*}"])
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    out_dir = os.path.join(os.getcwd(), "output_results", "Hydro_TKEATS_v4_hires_GPU")
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(2026)

    print(f"=== [0] GPU 확인: {torch.cuda.get_device_name(0)} | n_p=128, n_grid={N_LINE_GRID}, Walkers={N_WALKERS} ===")
    datasets = []
    for p in PHASES:
        local_file = os.path.join(out_dir, p["file"])
        w_clean, f_clean, e_clean, w_raw, f_raw = load_clean_spectrum(p["url"], local_file)
        eff_err = np.maximum(e_clean, 0.05 * np.abs(f_clean))
        datasets.append({
            "label": p["label"], "short": p["short"], "days": p["days"],
            "wave": w_clean[::SUBSAMPLE_STEP], "flux": f_clean[::SUBSAMPLE_STEP],
            "err": eff_err[::SUBSAMPLE_STEP], "wave_raw": w_raw, "flux_raw": f_raw,
        })
        print(f"  - {p['label']}: 피팅 픽셀 수 = {len(datasets[-1]['wave'])}")

    prev_fs = load_prev_init()
    if prev_fs:
        print("  - Paper_Final_GPU/final_summary.json 감지: 스마트 초기값 적용")

    configs = [
        ("Hydro_nfree_p3fix_TKEATS_v2", "hydro", [0, 1, 2, 3], None, "fixed", 3.0),
    ]

    summaries = {}
    dl_store, h0_store, trace_store = {}, {}, {}

    for tag, kind, p_idx_list, fixed_n, p_mode, fixed_p in configs:
        case_dir = os.path.join(out_dir, tag)
        os.makedirs(case_dir, exist_ok=True)

        if kind == "hydro":
            model = HydroJointGPUModel(datasets, p_idx_list, fixed_n=fixed_n, p_mode=p_mode, fixed_p=fixed_p)
            p0 = clip_to_bounds(build_hydro_init(prev_fs, fixed_n, p_mode), model)
        else:
            model = SharedDLJointGPUModel(datasets, p_idx_list, p_mode=p_mode, fixed_p=fixed_p)
            p0 = clip_to_bounds(build_shared_init(prev_fs, p_idx_list), model)

        samples, chain_post, elapsed, diag = run_two_phase_mcmc(model, p0, tag)
        np.save(os.path.join(case_dir, "joint_samples.npy"), samples)
        if tag in ("Hydro_nfree_p3fix", "Hydro_n5_p3fix"):
            trace_store[tag] = chain_post

        med = np.median(samples, axis=0)
        total_chi2, total_pix, epochs_out = 0.0, 0, []

        if kind == "hydro":
            th0_s, v0_s = samples[:, 0], samples[:, 1]
            n_s = samples[:, model.n_col] if model.n_col is not None else np.full(len(samples), float(fixed_n))
            p_s = samples[:, model.p_col] if model.p_col is not None else np.full(len(samples), float(fixed_p))
            k_s = 2.0 / (n_s - 1.0)
            dl_stat_s = (v0_s * C_CGS * T0_SEC) / (th0_s * 1e-11) / MPC_TO_CM
            dl_tot_s, h0_s = compute_h0_from_dl_stat(dl_stat_s, rng)
            rho0_s = (n_s - 1.0) / (KAPPA_FIDUCIAL * v0_s * C_CGS * T0_SEC)

            n_med = float(med[model.n_col]) if model.n_col is not None else float(fixed_n)
            p_med = float(med[model.p_col]) if model.p_col is not None else float(fixed_p)
            k_med = 2.0 / (n_med - 1.0)

            for m, d in enumerate(model.datasets):
                t_rat = d["days"] / T0_DAYS
                vp = med[1] * (t_rat ** (-k_med))
                n29 = (med[0] ** 2) * (t_rat ** (2.0 * (1.0 - k_med)))
                ep = med[model.ep_offset + m * 6: model.ep_offset + (m + 1) * 6]
                T_p, vm, tau0, eta_em, a1, a2 = ep
                f_t, _, mp_t = synthesize_batch_gpu(
                    model.wave_aa_t[m], model.wave_m_t[m],
                    *[torch.tensor([v], device=DEVICE, dtype=DTYPE) for v in (T_p, n29, vp, vm, tau0, eta_em, p_med, a1, a2)],
                    k_eats=k_med
                )
                f_mod, m_pcyg = f_t[0].cpu().numpy(), mp_t[0].cpu().numpy()
                chi2_m = float(np.sum(((d["flux"] - f_mod) / d["err"]) ** 2))
                total_chi2 += chi2_m
                total_pix += len(d["wave"])

                tm = (d["wave"] >= 7000.0) & (d["wave"] <= 10327.311)
                lam_min = d["wave"][tm][np.argmin(m_pcyg[tm])]
                rr = lam_min / 10327.311
                v_trough = float((1.0 - rr ** 2) / (1.0 + rr ** 2))
                vp_s = v0_s * (t_rat ** (-k_s))
                n29_s = (th0_s ** 2) * (t_rat ** (2.0 * (1.0 - k_s)))
                epochs_out.append({
                    "label": d["label"], "days": d["days"], "chi2": chi2_m,
                    "v_phot_c": stat_1d(vp_s), "v_trough_c": v_trough,
                    "v_tau_mean_c": compute_v_tau_numeric(vp, vm, p_med),
                    "N_29": stat_1d(n29_s), "T_prime_K": stat_1d(samples[:, model.ep_offset + m * 6]),
                    "eta_em": stat_1d(samples[:, model.ep_offset + m * 6 + 3]),
                })

            g_cols = [th0_s, v0_s]
            g_lbls = [r"$\theta_{0,11}$", r"$v_0$"]
            if model.n_col is not None:
                g_cols.append(n_s); g_lbls.append(r"$n$")
            if model.p_col is not None:
                g_cols.append(p_s); g_lbls.append(r"$p$")
            g_cols.extend([rho0_s * 1e15, dl_tot_s, h0_s])
            g_lbls.extend([r"$\rho_0\ [10^{-15}]$", r"$D_{L,\mathrm{tot}}$", r"$H_0$"])
            render_corner_plot(np.column_stack(g_cols), g_lbls, os.path.join(case_dir, f"Corner_Global_{tag}.png"), f"Global Posteriors ({tag})")

            summaries[tag] = {
                "tag": tag, "kind": "hydro", "fixed_n": fixed_n, "p_mode": p_mode, "fixed_p": fixed_p,
                "p_col": model.p_col, "ep_offset": model.ep_offset,
                "elapsed_min": round(elapsed, 2), "diagnostics": diag,
                "ndim": int(model.ndim), "total_pixels": int(total_pix),
                "total_chi2": float(total_chi2), "global_reduced_chi2": float(total_chi2 / max(1, total_pix - model.ndim)),
                "BIC": float(total_chi2 + model.ndim * np.log(total_pix)),
                "n_index": stat_1d(n_s), "k_index": stat_1d(k_s), "p_index": stat_1d(p_s),
                "v0_c": stat_1d(v0_s), "rho0_g_cm3_kappa0.5": stat_1d(rho0_s),
                "D_L_stat_Mpc": stat_1d(dl_stat_s), "D_L_tot_Mpc": stat_1d(dl_tot_s), "H0_km_s_Mpc": stat_1d(h0_s),
                "epochs": epochs_out, "med_theta": med.tolist(),
            }
        else:
            dl_stat_s = samples[:, 0]
            p_s = samples[:, model.p_col] if model.p_col is not None else np.full(len(samples), float(fixed_p))
            dl_tot_s, h0_s = compute_h0_from_dl_stat(dl_stat_s, rng)
            p_med = float(med[model.p_col]) if model.p_col is not None else float(fixed_p)
            vp_med_list = []

            for m, d in enumerate(model.datasets):
                ep = med[model.ep_offset + m * 7: model.ep_offset + (m + 1) * 7]
                T_p, vp, vm, tau0, eta_em, a1, a2 = ep
                vp_med_list.append(vp)
                t_sec = float(d["days"] * 86400.0)
                n29 = float((((vp * C_CGS * t_sec) / (med[0] * MPC_TO_CM)) ** 2) * 1e22)
                f_t, _, mp_t = synthesize_batch_gpu(
                    model.wave_aa_t[m], model.wave_m_t[m],
                    *[torch.tensor([v], device=DEVICE, dtype=DTYPE) for v in (T_p, n29, vp, vm, tau0, eta_em, p_med, a1, a2)],
                    k_eats=k_med
                )
                f_mod, m_pcyg = f_t[0].cpu().numpy(), mp_t[0].cpu().numpy()
                chi2_m = float(np.sum(((d["flux"] - f_mod) / d["err"]) ** 2))
                total_chi2 += chi2_m
                total_pix += len(d["wave"])

                tm = (d["wave"] >= 7000.0) & (d["wave"] <= 10327.311)
                lam_min = d["wave"][tm][np.argmin(m_pcyg[tm])]
                rr = lam_min / 10327.311
                v_trough = float((1.0 - rr ** 2) / (1.0 + rr ** 2))
                vp_s = samples[:, model.ep_offset + m * 7 + 1]
                n29_s = (((vp_s * C_CGS * t_sec) / (dl_stat_s * MPC_TO_CM)) ** 2) * 1e22
                epochs_out.append({
                    "label": d["label"], "days": d["days"], "chi2": chi2_m,
                    "v_phot_c": stat_1d(vp_s), "v_trough_c": v_trough,
                    "v_tau_mean_c": compute_v_tau_numeric(vp, vm, p_med),
                    "N_29": stat_1d(n29_s), "T_prime_K": stat_1d(samples[:, model.ep_offset + m * 7]),
                    "eta_em": stat_1d(samples[:, model.ep_offset + m * 7 + 4]),
                })

            slope_v, _ = np.polyfit(np.log(model.days_arr / T0_DAYS), np.log(vp_med_list), 1)
            k_eff = max(0.05, -slope_v)
            n_eff = float(1.0 + 2.0 / k_eff)
            rho0_eff = float((n_eff - 1.0) / (KAPPA_FIDUCIAL * vp_med_list[0] * C_CGS * T0_SEC))

            g_cols = [dl_stat_s, dl_tot_s, h0_s] + [samples[:, model.ep_offset + m * 7 + 1] for m in range(len(p_idx_list))]
            g_lbls = [r"$D_{L,\mathrm{stat}}$", r"$D_{L,\mathrm{tot}}$", r"$H_0$"] + [rf"$v_{{\mathrm{{phot}},{model.datasets[m]['short']}}}$" for m in range(len(p_idx_list))]
            render_corner_plot(np.column_stack(g_cols), g_lbls, os.path.join(case_dir, f"Corner_Global_{tag}.png"), f"Global Posteriors ({tag})")

            summaries[tag] = {
                "tag": tag, "kind": "shared", "fixed_n": None, "p_mode": p_mode, "fixed_p": fixed_p,
                "p_col": model.p_col, "ep_offset": model.ep_offset,
                "elapsed_min": round(elapsed, 2), "diagnostics": diag,
                "ndim": int(model.ndim), "total_pixels": int(total_pix),
                "total_chi2": float(total_chi2), "global_reduced_chi2": float(total_chi2 / max(1, total_pix - model.ndim)),
                "BIC": float(total_chi2 + model.ndim * np.log(total_pix)),
                "p_index": stat_1d(p_s), "n_eff_from_vphot": n_eff, "rho0_eff_g_cm3_kappa0.5": rho0_eff,
                "D_L_stat_Mpc": stat_1d(dl_stat_s), "D_L_tot_Mpc": stat_1d(dl_tot_s), "H0_km_s_Mpc": stat_1d(h0_s),
                "epochs": epochs_out, "med_theta": med.tolist(),
            }

        dl_store[tag] = dl_tot_s
        h0_store[tag] = h0_s

    with open(os.path.join(out_dir, "conv_p_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2, ensure_ascii=False)

    try:
        plot_comparisons(datasets, summaries, dl_store, h0_store, trace_store, out_dir)
    except Exception as e:
        print(f'--> plot_comparisons 생략 (사유: {e})')
    export_latex_table(summaries, os.path.join(out_dir, "paper_conv_tables.tex"))

    print("\n=========================================================================================================")
    print(" [수렴 안정화 & p 민감도 비교 최종 요약표]")
    print("=========================================================================================================")
    for tag, s in summaries.items():
        d = s["diagnostics"]
        extra = (f"n={s['n_index']['median']:.2f}, rho0={s['rho0_g_cm3_kappa0.5']['median']:.2e}"
                 if s["kind"] == "hydro"
                 else f"n_eff={s['n_eff_from_vphot']:.2f}, rho0_eff={s['rho0_eff_g_cm3_kappa0.5']:.2e}")
        print(
            f"[{tag:20s}] ({s['elapsed_min']:4.1f}m) Acc={d['acc_mean']:.3f} Rhat={d['rhat_med']:.3f}/{d['rhat_max']:.3f}({d['rhat_worst_param']}) | "
            f"RedChi2={s['global_reduced_chi2']:.3f} BIC={s['BIC']:.1f} | p={s['p_index']['median']:.2f} | {extra} | "
            f"DL={s['D_L_tot_Mpc']['median']:.2f} Mpc | H0={s['H0_km_s_Mpc']['median']:.1f}(+{s['H0_km_s_Mpc']['err_plus']:.1f}/-{s['H0_km_s_Mpc']['err_minus']:.1f})"
        )
    print(f"\n--> 전체 완료! 결과 폴더: {out_dir}")


if __name__ == "__main__":
    main()
