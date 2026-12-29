#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_shared_dl_gpu.py
AT2017gfo 단일 에포크 vs. Shared-D_L 조인트 EPM 통합 파이프라인 (100% PyTorch CUDA GPU)
- UV line-blanketing 마스킹 (4000 - 21500 AA) + Section 2.1 Eq.(5) 상대론적 연속광
- 거듭제곱 Sobolev 광학두께 tau(v) = tau0 * (v / v_phot)^(-p) + LTE Sr II 삼중항 일관 결합
- Stage 1: Single-Epoch Independent Fits (OB1..OB4)
- Stage 2: Shared-D_L Joint EPM (Days 1-2, Days 1-3, Days 1-4)
- 가로 오차막대 H_0 비교 플롯 + 전역/에포크별 코너플롯 자동 생성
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

H_SI = float(constants.h)
C_SI = float(constants.c)
K_SI = float(constants.k)
HC_OVER_K = (H_SI * C_SI) / K_SI
TWO_HC2 = 2.0 * H_SI * (C_SI ** 2)
C_CGS = 29979245800.0
MPC_TO_CM = 3.085677581491367e24

SR_LINES_AA = (10036.65, 10327.311, 10914.887)
SR_GF_WEIGHTS = (1.0 / 13.8, 8.1 / 13.8, 4.7 / 13.8)
NIR_C1, NIR_S1 = 15500.0, 580.0
NIR_C2, NIR_S2 = 20200.0, 800.0

SIGMA_SYS_DL = 0.0280
Z_COSMIC_MEAN = 0.00986
Z_COSMIC_ERR = 0.00049
Q0_DECEL = -0.53

SUBSAMPLE_STEP = 10
N_WALKERS = 80
N_STEPS_SINGLE = 7000
BURN_IN_SINGLE = 3000
N_STEPS_JOINT = 9000
BURN_IN_JOINT = 4000
THIN_STEP = 5

_xi_np, _wi_np = np.polynomial.legendre.leggauss(32)
GL_NODES = torch.tensor(0.5 * (_xi_np + 1.0), device=DEVICE, dtype=DTYPE)
GL_WEIGHTS = torch.tensor(0.5 * _wi_np, device=DEVICE, dtype=DTYPE)
NIR_M_T = torch.tensor([NIR_C1 * 1e-10, NIR_C2 * 1e-10], device=DEVICE, dtype=DTYPE)

PHASES = [
    {
        "label": "Phase +1.43d (OB1)",
        "short": "OB1",
        "days": 1.427,
        "url": "https://sid.erda.dk/share_redirect/df1fMhon6Z/dereddened%2Bderedshifted_spectra/AT2017gfo_ENGRAVE_v1.0_XSHOOTER_MJD-57983.969_Phase%2B1.43d_deredz.dat",
        "file": "OB1_1.43d.dat",
        # [T', v_phot, v_max, tau0, eta_em, amp1, amp2]
        "p_init_ep": [4680.0, 0.265, 0.425, 1.35, 0.45, 0.08, 0.35],
        "bounds_ep": [
            (3800.0, 5800.0),  # T'
            (0.18, 0.34),      # v_phot
            (0.30, 0.52),      # v_max
            (0.20, 4.50),      # tau0
            (0.20, 1.50),      # eta_em (물리적 LTT 감쇠 하한 유지)
            (0.00, 0.50),      # amp1
            (0.00, 0.80),      # amp2
        ],
        "n29_bounds": (0.30, 0.85),
        "n29_init": 0.52,
    },
    {
        "label": "Phase +2.42d (OB2)",
        "short": "OB2",
        "days": 2.417,
        "url": "https://sid.erda.dk/share_redirect/df1fMhon6Z/dereddened%2Bderedshifted_spectra/AT2017gfo_ENGRAVE_v1.0_XSHOOTER_MJD-57984.969_Phase%2B2.42d_deredz.dat",
        "file": "OB2_2.42d.dat",
        "p_init_ep": [3450.0, 0.215, 0.385, 1.55, 1.05, 0.11, 0.22],
        "bounds_ep": [
            (2700.0, 4300.0),
            (0.15, 0.29),
            (0.26, 0.48),
            (0.20, 5.00),
            (0.20, 3.50),
            (0.00, 0.50),
            (0.00, 0.80),
        ],
        "n29_bounds": (0.65, 1.65),
        "n29_init": 1.02,
    },
    {
        "label": "Phase +3.41d (OB3)",
        "short": "OB3",
        "days": 3.413,
        "url": "https://sid.erda.dk/share_redirect/df1fMhon6Z/dereddened%2Bderedshifted_spectra/AT2017gfo_ENGRAVE_v1.0_XSHOOTER_MJD-57985.974_Phase%2B3.41d_deredz.dat",
        "file": "OB3_3.41d.dat",
        "p_init_ep": [2950.0, 0.175, 0.355, 2.10, 2.50, 0.23, 0.44],
        "bounds_ep": [
            (2200.0, 3600.0),
            (0.12, 0.25),
            (0.22, 0.45),
            (0.20, 6.00),
            (0.50, 8.00),
            (0.00, 0.70),
            (0.00, 0.90),
        ],
        "n29_bounds": (0.90, 2.30),
        "n29_init": 1.45,
    },
    {
        "label": "Phase +4.40d (OB4)",
        "short": "OB4",
        "days": 4.403,
        "url": "https://sid.erda.dk/share_redirect/df1fMhon6Z/dereddened%2Bderedshifted_spectra/AT2017gfo_ENGRAVE_v1.0_XSHOOTER_MJD-57986.974_Phase%2B4.40d_deredz.dat",
        "file": "OB4_4.40d.dat",
        "p_init_ep": [2680.0, 0.150, 0.295, 0.80, 10.5, 0.32, 0.49],
        "bounds_ep": [
            (2000.0, 3300.0),
            (0.10, 0.22),
            (0.18, 0.42),
            (0.10, 4.00),
            (2.00, 20.0),
            (0.00, 0.80),
            (0.00, 1.00),
        ],
        "n29_bounds": (1.10, 2.80),
        "n29_init": 1.75,
    },
]


def load_clean_spectrum(url, local_path):
    os.makedirs(os.path.dirname(os.path.abspath(local_path)), exist_ok=True)
    fname = os.path.basename(local_path)

    if not os.path.exists(local_path):
        search_dirs = [os.getcwd(), os.path.join(os.getcwd(), "data"), os.path.join(os.getcwd(), "output_results")]
        found = False
        for sdir in search_dirs:
            if not os.path.isdir(sdir):
                continue
            for root, _, files in os.walk(sdir):
                if fname in files:
                    shutil.copy(os.path.join(root, fname), local_path)
                    found = True
                    break
            if found:
                break

        if not found:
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

    # UV Y II / Zr II line-blanketing(< 4000 AA) 및 텔루릭/접합 노이즈 제외
    mask = (
        (wave >= 4000.0) & (wave <= 21500.0)
        & ~((wave > 13100.0) & (wave < 14450.0))
        & ~((wave > 17500.0) & (wave < 19250.0))
        & ~((wave > 5330.0) & (wave < 5740.0))
    )
    return wave[mask], flux[mask], err[mask], wave, flux


# =====================================================================
# 100% PyTorch CUDA GPU 복사전달 엔진 (거듭제곱 광학두께 + LTE 삼중항 일관 결합)
# =====================================================================
@torch.no_grad()
def calc_f_surf_batch_gpu(wave_m_t, T_p, beta_phot):
    """Section 2.1 Eq. (5): 상대론적 구형 광구 표면 플럭스 [W m^-3]"""
    gamma = torch.rsqrt(1.0 - beta_phot ** 2)
    mu_p = GL_NODES[None, :]
    b_col = beta_phot[:, None]

    delta = gamma[:, None] * (1.0 + b_col * mu_p)
    ang_w = ((mu_p + b_col) / (delta ** 3)) * GL_WEIGHTS[None, :]

    denom_t = delta[:, None, :] * T_p[:, None, None]
    x = torch.clamp(HC_OVER_K / (wave_m_t[None, :, None] * denom_t), 1e-6, 700.0)
    b_lam = TWO_HC2 / ((wave_m_t[None, :, None] ** 5) * torch.expm1(x))

    return 2.0 * np.pi * gamma[:, None] * torch.sum(b_lam * ang_w[:, None, :], dim=-1)


@torch.no_grad()
def calc_single_line_powerlaw_gpu(wave_aa_t, lam0_aa, T_p, beta_phot, beta_max, tau0_k, p_idx, n_grid=128):
    """
    3D 원통 좌표계 상대론적 소볼레프 + LTT + D(lambda) GPU 배치 연산
    - 거듭제곱 광학두께 프로파일: tau_radial(v) = tau0 * (v / v_phot)^(-p)
    """
    K = T_p.shape[0]
    lam0_m = lam0_aa * 1e-10

    lam_min = lam0_aa * 0.52
    lam_max = lam0_aa * 1.78
    lam_grid = torch.linspace(lam_min, lam_max, n_grid, device=DEVICE, dtype=DTYPE)
    dlam = (lam_max - lam_min) / (n_grid - 1)

    A = (lam_grid / lam0_aa) ** 2
    A_3d = A[None, :, None]

    f_surf_grid = calc_f_surf_batch_gpu(lam_grid * 1e-10, T_p, beta_phot)
    x0 = torch.clamp(HC_OVER_K / (lam0_m * T_p), 1e-6, 700.0)
    b_lam0 = TWO_HC2 / ((lam0_m ** 5) * torch.expm1(x0))
    D_beam = (A[None, :] ** (-2.5)) * b_lam0[:, None] / torch.clamp(f_surf_grid / np.pi, min=1e-35)

    bph_1d = beta_phot[:, None, None]
    bm_1d = beta_max[:, None, None]
    tau_1d = tau0_k[:, None, None]
    p_1d = p_idx[:, None, None]

    # 1) 광구 원반 구간 (0 <= beta_p <= beta_phot, I_0 = 1)
    bp_in = bph_1d * GL_NODES[None, None, :]
    dp_in = bph_1d * GL_WEIGHTS[None, None, :]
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

    # 2) 외곽 림 구간 (beta_phot < beta_p <= beta_max, I_0 = 0)
    span_out = torch.clamp(bm_1d - bph_1d, min=1e-5)
    bp_out = bph_1d + span_out * GL_NODES[None, None, :]
    dp_out = span_out * GL_WEIGHTS[None, None, :]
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
def synthesize_batch_gpu(wave_aa_t, wave_m_t, T_p, N_29, v_phot, v_max, tau0, eta_em, p_idx, amp1, amp2):
    W = wave_aa_t.shape[0]
    all_wave_m = torch.cat([wave_m_t, NIR_M_T], dim=0)
    f_surf_all = calc_f_surf_batch_gpu(all_wave_m, T_p, v_phot)

    scale = N_29[:, None] * 1e-29
    f_cont = scale * f_surf_all[:, :W]
    f_c1 = scale * f_surf_all[:, W:W + 1]
    f_c2 = scale * f_surf_all[:, W + 1:W + 2]

    beta_max = torch.clamp(v_max, max=0.95)
    abs_prod = torch.ones_like(f_cont)
    emit_sum = torch.zeros_like(f_cont)

    # 흡수와 방출 모두 동일한 LTE gf 가중치 비율에 의해 일관 결정
    for k in range(3):
        f_k = calc_single_line_powerlaw_gpu(
            wave_aa_t, SR_LINES_AA[k], T_p, v_phot, beta_max,
            SR_GF_WEIGHTS[k] * tau0, p_idx, n_grid=128
        )
        abs_prod = abs_prod * torch.clamp(f_k, max=1.0)
        emit_sum = emit_sum + torch.clamp(f_k - 1.0, min=0.0)

    m_pcyg = abs_prod + eta_em[:, None] * emit_sum

    w_row = wave_aa_t[None, :]
    nir_add = (
        amp1[:, None] * f_c1 * torch.exp(-0.5 * ((w_row - NIR_C1) / NIR_S1) ** 2)
        + amp2[:, None] * f_c2 * torch.exp(-0.5 * ((w_row - NIR_C2) / NIR_S2) ** 2)
    )
    return f_cont * m_pcyg + nir_add, m_pcyg


# =====================================================================
# Stage 1: 단일 에포크 독립 피팅 모델 (9D)
# =====================================================================
class SingleEpochGPUModel:
    def __init__(self, d, p_cfg):
        self.d = d
        # [T', N_29, v_phot, v_max, tau0, eta_em, p_idx, amp1, amp2]
        b_ep = p_cfg["bounds_ep"]
        bounds = [
            b_ep[0],
            p_cfg["n29_bounds"],
            b_ep[1],
            b_ep[2],
            b_ep[3],
            b_ep[4],
            (4.0, 9.5),
            b_ep[5],
            b_ep[6],
        ]
        self.bounds = np.array(bounds, dtype=np.float64)
        self.low = self.bounds[:, 0]
        self.high = self.bounds[:, 1]
        self.ndim = 9

        self.wave_aa_t = torch.tensor(d["wave"], device=DEVICE, dtype=DTYPE)
        self.wave_m_t = torch.tensor(d["wave"] * 1e-10, device=DEVICE, dtype=DTYPE)
        self.flux_t = torch.tensor(d["flux"], device=DEVICE, dtype=DTYPE)
        self.inv_var_t = torch.tensor(1.0 / (d["err"] ** 2), device=DEVICE, dtype=DTYPE)

    def log_prior_1d(self, th):
        if np.any(th < self.low) or np.any(th > self.high):
            return -np.inf
        if th[3] <= th[2] + 0.02:  # v_max > v_phot + 0.02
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
        f_mod, _ = synthesize_batch_gpu(
            self.wave_aa_t, self.wave_m_t,
            th[:, 0], th[:, 1], th[:, 2], th[:, 3], th[:, 4], th[:, 5], th[:, 6], th[:, 7], th[:, 8]
        )
        diff = self.flux_t[None, :] - f_mod
        chi2 = torch.sum((diff ** 2) * self.inv_var_t[None, :], dim=1).cpu().numpy()
        for pos_i, orig_i in enumerate(valid_idx):
            if np.isfinite(chi2[pos_i]):
                out_lp[orig_i] += -0.5 * chi2[pos_i]
            else:
                out_lp[orig_i] = -np.inf
        return out_lp

    def neg_log_post_1d(self, th):
        val = self.log_prob_batch(th[None, :])[0]
        return 1e30 if not np.isfinite(val) else float(-val)


# =====================================================================
# Stage 2: Shared-D_L Joint EPM 모델 (D_L_stat + p_idx 공유, v_phot_m 자유)
# =====================================================================
class SharedDLJointGPUModel:
    def __init__(self, datasets, phase_indices):
        self.datasets = [datasets[i] for i in phase_indices]
        self.phase_indices = phase_indices
        self.n_epochs = len(self.datasets)
        self.days_arr = np.array([d["days"] for d in self.datasets], dtype=np.float64)

        # 전역 변수(2D): [D_L_stat_Mpc, p_idx] + 에포크별 7D x M
        bounds = [(25.0, 65.0), (4.0, 9.5)]
        for idx in phase_indices:
            bounds.extend(PHASES[idx]["bounds_ep"])

        self.bounds = np.array(bounds, dtype=np.float64)
        self.low = self.bounds[:, 0]
        self.high = self.bounds[:, 1]
        self.ndim = len(self.bounds)

        self.wave_aa_t = [torch.tensor(d["wave"], device=DEVICE, dtype=DTYPE) for d in self.datasets]
        self.wave_m_t = [torch.tensor(d["wave"] * 1e-10, device=DEVICE, dtype=DTYPE) for d in self.datasets]
        self.flux_t = [torch.tensor(d["flux"], device=DEVICE, dtype=DTYPE) for d in self.datasets]
        self.inv_var_t = [torch.tensor(1.0 / (d["err"] ** 2), device=DEVICE, dtype=DTYPE) for d in self.datasets]

    def log_prior_1d(self, th):
        if np.any(th < self.low) or np.any(th > self.high):
            return -np.inf
        ep_all = th[2:].reshape(self.n_epochs, 7)
        vp_arr = ep_all[:, 1]
        vm_arr = ep_all[:, 2]
        if np.any(vm_arr <= vp_arr + 0.02):
            return -np.inf
        # 단조 광구 후퇴 조건: v_phot(t_1) > v_phot(t_2) > ...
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
        dl_stat_mpc = th[:, 0]
        p_idx = th[:, 1]
        ep_all = th[:, 2:].view(n_v, self.n_epochs, 7)
        total_ll = torch.zeros(n_v, device=DEVICE, dtype=DTYPE)

        dl_cm = dl_stat_mpc * MPC_TO_CM
        for m in range(self.n_epochs):
            t_sec = float(self.days_arr[m] * 86400.0)
            vp_m = ep_all[:, m, 1]
            # 연속광 정규화 인자와 선 광구 속도의 직접 EPM 결합
            theta_m = (vp_m * C_CGS * t_sec) / dl_cm
            n29_m = (theta_m ** 2) * 1e22

            f_mod, _ = synthesize_batch_gpu(
                self.wave_aa_t[m], self.wave_m_t[m],
                ep_all[:, m, 0], n29_m, vp_m, ep_all[:, m, 2],
                ep_all[:, m, 3], ep_all[:, m, 4], p_idx,
                ep_all[:, m, 5], ep_all[:, m, 6],
            )
            diff = self.flux_t[m][None, :] - f_mod
            chi2_m = torch.sum((diff ** 2) * self.inv_var_t[m][None, :], dim=1)
            total_ll = total_ll - 0.5 * chi2_m

        ll_np = total_ll.cpu().numpy()
        for pos_i, orig_i in enumerate(valid_idx):
            if np.isfinite(ll_np[pos_i]):
                out_lp[orig_i] += ll_np[pos_i]
            else:
                out_lp[orig_i] = -np.inf
        return out_lp

    def neg_log_post_1d(self, th):
        val = self.log_prob_batch(th[None, :])[0]
        return 1e30 if not np.isfinite(val) else float(-val)


# =====================================================================
# 도우미 함수: 통계, 코너플롯, 가로 H_0 플롯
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


def compute_h0_from_dl_stat(dl_stat_s, rng):
    dl_tot_s = dl_stat_s * (1.0 + SIGMA_SYS_DL * rng.standard_normal(len(dl_stat_s)))
    z_draws = Z_COSMIC_MEAN + Z_COSMIC_ERR * rng.standard_normal(len(dl_tot_s))
    h0_s = ((C_CGS * 1e-5) * z_draws / dl_tot_s) * (1.0 + 0.5 * (1.0 - Q0_DECEL) * z_draws)
    return dl_tot_s, h0_s


def compute_v_tau_powerlaw(vp, vm, p):
    r = vp / max(vm, vp + 1e-4)
    return float(((p - 1.0) / (p - 2.0)) * vp * ((1.0 - (r ** (p - 2.0))) / max(1e-8, 1.0 - (r ** (p - 1.0)))))


def render_corner_plot(samples, labels, out_path, title="", color="#1B365D"):
    n_dim = samples.shape[1]
    fig, axes = plt.subplots(n_dim, n_dim, figsize=(2.2 * n_dim, 2.2 * n_dim), dpi=220)
    plt.subplots_adjust(wspace=0.08, hspace=0.08)

    for i in range(n_dim):
        for j in range(n_dim):
            ax = axes[i, j]
            if j > i:
                ax.axis("off")
                continue

            if i == j:
                x = samples[:, i]
                q16, q50, q84 = np.percentile(x, [16, 50, 84])
                ax.hist(x, bins=32, density=True, color=color, alpha=0.35, edgecolor=color, lw=1.0)
                ax.axvline(q16, color="#D32F2F", ls="--", lw=1.0)
                ax.axvline(q50, color="#111111", ls="-", lw=1.2)
                ax.axvline(q84, color="#D32F2F", ls="--", lw=1.0)
                ax.set_yticks([])
                fmt = ".2f" if abs(q50) >= 10 else ".3f"
                ax.set_title(
                    rf"{labels[i]} = ${q50:{fmt}}^{{+{q84-q50:{fmt}}}}_{{-{q50-q16:{fmt}}}}$",
                    fontsize=8.5, pad=4
                )
            else:
                x = samples[:, j]
                y = samples[:, i]
                H, xedges, yedges = np.histogram2d(x, y, bins=30)
                H = gaussian_filter(H.T, sigma=1.1)
                xc = 0.5 * (xedges[:-1] + xedges[1:])
                yc = 0.5 * (yedges[:-1] + yedges[1:])
                ax.pcolormesh(xedges, yedges, H, cmap="Blues", shading="auto")

                H_flat = np.sort(H.ravel())[::-1]
                cdf = np.cumsum(H_flat) / max(1e-12, np.sum(H_flat))
                lev68 = float(H_flat[np.searchsorted(cdf, 0.68)])
                lev95 = float(H_flat[np.searchsorted(cdf, 0.95)])
                if lev95 < lev68:
                    ax.contour(xc, yc, H, levels=[lev95, lev68], colors=[color, "#0D1B2A"], linewidths=[0.9, 1.3])

            if i < n_dim - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(labels[j], fontsize=9.5)
                ax.tick_params(axis="x", labelsize=7.5, rotation=30)

            if j > 0 or i == 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(labels[i], fontsize=9.5)
                ax.tick_params(axis="y", labelsize=7.5)

    if title:
        fig.suptitle(title, fontsize=13, fontweight="bold", y=0.995)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def run_mcmc_engine(model, theta_init, n_steps, burn_in, desc):
    print(f"\n--- [GPU MCMC] {desc} (ndim={model.ndim}D, Walkers={N_WALKERS}, Steps={n_steps}) ---")
    opt = minimize(model.neg_log_post_1d, theta_init, method="Powell", options={"maxiter": 400, "ftol": 1e-3})
    best_init = opt.x if np.isfinite(model.log_prior_1d(opt.x)) else theta_init

    rng = np.random.default_rng(2026)
    spans = model.high - model.low
    pos = []
    for _ in range(N_WALKERS):
        for _try in range(5000):
            cand = best_init + 0.015 * spans * rng.standard_normal(model.ndim)
            if np.isfinite(model.log_prior_1d(cand)):
                pos.append(cand)
                break
        else:
            pos.append(best_init.copy())
    pos = np.asarray(pos, dtype=np.float64)

    t0 = time.time()
    moves = [(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)]
    sampler = emcee.EnsembleSampler(N_WALKERS, model.ndim, model.log_prob_batch, vectorize=True, moves=moves)
    sampler.run_mcmc(pos, n_steps, progress=True)
    elapsed = (time.time() - t0) / 60.0
    samples = sampler.get_chain(discard=burn_in, thin=THIN_STEP, flat=True)
    return samples, elapsed


def plot_h0_horizontal(single_summaries, joint_summaries, out_path):
    entries = [
        ("Planck 2018 (CMB)", 67.40, 0.50, 0.50, 1.00, 1.00, "#5E35B1", "s", "lit"),
        ("SH0ES 2022 (Cepheid-SN Ia)", 73.04, 1.04, 1.04, 2.08, 2.08, "#EF6C00", "s", "lit"),
        ("Abbott et al. (2017, GW170817)", 70.00, 12.00, 8.00, 24.00, 14.00, "#546E7A", "D", "lit"),
        ("Sneppen et al. (2023a, Nature)", 65.60, 3.40, 3.40, 6.80, 6.80, "#2E7D32", "^", "lit"),
        ("Sneppen et al. (2023b, A&A)", 67.00, 3.60, 3.60, 7.20, 7.20, "#00838F", "^", "lit"),
    ]

    for s in single_summaries:
        h = s["H0_km_s_Mpc"]
        entries.append((f"Single-Epoch: {s['short']} ({s['days']}d)", h["median"], h["err_plus"], h["err_minus"], h["err2_plus"], h["err2_minus"], "#455A64", "v", "single"))

    joint_specs = [
        ("SharedDL_1to2d", r"Joint Shared-$D_L$ (Days 1–2)", "#1565C0", "o"),
        ("SharedDL_1to3d", r"Joint Shared-$D_L$ (Days 1–3)", "#00695C", "o"),
        ("SharedDL_1to4d", r"Joint Shared-$D_L$ (Days 1–4)", "#B71C1C", "o"),
    ]
    for tag, lbl, col, mk in joint_specs:
        h = joint_summaries[tag]["H0_km_s_Mpc"]
        entries.append((lbl, h["median"], h["err_plus"], h["err_minus"], h["err2_plus"], h["err2_minus"], col, mk, "joint"))

    fig, ax = plt.subplots(figsize=(10.8, 7.4), dpi=300)
    ax.axvspan(67.4 - 0.5, 67.4 + 0.5, color="#5E35B1", alpha=0.14, zorder=0)
    ax.axvspan(73.04 - 1.04, 73.04 + 1.04, color="#EF6C00", alpha=0.14, zorder=0)
    ax.axvline(67.4, color="#5E35B1", ls=":", lw=1.1, zorder=1)
    ax.axvline(73.04, color="#EF6C00", ls=":", lw=1.1, zorder=1)

    y_positions = np.arange(len(entries))[::-1]
    for y, (lbl, med, ep1, em1, ep2, em2, col, mk, kind) in zip(y_positions, entries):
        ax.hlines(y, med - em2, med + ep2, color=col, lw=1.2, alpha=0.45, zorder=2)
        ax.errorbar(
            med, y, xerr=[[em1], [ep1]],
            fmt=mk, color=col, ecolor=col,
            elinewidth=2.6 if kind == "joint" else 1.9,
            capsize=4.5, capthick=1.5,
            markersize=7.8 if kind == "joint" else 6.2, zorder=4
        )
        ax.text(
            med + ep1 + 0.7, y,
            rf"${med:.1f}^{{+{ep1:.1f}}}_{{-{em1:.1f}}}$",
            va="center", ha="left", fontsize=8.8,
            fontweight="bold" if kind == "joint" else "normal", color=col
        )

    ax.axhline(y_positions[4] - 0.5, color="gray", ls="--", lw=0.9, alpha=0.6)
    ax.axhline(y_positions[8] - 0.5, color="gray", ls="--", lw=0.9, alpha=0.6)

    ax.set_yticks(y_positions)
    ax.set_yticklabels([e[0] for e in entries], fontsize=9.5)
    for tick_lbl, e in zip(ax.get_yticklabels(), entries):
        if e[8] == "joint":
            tick_lbl.set_fontweight("bold")

    ax.set_xlim(52, 92)
    ax.set_ylim(-0.7, len(entries) - 0.3)
    ax.set_xlabel(r"Hubble Constant $H_0\ [\mathrm{km\ s^{-1}\ Mpc^{-1}}]$", fontsize=11.5, fontweight="bold")
    ax.set_title("Comparison of $H_0$: Literature vs. Single-Epoch & Shared-$D_L$ Joint Kilonova EPM", fontsize=11.8, fontweight="bold")
    ax.grid(True, axis="x", ls=":", alpha=0.45)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


# =====================================================================
# 메인 통합 실행부
# =====================================================================
def main():
    out_dir = os.path.join(os.getcwd(), "output_results", "SharedDL_Joint_GPU")
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(2026)

    print(f"=== [0] GPU 확인: {torch.cuda.get_device_name(0)} | VLT/X-Shooter (4000-21500 AA) 로드 ===")
    datasets = []
    for p in PHASES:
        local_file = os.path.join(out_dir, p["file"])
        w_clean, f_clean, e_clean, w_raw, f_raw = load_clean_spectrum(p["url"], local_file)
        eff_err = np.maximum(e_clean, 0.05 * np.abs(f_clean))
        datasets.append({
            "label": p["label"],
            "short": p["short"],
            "days": p["days"],
            "wave": w_clean[::SUBSAMPLE_STEP],
            "flux": f_clean[::SUBSAMPLE_STEP],
            "err": eff_err[::SUBSAMPLE_STEP],
            "wave_raw": w_raw,
            "flux_raw": f_raw,
        })
        print(f"  - {p['label']}: 피팅 픽셀 수 = {len(datasets[-1]['wave'])}")

    # -----------------------------------------------------------------
    # Stage 1: Single-Epoch Independent Fits (OB1..OB4)
    # -----------------------------------------------------------------
    single_summaries = []
    for idx, (d, p_cfg) in enumerate(zip(datasets, PHASES)):
        s_model = SingleEpochGPUModel(d, p_cfg)
        ep0 = p_cfg["p_init_ep"]
        th_init = np.array([ep0[0], p_cfg["n29_init"], ep0[1], ep0[2], ep0[3], ep0[4], 6.0, ep0[5], ep0[6]], dtype=np.float64)
        samples, elapsed = run_mcmc_engine(s_model, th_init, N_STEPS_SINGLE, BURN_IN_SINGLE, f"Single {p_cfg['label']}")
        np.save(os.path.join(out_dir, f"samples_single_{p_cfg['short']}.npy"), samples)

        n29_s = samples[:, 1]
        vp_s = samples[:, 2]
        t_sec = float(d["days"] * 86400.0)
        theta_s = np.sqrt(n29_s * 1e-22)
        dl_stat_s = (vp_s * C_CGS * t_sec) / theta_s / MPC_TO_CM
        dl_tot_s, h0_s = compute_h0_from_dl_stat(dl_stat_s, rng)

        med = np.median(samples, axis=0)
        f_mod_t, m_pcyg_t = synthesize_batch_gpu(
            s_model.wave_aa_t, s_model.wave_m_t,
            *[torch.tensor([v], device=DEVICE, dtype=DTYPE) for v in med]
        )
        f_mod = f_mod_t[0].cpu().numpy()
        m_pcyg = m_pcyg_t[0].cpu().numpy()
        chi2 = float(np.sum(((d["flux"] - f_mod) / d["err"]) ** 2))

        trough_mask = (d["wave"] >= 7000.0) & (d["wave"] <= 10327.311)
        lam_min = d["wave"][trough_mask][np.argmin(m_pcyg[trough_mask])]
        r_ratio = lam_min / 10327.311
        v_trough = float((1.0 - r_ratio ** 2) / (1.0 + r_ratio ** 2))
        v_tau = compute_v_tau_powerlaw(med[2], med[3], med[6])

        single_summaries.append({
            "label": d["label"],
            "short": d["short"],
            "days": d["days"],
            "elapsed_min": round(elapsed, 2),
            "reduced_chi2": float(chi2 / max(1, len(d["wave"]) - 9)),
            "T_prime_K": stat_1d(samples[:, 0]),
            "N_29": stat_1d(n29_s),
            "v_phot_c": stat_1d(vp_s),
            "v_trough_c": v_trough,
            "v_tau_mean_c": v_tau,
            "p_index": stat_1d(samples[:, 6]),
            "eta_em": stat_1d(samples[:, 5]),
            "D_L_stat_Mpc": stat_1d(dl_stat_s),
            "D_L_tot_Mpc": stat_1d(dl_tot_s),
            "H0_km_s_Mpc": stat_1d(h0_s),
            "med_theta": med.tolist(),
        })

    # -----------------------------------------------------------------
    # Stage 2: Shared-D_L Joint EPM (1-2d, 1-3d, 1-4d)
    # -----------------------------------------------------------------
    joint_cases = [
        ("SharedDL_1to2d", [0, 1]),
        ("SharedDL_1to3d", [0, 1, 2]),
        ("SharedDL_1to4d", [0, 1, 2, 3]),
    ]
    joint_summaries = {}

    for tag, p_idx_list in joint_cases:
        case_dir = os.path.join(out_dir, tag)
        os.makedirs(case_dir, exist_ok=True)
        j_model = SharedDLJointGPUModel(datasets, p_idx_list)

        # Single-epoch 최적값을 초기 출발점으로 활용
        p0_list = [42.5, 6.0]
        for idx in p_idx_list:
            sm = single_summaries[idx]["med_theta"]
            # [T', v_phot, v_max, tau0, eta_em, amp1, amp2]
            p0_list.extend([sm[0], sm[2], sm[3], sm[4], sm[5], sm[7], sm[8]])
        # 단조 감소 보장
        for m in range(1, len(p_idx_list)):
            prev_vp = p0_list[2 + (m - 1) * 7 + 1]
            curr_vp = p0_list[2 + m * 7 + 1]
            if curr_vp >= prev_vp:
                p0_list[2 + m * 7 + 1] = prev_vp - 0.015

        samples, elapsed = run_mcmc_engine(j_model, np.array(p0_list, dtype=np.float64), N_STEPS_JOINT, BURN_IN_JOINT, f"Joint {tag}")
        np.save(os.path.join(case_dir, "joint_samples.npy"), samples)

        dl_stat_s = samples[:, 0]
        p_s = samples[:, 1]
        dl_tot_s, h0_s = compute_h0_from_dl_stat(dl_stat_s, rng)

        # 전역 코너플롯
        g_cols = [dl_stat_s, dl_tot_s, h0_s, p_s]
        g_lbls = [r"$D_{L,\mathrm{stat}}$", r"$D_{L,\mathrm{tot}}$", r"$H_0$", r"$p$"]
        for m, d in enumerate(j_model.datasets):
            g_cols.append(samples[:, 2 + m * 7 + 1])
            g_lbls.append(rf"$v_{{\mathrm{{phot}},{d['short']}}}$")
        render_corner_plot(
            np.column_stack(g_cols), g_lbls,
            os.path.join(case_dir, f"Corner_Global_{tag}.png"),
            title=f"Global & Velocity Posteriors ({tag})"
        )

        # 에포크별 7D 코너플롯
        ep_lbls = [r"$T'\ [\mathrm{K}]$", r"$v_{\mathrm{phot}}$", r"$v_{\max}$", r"$\tau_0$", r"$\eta_{\mathrm{em}}$", r"$A_1$", r"$A_2$"]
        for m, d in enumerate(j_model.datasets):
            render_corner_plot(
                samples[:, 2 + m * 7: 2 + (m + 1) * 7], ep_lbls,
                os.path.join(case_dir, f"Corner_{d['short']}_{tag}.png"),
                title=f"{d['label']} Posteriors ({tag})"
            )

        med = np.median(samples, axis=0)
        ep_med = med[2:].reshape(len(p_idx_list), 7)
        total_chi2 = 0.0
        total_pix = 0
        epochs_out = []

        for m, d in enumerate(j_model.datasets):
            T_p, vp, vm, tau0, eta_em, a1, a2 = ep_med[m]
            t_sec = float(d["days"] * 86400.0)
            n29_val = float((((vp * C_CGS * t_sec) / (med[0] * MPC_TO_CM)) ** 2) * 1e22)

            f_mod_t, m_pcyg_t = synthesize_batch_gpu(
                j_model.wave_aa_t[m], j_model.wave_m_t[m],
                *[torch.tensor([val], device=DEVICE, dtype=DTYPE) for val in
                  (T_p, n29_val, vp, vm, tau0, eta_em, med[1], a1, a2)]
            )
            f_mod = f_mod_t[0].cpu().numpy()
            m_pcyg = m_pcyg_t[0].cpu().numpy()
            chi2_m = float(np.sum(((d["flux"] - f_mod) / d["err"]) ** 2))
            total_chi2 += chi2_m
            total_pix += len(d["wave"])

            trough_mask = (d["wave"] >= 7000.0) & (d["wave"] <= 10327.311)
            lam_min = d["wave"][trough_mask][np.argmin(m_pcyg[trough_mask])]
            r_ratio = lam_min / 10327.311
            v_trough = float((1.0 - r_ratio ** 2) / (1.0 + r_ratio ** 2))
            v_tau = compute_v_tau_powerlaw(vp, vm, med[1])

            vp_s = samples[:, 2 + m * 7 + 1]
            n29_s = (((vp_s * C_CGS * t_sec) / (dl_stat_s * MPC_TO_CM)) ** 2) * 1e22

            epochs_out.append({
                "label": d["label"],
                "days": d["days"],
                "chi2": chi2_m,
                "v_phot_c": stat_1d(vp_s),
                "v_trough_c": v_trough,
                "v_tau_mean_c": v_tau,
                "N_29": stat_1d(n29_s),
                "T_prime_K": stat_1d(samples[:, 2 + m * 7]),
                "eta_em": stat_1d(samples[:, 2 + m * 7 + 4]),
            })

        dof = max(1, total_pix - j_model.ndim)
        red_chi2 = total_chi2 / dof
        bic = total_chi2 + j_model.ndim * np.log(total_pix)

        joint_summaries[tag] = {
            "tag": tag,
            "phase_indices": p_idx_list,
            "elapsed_min": round(elapsed, 2),
            "ndim": int(j_model.ndim),
            "total_pixels": int(total_pix),
            "total_chi2": float(total_chi2),
            "global_reduced_chi2": float(red_chi2),
            "BIC": float(bic),
            "p_index": stat_1d(p_s),
            "D_L_stat_Mpc": stat_1d(dl_stat_s),
            "D_L_tot_Mpc": stat_1d(dl_tot_s),
            "H0_km_s_Mpc": stat_1d(h0_s),
            "epochs": epochs_out,
            "med_theta": med.tolist(),
        }

    full_summary = {"single_epochs": single_summaries, "joint_shared_dl": joint_summaries}
    with open(os.path.join(out_dir, "comparison_shared_dl_summary.json"), "w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2, ensure_ascii=False)

    # 콘솔 최종 비교표 출력
    print("\n====================================================================================")
    print(" [Stage 1: Single-Epoch Independent Fits 요약]")
    print("====================================================================================")
    for s in single_summaries:
        vp = s["v_phot_c"]
        print(
            f"[{s['short']}] Red.Chi2={s['reduced_chi2']:.3f} | v_phot={vp['median']:.3f}c (+{vp['err_plus']:.3f}/-{vp['err_minus']:.3f}) | "
            f"v_trough={s['v_trough_c']:.3f}c | <v>_tau={s['v_tau_mean_c']:.3f}c | p={s['p_index']['median']:.2f} | "
            f"D_L={s['D_L_tot_Mpc']['median']:.2f} Mpc | H_0={s['H0_km_s_Mpc']['median']:.2f}"
        )

    print("\n====================================================================================")
    print(" [Stage 2: Shared-D_L Joint EPM 요약]")
    print("====================================================================================")
    for tag, _ in joint_cases:
        js = joint_summaries[tag]
        print(
            f"[{tag:14s}] ({js['elapsed_min']:4.1f}m) Red.Chi2={js['global_reduced_chi2']:.3f} | BIC={js['BIC']:.1f} | "
            f"p={js['p_index']['median']:.2f} | D_L={js['D_L_tot_Mpc']['median']:.2f} Mpc | "
            f"H_0={js['H0_km_s_Mpc']['median']:.2f}(+{js['H0_km_s_Mpc']['err_plus']:.2f}/-{js['H0_km_s_Mpc']['err_minus']:.2f})"
        )
        for ep in js["epochs"]:
            vp = ep["v_phot_c"]["median"]
            print(f"    -> {ep['label']}: v_phot={vp:.3f}c, v_trough={ep['v_trough_c']:.3f}c, <v>_tau={ep['v_tau_mean_c']:.3f}c, N29={ep['N_29']['median']:.3f}")

    # 도판 1: 가로 오차막대 H_0 비교 플롯
    plot_h0_horizontal(single_summaries, joint_summaries, os.path.join(out_dir, "SharedDL_H0_Horizontal.png"))

    # 도판 2: Single-Epoch vs SharedDL_1to4d 스펙트럼 피팅 비교
    fig2, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=300)
    axes = axes.flatten()
    w_grid = np.linspace(4000.0, 21500.0, 1200)
    w_grid_aa_t = torch.tensor(w_grid, device=DEVICE, dtype=DTYPE)
    w_grid_m_t = torch.tensor(w_grid * 1e-10, device=DEVICE, dtype=DTYPE)

    j4_med = np.array(joint_summaries["SharedDL_1to4d"]["med_theta"])
    j4_ep = j4_med[2:].reshape(4, 7)

    for m, d in enumerate(datasets):
        ax = axes[m]
        sm = single_summaries[m]["med_theta"]
        f_sin_t, _ = synthesize_batch_gpu(
            w_grid_aa_t, w_grid_m_t,
            *[torch.tensor([val], device=DEVICE, dtype=DTYPE) for val in sm]
        )

        T_p, vp, vm, tau0, eta_em, a1, a2 = j4_ep[m]
        t_sec = float(d["days"] * 86400.0)
        n29_j = float((((vp * C_CGS * t_sec) / (j4_med[0] * MPC_TO_CM)) ** 2) * 1e22)
        f_jnt_t, _ = synthesize_batch_gpu(
            w_grid_aa_t, w_grid_m_t,
            *[torch.tensor([val], device=DEVICE, dtype=DTYPE) for val in
              (T_p, n29_j, vp, vm, tau0, eta_em, j4_med[1], a1, a2)]
        )

        ax.plot(d["wave_raw"], d["flux_raw"], color="silver", lw=0.6, label="VLT/X-Shooter")
        ax.plot(w_grid, f_sin_t[0].cpu().numpy(), color="#1565C0", ls="--", lw=1.7, label=rf"Single Fit ($v_{{\mathrm{{phot}}}}={sm[2]:.3f}c$)")
        ax.plot(w_grid, f_jnt_t[0].cpu().numpy(), color="#B71C1C", lw=1.9, label=rf"Shared-$D_L$ Joint ($v_{{\mathrm{{phot}}}}={vp:.3f}c$)")
        ax.set_title(d["label"], fontweight="bold")
        ax.set_xlim(4000, 21500)
        ax.set_xlabel(r"Rest Wavelength [$\mathrm{\AA}$]")
        ax.set_ylabel(r"$F_\lambda\ [\mathrm{erg\,s^{-1}\,cm^{-2}\,\AA^{-1}}]$")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8.5, loc="upper right")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "SharedDL_Spectra_Fit.png"), dpi=300)
    plt.close(fig2)

    print(f"\n--> 전체 완료! 결과 폴더: {out_dir}")


if __name__ == "__main__":
    main()
