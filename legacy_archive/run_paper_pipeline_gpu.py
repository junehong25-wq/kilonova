#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_paper_pipeline_gpu.py
AT2017gfo 3D 상대론적 복사전달 + EPM 최종 통합 GPU 파이프라인 (ApJ 논문 및 랩미팅 완결판)
- 모든 에포크 코너플롯을 논문 Table 1의 9개 파라미터 순서로 통일:
  [T', N_29, v_max, v_phot, tau_0, eta_em, p, A_1, A_2]
- 전역·우주론 공유 파라미터 코너플롯(Corner_Global_*) 별도 출력
- 이미 샘플링된 .npy 체인이 있을 경우 '--replot-only' 옵션으로 5초 만에 도판/표만 재생성 가능
"""

import os
import sys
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
from matplotlib.gridspec import GridSpec
from scipy import constants
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
import emcee

warnings.filterwarnings("ignore")

REPLOT_ONLY = ("--replot-only" in sys.argv)

if not REPLOT_ONLY and not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU를 찾을 수 없습니다. GPU 서버 환경을 확인하세요.")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float64

# =====================================================================
# 1. 물리·우주론 상수 및 GPU 구적 노드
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

# main.tex Eq.(16)-(17) & Table 1 동일 상수·라벨
SR_LINES_AA = (10036.65, 10327.311, 10914.887)
SR_GF_WEIGHTS = (1.0 / 13.8, 8.1 / 13.8, 4.7 / 13.8)
SR_EMIT_WEIGHTS = (0.12, 1.00, 0.15)
NIR_C1, NIR_S1 = 15500.0, 580.0
NIR_C2, NIR_S2 = 20200.0, 800.0

TABLE1_CORNER_LABELS = [
    r"$T'\ [\mathrm{K}]$",
    r"$N_{29}$",
    r"$v_{\max}\ [c]$",
    r"$v_{\mathrm{phot}}\ [c]$",
    r"$\tau_0$",
    r"$\eta_{\mathrm{em}}$",
    r"$p$",
    r"$A_1$",
    r"$A_2$",
]

SIGMA_SYS_DL = 0.0280
Z_COSMIC_MEAN = 0.00986
Z_COSMIC_ERR = 0.00049
Q0_DECEL = -0.53

TELLURIC_BANDS = [(13100.0, 14450.0), (17500.0, 19250.0)]

SUBSAMPLE_STEP = 10
N_WALKERS = 80
N_STEPS_SINGLE = 7000
BURN_IN_SINGLE = 3000
N_STEPS_JOINT = 10000
BURN_IN_JOINT = 4500
THIN_STEP = 5

_xi20, _wi20 = np.polynomial.legendre.leggauss(20)
GL_MU_N = torch.tensor(0.5 * (_xi20 + 1.0), device=DEVICE, dtype=DTYPE)
GL_MU_W = torch.tensor(0.5 * _wi20, device=DEVICE, dtype=DTYPE)

_xi32, _wi32 = np.polynomial.legendre.leggauss(32)
GL_P_N = torch.tensor(0.5 * (_xi32 + 1.0), device=DEVICE, dtype=DTYPE)
GL_P_W = torch.tensor(0.5 * _wi32, device=DEVICE, dtype=DTYPE)

NIR_M_T = torch.tensor([NIR_C1 * 1e-10, NIR_C2 * 1e-10], device=DEVICE, dtype=DTYPE)

PHASES = [
    {
        "label": "Phase +1.43d (OB1)",
        "short": "OB1",
        "days": 1.427,
        "url": "https://sid.erda.dk/share_redirect/df1fMhon6Z/dereddened%2Bderedshifted_spectra/AT2017gfo_ENGRAVE_v1.0_XSHOOTER_MJD-57983.969_Phase%2B1.43d_deredz.dat",
        "file": "OB1_1.43d.dat",
        "p_init_ep": [4450.0, 0.265, 0.440, 1.35, 0.05, 0.10, 0.36],
        "bounds_ep": [
            (3800.0, 5600.0),  # T'
            (0.18, 0.34),      # v_phot
            (0.30, 0.54),      # v_max
            (0.20, 4.50),      # tau0
            (0.00, 1.50),      # eta_em
            (0.00, 0.50),      # A1
            (0.00, 0.80),      # A2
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
        "p_init_ep": [3280.0, 0.215, 0.390, 1.45, 0.85, 0.11, 0.22],
        "bounds_ep": [
            (2700.0, 4200.0),
            (0.14, 0.29),
            (0.26, 0.50),
            (0.20, 5.00),
            (0.00, 4.00),
            (0.00, 0.50),
            (0.00, 0.80),
        ],
        "n29_bounds": (0.65, 1.65),
        "n29_init": 1.08,
    },
    {
        "label": "Phase +3.41d (OB3)",
        "short": "OB3",
        "days": 3.413,
        "url": "https://sid.erda.dk/share_redirect/df1fMhon6Z/dereddened%2Bderedshifted_spectra/AT2017gfo_ENGRAVE_v1.0_XSHOOTER_MJD-57985.974_Phase%2B3.41d_deredz.dat",
        "file": "OB3_3.41d.dat",
        "p_init_ep": [2890.0, 0.175, 0.340, 1.35, 3.20, 0.23, 0.45],
        "bounds_ep": [
            (2200.0, 3500.0),
            (0.11, 0.25),
            (0.22, 0.46),
            (0.20, 6.00),
            (0.50, 9.00),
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
        "p_init_ep": [2665.0, 0.150, 0.280, 0.55, 14.0, 0.32, 0.50],
        "bounds_ep": [
            (2000.0, 3200.0),
            (0.09, 0.22),
            (0.18, 0.42),
            (0.10, 4.00),
            (2.00, 25.0),
            (0.00, 0.80),
            (0.00, 1.00),
        ],
        "n29_bounds": (1.10, 2.80),
        "n29_init": 1.60,
    },
]

P_INDEX_BOUNDS = (1.5, 8.0)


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

    mask = (
        (wave >= 4000.0) & (wave <= 21500.0)
        & ~((wave > 13100.0) & (wave < 14450.0))
        & ~((wave > 17500.0) & (wave < 19250.0))
        & ~((wave > 5330.0) & (wave < 5740.0))
    )
    return wave[mask], flux[mask], err[mask], wave, flux


# =====================================================================
# 2. 100% PyTorch CUDA GPU 복사전달 엔진
# =====================================================================
@torch.no_grad()
def calc_f_surf_batch_gpu(wave_m_t, T_p, beta_phot):
    gamma = torch.rsqrt(1.0 - beta_phot ** 2)
    mu_p = GL_MU_N[None, :]
    b_col = beta_phot[:, None]

    delta = gamma[:, None] * (1.0 + b_col * mu_p)
    ang_w = ((mu_p + b_col) / (delta ** 3)) * GL_MU_W[None, :]

    denom_t = delta[:, None, :] * T_p[:, None, None]
    x = torch.clamp(HC_OVER_K / (wave_m_t[None, :, None] * denom_t), 1e-6, 700.0)
    b_lam = TWO_HC2 / ((wave_m_t[None, :, None] ** 5) * torch.expm1(x))

    return 2.0 * np.pi * gamma[:, None] * torch.sum(b_lam * ang_w[:, None, :], dim=-1)


@torch.no_grad()
def calc_single_line_powerlaw_gpu(wave_aa_t, lam0_aa, T_p, beta_phot, beta_max, tau0_k, p_idx, n_grid=288):
    K = T_p.shape[0]
    lam0_m = lam0_aa * 1e-10

    lam_min = lam0_aa * 0.55
    lam_max = lam0_aa * 1.45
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

    for k in range(3):
        f_k = calc_single_line_powerlaw_gpu(
            wave_aa_t, SR_LINES_AA[k], T_p, v_phot, beta_max,
            SR_GF_WEIGHTS[k] * tau0, p_idx, n_grid=288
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
# 3. 세 가지 물리 모델 래퍼
# =====================================================================
class SingleEpochGPUModel:
    def __init__(self, d, p_cfg):
        b_ep = p_cfg["bounds_ep"]
        bounds = [b_ep[0], p_cfg["n29_bounds"], b_ep[1], b_ep[2], b_ep[3], b_ep[4], P_INDEX_BOUNDS, b_ep[5], b_ep[6]]
        self.bounds = np.array(bounds, dtype=np.float64)
        self.low, self.high = self.bounds[:, 0], self.bounds[:, 1]
        self.ndim = 9

        self.wave_aa_t = torch.tensor(d["wave"], device=DEVICE, dtype=DTYPE)
        self.wave_m_t = torch.tensor(d["wave"] * 1e-10, device=DEVICE, dtype=DTYPE)
        self.flux_t = torch.tensor(d["flux"], device=DEVICE, dtype=DTYPE)
        self.inv_var_t = torch.tensor(1.0 / (d["err"] ** 2), device=DEVICE, dtype=DTYPE)

    def log_prior_1d(self, th):
        if np.any(th < self.low) or np.any(th > self.high) or th[3] <= th[2] + 0.02:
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
        f_mod, _, _ = synthesize_batch_gpu(
            self.wave_aa_t, self.wave_m_t,
            th[:, 0], th[:, 1], th[:, 2], th[:, 3], th[:, 4], th[:, 5], th[:, 6], th[:, 7], th[:, 8]
        )
        diff = self.flux_t[None, :] - f_mod
        chi2 = torch.sum((diff ** 2) * self.inv_var_t[None, :], dim=1).cpu().numpy()
        for pos_i, orig_i in enumerate(valid_idx):
            out_lp[orig_i] = (out_lp[orig_i] - 0.5 * chi2[pos_i]) if np.isfinite(chi2[pos_i]) else -np.inf
        return out_lp

    def neg_log_post_1d(self, th):
        val = self.log_prob_batch(th[None, :])[0]
        return 1e30 if not np.isfinite(val) else float(-val)


class SharedDLJointGPUModel:
    def __init__(self, datasets, phase_indices):
        self.datasets = [datasets[i] for i in phase_indices]
        self.phase_indices = phase_indices
        self.n_epochs = len(self.datasets)
        self.days_arr = np.array([d["days"] for d in self.datasets], dtype=np.float64)

        bounds = [(25.0, 65.0), P_INDEX_BOUNDS]
        for idx in phase_indices:
            bounds.extend(PHASES[idx]["bounds_ep"])
        self.bounds = np.array(bounds, dtype=np.float64)
        self.low, self.high = self.bounds[:, 0], self.bounds[:, 1]
        self.ndim = len(self.bounds)

        self.wave_aa_t = [torch.tensor(d["wave"], device=DEVICE, dtype=DTYPE) for d in self.datasets]
        self.wave_m_t = [torch.tensor(d["wave"] * 1e-10, device=DEVICE, dtype=DTYPE) for d in self.datasets]
        self.flux_t = [torch.tensor(d["flux"], device=DEVICE, dtype=DTYPE) for d in self.datasets]
        self.inv_var_t = [torch.tensor(1.0 / (d["err"] ** 2), device=DEVICE, dtype=DTYPE) for d in self.datasets]

    def log_prior_1d(self, th):
        if np.any(th < self.low) or np.any(th > self.high):
            return -np.inf
        ep_all = th[2:].reshape(self.n_epochs, 7)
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
        p_idx = th[:, 1]
        ep_all = th[:, 2:].view(n_v, self.n_epochs, 7)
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
            total_ll = total_ll - 0.5 * torch.sum((diff ** 2) * self.inv_var_t[m][None, :], dim=1)

        ll_np = total_ll.cpu().numpy()
        for pos_i, orig_i in enumerate(valid_idx):
            out_lp[orig_i] = (out_lp[orig_i] + ll_np[pos_i]) if np.isfinite(ll_np[pos_i]) else -np.inf
        return out_lp

    def neg_log_post_1d(self, th):
        val = self.log_prob_batch(th[None, :])[0]
        return 1e30 if not np.isfinite(val) else float(-val)


class HydroJointGPUModel:
    def __init__(self, datasets, phase_indices, fixed_n=None):
        self.datasets = [datasets[i] for i in phase_indices]
        self.phase_indices = phase_indices
        self.n_epochs = len(self.datasets)
        self.days_arr = np.array([d["days"] for d in self.datasets], dtype=np.float64)
        self.fixed_n = fixed_n

        bounds = [(0.35, 1.50), (0.18, 0.34)]
        if fixed_n is None:
            bounds.append((2.5, 14.0))
        bounds.append(P_INDEX_BOUNDS)

        for idx in phase_indices:
            b = PHASES[idx]["bounds_ep"]
            bounds.extend([b[0], b[2], b[3], b[4], b[5], b[6]])

        self.bounds = np.array(bounds, dtype=np.float64)
        self.low, self.high = self.bounds[:, 0], self.bounds[:, 1]
        self.ndim = len(self.bounds)
        self.ep_offset = 4 if fixed_n is None else 3

        self.wave_aa_t = [torch.tensor(d["wave"], device=DEVICE, dtype=DTYPE) for d in self.datasets]
        self.wave_m_t = [torch.tensor(d["wave"] * 1e-10, device=DEVICE, dtype=DTYPE) for d in self.datasets]
        self.flux_t = [torch.tensor(d["flux"], device=DEVICE, dtype=DTYPE) for d in self.datasets]
        self.inv_var_t = [torch.tensor(1.0 / (d["err"] ** 2), device=DEVICE, dtype=DTYPE) for d in self.datasets]

    def log_prior_1d(self, th):
        if np.any(th < self.low) or np.any(th > self.high):
            return -np.inf
        th0_11, v0 = th[0], th[1]
        n_idx = th[2] if self.fixed_n is None else float(self.fixed_n)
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
        th0_11 = th[:, 0]
        v0 = th[:, 1]
        if self.fixed_n is None:
            n_idx = th[:, 2]
            p_idx = th[:, 3]
        else:
            n_idx = torch.full((n_v,), float(self.fixed_n), device=DEVICE, dtype=DTYPE)
            p_idx = th[:, 2]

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
                ep_all[:, m, 4], ep_all[:, m, 5],
            )
            diff = self.flux_t[m][None, :] - f_mod
            total_ll = total_ll - 0.5 * torch.sum((diff ** 2) * self.inv_var_t[m][None, :], dim=1)

        ll_np = total_ll.cpu().numpy()
        for pos_i, orig_i in enumerate(valid_idx):
            out_lp[orig_i] = (out_lp[orig_i] + ll_np[pos_i]) if np.isfinite(ll_np[pos_i]) else -np.inf
        return out_lp

    def neg_log_post_1d(self, th):
        val = self.log_prob_batch(th[None, :])[0]
        return 1e30 if not np.isfinite(val) else float(-val)


# =====================================================================
# 4. 통계, 수렴 진단, Table 1 9-파라미터 코너플롯 렌더러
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


def compute_split_rhat(chain_3d):
    n_s, n_w, n_d = chain_3d.shape
    half = n_s // 2
    if half < 10:
        return 1.0, 1.0
    split = np.concatenate([chain_3d[:half], chain_3d[half:2 * half]], axis=1)
    means = np.mean(split, axis=0)
    vars_ = np.var(split, axis=0, ddof=1)
    W = np.mean(vars_, axis=0)
    B = half * np.var(means, axis=0, ddof=1)
    var_hat = ((half - 1.0) / half) * W + (1.0 / half) * B
    rhat = np.sqrt(np.where(W > 1e-18, var_hat / W, 1.0))
    return float(np.max(rhat)), float(np.median(rhat))


def compute_h0_from_dl_stat(dl_stat_s, rng):
    dl_tot_s = dl_stat_s * (1.0 + SIGMA_SYS_DL * rng.standard_normal(len(dl_stat_s)))
    z_draws = Z_COSMIC_MEAN + Z_COSMIC_ERR * rng.standard_normal(len(dl_tot_s))
    h0_s = ((C_CGS * 1e-5) * z_draws / dl_tot_s) * (1.0 + 0.5 * (1.0 - Q0_DECEL) * z_draws)
    return dl_tot_s, h0_s


def compute_v_tau_numeric(vp, vm, p):
    v_grid = np.linspace(vp, max(vm, vp + 1e-4), 120)
    tau_w = (v_grid / vp) ** (-p)
    return float(np.trapezoid(v_grid * tau_w, v_grid) / max(1e-12, np.trapezoid(tau_w, v_grid)))


def run_mcmc_engine(model, theta_init, n_steps, burn_in, desc):
    print(f"\n--- [GPU MCMC] {desc} (ndim={model.ndim}D, Walkers={N_WALKERS}, Steps={n_steps}) ---")
    opt = minimize(model.neg_log_post_1d, theta_init, method="Powell", options={"maxiter": 400, "ftol": 1e-3})
    best_init = opt.x if np.isfinite(model.log_prior_1d(opt.x)) else theta_init

    rng = np.random.default_rng(2026)
    spans = model.high - model.low
    pos = []
    for _ in range(N_WALKERS):
        for _try in range(5000):
            cand = best_init + 0.012 * spans * rng.standard_normal(model.ndim)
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

    chain_post = sampler.get_chain(discard=burn_in, thin=THIN_STEP)
    rhat_max, rhat_med = compute_split_rhat(chain_post)
    acc_mean = float(np.mean(sampler.acceptance_fraction))
    flat_samples = chain_post.reshape(-1, model.ndim)
    print(f"    -> 완료 ({elapsed:.2f}m) | Acc={acc_mean:.3f} | Split-Rhat(med/max)={rhat_med:.3f}/{rhat_max:.3f}")
    return flat_samples, elapsed, {"acc_mean": acc_mean, "rhat_med": rhat_med, "rhat_max": rhat_max}


def render_corner_plot(samples, labels, out_path, title="", color="#1B365D"):
    n_dim = samples.shape[1]
    fig, axes = plt.subplots(n_dim, n_dim, figsize=(2.15 * n_dim, 2.15 * n_dim), dpi=220)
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
                ax.hist(x, bins=32, range=(lo, hi), density=True, color=color, alpha=0.35, edgecolor=color, lw=0.9)
                ax.axvline(q16, color="#D32F2F", ls="--", lw=1.0)
                ax.axvline(q50, color="#111111", ls="-", lw=1.2)
                ax.axvline(q84, color="#D32F2F", ls="--", lw=1.0)
                ax.set_xlim(lo, hi)
                ax.set_yticks([])
                fmt = ".1f" if abs(q50) >= 100 else (".2f" if abs(q50) >= 10 else ".3f")
                ax.set_title(
                    rf"{labels[i]} = ${q50:{fmt}}^{{+{q84-q50:{fmt}}}}_{{-{q50-q16:{fmt}}}}$",
                    fontsize=8.0, pad=4
                )
            else:
                x, y = samples[:, j], samples[:, i]
                xlo, xhi = np.percentile(x, [0.5, 99.5])
                ylo, yhi = np.percentile(y, [0.5, 99.5])
                if xhi <= xlo:
                    xlo, xhi = x.min() - 1e-4, x.max() + 1e-4
                if yhi <= ylo:
                    ylo, yhi = y.min() - 1e-4, y.max() + 1e-4
                H, xedges, yedges = np.histogram2d(x, y, bins=30, range=[[xlo, xhi], [ylo, yhi]])
                H = gaussian_filter(H.T, sigma=1.15)
                xc = 0.5 * (xedges[:-1] + xedges[1:])
                yc = 0.5 * (yedges[:-1] + yedges[1:])
                ax.pcolormesh(xedges, yedges, H, cmap="Blues", shading="auto")

                H_flat = np.sort(H.ravel())[::-1]
                cdf = np.cumsum(H_flat) / max(1e-12, np.sum(H_flat))
                lev68 = float(H_flat[np.searchsorted(cdf, 0.68)])
                lev95 = float(H_flat[np.searchsorted(cdf, 0.95)])
                if lev95 < lev68:
                    ax.contour(xc, yc, H, levels=[lev95, lev68], colors=[color, "#0D1B2A"], linewidths=[0.9, 1.3])
                ax.set_xlim(xlo, xhi)
                ax.set_ylim(ylo, yhi)

            if i < n_dim - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(labels[j], fontsize=9.2)
                ax.tick_params(axis="x", labelsize=7.2, rotation=30)
            if j > 0 or i == 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(labels[i], fontsize=9.2)
                ax.tick_params(axis="y", labelsize=7.2)

    if title:
        fig.suptitle(title, fontsize=13, fontweight="bold", y=0.995)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def render_all_table1_corner_plots(datasets, out_dir):
    """저장된 .npy 체인으로부터 Table 1 9개 파라미터 순서의 코너플롯 일괄 생성"""
    rng = np.random.default_rng(2026)

    # 1) Stage 1: Single-Epoch 9D Table 1 Corner Plots
    single_corner_dir = os.path.join(out_dir, "CornerPlots_Table1_Single")
    os.makedirs(single_corner_dir, exist_ok=True)
    for d in datasets:
        npy_path = os.path.join(out_dir, f"samples_single_{d['short']}.npy")
        if not os.path.exists(npy_path):
            continue
        s = np.load(npy_path)
        # 샘플 열: [0:T', 1:N29, 2:v_phot, 3:v_max, 4:tau0, 5:eta_em, 6:p, 7:A1, 8:A2]
        # Table 1 순서: [T', N29, v_max, v_phot, tau0, eta_em, p, A1, A2]
        t1_mat = s[:, [0, 1, 3, 2, 4, 5, 6, 7, 8]]
        render_corner_plot(
            t1_mat, TABLE1_CORNER_LABELS,
            os.path.join(single_corner_dir, f"Corner_Table1_Single_{d['short']}.png"),
            title=f"{d['label']} — Table 1 Parameters (Single-Epoch Fit)"
        )

    # 2) Stage 2: Shared-DL 1-4d 9D Table 1 Corner Plots + Global Corner Plot
    sh4_dir = os.path.join(out_dir, "SharedDL_1to4d")
    sh4_npy = os.path.join(sh4_dir, "joint_samples.npy")
    if os.path.exists(sh4_npy):
        s = np.load(sh4_npy)
        dl_stat_s, p_s = s[:, 0], s[:, 1]
        dl_tot_s, h0_s = compute_h0_from_dl_stat(dl_stat_s, rng)

        g_cols = [dl_stat_s, dl_tot_s, h0_s, p_s] + [s[:, 2 + m * 7 + 1] for m in range(4)]
        g_lbls = [r"$D_{L,\mathrm{stat}}$", r"$D_{L,\mathrm{tot}}$", r"$H_0$", r"$p$"] + [rf"$v_{{\mathrm{{phot}},{datasets[m]['short']}}}$" for m in range(4)]
        render_corner_plot(
            np.column_stack(g_cols), g_lbls,
            os.path.join(sh4_dir, "Corner_Global_SharedDL_1to4d.png"),
            title="Global & Cosmological Posteriors (Shared-D_L 1–4d)"
        )

        for m, d in enumerate(datasets):
            t_sec = float(d["days"] * 86400.0)
            T_s = s[:, 2 + m * 7 + 0]
            vp_s = s[:, 2 + m * 7 + 1]
            vm_s = s[:, 2 + m * 7 + 2]
            tau_s = s[:, 2 + m * 7 + 3]
            eta_s = s[:, 2 + m * 7 + 4]
            a1_s = s[:, 2 + m * 7 + 5]
            a2_s = s[:, 2 + m * 7 + 6]
            n29_s = (((vp_s * C_CGS * t_sec) / (dl_stat_s * MPC_TO_CM)) ** 2) * 1e22

            t1_mat = np.column_stack([T_s, n29_s, vm_s, vp_s, tau_s, eta_s, p_s, a1_s, a2_s])
            render_corner_plot(
                t1_mat, TABLE1_CORNER_LABELS,
                os.path.join(sh4_dir, f"Corner_Table1_{d['short']}_SharedDL_1to4d.png"),
                title=f"{d['label']} — Table 1 Parameters (Shared-D_L 1–4d)"
            )

    # 3) Stage 3: Hydro Joint n-free 1-4d 9D Table 1 Corner Plots + Global Corner Plot
    hy4_dir = os.path.join(out_dir, "Hydro_1to4d_nfree")
    hy4_npy = os.path.join(hy4_dir, "joint_samples.npy")
    if os.path.exists(hy4_npy):
        s = np.load(hy4_npy)
        th0_11_s, v0_s, n_s, p_s = s[:, 0], s[:, 1], s[:, 2], s[:, 3]
        k_s = 2.0 / (n_s - 1.0)
        dl_stat_s = (v0_s * C_CGS * T0_SEC) / (th0_11_s * 1e-11) / MPC_TO_CM
        dl_tot_s, h0_s = compute_h0_from_dl_stat(dl_stat_s, rng)
        rho0_s = (n_s - 1.0) / (KAPPA_FIDUCIAL * v0_s * C_CGS * T0_SEC)

        render_corner_plot(
            np.column_stack([th0_11_s, v0_s, n_s, p_s, rho0_s * 1e15, dl_tot_s, h0_s]),
            [r"$\theta_{0,11}$", r"$v_0$", r"$n$", r"$p$", r"$\rho_0\ [10^{-15}]$", r"$D_{L,\mathrm{tot}}$", r"$H_0$"],
            os.path.join(hy4_dir, "Corner_Global_Hydro_1to4d_nfree.png"),
            title="Global Hydrodynamic & Cosmological Posteriors (Hydro n-free 1–4d)"
        )

        for m, d in enumerate(datasets):
            t_rat = d["days"] / T0_DAYS
            vp_s = v0_s * (t_rat ** (-k_s))
            n29_s = (th0_11_s ** 2) * (t_rat ** (2.0 * (1.0 - k_s)))
            T_s = s[:, 4 + m * 6 + 0]
            vm_s = s[:, 4 + m * 6 + 1]
            tau_s = s[:, 4 + m * 6 + 2]
            eta_s = s[:, 4 + m * 6 + 3]
            a1_s = s[:, 4 + m * 6 + 4]
            a2_s = s[:, 4 + m * 6 + 5]

            t1_mat = np.column_stack([T_s, n29_s, vm_s, vp_s, tau_s, eta_s, p_s, a1_s, a2_s])
            render_corner_plot(
                t1_mat, TABLE1_CORNER_LABELS,
                os.path.join(hy4_dir, f"Corner_Table1_{d['short']}_Hydro_1to4d_nfree.png"),
                title=f"{d['label']} — Table 1 Parameters (Hydro n-free 1–4d)"
            )


# =====================================================================
# 5. 논문용 5대 핵심 도판 및 LaTeX 표 생성
# =====================================================================
def generate_paper_figures(datasets, single_sum, shared_sum, hydro_sum, h0_store, dl_store, out_dir):
    w_grid = np.linspace(4000.0, 21500.0, 1400)
    w_grid_aa_t = torch.tensor(w_grid, device=DEVICE, dtype=DTYPE)
    w_grid_m_t = torch.tensor(w_grid * 1e-10, device=DEVICE, dtype=DTYPE)

    sh4 = shared_sum["SharedDL_1to4d"]
    sh4_med = np.array(sh4["med_theta"])
    sh4_ep = sh4_med[2:].reshape(4, 7)

    hy4 = hydro_sum["Hydro_1to4d_nfree"]
    hy4_med = np.array(hy4["med_theta"])
    hy4_ep = hy4_med[4:].reshape(4, 6)
    hy4_k = 2.0 / (hy4_med[2] - 1.0)

    # Fig 1: 4-Epoch Broadband Spectral Fits + Residual Subpanels
    fig1 = plt.figure(figsize=(15.5, 11.5), dpi=300)
    outer = GridSpec(2, 2, wspace=0.22, hspace=0.28)
    for m, d in enumerate(datasets):
        inner = outer[m].subgridspec(2, 1, height_ratios=[3.2, 1.0], hspace=0.05)
        ax_top = fig1.add_subplot(inner[0])
        ax_bot = fig1.add_subplot(inner[1], sharex=ax_top)

        T_p, vp, vm, tau0, eta_em, a1, a2 = sh4_ep[m]
        t_sec = float(d["days"] * 86400.0)
        n29_sh = float((((vp * C_CGS * t_sec) / (sh4_med[0] * MPC_TO_CM)) ** 2) * 1e22)
        f_sh_t, f_cont_t, _ = synthesize_batch_gpu(
            w_grid_aa_t, w_grid_m_t,
            *[torch.tensor([v], device=DEVICE, dtype=DTYPE) for v in (T_p, n29_sh, vp, vm, tau0, eta_em, sh4_med[1], a1, a2)]
        )
        f_sh_grid = f_sh_t[0].cpu().numpy()
        f_cont_grid = f_cont_t[0].cpu().numpy()

        t_rat = d["days"] / T0_DAYS
        vp_hy = hy4_med[1] * (t_rat ** (-hy4_k))
        n29_hy = (hy4_med[0] ** 2) * (t_rat ** (2.0 * (1.0 - hy4_k)))
        f_hy_t, _, _ = synthesize_batch_gpu(
            w_grid_aa_t, w_grid_m_t,
            *[torch.tensor([v], device=DEVICE, dtype=DTYPE) for v in
              (hy4_ep[m, 0], n29_hy, vp_hy, hy4_ep[m, 1], hy4_ep[m, 2], hy4_ep[m, 3], hy4_med[3], hy4_ep[m, 4], hy4_ep[m, 5])]
        )
        f_hy_grid = f_hy_t[0].cpu().numpy()

        f_sh_fit = np.interp(d["wave"], w_grid, f_sh_grid)
        res_sigma = (d["flux"] - f_sh_fit) / d["err"]

        for (tl, th_) in TELLURIC_BANDS:
            ax_top.axvspan(tl, th_, color="#E0E0E0", alpha=0.45, zorder=0)
            ax_bot.axvspan(tl, th_, color="#E0E0E0", alpha=0.45, zorder=0)

        ax_top.plot(d["wave_raw"], d["flux_raw"], color="#BDBDBD", lw=0.65, label="VLT/X-Shooter")
        ax_top.plot(w_grid, f_cont_grid, color="#455A64", ls=":", lw=1.3, label="Relativistic Continuum")
        ax_top.plot(w_grid, f_sh_grid, color="#B71C1C", lw=1.9, label=rf"Shared-$D_L$ ($v_{{\mathrm{{phot}}}}={vp:.3f}c$)")
        ax_top.plot(w_grid, f_hy_grid, color="#1565C0", ls="--", lw=1.5, label=rf"Hydro $n$-free ($v_{{\mathrm{{phot}}}}={vp_hy:.3f}c$)")
        ax_top.set_title(d["label"], fontsize=11.5, fontweight="bold")
        ax_top.set_ylabel(r"$F_\lambda\ [\mathrm{erg\,s^{-1}\,cm^{-2}\,\AA^{-1}}]$", fontsize=9.5)
        ax_top.grid(True, alpha=0.25)
        ax_top.legend(fontsize=8.2, loc="upper right")
        plt.setp(ax_top.get_xticklabels(), visible=False)

        ax_bot.axhline(0.0, color="black", lw=0.8, ls="--")
        ax_bot.plot(d["wave"], res_sigma, color="#B71C1C", lw=0.6, alpha=0.85)
        ax_bot.set_ylim(-4.5, 4.5)
        ax_bot.set_xlim(4000, 21500)
        ax_bot.set_ylabel(r"$(O-M)/\sigma$", fontsize=8.5)
        ax_bot.set_xlabel(r"Rest Wavelength [$\mathrm{\AA}$]", fontsize=9.5)
        ax_bot.grid(True, alpha=0.25)

    fig1.savefig(os.path.join(out_dir, "Fig1_Spectra_Fit_Residuals.png"), dpi=300, bbox_inches="tight")
    plt.close(fig1)

    # Fig 2: Sr II 1 um P Cygni Zoom-In
    fig2, axes2 = plt.subplots(2, 2, figsize=(14.5, 9.5), dpi=300)
    axes2 = axes2.flatten()
    w_zoom = np.linspace(7000.0, 13000.0, 800)
    wz_aa = torch.tensor(w_zoom, device=DEVICE, dtype=DTYPE)
    wz_m = torch.tensor(w_zoom * 1e-10, device=DEVICE, dtype=DTYPE)

    for m, d in enumerate(datasets):
        ax = axes2[m]
        sm = single_sum[m]["med_theta"]
        f_sin_z, _, _ = synthesize_batch_gpu(wz_aa, wz_m, *[torch.tensor([v], device=DEVICE, dtype=DTYPE) for v in sm])

        T_p, vp, vm, tau0, eta_em, a1, a2 = sh4_ep[m]
        n29_sh = float((((vp * C_CGS * d["days"] * 86400.0) / (sh4_med[0] * MPC_TO_CM)) ** 2) * 1e22)
        f_sh_z, _, _ = synthesize_batch_gpu(wz_aa, wz_m, *[torch.tensor([v], device=DEVICE, dtype=DTYPE) for v in (T_p, n29_sh, vp, vm, tau0, eta_em, sh4_med[1], a1, a2)])

        t_rat = d["days"] / T0_DAYS
        vp_hy = hy4_med[1] * (t_rat ** (-hy4_k))
        n29_hy = (hy4_med[0] ** 2) * (t_rat ** (2.0 * (1.0 - hy4_k)))
        f_hy_z, _, _ = synthesize_batch_gpu(
            wz_aa, wz_m,
            *[torch.tensor([v], device=DEVICE, dtype=DTYPE) for v in
              (hy4_ep[m, 0], n29_hy, vp_hy, hy4_ep[m, 1], hy4_ep[m, 2], hy4_ep[m, 3], hy4_med[3], hy4_ep[m, 4], hy4_ep[m, 5])]
        )

        m_raw = (d["wave_raw"] >= 7000.0) & (d["wave_raw"] <= 13000.0)
        ax.plot(d["wave_raw"][m_raw], d["flux_raw"][m_raw], color="#9E9E9E", lw=0.8, label="VLT/X-Shooter")
        ax.plot(w_zoom, f_sin_z[0].cpu().numpy(), color="#2E7D32", ls=":", lw=1.8, label=rf"Single ($v_{{\mathrm{{phot}}}}={sm[2]:.3f}c$)")
        ax.plot(w_zoom, f_sh_z[0].cpu().numpy(), color="#B71C1C", lw=2.0, label=rf"Shared-$D_L$ ($v_{{\mathrm{{phot}}}}={vp:.3f}c$)")
        ax.plot(w_zoom, f_hy_z[0].cpu().numpy(), color="#1565C0", ls="--", lw=1.7, label=rf"Hydro $n$-free ($v_{{\mathrm{{phot}}}}={vp_hy:.3f}c$)")
        for lam0 in SR_LINES_AA:
            ax.axvline(lam0, color="gray", ls="-.", lw=0.7, alpha=0.5)
        ax.set_title(rf"{d['label']} — $\mathrm{{Sr\,II}}$ Triplet Region", fontweight="bold")
        ax.set_xlim(7000, 13000)
        ax.set_xlabel(r"Rest Wavelength [$\mathrm{\AA}$]")
        ax.set_ylabel(r"$F_\lambda\ [\mathrm{erg\,s^{-1}\,cm^{-2}\,\AA^{-1}}]$")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8.2, loc="upper right")

    plt.tight_layout()
    fig2.savefig(os.path.join(out_dir, "Fig2_SrII_Line_Zoom.png"), dpi=300)
    plt.close(fig2)

    # Fig 3: 4-Panel Parameter Evolution
    fig3, axes3 = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=300)
    days = np.array([d["days"] for d in datasets])
    t_dense = np.linspace(1.2, 4.7, 200)

    ax = axes3[0, 0]
    T_sin = np.array([s["T_prime_K"]["median"] for s in single_sum])
    T_sh = np.array([e["T_prime_K"]["median"] for e in sh4["epochs"]])
    T_hy = np.array([e["T_prime_K"]["median"] for e in hy4["epochs"]])
    slope_T, inter_T = np.polyfit(np.log(days / T0_DAYS), np.log(T_sh), 1)
    alpha_cool = -slope_T
    ax.plot(days, T_sin, "o--", color="#2E7D32", label="Single-Epoch")
    ax.plot(days, T_sh, "s-", color="#B71C1C", lw=2.0, label=r"Shared-$D_L$ (1–4d)")
    ax.plot(days, T_hy, "^:", color="#1565C0", lw=1.8, label=r"Hydro $n$-free (1–4d)")
    ax.plot(t_dense, np.exp(inter_T) * ((t_dense / T0_DAYS) ** (-alpha_cool)), color="black", ls="-.", lw=1.1,
            label=rf"Cooling fit: $T' \propto t^{{-{alpha_cool:.2f}}}$")
    ax.set_title("(a) Comoving Photospheric Temperature $T'(t)$", fontweight="bold")
    ax.set_xlabel("Time Since Merger [days]")
    ax.set_ylabel(r"$T'\ [\mathrm{K}]$")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.3)

    ax = axes3[0, 1]
    vp_sin = np.array([s["v_phot_c"]["median"] for s in single_sum])
    vp_sh = np.array([e["v_phot_c"]["median"] for e in sh4["epochs"]])
    vp_hy = np.array([e["v_phot_c"]["median"] for e in hy4["epochs"]])
    v_sneppen = np.maximum(0.06, 0.254 - 0.03714 * (t_dense - T0_DAYS))
    ax.plot(days, vp_sin, "o--", color="#2E7D32", label="Single-Epoch")
    ax.plot(days, vp_sh, "s-", color="#B71C1C", lw=2.0, label=r"Shared-$D_L$ (1–4d)")
    ax.plot(days, vp_hy, "^-", color="#1565C0", lw=1.8,
            label=rf"Hydro $n={hy4['n_index']['median']:.2f}$ ($k={hy4['k_index']['median']:.2f}$)")
    ax.plot(t_dense, v_sneppen, color="#6A1B9A", ls=":", lw=1.6, label="Sneppen+23 Linear Ref.")
    ax.scatter([1.427], [0.278], marker="*", s=110, color="#000000", zorder=5, label=r"Sneppen+23a OB1 ($0.278c$)")
    ax.set_title(r"(b) Photospheric Velocity Recession $v_{\mathrm{phot}}(t)$", fontweight="bold")
    ax.set_xlabel("Time Since Merger [days]")
    ax.set_ylabel(r"$v_{\mathrm{phot}}\ [c]$")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.0)

    ax = axes3[1, 0]
    tau_sin = [s["med_theta"][4] for s in single_sum]
    tau_sh = [sh4_ep[m, 3] for m in range(4)]
    tau_hy = [hy4_ep[m, 2] for m in range(4)]
    ax.plot(days, tau_sin, "o--", color="#2E7D32", label="Single-Epoch")
    ax.plot(days, tau_sh, "s-", color="#B71C1C", lw=2.0, label=r"Shared-$D_L$ (1–4d)")
    ax.plot(days, tau_hy, "^:", color="#1565C0", lw=1.8, label=r"Hydro $n$-free (1–4d)")
    ax.set_title(r"(c) Reference $\mathrm{Sr\,II}$ Optical Depth $\tau_0(t)$", fontweight="bold")
    ax.set_xlabel("Time Since Merger [days]")
    ax.set_ylabel(r"$\tau_0$")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.3)

    ax = axes3[1, 1]
    eta_sin = [s["eta_em"]["median"] for s in single_sum]
    eta_sh = [e["eta_em"]["median"] for e in sh4["epochs"]]
    eta_hy = [e["eta_em"]["median"] for e in hy4["epochs"]]
    ax.axhline(1.0, color="gray", ls="--", lw=1.0, label=r"Pure Scattering ($\eta_{\mathrm{em}}=1$)")
    ax.plot(days, eta_sin, "o--", color="#2E7D32", label="Single-Epoch")
    ax.plot(days, eta_sh, "s-", color="#B71C1C", lw=2.0, label=r"Shared-$D_L$ (1–4d)")
    ax.plot(days, eta_hy, "^:", color="#1565C0", lw=1.8, label=r"Hydro $n$-free (1–4d)")
    ax.set_title(r"(d) Emission Scaling Factor $\eta_{\mathrm{em}}(t)$", fontweight="bold")
    ax.set_xlabel("Time Since Merger [days]")
    ax.set_ylabel(r"$\eta_{\mathrm{em}}$")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.3)

    plt.tight_layout()
    fig3.savefig(os.path.join(out_dir, "Fig3_Parameter_Evolution.png"), dpi=300)
    plt.close(fig3)

    # Fig 4: Horizontal Forest Plot for H_0
    entries = [
        ("Planck 2018 (CMB)", 67.40, 0.50, 0.50, 1.00, 1.00, "#5E35B1", "s", "lit"),
        ("SH0ES 2022 (Cepheid-SN Ia)", 73.04, 1.04, 1.04, 2.08, 2.08, "#EF6C00", "s", "lit"),
        ("Abbott et al. (2017, GW170817)", 70.00, 12.00, 8.00, 24.00, 14.00, "#546E7A", "D", "lit"),
        ("Sneppen et al. (2023a, Nature)", 65.60, 3.40, 3.40, 6.80, 6.80, "#2E7D32", "^", "lit"),
        ("Sneppen et al. (2023b, A&A)", 67.00, 3.60, 3.60, 7.20, 7.20, "#00838F", "^", "lit"),
    ]
    for s in single_sum:
        h = s["H0_km_s_Mpc"]
        entries.append((f"Single-Epoch: {s['short']} (+{s['days']:.2f}d)", h["median"], h["err_plus"], h["err_minus"], h["err2_plus"], h["err2_minus"], "#455A64", "v", "single"))

    joint_rows = [
        ("SharedDL_1to2d", r"Joint Shared-$D_L$ (Days 1–2)", "#1565C0", "o", shared_sum),
        ("SharedDL_1to3d", r"Joint Shared-$D_L$ (Days 1–3)", "#00695C", "o", shared_sum),
        ("SharedDL_1to4d", r"Joint Shared-$D_L$ (Days 1–4)", "#B71C1C", "o", shared_sum),
        ("Hydro_1to4d_nfree", r"Joint Hydro (Days 1–4, $n$ free)", "#6A1B9A", "P", hydro_sum),
        ("Hydro_1to4d_n5", r"Joint Hydro (Days 1–4, $n = 5.0$)", "#D84315", "P", hydro_sum),
    ]
    for tag, lbl, col, mk, src in joint_rows:
        h = src[tag]["H0_km_s_Mpc"]
        entries.append((lbl, h["median"], h["err_plus"], h["err_minus"], h["err2_plus"], h["err2_minus"], col, mk, "joint"))

    fig4, ax4 = plt.subplots(figsize=(11.2, 8.2), dpi=300)
    ax4.axvspan(67.4 - 0.5, 67.4 + 0.5, color="#5E35B1", alpha=0.14, zorder=0)
    ax4.axvspan(73.04 - 1.04, 73.04 + 1.04, color="#EF6C00", alpha=0.14, zorder=0)
    ax4.axvline(67.4, color="#5E35B1", ls=":", lw=1.1, zorder=1)
    ax4.axvline(73.04, color="#EF6C00", ls=":", lw=1.1, zorder=1)

    y_pos = np.arange(len(entries))[::-1]
    for y, (lbl, med, ep1, em1, ep2, em2, col, mk, kind) in zip(y_pos, entries):
        ax4.hlines(y, med - em2, med + ep2, color=col, lw=1.2, alpha=0.45, zorder=2)
        ax4.errorbar(
            med, y, xerr=[[em1], [ep1]],
            fmt=mk, color=col, ecolor=col,
            elinewidth=2.6 if kind == "joint" else 1.9,
            capsize=4.5, capthick=1.5,
            markersize=7.8 if kind == "joint" else 6.2, zorder=4
        )
        ax4.text(
            med + ep1 + 0.7, y,
            rf"${med:.1f}^{{+{ep1:.1f}}}_{{-{em1:.1f}}}$",
            va="center", ha="left", fontsize=8.8,
            fontweight="bold" if kind == "joint" else "normal", color=col
        )

    ax4.axhline(y_pos[4] - 0.5, color="gray", ls="--", lw=0.9, alpha=0.6)
    ax4.axhline(y_pos[8] - 0.5, color="gray", ls="--", lw=0.9, alpha=0.6)
    ax4.set_yticks(y_pos)
    ax4.set_yticklabels([e[0] for e in entries], fontsize=9.4)
    for t_lbl, e in zip(ax4.get_yticklabels(), entries):
        if e[8] == "joint":
            t_lbl.set_fontweight("bold")
    ax4.set_xlim(50, 92)
    ax4.set_ylim(-0.7, len(entries) - 0.3)
    ax4.set_xlabel(r"Hubble Constant $H_0\ [\mathrm{km\ s^{-1}\ Mpc^{-1}}]$", fontsize=11.5, fontweight="bold")
    ax4.set_title("Comparison of $H_0$ Constraints: Literature vs. Relativistic Kilonova EPM", fontsize=12.0, fontweight="bold")
    ax4.grid(True, axis="x", ls=":", alpha=0.45)
    plt.tight_layout()
    fig4.savefig(os.path.join(out_dir, "Fig4_H0_Horizontal_Comparison.png"), dpi=300)
    plt.close(fig4)

    # Fig 5: Luminosity Distance Posterior Comparison
    fig5, ax5 = plt.subplots(figsize=(9.5, 5.5), dpi=300)
    dl_plot_specs = [
        ("SharedDL_1to2d", r"Shared-$D_L$ (Days 1–2)", "#1565C0"),
        ("SharedDL_1to3d", r"Shared-$D_L$ (Days 1–3)", "#00695C"),
        ("SharedDL_1to4d", r"Shared-$D_L$ (Days 1–4)", "#B71C1C"),
        ("Hydro_1to4d_nfree", r"Hydro $n$-free (Days 1–4)", "#6A1B9A"),
        ("Hydro_1to4d_n5", r"Hydro $n=5$ (Days 1–4)", "#D84315"),
    ]
    for tag, lbl, col in dl_plot_specs:
        arr = dl_store[tag]
        ax5.hist(arr, bins=55, density=True, histtype="step", lw=2.1, color=col, label=lbl)
        ax5.hist(arr, bins=55, density=True, alpha=0.12, color=col)
    ax5.axvspan(40.7 - 2.5, 40.7 + 2.5, color="#FFB300", alpha=0.18, label=r"NGC 4993 SBF ($40.7 \pm 2.5$ Mpc)")
    ax5.axvspan(44.5 - 0.8, 44.5 + 0.8, color="#00838F", alpha=0.22, label=r"Sneppen+23b EPM ($44.5 \pm 0.8$ Mpc)")
    ax5.set_xlim(32, 54)
    ax5.set_xlabel(r"Total Luminosity Distance $D_{L,\mathrm{tot}}\ [\mathrm{Mpc}]$", fontsize=11.5, fontweight="bold")
    ax5.set_ylabel("Posterior Probability Density", fontsize=11)
    ax5.set_title("Multi-Epoch Joint EPM Luminosity Distance Posteriors", fontsize=12, fontweight="bold")
    ax5.grid(True, ls=":", alpha=0.4)
    ax5.legend(fontsize=8.5, loc="upper left")
    plt.tight_layout()
    fig5.savefig(os.path.join(out_dir, "Fig5_DL_Comparison.png"), dpi=300)
    plt.close(fig5)


def export_latex_tables(single_sum, shared_sum, hydro_sum, out_path):
    lines = [
        "% Auto-generated ApJ deluxetable* summary tables",
        r"\begin{deluxetable*}{lcccccccc}",
        r"\tablecaption{Model Comparison of Multi-Epoch Joint Relativistic EPM Fits for AT2017gfo. \label{tab:joint_comp}}",
        r"\tablehead{\colhead{Model} & \colhead{$N_{\mathrm{dim}}$} & \colhead{$\chi^2_\nu$} & \colhead{BIC} & \colhead{$p$} & \colhead{$n$} & \colhead{$\rho_0\ [10^{-15}\,\mathrm{g\,cm^{-3}}]$} & \colhead{$D_{L,\mathrm{tot}}\ [\mathrm{Mpc}]$} & \colhead{$H_0\ [\mathrm{km\,s^{-1}\,Mpc^{-1}}]$}}",
        r"\startdata",
    ]
    for tag, src in [
        ("SharedDL_1to2d", shared_sum),
        ("SharedDL_1to3d", shared_sum),
        ("SharedDL_1to4d", shared_sum),
        ("Hydro_1to4d_nfree", hydro_sum),
        ("Hydro_1to4d_n5", hydro_sum),
    ]:
        s = src[tag]
        p = s["p_index"]
        dl = s["D_L_tot_Mpc"]
        h0 = s["H0_km_s_Mpc"]
        if "n_index" in s:
            n_str = rf"${s['n_index']['median']:.2f}^{{+{s['n_index']['err_plus']:.2f}}}_{{-{s['n_index']['err_minus']:.2f}}}$" if s["fixed_n"] is None else f"${s['n_index']['median']:.1f}$ (fixed)"
            rho_str = rf"${s['rho0_g_cm3_kappa0.5']['median']*1e15:.2f}^{{+{s['rho0_g_cm3_kappa0.5']['err_plus']*1e15:.2f}}}_{{-{s['rho0_g_cm3_kappa0.5']['err_minus']*1e15:.2f}}}$"
        else:
            n_str = rf"${s['n_eff_from_vphot']:.2f}$ (eff.)"
            rho_str = rf"${s['rho0_eff_g_cm3_kappa0.5']*1e15:.2f}$ (eff.)"
        safe_tag = tag.replace("_", r"\_")
        lines.append(
            f"{safe_tag} & {s['ndim']} & {s['global_reduced_chi2']:.3f} & {s['BIC']:.1f} & "
            rf"${p['median']:.2f}^{{+{p['err_plus']:.2f}}}_{{-{p['err_minus']:.2f}}}$ & "
            f"{n_str} & {rho_str} & "
            rf"${dl['median']:.2f}^{{+{dl['err_plus']:.2f}}}_{{-{dl['err_minus']:.2f}}}$ & "
            rf"${h0['median']:.1f}^{{+{h0['err_plus']:.1f}}}_{{-{h0['err_minus']:.1f}}}$ \\"
        )
    lines.extend([r"\enddata", r"\end{deluxetable*}"])
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# =====================================================================
# 6. 메인 통합 실행부
# =====================================================================
def main():
    out_dir = os.path.join(os.getcwd(), "output_results", "Paper_Final_GPU")
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(2026)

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

    if REPLOT_ONLY:
        print("=== [--replot-only] 저장된 MCMC 체인으로 Table 1 9차원 코너플롯 재생성 ===")
        render_all_table1_corner_plots(datasets, out_dir)
        print(f"--> Table 1 9차원 코너플롯 재생성 완료! 경로: {out_dir}")
        return

    print(f"=== [0] GPU 확인: {torch.cuda.get_device_name(0)} | VLT/X-Shooter (4000-21500 AA) 로드 ===")
    for d in datasets:
        print(f"  - {d['label']}: 피팅 픽셀 수 = {len(d['wave'])}")

    h0_store, dl_store = {}, {}

    # Stage 1: Single-Epoch Independent Fits (OB1..OB4)
    single_summaries = []
    for d, p_cfg in zip(datasets, PHASES):
        s_model = SingleEpochGPUModel(d, p_cfg)
        ep0 = p_cfg["p_init_ep"]
        th_init = np.array([ep0[0], p_cfg["n29_init"], ep0[1], ep0[2], ep0[3], ep0[4], 3.0, ep0[5], ep0[6]], dtype=np.float64)
        samples, elapsed, diag = run_mcmc_engine(s_model, th_init, N_STEPS_SINGLE, BURN_IN_SINGLE, f"Single {p_cfg['label']}")
        np.save(os.path.join(out_dir, f"samples_single_{p_cfg['short']}.npy"), samples)

        n29_s, vp_s = samples[:, 1], samples[:, 2]
        t_sec = float(d["days"] * 86400.0)
        dl_stat_s = (vp_s * C_CGS * t_sec) / np.sqrt(n29_s * 1e-22) / MPC_TO_CM
        dl_tot_s, h0_s = compute_h0_from_dl_stat(dl_stat_s, rng)

        med = np.median(samples, axis=0)
        f_mod_t, _, m_pcyg_t = synthesize_batch_gpu(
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
        v_tau = compute_v_tau_numeric(med[2], med[3], med[6])

        single_summaries.append({
            "label": d["label"],
            "short": d["short"],
            "days": d["days"],
            "elapsed_min": round(elapsed, 2),
            "diagnostics": diag,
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

    # Stage 2: Shared-D_L Joint EPM (1-2d, 1-3d, 1-4d)
    shared_summaries = {}
    for tag, p_idx_list in [("SharedDL_1to2d", [0, 1]), ("SharedDL_1to3d", [0, 1, 2]), ("SharedDL_1to4d", [0, 1, 2, 3])]:
        case_dir = os.path.join(out_dir, tag)
        os.makedirs(case_dir, exist_ok=True)
        j_model = SharedDLJointGPUModel(datasets, p_idx_list)

        p0_list = [43.0, float(np.median([single_summaries[i]["p_index"]["median"] for i in p_idx_list]))]
        for idx in p_idx_list:
            sm = single_summaries[idx]["med_theta"]
            p0_list.extend([sm[0], sm[2], sm[3], sm[4], sm[5], sm[7], sm[8]])
        for m in range(1, len(p_idx_list)):
            prev_vp = p0_list[2 + (m - 1) * 7 + 1]
            if p0_list[2 + m * 7 + 1] >= prev_vp:
                p0_list[2 + m * 7 + 1] = prev_vp - 0.015

        samples, elapsed, diag = run_mcmc_engine(j_model, np.array(p0_list, dtype=np.float64), N_STEPS_JOINT, BURN_IN_JOINT, f"Stage2 {tag}")
        np.save(os.path.join(case_dir, "joint_samples.npy"), samples)

        dl_stat_s, p_s = samples[:, 0], samples[:, 1]
        dl_tot_s, h0_s = compute_h0_from_dl_stat(dl_stat_s, rng)
        h0_store[tag], dl_store[tag] = h0_s, dl_tot_s

        g_cols = [dl_stat_s, dl_tot_s, h0_s, p_s] + [samples[:, 2 + m * 7 + 1] for m in range(len(p_idx_list))]
        g_lbls = [r"$D_{L,\mathrm{stat}}$", r"$D_{L,\mathrm{tot}}$", r"$H_0$", r"$p$"] + [rf"$v_{{\mathrm{{phot}},{j_model.datasets[m]['short']}}}$" for m in range(len(p_idx_list))]
        render_corner_plot(np.column_stack(g_cols), g_lbls, os.path.join(case_dir, f"Corner_Global_{tag}.png"), title=f"Global Posteriors ({tag})")

        med = np.median(samples, axis=0)
        ep_med = med[2:].reshape(len(p_idx_list), 7)
        total_chi2, total_pix, epochs_out = 0.0, 0, []
        vp_med_list = []

        for m, d in enumerate(j_model.datasets):
            T_p, vp, vm, tau0, eta_em, a1, a2 = ep_med[m]
            vp_med_list.append(vp)
            t_sec = float(d["days"] * 86400.0)
            n29_val = float((((vp * C_CGS * t_sec) / (med[0] * MPC_TO_CM)) ** 2) * 1e22)
            f_mod_t, _, m_pcyg_t = synthesize_batch_gpu(
                j_model.wave_aa_t[m], j_model.wave_m_t[m],
                *[torch.tensor([v], device=DEVICE, dtype=DTYPE) for v in (T_p, n29_val, vp, vm, tau0, eta_em, med[1], a1, a2)]
            )
            f_mod, m_pcyg = f_mod_t[0].cpu().numpy(), m_pcyg_t[0].cpu().numpy()
            chi2_m = float(np.sum(((d["flux"] - f_mod) / d["err"]) ** 2))
            total_chi2 += chi2_m
            total_pix += len(d["wave"])

            trough_mask = (d["wave"] >= 7000.0) & (d["wave"] <= 10327.311)
            lam_min = d["wave"][trough_mask][np.argmin(m_pcyg[trough_mask])]
            r_ratio = lam_min / 10327.311
            v_trough = float((1.0 - r_ratio ** 2) / (1.0 + r_ratio ** 2))
            v_tau = compute_v_tau_numeric(vp, vm, med[1])

            vp_s = samples[:, 2 + m * 7 + 1]
            n29_s = (((vp_s * C_CGS * t_sec) / (dl_stat_s * MPC_TO_CM)) ** 2) * 1e22
            epochs_out.append({
                "label": d["label"], "days": d["days"], "chi2": chi2_m,
                "v_phot_c": stat_1d(vp_s), "v_trough_c": v_trough, "v_tau_mean_c": v_tau,
                "N_29": stat_1d(n29_s), "T_prime_K": stat_1d(samples[:, 2 + m * 7]),
                "eta_em": stat_1d(samples[:, 2 + m * 7 + 4]),
            })

        slope_v, _ = np.polyfit(np.log(j_model.days_arr / T0_DAYS), np.log(vp_med_list), 1)
        k_eff = max(0.05, -slope_v)
        n_eff = float(1.0 + 2.0 / k_eff)
        rho0_eff = float((n_eff - 1.0) / (KAPPA_FIDUCIAL * vp_med_list[0] * C_CGS * T0_SEC))

        shared_summaries[tag] = {
            "tag": tag, "phase_indices": p_idx_list, "elapsed_min": round(elapsed, 2),
            "diagnostics": diag, "ndim": int(j_model.ndim), "total_pixels": int(total_pix),
            "total_chi2": float(total_chi2), "global_reduced_chi2": float(total_chi2 / max(1, total_pix - j_model.ndim)),
            "BIC": float(total_chi2 + j_model.ndim * np.log(total_pix)),
            "p_index": stat_1d(p_s), "n_eff_from_vphot": n_eff, "rho0_eff_g_cm3_kappa0.5": rho0_eff,
            "D_L_stat_Mpc": stat_1d(dl_stat_s), "D_L_tot_Mpc": stat_1d(dl_tot_s), "H0_km_s_Mpc": stat_1d(h0_s),
            "epochs": epochs_out, "med_theta": med.tolist(),
        }

    # Stage 3: Hydrodynamic Recession Joint EPM (n_free & n=5.0 fixed)
    hydro_summaries = {}
    for tag, fn in [("Hydro_1to4d_nfree", None), ("Hydro_1to4d_n5", 5.0)]:
        case_dir = os.path.join(out_dir, tag)
        os.makedirs(case_dir, exist_ok=True)
        h_model = HydroJointGPUModel(datasets, [0, 1, 2, 3], fixed_n=fn)

        p_init_med = float(shared_summaries["SharedDL_1to4d"]["p_index"]["median"])
        p0_list = [0.72, 0.255]
        if fn is None:
            p0_list.append(5.2)
        p0_list.append(p_init_med)
        for idx in range(4):
            sm = single_summaries[idx]["med_theta"]
            p0_list.extend([sm[0], sm[3], sm[4], sm[5], sm[7], sm[8]])

        samples, elapsed, diag = run_mcmc_engine(h_model, np.array(p0_list, dtype=np.float64), N_STEPS_JOINT, BURN_IN_JOINT, f"Stage3 {tag}")
        np.save(os.path.join(case_dir, "joint_samples.npy"), samples)

        th0_11_s, v0_s = samples[:, 0], samples[:, 1]
        n_s = samples[:, 2] if fn is None else np.full(len(samples), float(fn))
        p_s = samples[:, 3] if fn is None else samples[:, 2]
        k_s = 2.0 / (n_s - 1.0)

        dl_stat_s = (v0_s * C_CGS * T0_SEC) / (th0_11_s * 1e-11) / MPC_TO_CM
        dl_tot_s, h0_s = compute_h0_from_dl_stat(dl_stat_s, rng)
        rho0_s = (n_s - 1.0) / (KAPPA_FIDUCIAL * v0_s * C_CGS * T0_SEC)
        h0_store[tag], dl_store[tag] = h0_s, dl_tot_s

        med = np.median(samples, axis=0)
        ep_med = med[h_model.ep_offset:].reshape(4, 6)
        n_med = med[2] if fn is None else float(fn)
        p_med = med[3] if fn is None else med[2]
        k_med = 2.0 / (n_med - 1.0)
        total_chi2, total_pix, epochs_out = 0.0, 0, []

        for m, d in enumerate(datasets):
            t_rat = d["days"] / T0_DAYS
            vp = med[1] * (t_rat ** (-k_med))
            n29 = (med[0] ** 2) * (t_rat ** (2.0 * (1.0 - k_med)))
            T_p, vm, tau0, eta_em, a1, a2 = ep_med[m]
            f_mod_t, _, m_pcyg_t = synthesize_batch_gpu(
                h_model.wave_aa_t[m], h_model.wave_m_t[m],
                *[torch.tensor([v], device=DEVICE, dtype=DTYPE) for v in (T_p, n29, vp, vm, tau0, eta_em, p_med, a1, a2)]
            )
            f_mod, m_pcyg = f_mod_t[0].cpu().numpy(), m_pcyg_t[0].cpu().numpy()
            chi2_m = float(np.sum(((d["flux"] - f_mod) / d["err"]) ** 2))
            total_chi2 += chi2_m
            total_pix += len(d["wave"])

            trough_mask = (d["wave"] >= 7000.0) & (d["wave"] <= 10327.311)
            lam_min = d["wave"][trough_mask][np.argmin(m_pcyg[trough_mask])]
            r_ratio = lam_min / 10327.311
            v_trough = float((1.0 - r_ratio ** 2) / (1.0 + r_ratio ** 2))
            v_tau = compute_v_tau_numeric(vp, vm, p_med)

            vp_s = v0_s * (t_rat ** (-k_s))
            n29_s = (th0_11_s ** 2) * (t_rat ** (2.0 * (1.0 - k_s)))
            epochs_out.append({
                "label": d["label"], "days": d["days"], "chi2": chi2_m,
                "v_phot_c": stat_1d(vp_s), "v_trough_c": v_trough, "v_tau_mean_c": v_tau,
                "N_29": stat_1d(n29_s), "T_prime_K": stat_1d(samples[:, h_model.ep_offset + m * 6]),
                "eta_em": stat_1d(samples[:, h_model.ep_offset + m * 6 + 3]),
            })

        hydro_summaries[tag] = {
            "tag": tag, "fixed_n": fn, "elapsed_min": round(elapsed, 2),
            "diagnostics": diag, "ndim": int(h_model.ndim), "total_pixels": int(total_pix),
            "total_chi2": float(total_chi2), "global_reduced_chi2": float(total_chi2 / max(1, total_pix - h_model.ndim)),
            "BIC": float(total_chi2 + h_model.ndim * np.log(total_pix)),
            "n_index": stat_1d(n_s), "k_index": stat_1d(k_s), "p_index": stat_1d(p_s),
            "v0_c": stat_1d(v0_s), "rho0_g_cm3_kappa0.5": stat_1d(rho0_s),
            "D_L_stat_Mpc": stat_1d(dl_stat_s), "D_L_tot_Mpc": stat_1d(dl_tot_s), "H0_km_s_Mpc": stat_1d(h0_s),
            "epochs": epochs_out, "med_theta": med.tolist(),
        }

    # 결과 저장 + 5대 도판 + Table 1 9D 코너플롯 + ApJ LaTeX 표 생성
    final_summary = {"single_epochs": single_summaries, "joint_shared_dl": shared_summaries, "joint_hydro": hydro_summaries}
    with open(os.path.join(out_dir, "final_summary.json"), "w", encoding="utf-8") as f:
        json.dump(final_summary, f, indent=2, ensure_ascii=False)

    generate_paper_figures(datasets, single_summaries, shared_summaries, hydro_summaries, h0_store, dl_store, out_dir)
    render_all_table1_corner_plots(datasets, out_dir)
    export_latex_tables(single_summaries, shared_summaries, hydro_summaries, os.path.join(out_dir, "paper_results_tables.tex"))

    print("\n============================================================================================")
    print(" [최종 요약표: Stage 1 Single / Stage 2 Shared-D_L / Stage 3 Hydro Joint (GPU)]")
    print("============================================================================================")
    for s in single_summaries:
        print(f"[Single {s['short']}] RedChi2={s['reduced_chi2']:.3f} | p={s['p_index']['median']:.2f} | v_phot={s['v_phot_c']['median']:.3f}c | D_L={s['D_L_tot_Mpc']['median']:.2f} | H0={s['H0_km_s_Mpc']['median']:.1f}")
    for tag, src in [
        ("SharedDL_1to2d", shared_summaries),
        ("SharedDL_1to3d", shared_summaries),
        ("SharedDL_1to4d", shared_summaries),
        ("Hydro_1to4d_nfree", hydro_summaries),
        ("Hydro_1to4d_n5", hydro_summaries),
    ]:
        s = src[tag]
        extra = f"n={s['n_index']['median']:.2f}, rho0={s['rho0_g_cm3_kappa0.5']['median']:.2e}" if "n_index" in s else f"n_eff={s['n_eff_from_vphot']:.2f}, rho0_eff={s['rho0_eff_g_cm3_kappa0.5']:.2e}"
        print(
            f"[{tag:17s}] RedChi2={s['global_reduced_chi2']:.3f} | BIC={s['BIC']:.1f} | p={s['p_index']['median']:.2f} | "
            f"{extra} | D_L={s['D_L_tot_Mpc']['median']:.2f} Mpc | "
            f"H0={s['H0_km_s_Mpc']['median']:.1f}(+{s['H0_km_s_Mpc']['err_plus']:.1f}/-{s['H0_km_s_Mpc']['err_minus']:.1f})"
        )
        for ep in s["epochs"]:
            print(f"    -> {ep['label']}: v_phot={ep['v_phot_c']['median']:.3f}c, v_trough={ep['v_trough_c']:.3f}c, <v>_tau={ep['v_tau_mean_c']:.3f}c")

    print(f"\n--> 전체 파이프라인 완료! 결과 폴더: {out_dir}")


if __name__ == "__main__":
    main()
