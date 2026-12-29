#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_joint_gpu_v2.py
AT2017gfo 다중 에포크 조인트 유체역학적 EPM (100% PyTorch CUDA GPU 버전)
- 연속광 EATS 림 수축 인자 ((1 - beta) / (1 - beta * mu))^2 반영
- 4개 모델 연속 비교:
  1) M0_1to2d : Epochs 1-2 (+1.43d, +2.42d), n free, single surface
  2) M0_1to3d : Epochs 1-3 (+1.43d..+3.41d), n free, single surface (Day 4 He I 제외)
  3) M0_1to4d : Epochs 1-4 (+1.43d..+4.40d), n free, single surface
  4) M1_1to4d : Epochs 1-4 (+1.43d..+4.40d), n free, stratified v_line = eta * v_cont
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

T0_DAYS = 1.427
T0_SEC = T0_DAYS * 86400.0

SR_LINES_AA = (10036.65, 10327.311, 10914.887)
SR_GF_WEIGHTS = (1.0 / 13.8, 8.1 / 13.8, 4.7 / 13.8)
SR_EMIT_WEIGHTS = (0.12, 1.00, 0.15)
NIR_C1, NIR_S1 = 15500.0, 580.0
NIR_C2, NIR_S2 = 20200.0, 800.0

SIGMA_SYS_DL = 0.0280
Z_COSMIC_MEAN = 0.00986
Z_COSMIC_ERR = 0.00049
Q0_DECEL = -0.53
KAPPA_FIDUCIAL = 0.5

SUBSAMPLE_STEP = 10
N_WALKERS = 96
N_STEPS = 10000
BURN_IN = 4000
THIN_STEP = 5

_xi_np, _wi_np = np.polynomial.legendre.leggauss(32)
GL_NODES = torch.tensor(0.5 * (_xi_np + 1.0), device=DEVICE, dtype=DTYPE)
GL_WEIGHTS = torch.tensor(0.5 * _wi_np, device=DEVICE, dtype=DTYPE)
NIR_M_T = torch.tensor([NIR_C1 * 1e-10, NIR_C2 * 1e-10], device=DEVICE, dtype=DTYPE)

PHASES = [
    {
        "label": "Phase +1.43d (OB1)",
        "days": 1.427,
        "url": "https://sid.erda.dk/share_redirect/df1fMhon6Z/dereddened%2Bderedshifted_spectra/AT2017gfo_ENGRAVE_v1.0_XSHOOTER_MJD-57983.969_Phase%2B1.43d_deredz.dat",
        "file": "OB1_1.43d.dat",
        "p_init": [4560.0, 0.405, 1.15, 0.03, 0.165, 0.08, 0.35],
        "bounds": [(3600.0, 5600.0), (0.28, 0.50), (0.20, 4.00), (0.00, 0.60), (0.02, 0.30), (0.00, 0.50), (0.00, 0.80)],
    },
    {
        "label": "Phase +2.42d (OB2)",
        "days": 2.417,
        "url": "https://sid.erda.dk/share_redirect/df1fMhon6Z/dereddened%2Bderedshifted_spectra/AT2017gfo_ENGRAVE_v1.0_XSHOOTER_MJD-57984.969_Phase%2B2.42d_deredz.dat",
        "file": "OB2_2.42d.dat",
        "p_init": [3320.0, 0.375, 1.45, 0.75, 0.105, 0.11, 0.22],
        "bounds": [(2600.0, 4200.0), (0.25, 0.48), (0.20, 5.00), (0.10, 3.00), (0.02, 0.25), (0.00, 0.50), (0.00, 0.80)],
    },
    {
        "label": "Phase +3.41d (OB3)",
        "days": 3.413,
        "url": "https://sid.erda.dk/share_redirect/df1fMhon6Z/dereddened%2Bderedshifted_spectra/AT2017gfo_ENGRAVE_v1.0_XSHOOTER_MJD-57985.974_Phase%2B3.41d_deredz.dat",
        "file": "OB3_3.41d.dat",
        "p_init": [2860.0, 0.355, 2.30, 2.35, 0.055, 0.23, 0.44],
        "bounds": [(2200.0, 3500.0), (0.22, 0.45), (0.20, 6.00), (0.50, 8.00), (0.01, 0.22), (0.00, 0.70), (0.00, 0.90)],
    },
    {
        "label": "Phase +4.40d (OB4)",
        "days": 4.403,
        "url": "https://sid.erda.dk/share_redirect/df1fMhon6Z/dereddened%2Bderedshifted_spectra/AT2017gfo_ENGRAVE_v1.0_XSHOOTER_MJD-57986.974_Phase%2B4.40d_deredz.dat",
        "file": "OB4_4.40d.dat",
        "p_init": [2660.0, 0.295, 0.65, 10.50, 0.060, 0.32, 0.49],
        "bounds": [(2000.0, 3200.0), (0.18, 0.42), (0.10, 4.00), (2.00, 20.0), (0.01, 0.20), (0.00, 0.80), (0.00, 1.00)],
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

    mask = (
        (wave >= 3600.0) & (wave <= 21500.0)
        & ~((wave > 13100.0) & (wave < 14450.0))
        & ~((wave > 17500.0) & (wave < 19250.0))
        & ~((wave > 5330.0) & (wave < 5740.0))
    )
    return wave[mask], flux[mask], err[mask], wave, flux


@torch.no_grad()
def calc_f_surf_batch_gpu(wave_m_t, T_p, beta_cont):
    """
    상대론적 구형 광구 표면 플럭스 + EATS 림 면적 수축 인자 ((1 - beta)/(1 - beta * mu))^2
    (Rees 1967; Sneppen et al. 2023a, b)
    """
    gamma = torch.rsqrt(1.0 - beta_cont ** 2)
    mu_p = GL_NODES[None, :]
    b_col = beta_cont[:, None]

    delta = gamma[:, None] * (1.0 + b_col * mu_p)
    mu_obs = (mu_p + b_col) / (1.0 + b_col * mu_p)
    eats_area = ((1.0 - b_col) / (1.0 - b_col * mu_obs)) ** 2

    ang_w = ((mu_p + b_col) / (delta ** 3)) * eats_area * GL_WEIGHTS[None, :]

    denom_t = delta[:, None, :] * T_p[:, None, None]
    x = torch.clamp(HC_OVER_K / (wave_m_t[None, :, None] * denom_t), 1e-6, 700.0)
    b_lam = TWO_HC2 / ((wave_m_t[None, :, None] ** 5) * torch.expm1(x))

    return 2.0 * np.pi * gamma[:, None] * torch.sum(b_lam * ang_w[:, None, :], dim=-1)


@torch.no_grad()
def calc_single_line_batch_gpu(wave_aa_t, lam0_aa, T_p, beta_cont, beta_line, beta_max, tau0_k, beta_e, n_grid=128):
    """
    3D 원통 좌표계 상대론적 소볼레프 + LTT + D(lambda) GPU 배치 연산
    - 연속광 경계: beta_cont (광구 원반 차폐 및 희석 인자 W 기준)
    - 선 형성층 하단: beta_line (M0에서는 beta_cont와 동일, M1에서는 eta * beta_cont)
    """
    K = T_p.shape[0]
    lam0_m = lam0_aa * 1e-10

    lam_min = lam0_aa * 0.52
    lam_max = lam0_aa * 1.78
    lam_grid = torch.linspace(lam_min, lam_max, n_grid, device=DEVICE, dtype=DTYPE)
    dlam = (lam_max - lam_min) / (n_grid - 1)

    A = (lam_grid / lam0_aa) ** 2
    A_3d = A[None, :, None]

    f_surf_grid = calc_f_surf_batch_gpu(lam_grid * 1e-10, T_p, beta_cont)
    x0 = torch.clamp(HC_OVER_K / (lam0_m * T_p), 1e-6, 700.0)
    b_lam0 = TWO_HC2 / ((lam0_m ** 5) * torch.expm1(x0))
    D_beam = (A[None, :] ** (-2.5)) * b_lam0[:, None] / torch.clamp(f_surf_grid / np.pi, min=1e-35)

    bc_1d = beta_cont[:, None, None]
    bl_1d = beta_line[:, None, None]
    bm_1d = beta_max[:, None, None]
    tau_1d = tau0_k[:, None, None]
    ve_1d = torch.clamp(beta_e[:, None, None], min=1e-4)

    # 1) 내부 연속광 광구 원반 구간: 0 <= beta_p <= beta_cont (I_0 = 1)
    bp_in = bc_1d * GL_NODES[None, None, :]
    dp_in = bc_1d * GL_WEIGHTS[None, None, :]
    disc_in = 1.0 - (1.0 + A_3d) * (1.0 - A_3d * (1.0 - bp_in ** 2))
    bz_in = (1.0 - torch.sqrt(torch.clamp(disc_in, min=0.0))) / (1.0 + A_3d)
    br_in = torch.sqrt(bp_in ** 2 + bz_in ** 2)
    bz_front = torch.sqrt(torch.clamp(bc_1d ** 2 - bp_in ** 2, min=0.0))

    r_min_line = torch.maximum(bc_1d, bl_1d)
    act_in = (disc_in >= 0.0) & (br_in >= r_min_line) & (br_in <= bm_1d) & (br_in < 0.999) & (bz_in >= bz_front)
    br_in_s = torch.where(act_in, br_in, torch.full_like(br_in, 0.2))
    mu_in = bz_in / br_in_s
    gam_in = torch.rsqrt(1.0 - br_in_s ** 2)
    tau_rad_in = tau_1d * torch.exp(-torch.clamp(br_in_s - bl_1d, min=0.0) / ve_1d)
    num_in = (1.0 - mu_in * br_in_s) ** 2
    den_in = gam_in * (1.0 - mu_in * br_in_s - (br_in_s ** 2) * (1.0 - mu_in ** 2))
    tau_sob_in = torch.where(den_in <= 1e-8, torch.full_like(den_in, 1e6), tau_rad_in * (num_in / torch.clamp(den_in, min=1e-8)))

    mu_ph_in = torch.sqrt(torch.clamp(1.0 - (bc_1d / br_in_s) ** 2, min=0.0))
    b_rel_in = (br_in_s - bc_1d) / (1.0 - br_in_s * bc_1d)
    W_in = torch.clamp(0.5 * (1.0 - (mu_ph_in - b_rel_in) / (1.0 - b_rel_in * mu_ph_in)), 0.0, 1.0)
    T_ltt_in = (1.0 + torch.clamp(bz_in - bz_front, min=0.0)) ** (-0.5)
    S_in = W_in * T_ltt_in * D_beam[:, :, None]

    ex_in = torch.exp(-torch.clamp(tau_sob_in, max=50.0))
    I_in = torch.where(act_in, ex_in + S_in * (1.0 - ex_in), torch.ones_like(ex_in))
    sum_in = torch.sum(I_in * bp_in * dp_in, dim=-1)

    # 2) 외곽 림 구간: beta_cont < beta_p <= beta_max (I_0 = 0)
    span_out = torch.clamp(bm_1d - bc_1d, min=1e-5)
    bp_out = bc_1d + span_out * GL_NODES[None, None, :]
    dp_out = span_out * GL_WEIGHTS[None, None, :]
    disc_out = 1.0 - (1.0 + A_3d) * (1.0 - A_3d * (1.0 - bp_out ** 2))
    bz_out = (1.0 - torch.sqrt(torch.clamp(disc_out, min=0.0))) / (1.0 + A_3d)
    br_out = torch.sqrt(bp_out ** 2 + bz_out ** 2)

    act_out = (disc_out >= 0.0) & (br_out >= r_min_line) & (br_out <= bm_1d) & (br_out < 0.999)
    br_out_s = torch.where(act_out, br_out, torch.full_like(br_out, 0.2))
    mu_out = bz_out / br_out_s
    gam_out = torch.rsqrt(1.0 - br_out_s ** 2)
    tau_rad_out = tau_1d * torch.exp(-torch.clamp(br_out_s - bl_1d, min=0.0) / ve_1d)
    num_out = (1.0 - mu_out * br_out_s) ** 2
    den_out = gam_out * (1.0 - mu_out * br_out_s - (br_out_s ** 2) * (1.0 - mu_out ** 2))
    tau_sob_out = torch.where(den_out <= 1e-8, torch.full_like(den_out, 1e6), tau_rad_out * (num_out / torch.clamp(den_out, min=1e-8)))

    mu_ph_out = torch.sqrt(torch.clamp(1.0 - (bc_1d / br_out_s) ** 2, min=0.0))
    b_rel_out = (br_out_s - bc_1d) / (1.0 - br_out_s * bc_1d)
    W_out = torch.clamp(0.5 * (1.0 - (mu_ph_out - b_rel_out) / (1.0 - b_rel_out * mu_ph_out)), 0.0, 1.0)
    T_ltt_out = (1.0 + torch.clamp(-bz_out, min=0.0)) ** (-0.5)
    S_out = W_out * T_ltt_out * D_beam[:, :, None]

    ex_out = torch.exp(-torch.clamp(tau_sob_out, max=50.0))
    I_out = torch.where(act_out, S_out * (1.0 - ex_out), torch.zeros_like(ex_out))
    sum_out = torch.sum(I_out * bp_out * dp_out, dim=-1)

    prof_grid = (sum_in + sum_out) / torch.clamp(0.5 * (beta_cont[:, None] ** 2), min=1e-12)

    u = (wave_aa_t[None, :] - lam_min) / dlam
    idx0 = torch.clamp(torch.floor(u).long(), 0, n_grid - 2)
    alpha = torch.clamp(u - idx0.to(DTYPE), 0.0, 1.0)
    idx0_exp = idx0.expand(K, -1)
    y0 = torch.gather(prof_grid, 1, idx0_exp)
    y1 = torch.gather(prof_grid, 1, idx0_exp + 1)
    return y0 + alpha * (y1 - y0)


@torch.no_grad()
def synthesize_batch_gpu(wave_aa_t, wave_m_t, T_p, N_29, vmax, v_cont, v_line, tau0, eta_em, ve, amp1, amp2):
    W = wave_aa_t.shape[0]
    all_wave_m = torch.cat([wave_m_t, NIR_M_T], dim=0)
    f_surf_all = calc_f_surf_batch_gpu(all_wave_m, T_p, v_cont)

    scale = N_29[:, None] * 1e-29
    f_cont = scale * f_surf_all[:, :W]
    f_c1 = scale * f_surf_all[:, W:W + 1]
    f_c2 = scale * f_surf_all[:, W + 1:W + 2]

    beta_max = torch.clamp(vmax, max=0.95)
    abs_prod = torch.ones_like(f_cont)
    emit_sum = torch.zeros_like(f_cont)

    for k in range(3):
        f_k = calc_single_line_batch_gpu(
            wave_aa_t, SR_LINES_AA[k], T_p, v_cont, v_line, beta_max,
            SR_GF_WEIGHTS[k] * tau0, ve, n_grid=128
        )
        abs_prod = abs_prod * torch.clamp(f_k, max=1.0)
        emit_sum = emit_sum + SR_EMIT_WEIGHTS[k] * torch.clamp(f_k - 1.0, min=0.0)

    m_pcyg = abs_prod + eta_em[:, None] * emit_sum

    w_row = wave_aa_t[None, :]
    nir_add = (
        amp1[:, None] * f_c1 * torch.exp(-0.5 * ((w_row - NIR_C1) / NIR_S1) ** 2)
        + amp2[:, None] * f_c2 * torch.exp(-0.5 * ((w_row - NIR_C2) / NIR_S2) ** 2)
    )
    return f_cont * m_pcyg + nir_add, m_pcyg


def unpack_params_np(theta_vec, days_arr, stratified=False):
    theta0_11 = theta_vec[0]
    v0 = theta_vec[1]
    n_idx = theta_vec[2]
    if stratified:
        eta_vel = theta_vec[3]
        ep_flat = theta_vec[4:]
    else:
        eta_vel = 1.0
        ep_flat = theta_vec[3:]

    k_exp = 2.0 / (n_idx - 1.0)
    t_ratio = days_arr / T0_DAYS
    vcont_arr = v0 * (t_ratio ** (-k_exp))
    vline_arr = eta_vel * vcont_arr
    n29_arr = (theta0_11 ** 2) * (t_ratio ** (2.0 * (1.0 - k_exp)))
    ep_params = ep_flat.reshape(len(days_arr), 7)
    return theta0_11, v0, n_idx, eta_vel, k_exp, vcont_arr, vline_arr, n29_arr, ep_params


class JointHydroV2Model:
    def __init__(self, datasets, phase_indices, stratified=False):
        self.datasets = [datasets[i] for i in phase_indices]
        self.phase_indices = phase_indices
        self.n_epochs = len(self.datasets)
        self.days_arr = np.array([d["days"] for d in self.datasets], dtype=np.float64)
        self.stratified = stratified

        g_bounds = [(0.30, 1.80), (0.16, 0.36), (2.5, 15.0)]
        if stratified:
            g_bounds.append((0.70, 1.35))  # eta = v_line / v_cont

        all_bounds = list(g_bounds)
        for idx in phase_indices:
            all_bounds.extend(PHASES[idx]["bounds"])

        self.bounds = np.array(all_bounds, dtype=np.float64)
        self.low = self.bounds[:, 0]
        self.high = self.bounds[:, 1]
        self.ndim = len(self.bounds)

        self.wave_aa_t = [torch.tensor(d["wave"], device=DEVICE, dtype=DTYPE) for d in self.datasets]
        self.wave_m_t = [torch.tensor(d["wave"] * 1e-10, device=DEVICE, dtype=DTYPE) for d in self.datasets]
        self.flux_t = [torch.tensor(d["flux"], device=DEVICE, dtype=DTYPE) for d in self.datasets]
        self.inv_var_t = [torch.tensor(1.0 / (d["err"] ** 2), device=DEVICE, dtype=DTYPE) for d in self.datasets]

    def log_prior_1d(self, theta_vec):
        if np.any(theta_vec < self.low) or np.any(theta_vec > self.high):
            return -np.inf
        theta0_11, v0, _, eta_vel, _, vcont_arr, vline_arr, n29_arr, ep_params = unpack_params_np(
            theta_vec, self.days_arr, self.stratified
        )
        if np.any(vcont_arr < 0.04) or np.any(vcont_arr > 0.45):
            return -np.inf
        if np.any(vline_arr < 0.04) or np.any(vline_arr > 0.45):
            return -np.inf
        if np.any(n29_arr <= 0.01) or np.any(n29_arr > 25.0):
            return -np.inf
        v_inner = np.maximum(vcont_arr, vline_arr)
        if np.any(ep_params[:, 1] <= v_inner + 0.015):
            return -np.inf

        dl_mpc = (v0 * C_CGS * T0_SEC) / (theta0_11 * 1e-11) / MPC_TO_CM
        if not (15.0 <= dl_mpc <= 100.0):
            return -np.inf

        if self.stratified:
            # 비구형성/층화 정규화 사전분포: M0 구대칭(eta=1.0) 중심 가우시안 (sigma=0.12)
            return -0.5 * ((eta_vel - 1.0) / 0.12) ** 2
        return 0.0

    @torch.no_grad()
    def log_prob_batch(self, theta_2d):
        n_w = theta_2d.shape[0]
        out_lp = np.full(n_w, -np.inf, dtype=np.float64)
        valid_idx = []
        valid_rows = []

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
        theta0_11 = th[:, 0]
        v0 = th[:, 1]
        n_idx = th[:, 2]
        if self.stratified:
            eta_vel = th[:, 3]
            ep_flat = th[:, 4:]
        else:
            eta_vel = torch.ones(n_v, device=DEVICE, dtype=DTYPE)
            ep_flat = th[:, 3:]

        k_exp = 2.0 / (n_idx - 1.0)
        ep_all = ep_flat.view(n_v, self.n_epochs, 7)
        total_ll = torch.zeros(n_v, device=DEVICE, dtype=DTYPE)

        for m in range(self.n_epochs):
            t_ratio = float(self.days_arr[m] / T0_DAYS)
            vc_m = v0 * (t_ratio ** (-k_exp))
            vl_m = eta_vel * vc_m
            n29_m = (theta0_11 ** 2) * (t_ratio ** (2.0 * (1.0 - k_exp)))

            f_mod, _ = synthesize_batch_gpu(
                self.wave_aa_t[m], self.wave_m_t[m],
                ep_all[:, m, 0], n29_m, ep_all[:, m, 1], vc_m, vl_m,
                ep_all[:, m, 2], ep_all[:, m, 3], ep_all[:, m, 4],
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

    def neg_log_post_1d(self, theta_vec):
        val = self.log_prob_batch(theta_vec[None, :])[0]
        return 1e30 if not np.isfinite(val) else float(-val)


def stat_1d(arr):
    q16, q50, q84 = np.percentile(arr, [16, 50, 84])
    return {"median": float(q50), "err_plus": float(q84 - q50), "err_minus": float(q50 - q16)}


def run_case(datasets, tag, phase_indices, stratified, out_dir):
    case_dir = os.path.join(out_dir, tag)
    os.makedirs(case_dir, exist_ok=True)

    model = JointHydroV2Model(datasets, phase_indices=phase_indices, stratified=stratified)
    p0_list = [0.78, 0.255, 5.2]
    if stratified:
        p0_list.append(0.95)
    for idx in phase_indices:
        p0_list.extend(PHASES[idx]["p_init"])
    theta_init = np.array(p0_list, dtype=np.float64)

    print(f"\n==================================================================")
    print(f" [GPU 실행] {tag} | Epochs={len(phase_indices)} | ndim={model.ndim}D | Stratified={stratified}")
    print(f"==================================================================")

    opt = minimize(model.neg_log_post_1d, theta_init, method="Powell", options={"maxiter": 450, "ftol": 1e-3})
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
    sampler.run_mcmc(pos, N_STEPS, progress=True)

    elapsed = (time.time() - t0) / 60.0
    samples = sampler.get_chain(discard=BURN_IN, thin=THIN_STEP, flat=True)
    np.save(os.path.join(case_dir, "joint_samples.npy"), samples)

    theta0_11_s = samples[:, 0]
    v0_s = samples[:, 1]
    n_s = samples[:, 2]
    eta_s = samples[:, 3] if stratified else np.ones(len(samples))
    k_s = 2.0 / (n_s - 1.0)

    dl_stat_s = (v0_s * C_CGS * T0_SEC) / (theta0_11_s * 1e-11) / MPC_TO_CM
    dl_tot_s = dl_stat_s * (1.0 + SIGMA_SYS_DL * rng.standard_normal(len(dl_stat_s)))
    z_draws = Z_COSMIC_MEAN + Z_COSMIC_ERR * rng.standard_normal(len(dl_tot_s))
    h0_s = ((C_CGS * 1e-5) * z_draws / dl_tot_s) * (1.0 + 0.5 * (1.0 - Q0_DECEL) * z_draws)

    kappa_rho0_s = (n_s - 1.0) / (v0_s * C_CGS * T0_SEC)
    rho0_s = kappa_rho0_s / KAPPA_FIDUCIAL

    med_theta = np.median(samples, axis=0)
    _, _, _, _, _, vc_med, vl_med, n29_med, ep_med = unpack_params_np(
        med_theta, model.days_arr, stratified=stratified
    )

    total_chi2 = 0.0
    total_pix = 0
    ep_offset = 4 if stratified else 3
    epochs_out = []

    for m, d in enumerate(model.datasets):
        T_p, vmax, tau0, eta_em, ve, a1, a2 = ep_med[m]
        f_mod_t, m_pcyg_t = synthesize_batch_gpu(
            model.wave_aa_t[m], model.wave_m_t[m],
            torch.tensor([T_p], device=DEVICE, dtype=DTYPE),
            torch.tensor([n29_med[m]], device=DEVICE, dtype=DTYPE),
            torch.tensor([vmax], device=DEVICE, dtype=DTYPE),
            torch.tensor([vc_med[m]], device=DEVICE, dtype=DTYPE),
            torch.tensor([vl_med[m]], device=DEVICE, dtype=DTYPE),
            torch.tensor([tau0], device=DEVICE, dtype=DTYPE),
            torch.tensor([eta_em], device=DEVICE, dtype=DTYPE),
            torch.tensor([ve], device=DEVICE, dtype=DTYPE),
            torch.tensor([a1], device=DEVICE, dtype=DTYPE),
            torch.tensor([a2], device=DEVICE, dtype=DTYPE),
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

        dv = vmax - vl_med[m]
        v_tau = float(vl_med[m] + ve - dv / (np.exp(dv / max(1e-4, ve)) - 1.0))

        t_ratio = d["days"] / T0_DAYS
        vc_s = v0_s * (t_ratio ** (-k_s))
        vl_s = eta_s * vc_s
        n29_s = (theta0_11_s ** 2) * (t_ratio ** (2.0 * (1.0 - k_s)))

        epochs_out.append({
            "label": d["label"],
            "days": d["days"],
            "chi2": chi2_m,
            "v_cont_c": stat_1d(vc_s),
            "v_line_c": stat_1d(vl_s),
            "v_trough_c": v_trough,
            "v_tau_mean_c": v_tau,
            "N_29": stat_1d(n29_s),
            "T_prime_K": stat_1d(samples[:, ep_offset + m * 7]),
            "eta_em": stat_1d(samples[:, ep_offset + m * 7 + 3]),
        })

    dof = max(1, total_pix - model.ndim)
    red_chi2 = total_chi2 / dof
    bic = total_chi2 + model.ndim * np.log(total_pix)

    summary = {
        "tag": tag,
        "phase_indices": phase_indices,
        "stratified": stratified,
        "elapsed_min": round(elapsed, 2),
        "ndim": int(model.ndim),
        "total_pixels": int(total_pix),
        "total_chi2": float(total_chi2),
        "global_reduced_chi2": float(red_chi2),
        "BIC": float(bic),
        "n_index": stat_1d(n_s),
        "k_index": stat_1d(k_s),
        "v0_cont_c": stat_1d(v0_s),
        "v0_line_c": stat_1d(eta_s * v0_s),
        "eta_vel_ratio": stat_1d(eta_s),
        "rho0_g_cm3_kappa0.5": stat_1d(rho0_s),
        "D_L_stat_Mpc": stat_1d(dl_stat_s),
        "D_L_tot_Mpc": stat_1d(dl_tot_s),
        "H0_km_s_Mpc": stat_1d(h0_s),
        "epochs": epochs_out,
        "med_theta": med_theta.tolist(),
    }

    with open(os.path.join(case_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary, h0_s


def main():
    out_dir = os.path.join(os.getcwd(), "output_results", "Joint_GPU_v2_EATS")
    os.makedirs(out_dir, exist_ok=True)

    print(f"=== [0] GPU 확인: {torch.cuda.get_device_name(0)} | EATS 연속광 보정 활성화 ===")
    datasets = []
    for p in PHASES:
        local_file = os.path.join(out_dir, p["file"])
        w_clean, f_clean, e_clean, w_raw, f_raw = load_clean_spectrum(p["url"], local_file)
        eff_err = np.maximum(e_clean, 0.05 * np.abs(f_clean))
        datasets.append({
            "label": p["label"],
            "days": p["days"],
            "wave": w_clean[::SUBSAMPLE_STEP],
            "flux": f_clean[::SUBSAMPLE_STEP],
            "err": eff_err[::SUBSAMPLE_STEP],
            "wave_raw": w_raw,
            "flux_raw": f_raw,
        })
        print(f"  - {p['label']}: 피팅 픽셀 수 = {len(datasets[-1]['wave'])}")

    cases = [
        ("M0_1to2d", [0, 1], False),
        ("M0_1to3d", [0, 1, 2], False),
        ("M0_1to4d", [0, 1, 2, 3], False),
        ("M1_1to4d", [0, 1, 2, 3], True),
    ]

    all_summaries = {}
    h0_dict = {}
    for tag, p_idx, strat in cases:
        s, h0_arr = run_case(datasets, tag, p_idx, strat, out_dir)
        all_summaries[tag] = s
        h0_dict[tag] = h0_arr

    with open(os.path.join(out_dir, "comparison_v2_summary.json"), "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, indent=2, ensure_ascii=False)

    print("\n====================================================================================")
    print(" [최종 비교표: EATS 보정 + 에포크 범위(1-2d/1-3d/1-4d) + M1 층화 속도비 모델]")
    print("====================================================================================")
    for tag, _, _ in cases:
        s = all_summaries[tag]
        print(
            f"[{tag:8s}] ({s['elapsed_min']:4.1f}m) Red.Chi2={s['global_reduced_chi2']:.3f} | "
            f"n={s['n_index']['median']:.2f} | v0_cont={s['v0_cont_c']['median']:.3f}c | "
            f"v0_line={s['v0_line_c']['median']:.3f}c | eta={s['eta_vel_ratio']['median']:.3f} | "
            f"D_L={s['D_L_tot_Mpc']['median']:.2f} Mpc | "
            f"H_0={s['H0_km_s_Mpc']['median']:.2f}(+{s['H0_km_s_Mpc']['err_plus']:.2f}/-{s['H0_km_s_Mpc']['err_minus']:.2f})"
        )
        for ep in s["epochs"]:
            vc = ep["v_cont_c"]["median"]
            vl = ep["v_line_c"]["median"]
            print(f"    -> {ep['label']}: v_cont={vc:.3f}c, v_line={vl:.3f}c, <v>_tau={ep['v_tau_mean_c']:.3f}c, v_trough={ep['v_trough_c']:.3f}c")

    # 도판 1: 4개 모델 H_0 사후분포 비교
    fig, ax = plt.subplots(figsize=(9.5, 5.6), dpi=300)
    colors = {"M0_1to2d": "#2E7D32", "M0_1to3d": "#1565C0", "M0_1to4d": "#B71C1C", "M1_1to4d": "#6A1B9A"}
    labels = {
        "M0_1to2d": "M0 (Days 1–2, Sneppen Baseline)",
        "M0_1to3d": "M0 (Days 1–3, No Day-4 He I)",
        "M0_1to4d": "M0 (Days 1–4, Single Surface)",
        "M1_1to4d": r"M1 (Days 1–4, Stratified $\eta=v_{\mathrm{line}}/v_{\mathrm{cont}}$)",
    }
    for tag in colors:
        ax.hist(h0_dict[tag], bins=55, density=True, histtype="step", lw=2.2, color=colors[tag], label=labels[tag])
        ax.hist(h0_dict[tag], bins=55, density=True, alpha=0.14, color=colors[tag])

    ax.axvspan(67.4 - 0.5, 67.4 + 0.5, color="#5E35B1", alpha=0.22, label=r"Planck 2018 ($67.4 \pm 0.5$)")
    ax.axvspan(73.04 - 1.04, 73.04 + 1.04, color="#FFB300", alpha=0.25, label=r"SH0ES 2022 ($73.04 \pm 1.04$)")
    ax.set_xlim(55, 88)
    ax.set_xlabel(r"$H_0\ [\mathrm{km\ s^{-1}\ Mpc^{-1}}]$")
    ax.set_ylabel("Posterior Probability Density")
    ax.grid(True, ls=":", alpha=0.4)
    ax.legend(fontsize=8.5, loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "Joint_v2_H0_Comparison.png"), dpi=300)
    plt.close(fig)

    # 도판 2: M0_1to4d vs M1_1to4d 스펙트럼 피팅 비교
    fig2, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=300)
    axes = axes.flatten()
    days_arr = np.array([d["days"] for d in datasets])
    _, _, _, _, _, vc_m0, vl_m0, n29_m0, ep_m0 = unpack_params_np(np.array(all_summaries["M0_1to4d"]["med_theta"]), days_arr, False)
    _, _, _, _, _, vc_m1, vl_m1, n29_m1, ep_m1 = unpack_params_np(np.array(all_summaries["M1_1to4d"]["med_theta"]), days_arr, True)

    w_grid = np.linspace(3600.0, 21500.0, 1200)
    w_grid_aa_t = torch.tensor(w_grid, device=DEVICE, dtype=DTYPE)
    w_grid_m_t = torch.tensor(w_grid * 1e-10, device=DEVICE, dtype=DTYPE)

    for m, d in enumerate(datasets):
        ax = axes[m]
        f_m0_t, _ = synthesize_batch_gpu(
            w_grid_aa_t, w_grid_m_t,
            *[torch.tensor([val], device=DEVICE, dtype=DTYPE) for val in
              (ep_m0[m, 0], n29_m0[m], ep_m0[m, 1], vc_m0[m], vl_m0[m], ep_m0[m, 2], ep_m0[m, 3], ep_m0[m, 4], ep_m0[m, 5], ep_m0[m, 6])]
        )
        f_m1_t, _ = synthesize_batch_gpu(
            w_grid_aa_t, w_grid_m_t,
            *[torch.tensor([val], device=DEVICE, dtype=DTYPE) for val in
              (ep_m1[m, 0], n29_m1[m], ep_m1[m, 1], vc_m1[m], vl_m1[m], ep_m1[m, 2], ep_m1[m, 3], ep_m1[m, 4], ep_m1[m, 5], ep_m1[m, 6])]
        )
        ax.plot(d["wave_raw"], d["flux_raw"], color="silver", lw=0.6, label="VLT/X-Shooter")
        ax.plot(w_grid, f_m0_t[0].cpu().numpy(), color="#B71C1C", lw=1.9, label=rf"M0 ($v_{{\mathrm{{phot}}}}={vc_m0[m]:.3f}c$)")
        ax.plot(w_grid, f_m1_t[0].cpu().numpy(), color="#6A1B9A", ls="--", lw=1.7, label=rf"M1 ($v_{{\mathrm{{cont}}}}={vc_m1[m]:.3f}c, v_{{\mathrm{{line}}}}={vl_m1[m]:.3f}c$)")
        ax.set_title(d["label"], fontweight="bold")
        ax.set_xlim(3600, 21500)
        ax.set_xlabel(r"Rest Wavelength [$\mathrm{\AA}$]")
        ax.set_ylabel(r"$F_\lambda\ [\mathrm{erg\,s^{-1}\,cm^{-2}\,\AA^{-1}}]$")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8.5, loc="upper right")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "Joint_v2_Spectra_Fit.png"), dpi=300)
    plt.close(fig2)

    print(f"\n--> 전체 완료! 결과 경로: {out_dir}")


if __name__ == "__main__":
    main()
