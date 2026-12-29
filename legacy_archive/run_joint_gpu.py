#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_joint_gpu.py
AT2017gfo 4-에포크 동시 결합(Joint) 유체역학적 EPM + 상대론적 LTE Sr II (100% PyTorch CUDA GPU 버전)
- emcee(vectorize=True) + 3D GPU 텐서 브로드캐스팅 + 32점 Gauss-Legendre 구적법
- Model 1: n 자유 피팅 (31D) / Model 2: n = 5.0 고정 피팅 (30D) 연속 실행 및 비교표 저장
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
    raise RuntimeError("CUDA GPU를 찾을 수 없습니다. GPU 서버 환경 및 PyTorch CUDA 설치를 확인하세요.")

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
N_STEPS = 12000
BURN_IN = 4500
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
def calc_f_surf_batch_gpu(wave_m_t, T_p, beta_p):
    gamma = torch.rsqrt(1.0 - beta_p ** 2)
    delta = gamma[:, None] * (1.0 + beta_p[:, None] * GL_NODES[None, :])
    ang_w = ((GL_NODES[None, :] + beta_p[:, None]) / (delta ** 3)) * GL_WEIGHTS[None, :]

    denom_t = delta[:, None, :] * T_p[:, None, None]
    x = torch.clamp(HC_OVER_K / (wave_m_t[None, :, None] * denom_t), 1e-6, 700.0)
    b_lam = TWO_HC2 / ((wave_m_t[None, :, None] ** 5) * torch.expm1(x))

    return 2.0 * np.pi * gamma[:, None] * torch.sum(b_lam * ang_w[:, None, :], dim=-1)


@torch.no_grad()
def calc_single_line_batch_gpu(wave_aa_t, lam0_aa, T_p, beta_p, beta_max, tau0_k, beta_e, n_grid=128):
    K = T_p.shape[0]
    lam0_m = lam0_aa * 1e-10

    lam_min = lam0_aa * 0.52
    lam_max = lam0_aa * 1.78
    lam_grid = torch.linspace(lam_min, lam_max, n_grid, device=DEVICE, dtype=DTYPE)
    dlam = (lam_max - lam_min) / (n_grid - 1)

    A = (lam_grid / lam0_aa) ** 2
    A_3d = A[None, :, None]

    f_surf_grid = calc_f_surf_batch_gpu(lam_grid * 1e-10, T_p, beta_p)
    x0 = torch.clamp(HC_OVER_K / (lam0_m * T_p), 1e-6, 700.0)
    b_lam0 = TWO_HC2 / ((lam0_m ** 5) * torch.expm1(x0))
    D_beam = (A[None, :] ** (-2.5)) * b_lam0[:, None] / torch.clamp(f_surf_grid / np.pi, min=1e-35)

    bp_1d = beta_p[:, None, None]
    bm_1d = beta_max[:, None, None]
    tau_1d = tau0_k[:, None, None]
    ve_1d = torch.clamp(beta_e[:, None, None], min=1e-4)

    bp_in = bp_1d * GL_NODES[None, None, :]
    dp_in = bp_1d * GL_WEIGHTS[None, None, :]
    disc_in = 1.0 - (1.0 + A_3d) * (1.0 - A_3d * (1.0 - bp_in ** 2))
    bz_in = (1.0 - torch.sqrt(torch.clamp(disc_in, min=0.0))) / (1.0 + A_3d)
    br_in = torch.sqrt(bp_in ** 2 + bz_in ** 2)
    bz_front = torch.sqrt(torch.clamp(bp_1d ** 2 - bp_in ** 2, min=0.0))

    act_in = (disc_in >= 0.0) & (br_in >= bp_1d) & (br_in <= bm_1d) & (br_in < 0.999) & (bz_in >= bz_front)
    br_in_s = torch.where(act_in, br_in, torch.full_like(br_in, 0.2))
    mu_in = bz_in / br_in_s
    gam_in = torch.rsqrt(1.0 - br_in_s ** 2)
    tau_rad_in = tau_1d * torch.exp(-(br_in_s - bp_1d) / ve_1d)
    num_in = (1.0 - mu_in * br_in_s) ** 2
    den_in = gam_in * (1.0 - mu_in * br_in_s - (br_in_s ** 2) * (1.0 - mu_in ** 2))
    tau_sob_in = torch.where(den_in <= 1e-8, torch.full_like(den_in, 1e6), tau_rad_in * (num_in / torch.clamp(den_in, min=1e-8)))

    mu_ph_in = torch.sqrt(torch.clamp(1.0 - (bp_1d / br_in_s) ** 2, min=0.0))
    b_rel_in = (br_in_s - bp_1d) / (1.0 - br_in_s * bp_1d)
    W_in = torch.clamp(0.5 * (1.0 - (mu_ph_in - b_rel_in) / (1.0 - b_rel_in * mu_ph_in)), 0.0, 1.0)
    T_ltt_in = (1.0 + torch.clamp(bz_in - bz_front, min=0.0)) ** (-0.5)
    S_in = W_in * T_ltt_in * D_beam[:, :, None]

    ex_in = torch.exp(-torch.clamp(tau_sob_in, max=50.0))
    I_in = torch.where(act_in, ex_in + S_in * (1.0 - ex_in), torch.ones_like(ex_in))
    sum_in = torch.sum(I_in * bp_in * dp_in, dim=-1)

    span_out = torch.clamp(bm_1d - bp_1d, min=1e-5)
    bp_out = bp_1d + span_out * GL_NODES[None, None, :]
    dp_out = span_out * GL_WEIGHTS[None, None, :]
    disc_out = 1.0 - (1.0 + A_3d) * (1.0 - A_3d * (1.0 - bp_out ** 2))
    bz_out = (1.0 - torch.sqrt(torch.clamp(disc_out, min=0.0))) / (1.0 + A_3d)
    br_out = torch.sqrt(bp_out ** 2 + bz_out ** 2)

    act_out = (disc_out >= 0.0) & (br_out >= bp_1d) & (br_out <= bm_1d) & (br_out < 0.999)
    br_out_s = torch.where(act_out, br_out, torch.full_like(br_out, 0.2))
    mu_out = bz_out / br_out_s
    gam_out = torch.rsqrt(1.0 - br_out_s ** 2)
    tau_rad_out = tau_1d * torch.exp(-(br_out_s - bp_1d) / ve_1d)
    num_out = (1.0 - mu_out * br_out_s) ** 2
    den_out = gam_out * (1.0 - mu_out * br_out_s - (br_out_s ** 2) * (1.0 - mu_out ** 2))
    tau_sob_out = torch.where(den_out <= 1e-8, torch.full_like(den_out, 1e6), tau_rad_out * (num_out / torch.clamp(den_out, min=1e-8)))

    mu_ph_out = torch.sqrt(torch.clamp(1.0 - (bp_1d / br_out_s) ** 2, min=0.0))
    b_rel_out = (br_out_s - bp_1d) / (1.0 - br_out_s * bp_1d)
    W_out = torch.clamp(0.5 * (1.0 - (mu_ph_out - b_rel_out) / (1.0 - b_rel_out * mu_ph_out)), 0.0, 1.0)
    T_ltt_out = (1.0 + torch.clamp(-bz_out, min=0.0)) ** (-0.5)
    S_out = W_out * T_ltt_out * D_beam[:, :, None]

    ex_out = torch.exp(-torch.clamp(tau_sob_out, max=50.0))
    I_out = torch.where(act_out, S_out * (1.0 - ex_out), torch.zeros_like(ex_out))
    sum_out = torch.sum(I_out * bp_out * dp_out, dim=-1)

    prof_grid = (sum_in + sum_out) / torch.clamp(0.5 * (beta_p[:, None] ** 2), min=1e-12)

    u = (wave_aa_t[None, :] - lam_min) / dlam
    idx0 = torch.clamp(torch.floor(u).long(), 0, n_grid - 2)
    alpha = torch.clamp(u - idx0.to(DTYPE), 0.0, 1.0)
    idx0_exp = idx0.expand(K, -1)
    y0 = torch.gather(prof_grid, 1, idx0_exp)
    y1 = torch.gather(prof_grid, 1, idx0_exp + 1)
    return y0 + alpha * (y1 - y0)


@torch.no_grad()
def synthesize_batch_gpu(wave_aa_t, wave_m_t, T_p, N_29, vmax, vphot, tau0, eta_em, ve, amp1, amp2):
    W = wave_aa_t.shape[0]
    all_wave_m = torch.cat([wave_m_t, NIR_M_T], dim=0)
    f_surf_all = calc_f_surf_batch_gpu(all_wave_m, T_p, vphot)

    scale = N_29[:, None] * 1e-29
    f_cont = scale * f_surf_all[:, :W]
    f_c1 = scale * f_surf_all[:, W:W + 1]
    f_c2 = scale * f_surf_all[:, W + 1:W + 2]

    beta_max = torch.clamp(vmax, max=0.95)
    abs_prod = torch.ones_like(f_cont)
    emit_sum = torch.zeros_like(f_cont)

    for k in range(3):
        f_k = calc_single_line_batch_gpu(
            wave_aa_t, SR_LINES_AA[k], T_p, vphot, beta_max,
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


def unpack_params_np(theta_vec, days_arr, fixed_n=None):
    theta0_11 = theta_vec[0]
    v0 = theta_vec[1]
    if fixed_n is None:
        n_idx = theta_vec[2]
        ep_flat = theta_vec[3:]
    else:
        n_idx = float(fixed_n)
        ep_flat = theta_vec[2:]

    k_exp = 2.0 / (n_idx - 1.0)
    t_ratio = days_arr / T0_DAYS
    vphot_arr = v0 * (t_ratio ** (-k_exp))
    n29_arr = (theta0_11 ** 2) * (t_ratio ** (2.0 * (1.0 - k_exp)))
    ep_params = ep_flat.reshape(len(days_arr), 7)
    return theta0_11, v0, n_idx, k_exp, vphot_arr, n29_arr, ep_params


class JointHydroGPUModel:
    def __init__(self, datasets, fixed_n=None):
        self.datasets = datasets
        self.n_epochs = len(datasets)
        self.days_arr = np.array([d["days"] for d in datasets], dtype=np.float64)
        self.fixed_n = fixed_n

        g_bounds = [(0.30, 1.60), (0.16, 0.34)]
        if fixed_n is None:
            g_bounds.append((2.5, 15.0))
        all_bounds = list(g_bounds)
        for p in PHASES:
            all_bounds.extend(p["bounds"])

        self.bounds = np.array(all_bounds, dtype=np.float64)
        self.low = self.bounds[:, 0]
        self.high = self.bounds[:, 1]
        self.ndim = len(self.bounds)

        self.wave_aa_t = [torch.tensor(d["wave"], device=DEVICE, dtype=DTYPE) for d in datasets]
        self.wave_m_t = [torch.tensor(d["wave"] * 1e-10, device=DEVICE, dtype=DTYPE) for d in datasets]
        self.flux_t = [torch.tensor(d["flux"], device=DEVICE, dtype=DTYPE) for d in datasets]
        self.inv_var_t = [torch.tensor(1.0 / (d["err"] ** 2), device=DEVICE, dtype=DTYPE) for d in datasets]

    def log_prior_1d(self, theta_vec):
        if np.any(theta_vec < self.low) or np.any(theta_vec > self.high):
            return -np.inf
        theta0_11, v0, _, _, vphot_arr, n29_arr, ep_params = unpack_params_np(
            theta_vec, self.days_arr, self.fixed_n
        )
        if np.any(vphot_arr < 0.04) or np.any(vphot_arr > 0.45):
            return -np.inf
        if np.any(n29_arr <= 0.01) or np.any(n29_arr > 25.0):
            return -np.inf
        if np.any(ep_params[:, 1] <= vphot_arr + 0.015):
            return -np.inf
        dl_mpc = (v0 * C_CGS * T0_SEC) / (theta0_11 * 1e-11) / MPC_TO_CM
        if not (15.0 <= dl_mpc <= 100.0):
            return -np.inf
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
        if self.fixed_n is None:
            n_idx = th[:, 2]
            ep_flat = th[:, 3:]
        else:
            n_idx = torch.full((n_v,), float(self.fixed_n), device=DEVICE, dtype=DTYPE)
            ep_flat = th[:, 2:]

        k_exp = 2.0 / (n_idx - 1.0)
        ep_all = ep_flat.view(n_v, self.n_epochs, 7)
        total_ll = torch.zeros(n_v, device=DEVICE, dtype=DTYPE)

        for m in range(self.n_epochs):
            t_ratio = float(self.days_arr[m] / T0_DAYS)
            vp_m = v0 * (t_ratio ** (-k_exp))
            n29_m = (theta0_11 ** 2) * (t_ratio ** (2.0 * (1.0 - k_exp)))

            f_mod, _ = synthesize_batch_gpu(
                self.wave_aa_t[m], self.wave_m_t[m],
                ep_all[:, m, 0], n29_m, ep_all[:, m, 1], vp_m,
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


def run_single_joint_case(datasets, fixed_n, out_dir):
    tag = f"n_fixed_{fixed_n:.1f}" if fixed_n is not None else "n_free"
    case_dir = os.path.join(out_dir, tag)
    os.makedirs(case_dir, exist_ok=True)

    model = JointHydroGPUModel(datasets, fixed_n=fixed_n)
    p0_list = [0.715, 0.245]
    if fixed_n is None:
        p0_list.append(6.0)
    for p in PHASES:
        p0_list.extend(p["p_init"])
    theta_init = np.array(p0_list, dtype=np.float64)

    print(f"\n============================================================")
    print(f" [GPU 실행 시작] {tag} (차원={model.ndim}D, Device={torch.cuda.get_device_name(0)}, Walkers={N_WALKERS}, Steps={N_STEPS})")
    print(f"============================================================")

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
    sampler.run_mcmc(pos, N_STEPS, progress=True)

    elapsed = (time.time() - t0) / 60.0
    samples = sampler.get_chain(discard=BURN_IN, thin=THIN_STEP, flat=True)
    np.save(os.path.join(case_dir, "joint_samples.npy"), samples)

    theta0_11_s = samples[:, 0]
    v0_s = samples[:, 1]
    n_s = samples[:, 2] if fixed_n is None else np.full(len(samples), float(fixed_n))
    k_s = 2.0 / (n_s - 1.0)

    dl_stat_s = (v0_s * C_CGS * T0_SEC) / (theta0_11_s * 1e-11) / MPC_TO_CM
    dl_tot_s = dl_stat_s * (1.0 + SIGMA_SYS_DL * rng.standard_normal(len(dl_stat_s)))
    z_draws = Z_COSMIC_MEAN + Z_COSMIC_ERR * rng.standard_normal(len(dl_tot_s))
    h0_s = ((C_CGS * 1e-5) * z_draws / dl_tot_s) * (1.0 + 0.5 * (1.0 - Q0_DECEL) * z_draws)

    kappa_rho0_s = (n_s - 1.0) / (v0_s * C_CGS * T0_SEC)
    rho0_s = kappa_rho0_s / KAPPA_FIDUCIAL

    med_theta = np.median(samples, axis=0)
    _, _, _, _, vp_med, n29_med, ep_med = unpack_params_np(med_theta, model.days_arr, fixed_n=fixed_n)

    total_chi2 = 0.0
    total_pix = 0
    ep_offset = 3 if fixed_n is None else 2
    epochs_out = []

    for m, d in enumerate(datasets):
        T_p, vmax, tau0, eta_em, ve, a1, a2 = ep_med[m]
        f_mod_t, m_pcyg_t = synthesize_batch_gpu(
            model.wave_aa_t[m], model.wave_m_t[m],
            torch.tensor([T_p], device=DEVICE, dtype=DTYPE),
            torch.tensor([n29_med[m]], device=DEVICE, dtype=DTYPE),
            torch.tensor([vmax], device=DEVICE, dtype=DTYPE),
            torch.tensor([vp_med[m]], device=DEVICE, dtype=DTYPE),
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

        dv = vmax - vp_med[m]
        v_tau = float(vp_med[m] + ve - dv / (np.exp(dv / max(1e-4, ve)) - 1.0))

        t_ratio = d["days"] / T0_DAYS
        vp_s = v0_s * (t_ratio ** (-k_s))
        n29_s = (theta0_11_s ** 2) * (t_ratio ** (2.0 * (1.0 - k_s)))

        epochs_out.append({
            "label": d["label"],
            "days": d["days"],
            "chi2": chi2_m,
            "v_phot_c": stat_1d(vp_s),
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
        "elapsed_min": round(elapsed, 2),
        "ndim": int(model.ndim),
        "total_pixels": int(total_pix),
        "total_chi2": float(total_chi2),
        "global_reduced_chi2": float(red_chi2),
        "BIC": float(bic),
        "n_index": stat_1d(n_s),
        "k_index": stat_1d(k_s),
        "v0_c": stat_1d(v0_s),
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
    out_dir = os.path.join(os.getcwd(), "output_results", "Joint_4Epoch_GPU")
    os.makedirs(out_dir, exist_ok=True)

    print(f"=== [0] GPU 확인: {torch.cuda.get_device_name(0)} | X-Shooter 4개 에포크 로드 ===")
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

    sum_free, h0_free = run_single_joint_case(datasets, fixed_n=None, out_dir=out_dir)
    sum_fixed, h0_fixed = run_single_joint_case(datasets, fixed_n=5.0, out_dir=out_dir)

    comp = {"n_free": sum_free, "n_fixed_5.0": sum_fixed}
    with open(os.path.join(out_dir, "comparison_summary.json"), "w", encoding="utf-8") as f:
        json.dump(comp, f, indent=2, ensure_ascii=False)

    print("\n========================================================================")
    print(" [최종 결과 비교표: 4-Epoch Joint Hydrodynamic EPM (GPU)]")
    print("========================================================================")
    for s in (sum_free, sum_fixed):
        print(
            f"[{s['tag']}] ({s['elapsed_min']}분) Red.Chi2={s['global_reduced_chi2']:.3f} | BIC={s['BIC']:.1f} | "
            f"n={s['n_index']['median']:.2f}(+{s['n_index']['err_plus']:.2f}/-{s['n_index']['err_minus']:.2f}) | "
            f"rho0={s['rho0_g_cm3_kappa0.5']['median']:.2e} g/cm^3 | "
            f"D_L={s['D_L_tot_Mpc']['median']:.2f} Mpc | "
            f"H_0={s['H0_km_s_Mpc']['median']:.2f}(+{s['H0_km_s_Mpc']['err_plus']:.2f}/-{s['H0_km_s_Mpc']['err_minus']:.2f})"
        )
        for ep in s["epochs"]:
            vp = ep["v_phot_c"]
            print(
                f"   -> {ep['label']}: v_phot={vp['median']:.3f}c (+{vp['err_plus']:.3f}/-{vp['err_minus']:.3f}), "
                f"<v>_tau={ep['v_tau_mean_c']:.3f}c, v_trough={ep['v_trough_c']:.3f}c"
            )

    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=300)
    axes = axes.flatten()
    days_arr = np.array([d["days"] for d in datasets])
    _, _, _, _, vp_f, n29_f, ep_f = unpack_params_np(np.array(sum_free["med_theta"]), days_arr, fixed_n=None)
    _, _, _, _, vp_x, n29_x, ep_x = unpack_params_np(np.array(sum_fixed["med_theta"]), days_arr, fixed_n=5.0)

    w_grid = np.linspace(3600.0, 21500.0, 1200)
    w_grid_aa_t = torch.tensor(w_grid, device=DEVICE, dtype=DTYPE)
    w_grid_m_t = torch.tensor(w_grid * 1e-10, device=DEVICE, dtype=DTYPE)

    for m, d in enumerate(datasets):
        ax = axes[m]
        f_mod_free_t, _ = synthesize_batch_gpu(
            w_grid_aa_t, w_grid_m_t,
            *[torch.tensor([val], device=DEVICE, dtype=DTYPE) for val in
              (ep_f[m, 0], n29_f[m], ep_f[m, 1], vp_f[m], ep_f[m, 2], ep_f[m, 3], ep_f[m, 4], ep_f[m, 5], ep_f[m, 6])]
        )
        f_mod_fix_t, _ = synthesize_batch_gpu(
            w_grid_aa_t, w_grid_m_t,
            *[torch.tensor([val], device=DEVICE, dtype=DTYPE) for val in
              (ep_x[m, 0], n29_x[m], ep_x[m, 1], vp_x[m], ep_x[m, 2], ep_x[m, 3], ep_x[m, 4], ep_x[m, 5], ep_x[m, 6])]
        )

        ax.plot(d["wave_raw"], d["flux_raw"], color="silver", lw=0.6, label="VLT/X-Shooter")
        ax.plot(w_grid, f_mod_free_t[0].cpu().numpy(), color="#B71C1C", lw=2.0, label=rf"Joint $n$-free ($v_{{\mathrm{{phot}}}}={vp_f[m]:.3f}c$)")
        ax.plot(w_grid, f_mod_fix_t[0].cpu().numpy(), color="#1565C0", ls="--", lw=1.6, label=rf"Joint $n=5$ ($v_{{\mathrm{{phot}}}}={vp_x[m]:.3f}c$)")
        ax.set_title(d["label"], fontweight="bold")
        ax.set_xlim(3600, 21500)
        ax.set_xlabel(r"Rest Wavelength [$\mathrm{\AA}$]")
        ax.set_ylabel(r"$F_\lambda\ [\mathrm{erg\,s^{-1}\,cm^{-2}\,\AA^{-1}}]$")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8.5, loc="upper right")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "Joint_4Epoch_Spectra_Fit.png"), dpi=300)
    plt.close(fig)

    fig2, ax2 = plt.subplots(figsize=(8.5, 5.2), dpi=300)
    ax2.hist(h0_free, bins=55, density=True, color="#B71C1C", alpha=0.35, edgecolor="#B71C1C", label="Joint 4-Epoch ($n$ free)")
    ax2.hist(h0_fixed, bins=55, density=True, color="#1565C0", alpha=0.30, edgecolor="#1565C0", label="Joint 4-Epoch ($n = 5.0$)")
    ax2.axvspan(67.4 - 0.5, 67.4 + 0.5, color="#5E35B1", alpha=0.22, label=r"Planck 2018 ($67.4 \pm 0.5$)")
    ax2.axvspan(73.04 - 1.04, 73.04 + 1.04, color="#FFB300", alpha=0.25, label=r"SH0ES 2022 ($73.04 \pm 1.04$)")
    ax2.set_xlim(55, 85)
    ax2.set_xlabel(r"$H_0\ [\mathrm{km\ s^{-1}\ Mpc^{-1}}]$")
    ax2.set_ylabel("Posterior Density")
    ax2.grid(True, ls=":", alpha=0.4)
    ax2.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "Joint_H0_Comparison.png"), dpi=300)
    plt.close(fig2)

    print(f"\n--> 전체 완료! 결과 폴더: {out_dir}")


if __name__ == "__main__":
    main()
