#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_joint_all.py
AT2017gfo 4-에포크 동시 결합(Joint) 유체역학적 EPM + 상대론적 LTE Sr II 독립 실행 파이프라인
- 외부 src 모듈 의존성 없음 (단독 실행 가능)
- Model 1: n 자유 피팅 (31D) / Model 2: n = 5.0 고정 피팅 (30D) 자동 연속 수행 및 비교표 출력
"""

import os
import ssl
import json
import time
import shutil
import warnings
import urllib.request
import multiprocessing as mp

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import constants
from scipy.interpolate import interp1d
from scipy.optimize import minimize
import emcee

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        def wrapper(func):
            return func
        return wrapper

warnings.filterwarnings("ignore")

# =====================================================================
# 1. 물리 상수 및 실행 설정
# =====================================================================
H_SI = constants.h
C_SI = constants.c
K_SI = constants.k
C_CGS = 29979245800.0
MPC_TO_CM = 3.085677581491367e24

T0_DAYS = 1.427
T0_SEC = T0_DAYS * 86400.0

# Sr II LTE 삼중항 (Eq. 16) 및 NIR 블렌드 (Eq. 17)
SR_LINES_AA = (10036.65, 10327.311, 10914.887)
SR_GF_WEIGHTS = (1.0 / 13.8, 8.1 / 13.8, 4.7 / 13.8)
SR_EMIT_WEIGHTS = (0.12, 1.00, 0.15)
NIR_C1, NIR_S1 = 15500.0, 580.0
NIR_C2, NIR_S2 = 20200.0, 800.0

# 우주론 및 계통오차 상수 (Eqs. 23-24)
SIGMA_SYS_DL = 0.0280
Z_COSMIC_MEAN = 0.00986
Z_COSMIC_ERR = 0.00049
Q0_DECEL = -0.53
KAPPA_FIDUCIAL = 0.5  # [cm^2 g^-1]

# MCMC 하이퍼파라미터
SUBSAMPLE_STEP = 6
N_WALKERS = 96
N_STEPS = 10000
BURN_IN = 4000
THIN_STEP = 5
N_CORES = max(1, min(48, (os.cpu_count() or 4) - 2))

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


# =====================================================================
# 2. 데이터 로더 (내장)
# =====================================================================
def load_clean_spectrum(url, local_path):
    os.makedirs(os.path.dirname(os.path.abspath(local_path)), exist_ok=True)
    fname = os.path.basename(local_path)

    if not os.path.exists(local_path):
        search_dirs = [
            os.getcwd(),
            os.path.join(os.getcwd(), "data"),
            os.path.join(os.getcwd(), "output"),
            os.path.join(os.getcwd(), "output_results"),
        ]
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

    # 텔루릭 흡수대 및 X-shooter VIS/NIR 접합부 마스킹
    mask = (
        (wave >= 3600.0) & (wave <= 21500.0)
        & ~((wave > 13100.0) & (wave < 14450.0))
        & ~((wave > 17500.0) & (wave < 19250.0))
        & ~((wave > 5330.0) & (wave < 5740.0))
    )
    return wave[mask], flux[mask], err[mask], wave, flux


# =====================================================================
# 3. 상대론적 복사전달 물리 엔진 (Numba 가속, Eqs. 1-17)
# =====================================================================
@njit(fastmath=True)
def planck_si_scalar(lam_m, temp):
    if temp <= 0.0 or lam_m <= 0.0:
        return 0.0
    x = (H_SI * C_SI) / (lam_m * K_SI * temp)
    if x > 700.0:
        return 0.0
    return (2.0 * H_SI * C_SI * C_SI) / ((lam_m ** 5) * (np.exp(x) - 1.0))


@njit(fastmath=True)
def calc_f_surf_scalar(lam_m, T_prime, beta_phot, n_mu=24):
    """Eq. (5): 상대론적 구형 광구 표면 플럭스 [W m^-3]"""
    if beta_phot <= 0.0:
        return np.pi * planck_si_scalar(lam_m, T_prime)
    if beta_phot >= 0.999:
        return 0.0
    gamma = 1.0 / np.sqrt(1.0 - beta_phot * beta_phot)
    dmu = 1.0 / n_mu
    acc = 0.0
    for i in range(n_mu):
        mu_p = (i + 0.5) * dmu
        delta = gamma * (1.0 + beta_phot * mu_p)
        b_val = planck_si_scalar(lam_m, delta * T_prime)
        acc += ((mu_p + beta_phot) / (delta ** 3)) * b_val * dmu
    return 2.0 * np.pi * gamma * acc


@njit(fastmath=True)
def calc_f_surf_array(wave_AA, T_prime, beta_phot, n_mu=24):
    n = len(wave_AA)
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        out[i] = calc_f_surf_scalar(wave_AA[i] * 1e-10, T_prime, beta_phot, n_mu)
    return out


@njit(fastmath=True)
def calc_single_line_grid(lam_grid_AA, lam0_AA, T_prime, beta_phot, beta_max, tau0_k, beta_e, n_p=56):
    """Eqs. (8)-(15): 3D 원통 좌표계 상대론적 소볼레프 + LTT + D(lambda) 단일선 프로파일"""
    n_lam = len(lam_grid_AA)
    prof = np.ones(n_lam, dtype=np.float64)
    if tau0_k <= 1e-6 or beta_max <= beta_phot + 1e-5:
        return prof

    lam0_m = lam0_AA * 1e-10
    b_lam0 = planck_si_scalar(lam0_m, T_prime)
    norm_disk = 0.5 * beta_phot * beta_phot

    # 분할 구적법: [0, beta_phot] (광구 원반) + [beta_phot, beta_max] (림 외곽)
    n_in = max(16, int(n_p * 0.55))
    n_out = max(16, n_p - n_in)
    dp_in = beta_phot / n_in
    dp_out = (beta_max - beta_phot) / n_out

    for i in range(n_lam):
        lam_AA = lam_grid_AA[i]
        lam_m = lam_AA * 1e-10
        A = (lam_AA / lam0_AA) ** 2

        f_surf_lam = calc_f_surf_scalar(lam_m, T_prime, beta_phot, n_mu=20)
        if f_surf_lam > 0.0:
            D_beam = (A ** (-2.5)) * b_lam0 / (f_surf_lam / np.pi)
        else:
            D_beam = 1.0

        sum_int = 0.0

        # 1) 내부 원반 구간 (0 <= beta_p <= beta_phot, I_0 = 1)
        for j in range(n_in):
            bp = (j + 0.5) * dp_in
            disc = 1.0 - (1.0 + A) * (1.0 - A * (1.0 - bp * bp))
            I_ray = 1.0
            if disc >= 0.0:
                bz = (1.0 - np.sqrt(disc)) / (1.0 + A)
                br = np.sqrt(bp * bp + bz * bz)
                if beta_phot <= br <= beta_max and br < 0.999:
                    bz_front = np.sqrt(max(0.0, beta_phot * beta_phot - bp * bp))
                    if bz >= bz_front:
                        mu = bz / br
                        gamma_r = 1.0 / np.sqrt(1.0 - br * br)
                        tau_rad = tau0_k * np.exp(-(br - beta_phot) / max(1e-4, beta_e))
                        num = (1.0 - mu * br) ** 2
                        den = gamma_r * (1.0 - mu * br - br * br * (1.0 - mu * mu))
                        tau_sob = 1e6 if den <= 1e-8 else tau_rad * (num / den)

                        mu_ph = np.sqrt(max(0.0, 1.0 - (beta_phot / br) ** 2))
                        b_rel = (br - beta_phot) / (1.0 - br * beta_phot)
                        mu_ph_p = (mu_ph - b_rel) / (1.0 - b_rel * mu_ph)
                        W_rel = max(0.0, min(1.0, 0.5 * (1.0 - mu_ph_p)))

                        d_delay = max(0.0, bz - bz_front)
                        T_ltt = (1.0 + d_delay) ** (-0.5)
                        S_line = W_rel * T_ltt * D_beam

                        ex = np.exp(-min(50.0, tau_sob))
                        I_ray = ex + S_line * (1.0 - ex)
            sum_int += I_ray * bp * dp_in

        # 2) 외곽 림 구간 (beta_phot < beta_p <= beta_max, I_0 = 0)
        for j in range(n_out):
            bp = beta_phot + (j + 0.5) * dp_out
            disc = 1.0 - (1.0 + A) * (1.0 - A * (1.0 - bp * bp))
            I_ray = 0.0
            if disc >= 0.0:
                bz = (1.0 - np.sqrt(disc)) / (1.0 + A)
                br = np.sqrt(bp * bp + bz * bz)
                if beta_phot <= br <= beta_max and br < 0.999:
                    mu = bz / br
                    gamma_r = 1.0 / np.sqrt(1.0 - br * br)
                    tau_rad = tau0_k * np.exp(-(br - beta_phot) / max(1e-4, beta_e))
                    num = (1.0 - mu * br) ** 2
                    den = gamma_r * (1.0 - mu * br - br * br * (1.0 - mu * mu))
                    tau_sob = 1e6 if den <= 1e-8 else tau_rad * (num / den)

                    mu_ph = np.sqrt(max(0.0, 1.0 - (beta_phot / br) ** 2))
                    b_rel = (br - beta_phot) / (1.0 - br * beta_phot)
                    mu_ph_p = (mu_ph - b_rel) / (1.0 - b_rel * mu_ph)
                    W_rel = max(0.0, min(1.0, 0.5 * (1.0 - mu_ph_p)))

                    d_delay = -bz if bz < 0.0 else 0.0
                    T_ltt = (1.0 + d_delay) ** (-0.5)
                    S_line = W_rel * T_ltt * D_beam

                    ex = np.exp(-min(50.0, tau_sob))
                    I_ray = S_line * (1.0 - ex)
            sum_int += I_ray * bp * dp_out

        prof[i] = sum_int / norm_disk if norm_disk > 0.0 else 1.0

    return prof


def synthesize_spectrum(wave_AA, T_prime, N_29, vmax, vphot, tau0, eta_em, ve, amp1, amp2):
    """Eqs. (6)-(7), (16)-(17): 전체 합성 플럭스 및 P Cygni 연산자 반환"""
    f_surf = calc_f_surf_array(wave_AA, T_prime, vphot, n_mu=24)
    f_cont = (N_29 * 1e-29) * f_surf

    beta_max = min(vmax, 0.95)
    abs_prod = np.ones_like(wave_AA, dtype=np.float64)
    emit_sum = np.zeros_like(wave_AA, dtype=np.float64)

    for k in range(3):
        lam0 = SR_LINES_AA[k]
        tau_k = SR_GF_WEIGHTS[k] * tau0
        w_emit = SR_EMIT_WEIGHTS[k]

        lam_min = lam0 * np.sqrt((1.0 - beta_max) / (1.0 + beta_max)) * 0.94
        lam_max = lam0 * np.sqrt((1.0 + beta_max) / (1.0 - beta_max)) * 1.06
        lam_grid = np.linspace(lam_min, lam_max, 72)

        f_grid = calc_single_line_grid(lam_grid, lam0, T_prime, vphot, beta_max, tau_k, ve, n_p=56)
        f_interp = np.interp(wave_AA, lam_grid, f_grid, left=1.0, right=1.0)

        abs_prod *= np.minimum(f_interp, 1.0)
        emit_sum += w_emit * np.maximum(f_interp - 1.0, 0.0)

    m_pcyg = abs_prod + eta_em * emit_sum

    f_c1 = (N_29 * 1e-29) * calc_f_surf_scalar(NIR_C1 * 1e-10, T_prime, vphot, n_mu=24)
    f_c2 = (N_29 * 1e-29) * calc_f_surf_scalar(NIR_C2 * 1e-10, T_prime, vphot, n_mu=24)
    nir_add = (
        amp1 * f_c1 * np.exp(-0.5 * ((wave_AA - NIR_C1) / NIR_S1) ** 2)
        + amp2 * f_c2 * np.exp(-0.5 * ((wave_AA - NIR_C2) / NIR_S2) ** 2)
    )

    f_mod = f_cont * m_pcyg + nir_add
    return f_mod, f_cont, m_pcyg


# =====================================================================
# 4. 조인트 MCMC 우도 및 사전분포 (직교 기저 theta0_11, v0, n)
# =====================================================================
def unpack_params(theta_vec, days_arr, fixed_n=None):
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


class JointHydroModel:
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

    def log_prior(self, theta_vec):
        if np.any(theta_vec < self.low) or np.any(theta_vec > self.high):
            return -np.inf

        theta0_11, v0, _, _, vphot_arr, n29_arr, ep_params = unpack_params(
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

    def log_prob(self, theta_vec):
        lp = self.log_prior(theta_vec)
        if not np.isfinite(lp):
            return -np.inf

        _, _, _, _, vphot_arr, n29_arr, ep_params = unpack_params(
            theta_vec, self.days_arr, self.fixed_n
        )
        total_ll = 0.0
        for m, d in enumerate(self.datasets):
            T_p, vmax, tau0, eta_em, ve, a1, a2 = ep_params[m]
            f_mod, _, _ = synthesize_spectrum(
                d["wave"], T_p, n29_arr[m], vmax, vphot_arr[m], tau0, eta_em, ve, a1, a2
            )
            if not np.all(np.isfinite(f_mod)):
                return -np.inf
            chi2 = np.sum(((d["flux"] - f_mod) / d["err"]) ** 2)
            total_ll += -0.5 * chi2

        return lp + float(total_ll)

    def neg_log_post(self, theta_vec):
        val = self.log_prob(theta_vec)
        return 1e30 if not np.isfinite(val) else -val


# =====================================================================
# 5. 단일 모델 실행 및 사후분포 통계 요약
# =====================================================================
def stat_1d(arr):
    q16, q50, q84 = np.percentile(arr, [16, 50, 84])
    return {"median": float(q50), "err_plus": float(q84 - q50), "err_minus": float(q50 - q16)}


def run_single_joint_case(datasets, fixed_n, out_dir):
    tag = f"n_fixed_{fixed_n:.1f}" if fixed_n is not None else "n_free"
    case_dir = os.path.join(out_dir, tag)
    os.makedirs(case_dir, exist_ok=True)

    model = JointHydroModel(datasets, fixed_n=fixed_n)
    p0_list = [0.715, 0.245]
    if fixed_n is None:
        p0_list.append(6.0)
    for p in PHASES:
        p0_list.extend(p["p_init"])
    theta_init = np.array(p0_list, dtype=np.float64)

    print(f"\n============================================================")
    print(f" [실행 시작] {tag} (차원={model.ndim}D, Cores={N_CORES}, Walkers={N_WALKERS}, Steps={N_STEPS})")
    print(f"============================================================")

    opt = minimize(model.neg_log_post, theta_init, method="Powell", options={"maxiter": 2500, "ftol": 1e-4})
    best_init = opt.x if np.isfinite(model.log_prior(opt.x)) else theta_init

    rng = np.random.default_rng(2026)
    spans = model.high - model.low
    pos = []
    for _ in range(N_WALKERS):
        for _try in range(5000):
            cand = best_init + 0.015 * spans * rng.standard_normal(model.ndim)
            if np.isfinite(model.log_prior(cand)):
                pos.append(cand)
                break
        else:
            pos.append(best_init.copy())
    pos = np.asarray(pos, dtype=np.float64)

    t0 = time.time()
    moves = [(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)]
    with mp.Pool(processes=N_CORES) as pool:
        sampler = emcee.EnsembleSampler(N_WALKERS, model.ndim, model.log_prob, pool=pool, moves=moves)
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
    _, _, _, _, vp_med, n29_med, ep_med = unpack_params(med_theta, model.days_arr, fixed_n=fixed_n)

    total_chi2 = 0.0
    total_pix = 0
    ep_offset = 3 if fixed_n is None else 2
    epochs_out = []

    for m, d in enumerate(datasets):
        T_p, vmax, tau0, eta_em, ve, a1, a2 = ep_med[m]
        f_mod, _, m_pcyg = synthesize_spectrum(
            d["wave"], T_p, n29_med[m], vmax, vp_med[m], tau0, eta_em, ve, a1, a2
        )
        chi2_m = float(np.sum(((d["flux"] - f_mod) / d["err"]) ** 2))
        total_chi2 += chi2_m
        total_pix += len(d["wave"])

        # 보조 운동학 지표: v_trough 및 Eq. (18) <v>_tau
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


# =====================================================================
# 6. 메인 통합 실행부 (n_free & n_fixed 동시 비교 및 도판 출력)
# =====================================================================
def main():
    out_dir = os.path.join(os.getcwd(), "output_results", "Joint_4Epoch_Standalone")
    os.makedirs(out_dir, exist_ok=True)

    print("=== [0] VLT/X-Shooter 4개 에포크 분광 데이터 준비 ===")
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

    # 1) n 자유 모델 (31D) & 2) n = 5.0 고정 모델 (30D) 연속 실행
    sum_free, h0_free = run_single_joint_case(datasets, fixed_n=None, out_dir=out_dir)
    sum_fixed, h0_fixed = run_single_joint_case(datasets, fixed_n=5.0, out_dir=out_dir)

    comp = {"n_free": sum_free, "n_fixed_5.0": sum_fixed}
    with open(os.path.join(out_dir, "comparison_summary.json"), "w", encoding="utf-8") as f:
        json.dump(comp, f, indent=2, ensure_ascii=False)

    # 최종 랩미팅 보고용 요약 출력
    print("\n========================================================================")
    print(" [최종 결과 비교표: 4-Epoch Joint Hydrodynamic EPM]")
    print("========================================================================")
    for s in (sum_free, sum_fixed):
        print(
            f"[{s['tag']}] Red.Chi2={s['global_reduced_chi2']:.3f} | BIC={s['BIC']:.1f} | "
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

    # 도판 1: 4-에포크 스펙트럼 피팅 비교 플롯
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=300)
    axes = axes.flatten()
    days_arr = np.array([d["days"] for d in datasets])
    _, _, _, _, vp_f, n29_f, ep_f = unpack_params(np.array(sum_free["med_theta"]), days_arr, fixed_n=None)
    _, _, _, _, vp_x, n29_x, ep_x = unpack_params(np.array(sum_fixed["med_theta"]), days_arr, fixed_n=5.0)

    for m, d in enumerate(datasets):
        ax = axes[m]
        w_grid = np.linspace(3600.0, 21500.0, 1200)
        f_mod_free, _, _ = synthesize_spectrum(w_grid, ep_f[m, 0], n29_f[m], ep_f[m, 1], vp_f[m], *ep_f[m, 2:])
        f_mod_fix, _, _ = synthesize_spectrum(w_grid, ep_x[m, 0], n29_x[m], ep_x[m, 1], vp_x[m], *ep_x[m, 2:])

        ax.plot(d["wave_raw"], d["flux_raw"], color="silver", lw=0.6, label="VLT/X-Shooter")
        ax.plot(w_grid, f_mod_free, color="#B71C1C", lw=2.0, label=rf"Joint $n$-free ($v_{{\mathrm{{phot}}}}={vp_f[m]:.3f}c$)")
        ax.plot(w_grid, f_mod_fix, color="#1565C0", ls="--", lw=1.6, label=rf"Joint $n=5$ ($v_{{\mathrm{{phot}}}}={vp_x[m]:.3f}c$)")
        ax.set_title(d["label"], fontweight="bold")
        ax.set_xlim(3600, 21500)
        ax.set_xlabel(r"Rest Wavelength [$\mathrm{\AA}$]")
        ax.set_ylabel(r"$F_\lambda\ [\mathrm{erg\,s^{-1}\,cm^{-2}\,\AA^{-1}}]$")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8.5, loc="upper right")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "Joint_4Epoch_Spectra_Fit.png"), dpi=300)
    plt.close(fig)

    # 도판 2: H_0 사후분포 비교 플롯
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
    mp.freeze_support()
    main()
