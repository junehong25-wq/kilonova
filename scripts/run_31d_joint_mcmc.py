#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
scripts/run_31d_joint_mcmc.py
AT2017gfo 초기 4개 광구기 에포크(+1.43d ~ +4.40d) 31차원 조인트 GPU MCMC 파이프라인
- 31D 구성: 공유 파라미터 3개 (theta_0, v_0, n) + 에포크별 7개 파라미터 x 4 에포크 = 31차원
- 산출물:
  (i)   공유 파라미터 (theta_0, v_0, n) 코너 플롯 (+ 파생 D_L, H_0, rho_0 확장 코너 플롯)
  (ii)  기준 밀도 rho_0 환산값 (광구 연속광 조건 기반 rho_0 및 Sr II Sobolev 밀도 동시 산출)
  (iii) 단독 피팅 vs. 31D 조인트 피팅의 v_phot(t) 진화 및 H_0 사후분포 비교 플롯
"""

import os
import sys
import ssl
import json
import time
import shutil
import inspect
import warnings
import argparse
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

import config.settings as cfg
from src.models import planck_with_mod_batch_gpu

try:
    from src.continuum import DEVICE, COMPUTE_DTYPE, ACCUM_DTYPE
except ImportError:
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    COMPUTE_DTYPE = torch.float64
    ACCUM_DTYPE = torch.float64

PHASES_CONFIG = cfg.PHASES_CONFIG
C_CGS = getattr(cfg, "C_CGS", 2.99792458e10)
MPC_TO_CM = getattr(cfg, "MPC_TO_CM", 3.085677581e24)
TELLURIC_BANDS_AA = getattr(
    cfg, "TELLURIC_BANDS_AA",
    [(6860.0, 6960.0), (7580.0, 7700.0), (13400.0, 14500.0), (18000.0, 19600.0)]
)
ARTIFACT_BANDS_AA = getattr(
    cfg, "ARTIFACT_BANDS_AA",
    [(5500.0, 5650.0), (10000.0, 10200.0)]
)
LAM_SR_10327_AA = getattr(cfg, "LAM_SR_10327_AA", 10327.31)
Z_COSMIC_MEAN = getattr(cfg, "Z_COSMIC_MEAN", 0.009783)
Z_COSMIC_ERR = getattr(cfg, "Z_COSMIC_ERR", 0.00073)
Q0_DECEL = getattr(cfg, "Q0_DECEL", -0.53)

warnings.filterwarnings("ignore")

OUT_DIR = os.path.join(PROJECT_ROOT, "output_results", "Joint_31D_Hydro_EPM")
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
    "legend.framealpha": 0.92,
})


# ---------------------------------------------------------------------------
# 1. 스펙트럼 데이터 로드 및 호환성 래퍼
# ---------------------------------------------------------------------------
def load_photospheric_epochs(n_epochs=4):
    epochs = []
    search_dirs = [
        "output_results/Paper1_Final_Pipeline/data_cache",
        "output_results/Recession_Model_Comparison/data_cache",
        "output_results/Day2_Degeneracy_Diagnostic/data_cache",
        "output_results/Ablation_Relativistic_PureLTE",
        "output_results/Joint_NonCircular_PureLTE_EPM",
        "output_results/GPU_10Epoch_Relativistic_PureLTE_SrII",
        "output",
    ]
    for p_cfg in PHASES_CONFIG[:n_epochs]:
        fn = p_cfg["filename"]
        local_path = os.path.join(CACHE_DIR, fn)
        if not os.path.exists(local_path):
            for sdir in search_dirs:
                cand = os.path.join(PROJECT_ROOT, sdir, fn)
                if os.path.exists(cand):
                    shutil.copy2(cand, local_path)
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
        ok = ~np.isnan(w) & ~np.isnan(f) & ~np.isnan(e) & (f > 0)
        w, f, e = w[ok], f[ok], e[ok]
        if w.max() < 3000.0:
            w = w * 10.0

        fit_mask = (w >= 3800.0) & (w <= 21500.0)
        for lo, hi in TELLURIC_BANDS_AA + ARTIFACT_BANDS_AA:
            fit_mask &= ~((w > lo) & (w < hi))

        w_fit, f_fit, e_fit = w[fit_mask], f[fit_mask], e[fit_mask]
        eff_err = np.maximum(e_fit, 0.05 * np.abs(f_fit))
        step = max(1, len(w_fit) // 1500)
        w_s, f_s, e_s = w_fit[::step], f_fit[::step], eff_err[::step]

        epochs.append({
            "cfg": p_cfg,
            "label": p_cfg["label"],
            "days": float(p_cfg["days"]),
            "wave": w_s,
            "flux": f_s,
            "err": e_s,
            "wave_t": torch.tensor(w_s, device=DEVICE, dtype=COMPUTE_DTYPE),
            "flux_t": torch.tensor(f_s, device=DEVICE, dtype=COMPUTE_DTYPE),
            "err_t": torch.tensor(e_s, device=DEVICE, dtype=COMPUTE_DTYPE),
            "n_pix": len(w_s),
        })
    return epochs


_MODEL_SIG = inspect.signature(planck_with_mod_batch_gpu).parameters
print(f"[모델 시그니처 확인] planck_with_mod_batch_gpu{inspect.signature(planck_with_mod_batch_gpu)}", flush=True)


def eval_batch_gpu(wave_t, th9, days):
    kw = {}
    if "days" in _MODEL_SIG:
        kw["days"] = days
    elif "t_days" in _MODEL_SIG:
        kw["t_days"] = days
    if "profile_mode" in _MODEL_SIG:
        kw["profile_mode"] = "powerlaw"
    if "rel_mode" in _MODEL_SIG:
        kw["rel_mode"] = "FullRel"
    if "use_nlte" in _MODEL_SIG:
        kw["use_nlte"] = False
    return planck_with_mod_batch_gpu(wave_t, th9, **kw)


# ---------------------------------------------------------------------------
# 2. 통계, 수렴 진단, 우주론 및 기준 밀도 rho_0 환산 유틸리티
# ---------------------------------------------------------------------------
def summarize_array(arr):
    a = np.asarray(arr, dtype=np.float64)
    a = a[np.isfinite(a)]
    p16, p50, p84 = np.percentile(a, [16.0, 50.0, 84.0])
    return {
        "median": float(p50),
        "p16": float(p16),
        "p84": float(p84),
        "err_minus": float(p50 - p16),
        "err_plus": float(p84 - p50),
        "sigma": float(0.5 * (p84 - p16)),
    }


def compute_split_rhat(chain_3d):
    n_s, _, n_d = chain_3d.shape
    half = n_s // 2
    if half < 10:
        return np.full(n_d, np.nan)
    chains = np.concatenate([chain_3d[:half], chain_3d[half:2 * half]], axis=1)
    n_c = chains.shape[0]
    means = np.mean(chains, axis=0)
    var_within = np.mean(np.var(chains, axis=0, ddof=1), axis=0)
    var_between = n_c * np.var(means, axis=0, ddof=1)
    var_hat = ((n_c - 1.0) / n_c) * var_within + (1.0 / n_c) * var_between
    return np.sqrt(np.maximum(var_hat / np.maximum(var_within, 1e-18), 1.0))


def h0_from_dl_samples(dl_samples, seed=2026):
    rng = np.random.default_rng(seed)
    dl = np.asarray(dl_samples, dtype=np.float64)
    z_samp = rng.normal(Z_COSMIC_MEAN, Z_COSMIC_ERR, size=len(dl))
    c_kms = C_CGS * 1e-5
    return (c_kms * z_samp / dl) * (1.0 + 0.5 * (1.0 - Q0_DECEL) * z_samp)


def convert_to_rho0(v0_samples, n_samples, t0_days, tau0_ep1=None, T_ep1=None):
    t0_sec = t0_days * 86400.0
    v0_cms = v0_samples * C_CGS

    kappa_rho0 = (2.0 / 3.0) * (n_samples - 1.0) / (v0_cms * t0_sec)
    rho0_kappa05 = kappa_rho0 / 0.5
    rho0_kappa10 = kappa_rho0 / 1.0

    m_sun_g = 1.98847e33
    r0_cm = v0_cms * t0_sec
    n_safe = np.maximum(n_samples, 3.05)
    mej_kappa05_msun = (4.0 * np.pi * (r0_cm ** 3) * rho0_kappa05 / (n_safe - 3.0)) / m_sun_g

    out = {
        "kappa_rho0_cgs": kappa_rho0,
        "rho0_kappa05_gcm3": rho0_kappa05,
        "rho0_kappa10_gcm3": rho0_kappa10,
        "Mej_outer_kappa05_Msun": mej_kappa05_msun,
    }

    if tau0_ep1 is not None:
        sigma_sob_const = 0.0265401
        f_osc = 0.089
        lam_cm = LAM_SR_10327_AA * 1e-8
        n_sr_lower = tau0_ep1 / (sigma_sob_const * f_osc * lam_cm * t0_sec)
        m_sr_g = 87.62 * 1.660539e-24
        out["n_SrII_lower_cm3"] = n_sr_lower
        out["rho_SrII_lower_gcm3"] = n_sr_lower * m_sr_g

    return out


# ---------------------------------------------------------------------------
# 3. 단독 피팅 결과 로드 (또는 미존재 시 자동 실행)
# ---------------------------------------------------------------------------
def load_or_run_single_epoch_baseline(epochs_data, force_run=False):
    cand_jsons = [
        os.path.join(PROJECT_ROOT, "output_results", "Paper1_Final_Pipeline", "stage1_10epochs_summary.json"),
        os.path.join(PROJECT_ROOT, "output_results", "GPU_10Epoch_Relativistic_PureLTE_SrII", "fit_summary_10epochs.json"),
    ]
    if not force_run:
        for jp in cand_jsons:
            if os.path.exists(jp):
                with open(jp, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                eps = raw.get("epochs", [])[:4]
                if len(eps) == 4:
                    parsed = []
                    for i, e in enumerate(eps):
                        days = float(e["days"])
                        if "parameters" in e:
                            vp = e["parameters"]["vphot"]
                            n29 = e["parameters"]["N_29"]
                        else:
                            vp = e["vphot"]
                            n29 = e["N_29"]

                        if "DL_phot" in e:
                            dl_st = e["DL_phot"]
                        else:
                            dl_med = float(e.get("dl_med", 42.0))
                            dl_sig = 0.5 * (float(e.get("dl_err_minus", 1.5)) + float(e.get("dl_err_plus", 1.5)))
                            dl_st = {"median": dl_med, "err_minus": dl_sig, "err_plus": dl_sig, "sigma": dl_sig}

                        rng = np.random.default_rng(100 + i)
                        dl_s = rng.normal(dl_st["median"], max(dl_st.get("sigma", 1.0), 0.2), size=20000)
                        h0_s = h0_from_dl_samples(dl_s, seed=200 + i)
                        parsed.append({
                            "label": e.get("label", epochs_data[i]["label"]),
                            "days": days,
                            "vphot": vp,
                            "N_29": n29,
                            "DL_phot": dl_st,
                            "H0": summarize_array(h0_s),
                            "h0_samples": h0_s,
                            "dl_samples": dl_s,
                        })
                    print(f"[기준 데이터 로드] 기존 단독 피팅 요약 사용: {jp}", flush=True)
                    return parsed

    print("[기준 데이터 생성] 기존 단독 요약 파일이 없어 4개 에포크 단독 9D MCMC를 실행합니다...", flush=True)
    parsed = []
    for i, ep in enumerate(epochs_data):
        b = ep["cfg"]["bounds"]
        low_b = np.array([x[0] for x in b], dtype=np.float64)
        high_b = np.array([x[1] for x in b], dtype=np.float64)
        span = high_b - low_b
        center = np.clip(np.array(ep["cfg"]["init_guess"], dtype=np.float64), low_b + 0.02 * span, high_b - 0.02 * span)

        def lp_single(th):
            in_b = np.all((th >= low_b[None, :]) & (th <= high_b[None, :]), axis=1)
            phys = (th[:, 2] > th[:, 3] + 0.025) & (th[:, 2] <= 0.65)
            valid = in_b & phys
            if not np.any(valid):
                return np.full(th.shape[0], -np.inf)
            safe = np.where(valid[:, None], th, center[None, :])
            mod_t, _, _ = eval_batch_gpu(ep["wave_t"], safe, ep["days"])
            c2 = torch.sum(((ep["flux_t"][None, :] - mod_t) / ep["err_t"][None, :]).to(ACCUM_DTYPE) ** 2, dim=1).cpu().numpy()
            return np.where(valid, -0.5 * c2, -np.inf)

        rng = np.random.default_rng(2026 + i)
        pos = np.clip(center[None, :] + 0.01 * span[None, :] * rng.standard_normal((64, 9)), low_b + 1e-4 * span, high_b - 1e-4 * span)
        sampler = emcee.EnsembleSampler(64, 9, lp_single, vectorize=True)
        sampler.run_mcmc(pos, 6000, progress=False)
        print(f"  -> 단독 에포크 {i+1}/4 (+{ep['days']:.2f}d) MCMC 완료", flush=True)
        flat = sampler.get_chain(discard=3000, thin=5, flat=True)
        r_cm = flat[:, 3] * C_CGS * (ep["days"] * 86400.0)
        theta_rad = np.sqrt(np.maximum(flat[:, 1], 1e-12) * 1e-22)
        dl_s = (r_cm / theta_rad) / MPC_TO_CM
        h0_s = h0_from_dl_samples(dl_s, seed=300 + i)
        parsed.append({
            "label": ep["label"],
            "days": ep["days"],
            "vphot": summarize_array(flat[:, 3]),
            "N_29": summarize_array(flat[:, 1]),
            "DL_phot": summarize_array(dl_s),
            "H0": summarize_array(h0_s),
            "h0_samples": h0_s,
            "dl_samples": dl_s,
        })
    return parsed


# ---------------------------------------------------------------------------
# 4. 31차원 조인트 MCMC 실행기 (백그라운드 로그 친화적 주기 출력)
# ---------------------------------------------------------------------------
def gpu_global_map_search(log_prob_vec_fn, low_b, high_b, init_hint, n_iters=90, pop=320, n_elite=32, n_restarts=3):
    ndim = len(low_b)
    span = high_b - low_b
    best_x = None
    best_lp = -np.inf
    rng = np.random.default_rng(2026)

    for rs in range(n_restarts):
        if rs == 0:
            mu = np.clip(init_hint.copy(), low_b + 0.02 * span, high_b - 0.02 * span)
            std = 0.25 * span
        else:
            mu = np.clip(0.5 * (low_b + high_b) + 0.12 * span * rng.standard_normal(ndim), low_b + 0.05 * span, high_b - 0.05 * span)
            std = 0.32 * span

        for it in range(n_iters):
            cand = mu[None, :] + std[None, :] * rng.standard_normal((pop, ndim))
            if it == 0 and rs == 0:
                cand[0] = np.clip(init_hint, low_b + 1e-4 * span, high_b - 1e-4 * span)
            cand = np.clip(cand, low_b + 1e-5 * span, high_b - 1e-5 * span)
            lp = log_prob_vec_fn(cand)
            valid = np.isfinite(lp)
            if not np.any(valid):
                std = np.minimum(std * 1.15, 0.45 * span)
                continue
            order = np.argsort(lp)[::-1]
            top = order[:min(n_elite, int(np.sum(valid)))]
            if lp[top[0]] > best_lp:
                best_lp = float(lp[top[0]])
                best_x = cand[top[0]].copy()
            elites = cand[top]
            mu = np.mean(elites, axis=0)
            std = np.maximum(np.std(elites, axis=0), 0.002 * span)

    return best_x, best_lp


def run_31d_joint_mcmc(epochs_data, n_walkers=128, n_steps=20000, burn_in=10000, thin=10):
    t0_wall = time.time()
    M = len(epochs_data)
    assert M == 4, "31차원 조인트 MCMC는 초기 4개 에포크(+1.43d ~ +4.40d)를 사용합니다."

    days_arr = np.array([ep["days"] for ep in epochs_data], dtype=np.float64)
    t0_days = days_arr[0]
    n_pix_tot = sum(ep["n_pix"] for ep in epochs_data)

    param_names_31d = ["theta0_1e11", "v0", "n_dens"]
    low_list = [0.45, 0.16, 2.5]
    high_list = [1.10, 0.36, 12.0]
    init_list = [0.721, 0.255, 5.38]

    for k, ep in enumerate(epochs_data):
        b = ep["cfg"]["bounds"]
        g = ep["cfg"]["init_guess"]
        idx_s = k + 1
        param_names_31d += [
            f"T_{idx_s}", f"dvmax_{idx_s}", f"tau_{idx_s}",
            f"trans_{idx_s}", f"ntau_{idx_s}", f"amp1_{idx_s}", f"amp2_{idx_s}"
        ]
        low_list += [b[0][0], 0.03, b[4][0], b[5][0], b[6][0], b[7][0], b[8][0]]
        high_list += [b[0][1], 0.35, b[4][1], b[5][1], b[6][1], b[7][1], b[8][1]]
        dv_init = float(np.clip(g[2] - g[3], 0.06, 0.22))
        init_list += [g[0], dv_init, g[4], max(b[5][0] + 0.01, g[5]), g[6], g[7], g[8]]

    low_b = np.array(low_list, dtype=np.float64)
    high_b = np.array(high_list, dtype=np.float64)
    span = high_b - low_b
    init_vec = np.clip(np.array(init_list, dtype=np.float64), low_b + 0.02 * span, high_b - 0.02 * span)
    ndim = len(param_names_31d)
    assert ndim == 31, f"예상 차원(31)과 불일치: {ndim}"

    print("\n" + "=" * 96, flush=True)
    print(f" [31차원 조인트 GPU MCMC 가동 | Device={DEVICE} | ndim={ndim}, Walkers={n_walkers}, Steps={n_steps}]", flush=True)
    print("=" * 96, flush=True)

    def unpack_epoch_th9(theta_2d, k):
        theta0 = theta_2d[:, 0] * 1e-11
        v0 = theta_2d[:, 1]
        n_dens = theta_2d[:, 2]
        k_rec = 2.0 / (n_dens - 1.0)

        ratio_t = days_arr[k] / t0_days
        vp_k = v0 * (ratio_t ** (-k_rec))
        theta_k = theta0 * (ratio_t ** (1.0 - k_rec))
        n29_k = (theta_k ** 2) * 1e22

        off = 3 + 7 * k
        T_k = theta_2d[:, off + 0]
        vmax_k = vp_k + theta_2d[:, off + 1]
        tau_k = theta_2d[:, off + 2]
        tr_k = theta_2d[:, off + 3]
        ntau_k = theta_2d[:, off + 4]
        a1_k = theta_2d[:, off + 5]
        a2_k = theta_2d[:, off + 6]

        th9 = np.column_stack([T_k, n29_k, vmax_k, vp_k, tau_k, tr_k, ntau_k, a1_k, a2_k])
        return th9, vp_k

    def log_prob_vec(theta_2d):
        in_b = np.all((theta_2d >= low_b[None, :]) & (theta_2d <= high_b[None, :]), axis=1)
        if not np.any(in_b):
            return np.full(theta_2d.shape[0], -np.inf, dtype=np.float64)

        safe = np.where(in_b[:, None], theta_2d, init_vec[None, :])
        theta0 = safe[:, 0] * 1e-11
        v0 = safe[:, 1]
        dl_mpc = (v0 * C_CGS * (t0_days * 86400.0) / theta0) / MPC_TO_CM
        valid = in_b & (dl_mpc >= 20.0) & (dl_mpc <= 80.0)

        chi2_tot = np.zeros(theta_2d.shape[0], dtype=np.float64)
        for k, ep in enumerate(epochs_data):
            th9, vp_k = unpack_epoch_th9(safe, k)
            valid &= (vp_k >= 0.05) & (vp_k <= 0.45) & (th9[:, 2] <= 0.65)
            mod_t, _, _ = eval_batch_gpu(ep["wave_t"], th9, ep["days"])
            diff = (ep["flux_t"][None, :] - mod_t) / ep["err_t"][None, :]
            chi2_tot += torch.sum(diff.to(ACCUM_DTYPE) ** 2, dim=1).cpu().numpy()

        ll = -0.5 * chi2_tot
        return np.where(valid & np.isfinite(ll), ll, -np.inf)

    print("[단계 1/2] GPU 전역 초기 MAP 탐색 수행 중...", flush=True)
    best_x, best_lp = gpu_global_map_search(
        log_prob_vec, low_b, high_b, init_hint=init_vec, n_iters=90, pop=320, n_elite=32, n_restarts=3
    )
    center = best_x if best_x is not None else init_vec
    print(f"[단계 1/2 완료] 초기 MAP logP = {best_lp:.2f}", flush=True)

    rng = np.random.default_rng(2026)
    pos = np.clip(
        center[None, :] + 0.006 * span[None, :] * rng.standard_normal((n_walkers, ndim)),
        low_b[None, :] + 1e-4 * span[None, :],
        high_b[None, :] - 1e-4 * span[None, :]
    )

    sampler = emcee.EnsembleSampler(
        n_walkers, ndim, log_prob_vec, vectorize=True,
        moves=[(emcee.moves.DEMove(), 0.70), (emcee.moves.DESnookerMove(), 0.30)]
    )

    print("[단계 2/2] 31D Ensemble MCMC 샘플링 시작...", flush=True)
    chunk_size = max(500, n_steps // 20)
    steps_done = 0
    state = pos
    while steps_done < n_steps:
        run_n = min(chunk_size, n_steps - steps_done)
        state = sampler.run_mcmc(state, run_n, progress=False)
        steps_done += run_n
        elapsed = time.time() - t0_wall
        eta = elapsed * (n_steps - steps_done) / max(steps_done, 1)
        acc_now = float(np.mean(sampler.acceptance_fraction))
        best_now = float(np.max(sampler.get_log_prob()))
        print(
            f"  [진행률 {steps_done:5d}/{n_steps:5d} ({100.0*steps_done/n_steps:5.1f}%)] "
            f"경과: {elapsed/60.0:5.1f}분 | 남은시간(예상): {eta/60.0:5.1f}분 | "
            f"채택률: {acc_now:.3f} | Max logP: {best_now:.2f}",
            flush=True
        )

    chain_post = sampler.get_chain(discard=burn_in)
    rhat_arr = compute_split_rhat(chain_post)
    max_rhat = float(np.nanmax(rhat_arr))
    acc_frac = float(np.mean(sampler.acceptance_fraction))

    flat_samples = sampler.get_chain(discard=burn_in, thin=thin, flat=True)
    log_p_flat = sampler.get_log_prob(discard=burn_in, thin=thin, flat=True)
    np.save(os.path.join(OUT_DIR, "flat_samples_31D.npy"), flat_samples)

    chi2_min = float(-2.0 * np.max(log_p_flat))
    dof = max(1, n_pix_tot - ndim)
    red_chi2 = chi2_min / dof

    theta0_rad_s = flat_samples[:, 0] * 1e-11
    v0_s = flat_samples[:, 1]
    n_s = flat_samples[:, 2]
    k_rec_s = 2.0 / (n_s - 1.0)

    dl_s = (v0_s * C_CGS * (t0_days * 86400.0) / theta0_rad_s) / MPC_TO_CM
    h0_s = h0_from_dl_samples(dl_s, seed=2026)
    rho0_dict = convert_to_rho0(v0_s, n_s, t0_days, tau0_ep1=flat_samples[:, 5], T_ep1=flat_samples[:, 3])

    np.save(os.path.join(OUT_DIR, "joint_31D_H0_samples.npy"), h0_s)
    np.save(os.path.join(OUT_DIR, "joint_31D_DL_samples.npy"), dl_s)

    joint_epochs_summary = []
    for k, ep in enumerate(epochs_data):
        ratio_t = ep["days"] / t0_days
        vp_k_s = v0_s * (ratio_t ** (-k_rec_s))
        off = 3 + 7 * k
        joint_epochs_summary.append({
            "label": ep["label"],
            "days": ep["days"],
            "v_phot_joint": summarize_array(vp_k_s),
            "T_prime": summarize_array(flat_samples[:, off + 0]),
            "tau0": summarize_array(flat_samples[:, off + 2]),
            "trans": summarize_array(flat_samples[:, off + 3]),
            "n_tau": summarize_array(flat_samples[:, off + 4]),
        })

    summary = {
        "ndim": ndim,
        "n_walkers": n_walkers,
        "n_steps": n_steps,
        "burn_in": burn_in,
        "elapsed_sec": float(time.time() - t0_wall),
        "acceptance_fraction": acc_frac,
        "max_Rhat": max_rhat,
        "chi2_min": chi2_min,
        "joint_red_chi2": red_chi2,
        "shared_parameters": {
            "theta0_1e11_rad": summarize_array(flat_samples[:, 0]),
            "theta0_rad": summarize_array(theta0_rad_s),
            "v0_c": summarize_array(v0_s),
            "n_dens": summarize_array(n_s),
            "k_recession": summarize_array(k_rec_s),
        },
        "derived_cosmology": {
            "D_L_Mpc": summarize_array(dl_s),
            "H0_km_s_Mpc": summarize_array(h0_s),
        },
        "rho0_conversions": {k: summarize_array(v) for k, v in rho0_dict.items()},
        "epochs": joint_epochs_summary,
    }

    with open(os.path.join(OUT_DIR, "joint_31D_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 96, flush=True)
    print(f" [31D 조인트 MCMC 완료 | max_Rhat={max_rhat:.4f} | a_f={acc_frac:.3f} | Red.Chi2={red_chi2:.3f}]", flush=True)
    sh = summary["shared_parameters"]
    dc = summary["derived_cosmology"]
    rh = summary["rho0_conversions"]
    print(f"  (i)  공유 파라미터:", flush=True)
    print(f"       * theta_0 = {sh['theta0_1e11_rad']['median']:.4f} (+{sh['theta0_1e11_rad']['err_plus']:.4f} / -{sh['theta0_1e11_rad']['err_minus']:.4f}) x 10^-11 rad", flush=True)
    print(f"       * v_0     = {sh['v0_c']['median']:.4f} (+{sh['v0_c']['err_plus']:.4f} / -{sh['v0_c']['err_minus']:.4f}) c", flush=True)
    print(f"       * n       = {sh['n_dens']['median']:.2f} (+{sh['n_dens']['err_plus']:.2f} / -{sh['n_dens']['err_minus']:.2f})  (k = {sh['k_recession']['median']:.3f})", flush=True)
    print(f"  (ii) 기준 밀도 rho_0 환산값 (at t_0 = {t0_days:.3f}d, v_0):", flush=True)
    print(f"       * kappa_eff * rho_0      = {rh['kappa_rho0_cgs']['median']:.3e} (+{rh['kappa_rho0_cgs']['err_plus']:.2e} / -{rh['kappa_rho0_cgs']['err_minus']:.2e}) cm^-1", flush=True)
    print(f"       * rho_0 (kappa=0.5)      = {rh['rho0_kappa05_gcm3']['median']:.3e} (+{rh['rho0_kappa05_gcm3']['err_plus']:.2e} / -{rh['rho0_kappa05_gcm3']['err_minus']:.2e}) g cm^-3", flush=True)
    print(f"       * rho_0 (kappa=1.0)      = {rh['rho0_kappa10_gcm3']['median']:.3e} (+{rh['rho0_kappa10_gcm3']['err_plus']:.2e} / -{rh['rho0_kappa10_gcm3']['err_minus']:.2e}) g cm^-3", flush=True)
    print(f"       * rho_SrII,lower (tau_0) = {rh['rho_SrII_lower_gcm3']['median']:.3e} (+{rh['rho_SrII_lower_gcm3']['err_plus']:.2e} / -{rh['rho_SrII_lower_gcm3']['err_minus']:.2e}) g cm^-3", flush=True)
    print(f"  (iii) 단일 조인트 우주론 제약:", flush=True)
    print(f"       * D_L (4-Epoch Joint)    = {dc['D_L_Mpc']['median']:.2f} (+{dc['D_L_Mpc']['err_plus']:.2f} / -{dc['D_L_Mpc']['err_minus']:.2f}) Mpc", flush=True)
    print(f"       * H_0 (4-Epoch Joint)    = {dc['H0_km_s_Mpc']['median']:.2f} (+{dc['H0_km_s_Mpc']['err_plus']:.2f} / -{dc['H0_km_s_Mpc']['err_minus']:.2f}) km s^-1 Mpc^-1", flush=True)
    print("=" * 96 + "\n", flush=True)

    return flat_samples, summary, dl_s, h0_s, rho0_dict


# ---------------------------------------------------------------------------
# 5. 도판 생성
# ---------------------------------------------------------------------------
def plot_corner_smooth(samples, labels, title, out_path):
    ndim = samples.shape[1]
    fig, axes = plt.subplots(ndim, ndim, figsize=(2.6 * ndim, 2.6 * ndim), dpi=300)
    rng = np.random.default_rng(77)
    sub = samples[rng.choice(len(samples), size=min(8000, len(samples)), replace=False)]

    for i in range(ndim):
        for j in range(ndim):
            ax = axes[i, j]
            if j > i:
                ax.axis("off")
                continue
            xi = sub[:, i]
            if i == j:
                p16, p50, p84 = np.percentile(samples[:, i], [16, 50, 84])
                lo, hi = np.percentile(samples[:, i], [0.4, 99.6])
                if hi <= lo:
                    hi = lo + 1e-3
                grid = np.linspace(lo, hi, 180)
                try:
                    kde = gaussian_kde(xi)
                    y = kde(grid)
                    ax.plot(grid, y, color="#AD1457", lw=1.8)
                    ax.fill_between(grid, 0, y, color="#F48FB1", alpha=0.38)
                except Exception:
                    ax.hist(xi, bins=32, density=True, color="#F48FB1", alpha=0.5)
                ax.axvline(p50, color="#880E4F", lw=1.4)
                ax.axvline(p16, color="#880E4F", lw=1.0, ls="--")
                ax.axvline(p84, color="#880E4F", lw=1.0, ls="--")
                ax.set_yticks([])
                ax.set_title(f"{labels[i]}\n${p50:.3g}^{{+{p84 - p50:.2g}}}_{{-{p50 - p16:.2g}}}$", fontsize=9.8)
            else:
                xj = sub[:, j]
                xlo, xhi = np.percentile(samples[:, j], [0.4, 99.6])
                ylo, yhi = np.percentile(samples[:, i], [0.4, 99.6])
                if xhi > xlo and yhi > ylo:
                    H, xe, ye = np.histogram2d(xj, xi, bins=38, range=[[xlo, xhi], [ylo, yhi]])
                    H_s = H.T
                    xc = 0.5 * (xe[:-1] + xe[1:])
                    yc = 0.5 * (ye[:-1] + ye[1:])
                    flat_h = np.sort(H_s.ravel())[::-1]
                    cdf = np.cumsum(flat_h) / max(flat_h.sum(), 1e-12)
                    l68 = flat_h[np.searchsorted(cdf, 0.683)]
                    l95 = flat_h[np.searchsorted(cdf, 0.954)]
                    if l68 > l95 > 0:
                        ax.contourf(xc, yc, H_s, levels=[l95, l68, H_s.max() * 1.01], colors=["#F8BBD0", "#E91E63"], alpha=0.72)
                        ax.contour(xc, yc, H_s, levels=[l95, l68], colors=["#880E4F", "#880E4F"], linewidths=0.9)
                    ax.plot(np.median(samples[:, j]), np.median(samples[:, i]), "o", color="#1A237E", ms=3.5)
                    ax.set_xlim(xlo, xhi)
                    ax.set_ylim(ylo, yhi)
            if i == ndim - 1:
                ax.set_xlabel(labels[j], fontsize=10.5)
                ax.tick_params(axis="x", labelsize=8.5, labelrotation=25)
            else:
                ax.set_xticklabels([])
            if j == 0 and i > 0:
                ax.set_ylabel(labels[i], fontsize=10.5)
                ax.tick_params(axis="y", labelsize=8.5)
            elif j > 0:
                ax.set_yticklabels([])

    fig.suptitle(title, fontsize=13.0, fontweight="bold", y=1.015)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_deliverable_plots(flat_samples, summary, dl_s, h0_s, rho0_dict, single_results):
    shared_3d = flat_samples[:, :3]
    shared_labels = [
        r"$\theta_0\ [10^{-11}\,\mathrm{rad}]$",
        r"$v_0\ [c]$",
        r"$n\ (\rho \propto v^{-n})$",
    ]
    p_corner_3d = os.path.join(FIG_DIR, "Fig1_Shared_Parameters_Corner_3D.png")
    plot_corner_smooth(
        shared_3d, shared_labels,
        r"31D Joint MCMC: Shared Hydrodynamic & Angular Parameters $(\theta_0, v_0, n)$",
        p_corner_3d
    )

    derived_6d = np.column_stack([
        flat_samples[:, 0],
        flat_samples[:, 1],
        flat_samples[:, 2],
        rho0_dict["rho0_kappa05_gcm3"] * 1e14,
        dl_s,
        h0_s,
    ])
    derived_labels = [
        r"$\theta_0\ [10^{-11}\,\mathrm{rad}]$",
        r"$v_0\ [c]$",
        r"$n$",
        r"$\rho_0\ [10^{-14}\,\mathrm{g\,cm^{-3}}]$",
        r"$D_L\ [\mathrm{Mpc}]$",
        r"$H_0\ [\mathrm{km\,s^{-1}\,Mpc^{-1}}]$",
    ]
    p_corner_6d = os.path.join(FIG_DIR, "Fig1b_Shared_and_Cosmo_Rho0_Corner_6D.png")
    plot_corner_smooth(
        derived_6d, derived_labels,
        r"31D Joint MCMC: Shared Parameters & Derived $(\rho_0, D_L, H_0)$ Posteriors",
        p_corner_6d
    )

    fig = plt.figure(figsize=(15.5, 6.6), dpi=300)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.05, 1.15], wspace=0.22)

    ax_v = fig.add_subplot(gs[0])
    d4 = np.array([r["days"] for r in single_results], dtype=np.float64)
    vp_single_med = np.array([r["vphot"]["median"] for r in single_results], dtype=np.float64)
    vp_single_lo = np.array([r["vphot"].get("err_minus", r["vphot"].get("sigma", 0.01)) for r in single_results], dtype=np.float64)
    vp_single_hi = np.array([r["vphot"].get("err_plus", r["vphot"].get("sigma", 0.01)) for r in single_results], dtype=np.float64)

    t_grid = np.linspace(1.30, 4.65, 180)
    v0_s = flat_samples[:, 1:2]
    n_s = flat_samples[:, 2:3]
    v_curves = v0_s * ((t_grid[None, :] / d4[0]) ** (-2.0 / (n_s - 1.0)))
    vp02, vp16, vp50, vp84, vp98 = np.percentile(v_curves, [2.5, 16.0, 50.0, 84.0, 97.5], axis=0)

    ax_v.fill_between(t_grid, vp02, vp98, color="#F48FB1", alpha=0.22, label=r"31D Joint Fit $2\sigma$ Band")
    ax_v.fill_between(t_grid, vp16, vp84, color="#E91E63", alpha=0.36, label=r"31D Joint Fit $1\sigma$ Band")
    sh = summary["shared_parameters"]
    ax_v.plot(
        t_grid, vp50, color="#AD1457", lw=2.3,
        label=rf"31D Joint $v_{{\mathrm{{phot}}}}(t) = v_0(t/t_0)^{{-2/(n-1)}}$ ($v_0={sh['v0_c']['median']:.3f}c,\ n={sh['n_dens']['median']:.2f}$)"
    )

    ax_v.errorbar(
        d4, vp_single_med, yerr=[vp_single_lo, vp_single_hi],
        fmt="o--", color="#00897B", ecolor="#00897B", lw=1.6, elinewidth=2.0,
        ms=7.5, capsize=4.5, zorder=6,
        label=r"Single-Epoch Independent Fits ($v_{\mathrm{phot}}(t_i)$)"
    )
    ax_v.annotate(
        "Day 2 Single-Fit\n$(v_{\\mathrm{phot}}, v_e)$ Degeneracy",
        xy=(d4[1], vp_single_med[1]), xytext=(d4[1] + 0.35, vp_single_med[1] - 0.032),
        fontsize=8.8, color="#00695C", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#00695C", lw=1.2)
    )

    ax_v.set_xlabel("Time Since Merger [days]", fontsize=11.5, fontweight="bold")
    ax_v.set_ylabel(r"Photospheric Velocity $v_{\mathrm{phot}}(t)\ [c]$", fontsize=11.5, fontweight="bold")
    ax_v.set_title(r"(a) Photospheric Recession: Single-Epoch vs. 31D Joint Fit", fontsize=12.0, fontweight="bold")
    ax_v.set_xlim(1.25, 4.70)
    ax_v.grid(True, ls=":", alpha=0.38)
    ax_v.legend(loc="upper right", fontsize=8.5)

    ax_h = fig.add_subplot(gs[1])
    h_grid = np.linspace(52.0, 92.0, 500)

    ax_h.axvspan(67.4 - 0.5, 67.4 + 0.5, color="#5E35B1", alpha=0.22, label=r"Planck 2018 CMB ($67.4 \pm 0.5$)")
    ax_h.axvspan(73.04 - 1.04, 73.04 + 1.04, color="#FFA726", alpha=0.24, label=r"SH0ES 2022 ($73.04 \pm 1.04$)")

    ep_colors = ["#00897B", "#26A69A", "#4DB6AC", "#80CBC4"]
    weights_iv = []
    min_len = min(len(r["h0_samples"]) for r in single_results)
    for k, r in enumerate(single_results):
        st_h = r["H0"]
        kde_k = gaussian_kde(r["h0_samples"])
        ax_h.plot(
            h_grid, kde_k(h_grid), color=ep_colors[k], ls=":", lw=1.3, alpha=0.85,
            label=rf"Single +{r['days']:.2f}d ($H_0={st_h['median']:.1f}\pm{st_h['sigma']:.1f}$)"
        )
        weights_iv.append(1.0 / max(r["DL_phot"].get("sigma", 1.5) ** 2, 0.05))

    weights_iv = np.array(weights_iv) / np.sum(weights_iv)
    dl_weighted_sneppen = np.sum([w * r["dl_samples"][:min_len] for w, r in zip(weights_iv, single_results)], axis=0)
    h0_weighted_sneppen = h0_from_dl_samples(dl_weighted_sneppen, seed=999)
    st_w = summarize_array(h0_weighted_sneppen)
    kde_w = gaussian_kde(h0_weighted_sneppen)
    ax_h.plot(
        h_grid, kde_w(h_grid), color="#1565C0", ls="--", lw=2.0,
        label=rf"Single Weighted Avg. (Sneppen-style): ${st_w['median']:.1f}^{{+{st_w['err_plus']:.1f}}}_{{-{st_w['err_minus']:.1f}}}$"
    )

    st_j = summary["derived_cosmology"]["H0_km_s_Mpc"]
    kde_j = gaussian_kde(h0_s)
    y_j = kde_j(h_grid)
    ax_h.plot(
        h_grid, y_j, color="#C2185B", ls="-", lw=2.6,
        label=rf"31D Joint MCMC Direct $H_0$: ${st_j['median']:.1f}^{{+{st_j['err_plus']:.1f}}}_{{-{st_j['err_minus']:.1f}}}$"
    )
    ax_h.fill_between(h_grid, 0.0, y_j, color="#F48FB1", alpha=0.32)
    ax_h.axvline(st_j["median"], color="#C2185B", ls="-.", lw=1.3)

    ax_h.set_xlim(54.0, 90.0)
    ax_h.set_ylim(bottom=0.0)
    ax_h.set_xlabel(r"Hubble Constant $H_0\ [\mathrm{km\ s^{-1}\ Mpc^{-1}}]$", fontsize=11.5, fontweight="bold")
    ax_h.set_ylabel("Posterior Probability Density", fontsize=11.5, fontweight="bold")
    ax_h.set_title(r"(b) Direct Single $H_0$ Posterior vs. Single-Epoch Fits", fontsize=12.0, fontweight="bold")
    ax_h.grid(True, ls=":", alpha=0.38)
    ax_h.legend(loc="upper right", fontsize=8.0)

    p_comp = os.path.join(FIG_DIR, "Fig2_Single_vs_Joint_Vphot_and_H0.png")
    plt.savefig(p_comp, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"[도판 저장 완료]\n  1) {p_corner_3d}\n  2) {p_corner_6d}\n  3) {p_comp}", flush=True)


# ---------------------------------------------------------------------------
# 6. 메인 엔트리포인트
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="31D Joint MCMC & Comparison Plot Generator")
    parser.add_argument("--walkers", type=int, default=128, help="emcee 워커 수 (기본: 128)")
    parser.add_argument("--steps", type=int, default=20000, help="총 MCMC 스텝 수 (기본: 20000)")
    parser.add_argument("--burn-in", type=int, default=10000, help="Burn-in 스텝 수 (기본: 10000)")
    parser.add_argument("--thin", type=int, default=10, help="Thinning 간격 (기본: 10)")
    parser.add_argument("--plots-only", action="store_true", help="저장된 31D 샘플/요약으로 도판만 재생성")
    parser.add_argument("--rerun-single", action="store_true", help="단독 피팅도 새로 실행")
    args = parser.parse_args()

    epochs_data = load_photospheric_epochs(n_epochs=4)
    single_results = load_or_run_single_epoch_baseline(epochs_data, force_run=args.rerun_single)

    if args.plots_only:
        flat_samples = np.load(os.path.join(OUT_DIR, "flat_samples_31D.npy"))
        dl_s = np.load(os.path.join(OUT_DIR, "joint_31D_DL_samples.npy"))
        h0_s = np.load(os.path.join(OUT_DIR, "joint_31D_H0_samples.npy"))
        with open(os.path.join(OUT_DIR, "joint_31D_summary.json"), "r", encoding="utf-8") as f:
            summary = json.load(f)
        rho0_dict = convert_to_rho0(
            flat_samples[:, 1], flat_samples[:, 2], epochs_data[0]["days"],
            tau0_ep1=flat_samples[:, 5], T_ep1=flat_samples[:, 3]
        )
    else:
        flat_samples, summary, dl_s, h0_s, rho0_dict = run_31d_joint_mcmc(
            epochs_data,
            n_walkers=args.walkers,
            n_steps=args.steps,
            burn_in=args.burn_in,
            thin=args.thin,
        )

    generate_deliverable_plots(flat_samples, summary, dl_s, h0_s, rho0_dict, single_results)
    print("[전체 31D 조인트 MCMC 파이프라인 정상 종료]", flush=True)


if __name__ == "__main__":
    main()
