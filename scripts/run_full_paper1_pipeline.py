#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
scripts/run_full_paper1_pipeline.py
Paper 1 (Relativistic Pure LTE Sr II Radiative Transfer & Non-Circular Hydrodynamic EPM)
완전 통합 마스터 파이프라인 (Stage 1 ~ Stage 4)
- 베이지안 Jitter 우도(sig_sys) + NIR 제외 민감도 테스트(< 13,000 AA)
- 3단계 상대론적 오차 분해 (Classical -> SemiRel -> FullRel)
- 직교 재매개변수화 [theta0, v0, n] 비순환 유체역학 Joint MCMC + 5대 대안 모델(M0~M4) AIC/BIC 벤치마크
- 통계 오차 + 체계 오차 예산(플럭스 교정·소광·비구형성) 정식 전파
- 저널 투고용 300 DPI 도판 9종 (막대그래프 완전 배제) & LaTeX 표 일괄 생성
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
    w_grid = np.linspace(6800.0, 10200.0, 341)
    w_t = torch.tensor(w_grid, device=DEVICE, dtype=COMPUTE_DTYPE)
    _, _, pcyg_t = planck_with_mod_batch_gpu(w_t, sub, profile_mode="exp", rel_mode=rel_mode, use_nir=False)
    pcyg = pcyg_t.cpu().numpy()
    lam_min = w_grid[np.argmin(pcyg, axis=1)]
    ratio = lam_min / LAM_SR_10327_AA
    v_tr = (1.0 - ratio ** 2) / (1.0 + ratio ** 2)
    return v_tr, float(np.median(lam_min))


def gpu_global_map_search(log_prob_vec_fn, low_b, high_b, init_hint=None, n_iters=60, pop=256, n_elite=24, n_restarts=2):
    ndim = len(low_b)
    span = high_b - low_b
    best_x = None
    best_lp = -np.inf
    rng = np.random.default_rng(2026)

    for rs in range(n_restarts):
        if rs == 0 and init_hint is not None:
            mu = np.clip(np.array(init_hint, dtype=np.float64), low_b + 0.02 * span, high_b - 0.02 * span)
            std = 0.28 * span
        else:
            mu = 0.5 * (low_b + high_b) + 0.15 * span * rng.standard_normal(ndim)
            mu = np.clip(mu, low_b + 0.05 * span, high_b - 0.05 * span)
            std = 0.35 * span

        for it in range(n_iters):
            cand = mu[None, :] + std[None, :] * rng.standard_normal((pop, ndim))
            if it == 0 and init_hint is not None and rs == 0:
                cand[0] = np.clip(init_hint, low_b + 1e-4 * span, high_b - 1e-4 * span)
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
            std = np.maximum(np.std(elites, axis=0), 0.002 * span)

    return best_x, best_lp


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
# STAGE 1 & STAGE 2: 10D 단일 에포크 MCMC (Jitter 포함)
# =====================================================================
def run_single_epoch_mcmc(ep_data, rel_mode="FullRel", use_nir=True, n_walkers=128, n_steps=16000, burn_in=8000, thin=10):
    t0 = time.time()
    p_cfg = ep_data["cfg"]
    days = ep_data["days"]
    bounds = p_cfg["bounds"]
    low_b = np.array([b[0] for b in bounds], dtype=np.float64)
    high_b = np.array([b[1] for b in bounds], dtype=np.float64)
    span = high_b - low_b
    ndim = len(bounds)
    fallback = np.clip(np.array(p_cfg["init_guess"], dtype=np.float64), low_b + 0.02 * span, high_b - 0.02 * span)

    w_t = ep_data["wave_t"] if use_nir else ep_data["wave_opt_t"]
    f_t = ep_data["flux_t"] if use_nir else ep_data["flux_opt_t"]
    e_t = ep_data["err_t"] if use_nir else ep_data["err_opt_t"]

    def log_prob_vec(th_2d):
        in_b = np.all((th_2d >= low_b[None, :]) & (th_2d <= high_b[None, :]), axis=1)
        phys = (th_2d[:, 2] > th_2d[:, 3] + 0.025) & (th_2d[:, 2] <= 0.65)
        valid = in_b & phys
        if not np.any(valid):
            return np.full(th_2d.shape[0], -np.inf, dtype=np.float64)
        safe = np.where(valid[:, None], th_2d, fallback[None, :])
        mod_t, _, _ = planck_with_mod_batch_gpu(w_t, safe, profile_mode="exp", rel_mode=rel_mode, use_nir=use_nir)
        ll, _ = gaussian_jitter_loglike(f_t, e_t, mod_t, safe[:, 9])
        return np.where(valid & np.isfinite(ll), ll, -np.inf)

    best_x, _ = gpu_global_map_search(log_prob_vec, low_b, high_b, init_hint=fallback, n_iters=55, pop=256, n_elite=24, n_restarts=2)
    center = best_x if best_x is not None else fallback

    rng = np.random.default_rng(2026 + int(days * 100) + (0 if use_nir else 999))
    pos = np.zeros((n_walkers, ndim), dtype=np.float64)
    for k in range(n_walkers):
        for _ in range(500):
            cand = center + 0.008 * span * rng.standard_normal(ndim)
            cand = np.clip(cand, low_b + 1e-4 * span, high_b - 1e-4 * span)
            if cand[2] > cand[3] + 0.025:
                pos[k] = cand
                break
        else:
            pos[k] = center

    sampler = emcee.EnsembleSampler(
        n_walkers, ndim, log_prob_vec, vectorize=True,
        moves=[(emcee.moves.DEMove(), 0.7), (emcee.moves.DESnookerMove(), 0.3)]
    )
    sampler.run_mcmc(pos, n_steps, progress=True)
    chain_post = sampler.get_chain(discard=burn_in)
    max_rhat = float(np.nanmax(compute_split_rhat(chain_post)))
    flat = sampler.get_chain(discard=burn_in, thin=thin, flat=True)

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
        f"Rhat={max_rhat:.3f} | T'={med_th[0]:.0f}K | vphot={med_th[3]:.3f}c | trans={med_th[5]:.2f} | "
        f"sig_sys={med_th[9]:.3f} | DL(phot)={np.median(dl_phot):.2f}"
    )

    res = {
        "label": ep_data["label"],
        "days": days,
        "filename": p_cfg["filename"],
        "mode": rel_mode,
        "use_nir": bool(use_nir),
        "n_pix": int(len(w_t)),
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
    return res, flat


def run_stage1_and_stage2(all_epochs):
    print("\n" + "=" * 96)
    print(" [STAGE 1/4] 10-Epoch Independent Pure LTE Sr II MCMC (10D w/ Jitter sig_sys)")
    print("=" * 96)
    s1_epochs = []
    s1_flats = {}
    for idx, ep in enumerate(all_epochs):
        res, flat = run_single_epoch_mcmc(ep, rel_mode="FullRel", use_nir=True, n_walkers=128, n_steps=16000, burn_in=8000, thin=10)
        res["epoch_idx"] = idx + 1
        s1_epochs.append(res)
        s1_flats[ep["label"]] = flat
        if idx == 0:
            np.save(os.path.join(OUT_DIR, "flat_OB1_FullRel.npy"), flat)

    # NIR(<13000 AA) 민감도 테스트 (Epoch 1)
    res_ob1_nonir, _ = run_single_epoch_mcmc(all_epochs[0], rel_mode="FullRel", use_nir=False, n_walkers=128, n_steps=12000, burn_in=6000, thin=10)

    d_arr = np.array([e["days"] for e in s1_epochs[:4]])
    tr_arr = np.array([e["parameters"]["trans"]["median"] for e in s1_epochs[:4]])
    t_eq = float(np.interp(1.0, tr_arr, d_arr)) if (tr_arr.min() < 1.0 < tr_arr.max()) else np.nan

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
    print("=" * 96)
    s2_summary = {}
    for idx in range(4):
        ep = all_epochs[idx]
        lbl = ep["label"]
        res_cl, _ = run_single_epoch_mcmc(ep, rel_mode="Classical", use_nir=True, n_walkers=128, n_steps=12000, burn_in=6000, thin=10)
        res_sr, _ = run_single_epoch_mcmc(ep, rel_mode="SemiRel", use_nir=True, n_walkers=128, n_steps=12000, burn_in=6000, thin=10)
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
def run_joint_hydro_model(epochs_sub, model_code="M0_Baseline_1to4d", s1_epochs=None, n_walkers=128, n_steps=16000, burn_in=8000, thin=10):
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

    # theta0_1e11 in [0.45, 1.35] (N29 ~ 0.20..1.82), v0 in [0.18, 0.35], n_dens in [3.0, 9.5]
    g_low = [0.45, 0.18, 3.0]
    g_high = [1.35, 0.35, 9.5]
    g_init = [0.83, 0.255, 5.3]
    if is_m1:
        g_low.append(0.75); g_high.append(1.35); g_init.append(1.00)  # eta = v_line / v_cont
    elif is_m2:
        g_low.append(-2.5); g_high.append(2.5); g_init.append(0.00)   # xi (kappa ~ T'^xi)
    elif is_m3:
        g_low.append(0.05); g_high.append(0.18); g_init.append(0.10)  # v_floor
    n_glob = len(g_low)

    ep_low, ep_high, ep_init = [], [], []
    n_per_ep = 8
    for m, ep in enumerate(epochs_sub):
        b = ep["cfg"]["bounds"]
        if s1_epochs is not None and m < len(s1_epochs):
            p_s1 = s1_epochs[m]["parameters"]
            t_in = p_s1["T_prime"]["median"]
            dvm_in = max(0.06, p_s1["vmax"]["median"] - p_s1["vphot"]["median"])
            tau_in = p_s1["tau"]["median"]
            tr_in = p_s1["trans"]["median"]
            ve_in = p_s1["ve"]["median"]
            a1_in = p_s1["amp1"]["median"]
            a2_in = p_s1["amp2"]["median"]
            ss_in = p_s1["sig_sys"]["median"]
        else:
            ig = ep["cfg"]["init_guess"]
            t_in, dvm_in, tau_in, tr_in, ve_in, a1_in, a2_in, ss_in = ig[0], ig[2] - ig[3], ig[4], ig[5], ig[6], ig[7], ig[8], ig[9]

        if is_m4:
            sh_lo, sh_hi, sh_in = 2.0, 10.0, 5.0
        else:
            sh_lo, sh_hi, sh_in = b[6][0], b[6][1], ve_in

        ep_low.extend([b[0][0], 0.03, b[4][0], b[5][0], sh_lo, b[7][0], b[8][0], b[9][0]])
        ep_high.extend([b[0][1], 0.36, b[4][1], b[5][1], sh_hi, b[7][1], b[8][1], b[9][1]])
        ep_init.extend([t_in, min(0.30, dvm_in), tau_in, tr_in, sh_in, a1_in, a2_in, ss_in])

    low_b = np.array(g_low + ep_low, dtype=np.float64)
    high_b = np.array(g_high + ep_high, dtype=np.float64)
    span = high_b - low_b
    init_vec = np.clip(np.array(g_init + ep_init, dtype=np.float64), low_b + 0.02 * span, high_b - 0.02 * span)
    ndim = len(low_b)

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

    def log_prob_vec(th_2d):
        in_b = np.all((th_2d >= low_b[None, :]) & (th_2d <= high_b[None, :]), axis=1)
        valid = in_b.copy()
        for m in range(M):
            th9, vc, vl, dl_m, _ = build_epoch_thetas(th_2d, m)
            valid &= (dl_m >= 25.0) & (dl_m <= 75.0) & (vc >= 0.05) & (vc <= 0.42) & (vl >= 0.05) & (vl <= 0.42) & (th9[:, 2] <= 0.62)
        if not np.any(valid):
            return np.full(th_2d.shape[0], -np.inf, dtype=np.float64)

        safe = np.where(valid[:, None], th_2d, init_vec[None, :])
        ll_tot = np.zeros(th_2d.shape[0], dtype=np.float64)
        for m, ep in enumerate(epochs_sub):
            th9, vc, _, _, sig_s = build_epoch_thetas(safe, m)
            vc_t = torch.as_tensor(vc, device=DEVICE, dtype=COMPUTE_DTYPE)
            mod_t, _, _ = planck_with_mod_batch_gpu(
                ep["wave_t"], th9, profile_mode=prof_mode, rel_mode="FullRel", v_cont_override_t=vc_t, use_nir=True
            )
            ll_m, _ = gaussian_jitter_loglike(ep["flux_t"], ep["err_t"], mod_t, sig_s)
            ll_tot += ll_m

        return np.where(valid & np.isfinite(ll_tot), ll_tot, -np.inf)

    best_x, _ = gpu_global_map_search(
        log_prob_vec, low_b, high_b, init_hint=init_vec, n_iters=80, pop=320, n_elite=32, n_restarts=3
    )
    center = best_x if best_x is not None else init_vec

    rng = np.random.default_rng(2026 + len(model_code))
    pos = np.zeros((n_walkers, ndim), dtype=np.float64)
    for k in range(n_walkers):
        cand = center + 0.006 * span * rng.standard_normal(ndim)
        pos[k] = np.clip(cand, low_b + 1e-4 * span, high_b - 1e-4 * span)

    sampler = emcee.EnsembleSampler(
        n_walkers, ndim, log_prob_vec, vectorize=True,
        moves=[(emcee.moves.DEMove(), 0.70), (emcee.moves.DESnookerMove(), 0.30)]
    )
    sampler.run_mcmc(pos, n_steps, progress=True)
    chain_post = sampler.get_chain(discard=burn_in)
    max_rhat = float(np.nanmax(compute_split_rhat(chain_post)))
    flat = sampler.get_chain(discard=burn_in, thin=thin, flat=True)
    log_p_flat = sampler.get_log_prob(discard=burn_in, thin=thin, flat=True)

    best_idx = int(np.argmax(log_p_flat))
    max_ll = float(log_p_flat[best_idx])
    med_th = np.median(flat, axis=0)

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
        f"  [{model_code:24s}] {elapsed:5.1f}s | k={ndim} | RedChi2={red_chi2:.3f} | BIC={bic:.1f} | "
        f"Rhat={max_rhat:.3f} | D_L={np.median(dl_tot_samp):.2f} Mpc | "
        f"H_0={np.median(h0_tot_samp):.2f} | v0={np.median(v0_samp):.4f}c | n={np.median(n_samp):.2f}"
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
    return out, flat, dl_stat_samp, dl_tot_samp, h0_tot_samp


def run_stage3(all_epochs, s1_summary):
    print("\n" + "=" * 96)
    print(" [STAGE 3/4] Orthogonal Non-Circular Hydrodynamic Joint MCMC & 5-Model Benchmark")
    print("=" * 96)
    s1_eps = s1_summary["epochs"]
    ep3 = all_epochs[:3]
    ep4 = all_epochs[:4]

    m0_4ep, flat_m0, dl_stat_m0, dl_tot_m0, h0_m0 = run_joint_hydro_model(
        ep4, "M0_Baseline_1to4d", s1_eps, n_walkers=128, n_steps=16000, burn_in=8000, thin=10
    )
    np.save(os.path.join(OUT_DIR, "flat_M0_Joint4Epoch.npy"), flat_m0)
    np.save(os.path.join(OUT_DIR, "dl_M0_stat_samples.npy"), dl_stat_m0)
    np.save(os.path.join(OUT_DIR, "dl_M0_total_samples.npy"), dl_tot_m0)
    np.save(os.path.join(OUT_DIR, "h0_M0_joint_samples.npy"), h0_m0)

    j3_ep, _, _, _, _ = run_joint_hydro_model(ep3, "Joint_3Epoch_1to3d", s1_eps, n_walkers=128, n_steps=12000, burn_in=6000, thin=10)
    m1, _, _, _, _ = run_joint_hydro_model(ep4, "M1_Stratified", s1_eps, n_walkers=128, n_steps=10000, burn_in=5000, thin=10)
    m2, _, _, _, _ = run_joint_hydro_model(ep4, "M2_OpacityEvol", s1_eps, n_walkers=128, n_steps=10000, burn_in=5000, thin=10)
    m3, _, _, _, _ = run_joint_hydro_model(ep4, "M3_FloorCapped", s1_eps, n_walkers=128, n_steps=10000, burn_in=5000, thin=10)
    m4, _, _, _, _ = run_joint_hydro_model(ep4, "M4_PowerLawTau", s1_eps, n_walkers=128, n_steps=10000, burn_in=5000, thin=10)

    bench_list = [m0_4ep, m1, m2, m3, m4]
    bic_min = min(x["BIC"] for x in bench_list)
    aic_min = min(x["AIC"] for x in bench_list)
    for x in bench_list:
        x["delta_BIC"] = float(x["BIC"] - bic_min)
        x["delta_AIC"] = float(x["AIC"] - aic_min)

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
def plot_spectrum_grid_with_residuals(epochs_data, s1_epochs, indices, title, out_name, ncols=2):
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

        sr_win = (w_d >= 7000.0) & (w_d <= 12000.0)
        ax.fill_between(w_d[sr_win], cont_d[sr_win], mod_d[sr_win], color="#F48FB1", alpha=0.28,
                        label=(r"$\mathrm{Sr\,II}$ Triplet Contribution" if k == 0 else None))
        ax.plot(w_d, f_d, color="#616161", lw=0.7, alpha=0.80, label=("VLT/X-shooter" if k == 0 else None))
        ax.plot(w_d, cont_d, color="#1976D2", ls="--", lw=1.4, label=(r"EATS Relativistic Continuum ($T'$)" if k == 0 else None))
        ax.plot(w_d, mod_d, color="#C2185B", lw=1.8, label=(r"Full-Rel Pure LTE $\mathrm{Sr\,II}$" if k == 0 else None))

        ymax = np.percentile(f_d[np.isfinite(f_d)], 99.2) * 1.18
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
            ax.legend(fontsize=7.5, loc="upper right", ncol=1)
            ax.text(0.03, 0.08, txt, transform=ax.transAxes, fontsize=8.0,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#BDBDBD", alpha=0.9))
        else:
            ax.text(0.97, 0.88, txt, transform=ax.transAxes, fontsize=8.0, ha="right", va="top",
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#BDBDBD", alpha=0.9))

        axr.axhline(0.0, color="black", lw=0.8, ls=":")
        axr.plot(ep["wave"], res_norm, ".", color="#424242", ms=1.2, alpha=0.55)
        axr.set_ylim(-3.5, 3.5)
        axr.set_yticks([-2, 0, 2])
        axr.set_xlabel(r"Rest Wavelength $\lambda\ [\mathrm{\AA}]$", fontsize=9.5)

    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.995)
    plt.savefig(os.path.join(FIG_DIR, out_name), dpi=300, bbox_inches="tight")
    plt.close(fig)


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
                    ax.hist(xi, bins=30, density=True, color="#64B5F6", alpha=0.5)
                ax.axvline(p50, color="#C62828", lw=1.2)
                ax.axvline(p16, color="#C62828", lw=0.9, ls="--")
                ax.axvline(p84, color="#C62828", lw=0.9, ls="--")
                ax.set_yticks([])
                ax.set_title(f"{labels[i]}\n${p50:.3g}^{{+{p84-p50:.2g}}}_{{-{p50-p16:.2g}}}$", fontsize=8.3)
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
    print("=" * 96)
    s1_eps = s1["epochs"]

    plot_spectrum_grid_with_residuals(
        all_epochs, s1_eps, [0, 1, 2, 3],
        r"Broadband Relativistic Spectral Synthesis — Photospheric Phase (+1.43d to +4.40d)",
        "Fig1A_Spectrum_Fit_Photospheric_1to4d.png", ncols=2
    )
    plot_spectrum_grid_with_residuals(
        all_epochs, s1_eps, [4, 5, 6, 7, 8, 9],
        r"Broadband Spectral Synthesis — Late-Time Transition & Pure LTE Breakdown (+5.40d to +10.40d)",
        "Fig1B_Spectrum_Fit_Late_5to10d.png", ncols=3
    )

    # Fig 2: 연속광 정규화 1um P-Cygni 라인 진화 스택
    fig, ax = plt.subplots(figsize=(8.6, 10.5), dpi=300)
    w_line = np.linspace(6500.0, 12800.0, 420)
    w_lt = torch.tensor(w_line, device=DEVICE, dtype=COMPUTE_DTYPE)
    cmap = plt.cm.plasma(np.linspace(0.08, 0.88, 10))
    for i, ep in enumerate(all_epochs):
        p = s1_eps[i]["parameters"]
        th = np.array([[p[nm]["median"] for nm in PARAM_NAMES]], dtype=np.float64)
        with torch.no_grad():
            _, cont_d_t, _ = planck_with_mod_batch_gpu(ep["wave_t"], th, profile_mode="exp", rel_mode="FullRel", use_nir=False)
            _, _, pcyg_t = planck_with_mod_batch_gpu(w_lt, th, profile_mode="exp", rel_mode="FullRel", use_nir=False)
        obs_norm = ep["flux"] / np.maximum(cont_d_t[0].cpu().numpy(), 1e-30)
        win = (ep["wave"] >= 6500.0) & (ep["wave"] <= 12800.0)
        off = (9 - i) * 1.15
        ax.axhline(1.0 + off, color="#E0E0E0", ls=":", lw=0.8)
        ax.plot(ep["wave"][win], obs_norm[win] + off, color="#9E9E9E", lw=0.75, alpha=0.8)
        ax.plot(w_line, pcyg_t[0].cpu().numpy() + off, color=cmap[i], lw=1.7)
        ax.text(6560, 1.12 + off, f"+{ep['days']:.2f}d ($\\mathrm{{trans}}={p['trans']['median']:.2f}$)", fontsize=8.5, fontweight="bold", color=cmap[i])

    ax.axvline(LAM_SR_10327_AA, color="#1565C0", ls="--", lw=1.2, label=r"$\mathrm{Sr\,II}\ 10327\,\mathrm{\AA}$ (Rest)")
    ax.axvline(10833.31, color="#2E7D32", ls="-.", lw=1.2, label=r"$\mathrm{He\,I}\ 10833\,\mathrm{\AA}$ (Rest)")
    ax.set_xlim(6500, 12800)
    ax.set_ylim(0.3, 12.6)
    ax.set_xlabel(r"Rest Wavelength $\lambda\ [\mathrm{\AA}]$", fontsize=11)
    ax.set_ylabel(r"Continuum-Normalized Flux $F_\lambda / F_{\mathrm{cont}} + \mathrm{Offset}$", fontsize=11)
    ax.set_title(r"Evolution of the $1\,\mu\mathrm{m}$ P-Cygni Profile across Ten Epochs (+1.43d to +10.40d)", fontsize=12, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "Fig2_Normalized_Line_Profiles_10Epochs.png"), dpi=300)
    plt.close(fig)

    # Fig 3: 10-에포크 물리 파라미터 진화 (6패널)
    days_all = np.array([e["days"] for e in s1_eps])
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.8), dpi=300)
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
    axes[0, 0].legend(fontsize=8.5)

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
    axes[0, 2].legend(fontsize=7.6)

    tr = np.array([max(e["parameters"]["trans"]["median"], 1e-3) for e in s1_eps])
    axes[1, 0].plot(days_all, tr, "o-", color="#6A1B9A", ms=5, lw=1.6)
    axes[1, 0].axhline(1.0, color="#2E7D32", ls="--", lw=1.2, label=r"Pure Scattering ($\mathrm{trans}=1$)")
    if np.isfinite(s1["t_eq_trans1_days"]):
        axes[1, 0].axvline(s1["t_eq_trans1_days"], color="#2E7D32", ls=":", lw=1.2)
        axes[1, 0].text(s1["t_eq_trans1_days"] + 0.15, 1.35, f"$t_{{\\mathrm{{eq}}}}=+{s1['t_eq_trans1_days']:.2f}\\,\\mathrm{{d}}$", fontsize=8.5, color="#1B5E20")
    axes[1, 0].set_yscale("log"); axes[1, 0].set_ylabel(r"Emission Factor $\mathrm{trans}$"); axes[1, 0].set_xlabel("Time Since Merger [days]")
    axes[1, 0].set_title("(d) Radiative Regime Transition"); axes[1, 0].legend(fontsize=8)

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

    fig.suptitle(r"Ten-Epoch Parameter Evolution & Validity Domain of Pure LTE $\mathrm{Sr\,II}$", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "Fig3_Parameter_Time_Evolution_10Epochs.png"), dpi=300)
    plt.close(fig)

    # Fig 4: 3단계 상대론적 오차 분해 (궤적 + 편향률 플롯, 막대그래프 배제)
    ep_labels_4 = [all_epochs[i]["label"] for i in range(4)]
    d4 = days_all[:4]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), dpi=300)
    styles = {
        "Classical": ("o--", "#607D8B", "Model A: Classical (Non-Rel Cont. + Planar Line)"),
        "SemiRel":   ("s-.", "#FB8C00", "Model B: Semi-Rel (EATS Cont. + Planar Line)"),
        "FullRel":   ("D-",  "#C2185B", "Model C: Full-Rel (EATS Cont. + Curved EFS + LTT)"),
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
    axes[1, 0].plot(d4, 100.0 * (T_clas - T_full) / T_full, "o--", color="#607D8B", lw=1.8, ms=6.5, label=r"$\Delta_1$: Classical vs Full-Rel")
    axes[1, 0].plot(d4, 100.0 * (T_semi - T_full) / T_full, "s-.", color="#FB8C00", lw=1.8, ms=6.5, label=r"$\Delta_2$: Semi-Rel vs Full-Rel")
    axes[1, 0].axhline(0.0, color="black", ls=":", lw=1.0)
    axes[1, 0].set_ylabel(r"Fractional Temperature Bias $\Delta T' / T'_{\mathrm{Full}}\ [\%]$")
    axes[1, 0].set_xlabel("Time Since Merger [days]")
    axes[1, 0].set_title(r"(c) Continuum Relativistic Temperature Bias ($\Delta_1$)")
    axes[1, 0].legend(fontsize=8.5); axes[1, 0].grid(True, ls=":", alpha=0.4)

    v_full = np.array([s2[l]["FullRel"]["parameters"]["vphot"]["median"] for l in ep_labels_4])
    v_clas = np.array([s2[l]["Classical"]["parameters"]["vphot"]["median"] for l in ep_labels_4])
    v_semi = np.array([s2[l]["SemiRel"]["parameters"]["vphot"]["median"] for l in ep_labels_4])
    axes[1, 1].plot(d4, 100.0 * (v_clas - v_full) / v_full, "o--", color="#607D8B", lw=1.8, ms=6.5, label=r"Classical vs Full-Rel")
    axes[1, 1].plot(d4, 100.0 * (v_semi - v_full) / v_full, "s-.", color="#FB8C00", lw=1.8, ms=6.5, label=r"$\Delta_2$: Semi-Rel vs Full-Rel (Curved EFS + LTT)")
    axes[1, 1].axhline(0.0, color="black", ls=":", lw=1.0)
    axes[1, 1].set_ylabel(r"Fractional Velocity Bias $\Delta v_{\mathrm{phot}} / v_{\mathrm{Full}}\ [\%]$")
    axes[1, 1].set_xlabel("Time Since Merger [days]")
    axes[1, 1].set_title(r"(d) Curved EFS & LTT Kinematic Bias ($\Delta_2$)")
    axes[1, 1].legend(fontsize=8.5); axes[1, 1].grid(True, ls=":", alpha=0.4)

    axes[0, 0].set_ylabel(r"Inferred Temperature $T'\ [\mathrm{K}]$"); axes[0, 0].set_title("(a) Comoving Temperature across Ablation Stages")
    axes[0, 0].legend(fontsize=8); axes[0, 0].grid(True, ls=":", alpha=0.4)
    axes[0, 1].set_ylabel(r"Inferred Photospheric Velocity $v_{\mathrm{phot}}\ [c]$"); axes[0, 1].set_title("(b) Photospheric Velocity across Ablation Stages")
    axes[0, 1].legend(fontsize=8); axes[0, 1].grid(True, ls=":", alpha=0.4)

    fig.suptitle("Three-Stage Relativistic Radiative-Transfer Bias Decomposition", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "Fig4_Relativistic_Ablation_Bias.png"), dpi=300)
    plt.close(fig)

    # Fig 5: 유체역학 후퇴 궤적 (1sigma/2sigma 밴드) + 5대 모델 AIC/BIC & D_L 비교 (v_ref 완전 배제)
    flat_m0 = np.load(os.path.join(OUT_DIR, "flat_M0_Joint4Epoch.npy"))
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=300)

    ax = axes[0]
    t_grid = np.linspace(1.32, 4.60, 150)
    rng = np.random.default_rng(42)
    idx_b = rng.choice(len(flat_m0), size=min(2000, len(flat_m0)), replace=False)
    v_curves = flat_m0[idx_b, 1:2] * (t_grid[None, :] / d4[0]) ** (-2.0 / (flat_m0[idx_b, 2:3] - 1.0))
    v_p02, v_p16, v_p50, v_p84, v_p98 = np.percentile(v_curves, [2.5, 16, 50, 84, 97.5], axis=0)
    ax.fill_between(t_grid, v_p02, v_p98, color="#F48FB1", alpha=0.22, label=r"Joint M0 $2\sigma$ Band")
    ax.fill_between(t_grid, v_p16, v_p84, color="#E91E63", alpha=0.35, label=r"Joint M0 $1\sigma$ Band")
    ax.plot(t_grid, v_p50, color="#AD1457", lw=2.2,
            label=rf"Non-Circular Joint M0 ($v_0={m0['v0_c']['median']:.3f}c,\ n={m0['n_dens']['median']:.2f}$)")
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
    y_pos = np.arange(len(rows_b))[::-1]
    for y, (name, item) in zip(y_pos, rows_b):
        dl_st = item["D_L_stat_Mpc"]
        dl_tt = item["D_L_total_Mpc"]
        col = "#C2185B" if "M0:" in name else "#37474F"
        ax.errorbar(dl_tt["median"], y, xerr=[[dl_tt["err_minus"]], [dl_tt["err_plus"]]], fmt="none", ecolor=col, elinewidth=1.1, alpha=0.45)
        ax.errorbar(dl_st["median"], y, xerr=[[dl_st["err_minus"]], [dl_st["err_plus"]]], fmt="o", color=col, ecolor=col, ms=7, lw=2.4, capsize=3.5)
        dbic_str = f"$\\Delta\\mathrm{{BIC}}={item['delta_BIC']:+.1f}$" if "delta_BIC" in item else f"$\\chi^2_\\nu={item['joint_red_chi2']:.2f}$"
        ax.text(dl_tt["median"] + dl_tt["err_plus"] + 0.6, y, dbic_str, va="center", fontsize=8.2, color=col, fontweight=("bold" if "M0:" in name else "normal"))

    ax.set_yticks(y_pos); ax.set_yticklabels([r[0] for r in rows_b], fontsize=8.8)
    ax.set_xlabel(r"Luminosity Distance $D_L\ [\mathrm{Mpc}]$ (Thick: Stat / Thin: Stat+Sys)", fontsize=10.2)
    ax.set_title(r"(b) Recession Model Selection ($\Delta\mathrm{BIC}$) & Distance Consistency", fontsize=11.5, fontweight="bold")
    ax.set_xlim(28, 63); ax.grid(True, axis="x", ls=":", alpha=0.38); ax.legend(fontsize=8, loc="lower left")

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "Fig5_NonCircular_Joint_EPM_Hydrodynamics.png"), dpi=300)
    plt.close(fig)

    # Fig 6: H0 우주론 제약 — 상단 Smooth KDE 곡선 + 하단 Forest/Whisker 비교 플롯 (v_ref 완전 배제)
    h0_m0_samp = np.load(os.path.join(OUT_DIR, "h0_M0_joint_samples.npy"))
    h0_ob1_samp = np.load(os.path.join(OUT_DIR, "h0_ob1_single_samples.npy"))

    fig = plt.figure(figsize=(10.5, 8.6), dpi=300)
    gs = gridspec.GridSpec(2, 1, height_ratios=[1.15, 1.35], hspace=0.22)

    ax1 = fig.add_subplot(gs[0])
    h_grid = np.linspace(52.0, 86.0, 500)
    ax1.axvspan(67.4 - 0.5, 67.4 + 0.5, color="#7E57C2", alpha=0.25, label=r"Planck 2018 CMB ($67.4\pm0.5$)")
    ax1.axvspan(73.04 - 1.04, 73.04 + 1.04, color="#FFA726", alpha=0.25, label=r"SH0ES 2022 ($73.04\pm1.04$)")

    for arr, col, ls, lw, lab_prefix in [
        (h0_m0_samp, "#C2185B", "-",  2.4, "Non-Circular Joint M0 (1–4d, Stat+Sys)"),
        (h0_ob1_samp, "#00897B", "--", 1.9, "Single-Epoch Full-Rel (+1.43d, Stat+Sys)"),
    ]:
        st = summarize_array(arr)
        kde = gaussian_kde(arr)
        y = kde(h_grid)
        ax1.plot(h_grid, y, color=col, ls=ls, lw=lw,
                 label=rf"{lab_prefix}: $H_0 = {st['median']:.1f}^{{+{st['err_plus']:.1f}}}_{{-{st['err_minus']:.1f}}}$")
        ax1.fill_between(h_grid, 0.0, y, color=col, alpha=(0.18 if ls == "-" else 0.10))
        if ls == "-":
            ax1.axvline(st["median"], color=col, ls="-", lw=1.0, alpha=0.7)

    ax1.set_xlim(54, 84)
    ax1.set_ylim(bottom=0.0)
    ax1.set_ylabel("Posterior Probability Density", fontsize=10.5)
    ax1.set_title("(a) Smooth Posterior Distributions of $H_0$ from Non-Circular Relativistic Kilonova EPM", fontsize=11.3, fontweight="bold")
    ax1.grid(True, ls=":", alpha=0.35)
    ax1.legend(fontsize=8.5, loc="upper right")

    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax2.axvspan(67.4 - 0.5, 67.4 + 0.5, color="#7E57C2", alpha=0.20)
    ax2.axvspan(73.04 - 1.04, 73.04 + 1.04, color="#FFA726", alpha=0.20)

    h0_m0_st = m0["H0_total_km_s_Mpc"]
    h0_ob1_st = s1["single_OB1_FullRel_EPM"]["H0_total_km_s_Mpc"]
    p2_m0, p98_m0 = np.percentile(h0_m0_samp, [2.5, 97.5])
    p2_ob1, p98_ob1 = np.percentile(h0_ob1_samp, [2.5, 97.5])

    lit_rows = [
        ("This Work: Non-Circular Joint M0 (1–4d)", h0_m0_st["median"], h0_m0_st["err_minus"], h0_m0_st["err_plus"], h0_m0_st["median"] - p2_m0, p98_m0 - h0_m0_st["median"], "#C2185B", "D", True),
        ("This Work: Single-Epoch Full-Rel (+1.43d)", h0_ob1_st["median"], h0_ob1_st["err_minus"], h0_ob1_st["err_plus"], h0_ob1_st["median"] - p2_ob1, p98_ob1 - h0_ob1_st["median"], "#00897B", "s", False),
        ("Sneppen et al. (2023a, Nature; 1–2d)", 65.6, 3.4, 3.4, 6.8, 6.8, "#455A64", "o", False),
        ("Sneppen et al. (2023b, A&A; 1–2d)", 67.0, 3.6, 3.6, 7.2, 7.2, "#455A64", "o", False),
        ("GW170817 Standard Siren (Abbott+ 2017)", 70.0, 8.0, 12.0, 14.0, 24.0, "#5D4037", "^", False),
        ("GW170817 + VLBI Jet (Hotokezaka+ 2019)", 68.9, 4.5, 4.6, 9.0, 9.2, "#5D4037", "^", False),
        ("Planck 2018 CMB (Flat $\\Lambda$CDM)", 67.4, 0.5, 0.5, 1.0, 1.0, "#5E35B1", "P", False),
        ("SH0ES 2022 (Cepheids + SNe Ia)", 73.04, 1.04, 1.04, 2.08, 2.08, "#EF6C00", "P", False),
    ]
    ys = np.arange(len(lit_rows))[::-1]
    for y, (lbl, med, em1, ep1, em2, ep2, col, mk, bold) in zip(ys, lit_rows):
        ax2.errorbar(med, y, xerr=[[em2], [ep2]], fmt="none", ecolor=col, elinewidth=1.1, alpha=0.45, capsize=0)
        ax2.errorbar(med, y, xerr=[[em1], [ep1]], fmt=mk, color=col, ecolor=col, elinewidth=2.6, ms=(7.5 if bold else 6.0), capsize=3.5, zorder=5)
        ax2.text(83.6, y, rf"${med:.1f}^{{+{ep1:.1f}}}_{{-{em1:.1f}}}$", va="center", ha="right",
                 fontsize=8.5, color=col, fontweight=("bold" if bold else "normal"))

    ax2.set_yticks(ys)
    ax2.set_yticklabels([r[0] for r in lit_rows], fontsize=9.0)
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
    plot_corner_smooth(glob_samp, glob_labels, "Non-Circular Hydrodynamic Joint MCMC (M0) — Global Posteriors", "Fig8_Corner_Joint_4Epoch_Global.png")

    # LaTeX 표 생성
    tex_lines = [
        "% Auto-generated LaTeX Summary Rows from Paper1_Final_Pipeline (EATS + NIST LTE Sr II)",
        "% Columns: Phase | T' | N_29 | v_phot | v_trough | v_e | trans | sig_sys(%) | DL_phot(stat) | RedChi2",
    ]
    for e in s1_eps:
        p = e["parameters"]
        tex_lines.append(
            f"+{e['days']:.2f} & ${p['T_prime']['median']:.0f} \\pm {p['T_prime']['sigma']:.0f}$ & "
            f"${p['N_29']['median']:.3f}$ & ${p['vphot']['median']:.3f} \\pm {p['vphot']['sigma']:.3f}$ & "
            f"${e['v_trough']['median']:.3f} \\pm {e['v_trough']['sigma']:.3f}$ & "
            f"${p['ve']['median']:.3f}$ & ${p['trans']['median']:.2f}$ & "
            f"${p['sig_sys']['median']*100:.1f}$ & ${e['DL_phot']['median']:.2f} \\pm {e['DL_phot']['sigma']:.2f}$ & "
            f"${e['red_chi2']:.2f}$ \\\\"
        )
    tex_lines.append("\n% Stage 3 Model Benchmark (M0-M4):")
    for mc, item in s3["model_benchmark"].items():
        dls = item["D_L_stat_Mpc"]
        dlt = item["D_L_total_Mpc"]
        h0 = item["H0_total_km_s_Mpc"]
        tex_lines.append(
            f"{mc} & {item['ndim']} & {item['joint_red_chi2']:.3f} & "
            f"{item['delta_BIC']:+.1f} & ${dls['median']:.2f}^{{+{dls['err_plus']:.2f}}}_{{-{dls['err_minus']:.2f}}}$ & "
            f"${dlt['median']:.2f}^{{+{dlt['err_plus']:.2f}}}_{{-{dlt['err_minus']:.2f}}}$ & "
            f"${h0['median']:.2f}^{{+{h0['err_plus']:.2f}}}_{{-{h0['err_minus']:.2f}}}$ & "
            f"${item['v0_c']['median']:.4f}$ & ${item['n_dens']['median']:.2f}$ & {item['max_Rhat']:.3f} \\\\"
        )

    with open(os.path.join(OUT_DIR, "paper1_generated_tables.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex_lines) + "\n")

    print(f"  [완료] 도판 9종 및 LaTeX 표 저장 완료: {FIG_DIR}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plots-only", action="store_true", help="기존 JSON/NPY를 읽어 Stage 4 도판만 재생성")
    args = parser.parse_args()

    all_epochs = [load_epoch_data(cfg) for cfg in PHASES_CONFIG]

    if args.plots_only:
        with open(os.path.join(OUT_DIR, "stage1_10epochs_summary.json")) as f: s1 = json.load(f)
        with open(os.path.join(OUT_DIR, "stage2_ablation_summary.json")) as f: s2 = json.load(f)
        with open(os.path.join(OUT_DIR, "stage3_joint_noncircular_summary.json")) as f: s3 = json.load(f)
    else:
        s1, s2 = run_stage1_and_stage2(all_epochs)
        s3 = run_stage3(all_epochs, s1)

    generate_all_figures_and_tables(all_epochs, s1, s2, s3)
    print("\n>>> [전체 파이프라인 정상 완료]")


if __name__ == "__main__":
    main()
