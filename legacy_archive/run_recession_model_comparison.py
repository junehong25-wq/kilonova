#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
광구 후퇴 법칙(Photospheric Recession Law) 6대 경쟁 모델 정량 검증 파이프라인
- M0  : Baseline Single Power-Law (1-4d, v_cont = v_line)
- M0b : Baseline Single Power-Law (1-3d, Day 4 He I 오염 제외)
- M1  : Stratified Power-Law (v_line = eta * v_cont, 선-연속광 층화 분리)
- M2  : Opacity-Evolving Power-Law (kappa ~ T'^xi, 재결합 불투명도 진화)
- M3  : Floor-Capped Power-Law (v_phot = max(v_floor, v0*(t/t0)^-k))
- M4  : Non-Parametric Tau-Weighted Joint EPM (시간 함수 미가정, <v>_tau 결합)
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
import emcee

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config.settings import (
    PHASES_CONFIG, C_CGS, MPC_TO_CM,
    CEN1_AA, SIG1_AA, CEN2_AA, SIG2_AA,
    Z_COSMIC_MEAN, Z_COSMIC_ERR, Q0_DECEL
)
from src.continuum import (
    DEVICE, COMPUTE_DTYPE, ACCUM_DTYPE,
    calc_relativistic_blackbody_batch_gpu
)
from src.models import planck_with_mod_batch_gpu, calc_combined_pcygni_batch_gpu

warnings.filterwarnings("ignore")

OUT_DIR = os.path.join(PROJECT_ROOT, "output_results", "Recession_Model_Comparison")
CACHE_DIR = os.path.join(OUT_DIR, "data_cache")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "stix",
    "axes.linewidth": 1.1,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
})


def load_spectrum_clean(url, filename):
    local_path = os.path.join(CACHE_DIR, filename)
    if not os.path.exists(local_path):
        for sdir in [
            "output_results/Paper1_Final_Pipeline/data_cache",
            "output_results/Ablation_Relativistic_PureLTE",
            "output_results/Joint_NonCircular_PureLTE_EPM",
            "output_results/GPU_10Epoch_Relativistic_PureLTE_SrII",
        ]:
            cand = os.path.join(PROJECT_ROOT, sdir, filename)
            if os.path.exists(cand):
                shutil.copy(cand, local_path)
                break
        if not os.path.exists(local_path):
            ctx = ssl.create_default_context()
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, context=ctx) as resp, open(local_path, "wb") as out_f:
                out_f.write(resp.read())

    df = pd.read_csv(local_path, sep=r"\s+", comment="#", header=None, on_bad_lines="skip")
    w = pd.to_numeric(df[0], errors="coerce").values
    f = pd.to_numeric(df[1], errors="coerce").values
    e = pd.to_numeric(df[3], errors="coerce").values
    ok = ~np.isnan(w) & ~np.isnan(f) & ~np.isnan(e) & (f > 0)
    w, f, e = w[ok], f[ok], e[ok]
    if w.max() < 3000:
        w = w * 10.0

    mask = (
        (w >= 3800.0) & (w <= 21500.0)
        & ~((w > 13100.0) & (w < 14400.0))
        & ~((w > 17550.0) & (w < 19200.0))
        & ~((w > 5330.0) & (w < 5740.0))
    )
    return w[mask], f[mask], e[mask]


@torch.no_grad()
def forward_decoupled_batch_gpu(wave_aa_t, T_p, N_29, vmax, vline, vcont, tau, trans, ve, amp1, amp2, days):
    """연속광 광구 속도(vcont)와 선 형성층 내측 속도(vline)를 분리하여 합성하는 순방향 커널"""
    th_c = torch.as_tensor(np.column_stack([T_p, vcont]), device=DEVICE, dtype=COMPUTE_DTYPE)
    cont_unit = calc_relativistic_blackbody_batch_gpu(wave_aa_t, th_c[:, 0], th_c[:, 1])
    N_t = torch.as_tensor(N_29, device=DEVICE, dtype=COMPUTE_DTYPE)
    cont_flux = (N_t[:, None] * 1e-29) * cont_unit

    th_l = torch.as_tensor(np.column_stack([vmax, vline, tau, trans, ve, amp1, amp2]), device=DEVICE, dtype=COMPUTE_DTYPE)
    pcyg_mod = calc_combined_pcygni_batch_gpu(
        wave_aa_t, th_l[:, 0], th_l[:, 1], th_l[:, 2], th_l[:, 3], th_l[:, 4], days, use_nlte=False
    )
    w_row = wave_aa_t[None, :]
    nir_mod = (
        1.0
        + th_l[:, 5:6] * torch.exp(-0.5 * ((w_row - CEN1_AA) / SIG1_AA) ** 2)
        + th_l[:, 6:7] * torch.exp(-0.5 * ((w_row - CEN2_AA) / SIG2_AA) ** 2)
    )
    return cont_flux * pcyg_mod * nir_mod


def compute_split_rhat(chain_3d):
    n_steps, n_walkers, ndim = chain_3d.shape
    half = n_steps // 2
    split = np.concatenate([chain_3d[:half], chain_3d[half:2 * half]], axis=1)
    chain_means = np.mean(split, axis=0)
    chain_vars = np.var(split, axis=0, ddof=1)
    W = np.mean(chain_vars, axis=0)
    B = half * np.var(chain_means, axis=0, ddof=1)
    var_hat = ((half - 1.0) / half) * W + (1.0 / half) * B
    rhat = np.sqrt(np.maximum(var_hat, 1e-30) / np.maximum(W, 1e-30))
    return float(np.max(rhat))


def h0_samples_from_dl(dl_samples):
    rng = np.random.default_rng(2026)
    z_samp = rng.normal(Z_COSMIC_MEAN, Z_COSMIC_ERR, size=len(dl_samples))
    c_kms = C_CGS * 1e-5
    cosmo_corr = 1.0 + 0.5 * (1.0 - Q0_DECEL) * z_samp
    return (c_kms * z_samp / dl_samples) * cosmo_corr


def qstats(arr):
    p16, p50, p84 = np.percentile(arr, [16, 50, 84])
    return {
        "median": float(p50),
        "p16": float(p16),
        "p84": float(p84),
        "err_minus": float(p50 - p16),
        "err_plus": float(p84 - p50),
        "sigma": float(0.5 * (p84 - p16)),
    }


def prepare_epochs(n_epochs=4):
    ep_data = []
    for p_cfg in PHASES_CONFIG[:n_epochs]:
        w_fit, f_fit, e_fit = load_spectrum_clean(p_cfg["url"], p_cfg["filename"])
        eff_err = np.maximum(e_fit, 0.05 * np.abs(f_fit))
        step = max(1, len(w_fit) // 1200)
        x_f, y_f, err_f = w_fit[::step], f_fit[::step], eff_err[::step]
        ep_data.append({
            "label": p_cfg["label"],
            "days": float(p_cfg["days"]),
            "bounds": p_cfg["bounds"],
            "init": p_cfg["init_guess"],
            "wave_t": torch.tensor(x_f, device=DEVICE, dtype=COMPUTE_DTYPE),
            "flux_t": torch.tensor(y_f, device=DEVICE, dtype=COMPUTE_DTYPE),
            "err_t": torch.tensor(err_f, device=DEVICE, dtype=COMPUTE_DTYPE),
            "n_pix": int(len(x_f)),
        })
    return ep_data


def run_single_model(model_key, title, n_walkers=128, n_steps=12000, burn_in=6000):
    t0 = time.time()
    n_ep = 3 if model_key == "M0b_Baseline_1to3d" else 4
    ep_data = prepare_epochs(n_ep)
    t0_days = ep_data[0]["days"]
    tot_pix = sum(e["n_pix"] for e in ep_data)

    # 모델별 전역 파라미터 정의
    if model_key in ["M0_Baseline_1to4d", "M0b_Baseline_1to3d"]:
        g_low = [0.55, 0.24, 2.5]
        g_high = [1.05, 0.35, 11.0]
        g_init = [0.720, 0.280, 5.30]
    elif model_key == "M1_Stratified_1to4d":
        # [theta0_1e11, v0_cont, n_dens, eta_strat]
        g_low = [0.55, 0.21, 2.5, 0.85]
        g_high = [1.05, 0.34, 11.0, 1.45]
        g_init = [0.720, 0.262, 5.20, 1.08]
    elif model_key == "M2_OpacityEvol_1to4d":
        # [theta0_1e11, v0, n_dens, xi_opacity]
        g_low = [0.55, 0.22, 2.5, -1.0]
        g_high = [1.05, 0.35, 11.0, 4.0]
        g_init = [0.720, 0.275, 5.50, 0.50]
    elif model_key == "M3_FloorCapped_1to4d":
        # [theta0_1e11, v0, n_dens, v_floor]
        g_low = [0.55, 0.22, 2.5, 0.06]
        g_high = [1.05, 0.35, 11.0, 0.22]
        g_init = [0.720, 0.278, 5.20, 0.14]
    elif model_key == "M4_NonParam_TauMean":
        # [D_L_Mpc] + 에포크별 [T', v_phot, dv_max, tau, trans, ve, amp1, amp2]
        g_low = [28.0]
        g_high = [65.0]
        g_init = [43.5]
    else:
        raise ValueError(model_key)

    n_glob = len(g_init)
    low_list, high_list, init_list = list(g_low), list(g_high), list(g_init)

    for ed in ep_data:
        b, g = ed["bounds"], ed["init"]
        if model_key == "M4_NonParam_TauMean":
            low_list += [b[0][0], b[3][0], 0.03, b[4][0], b[5][0], b[6][0], b[7][0], b[8][0]]
            high_list += [b[0][1], b[3][1], 0.32, b[4][1], b[5][1], b[6][1], b[7][1], b[8][1]]
            init_list += [g[0], g[3], np.clip(g[2] - g[3], 0.06, 0.22), g[4], max(b[5][0] + 0.01, g[5]), g[6], g[7], g[8]]
        else:
            low_list += [b[0][0], 0.03, b[4][0], b[5][0], b[6][0], b[7][0], b[8][0]]
            high_list += [b[0][1], 0.32, b[4][1], b[5][1], b[6][1], b[7][1], b[8][1]]
            init_list += [g[0], np.clip(g[2] - g[3], 0.06, 0.22), g[4], max(b[5][0] + 0.01, g[5]), g[6], g[7], g[8]]

    low_b = np.array(low_list, dtype=np.float64)
    high_b = np.array(high_list, dtype=np.float64)
    spans = high_b - low_b
    center = np.array(init_list, dtype=np.float64)
    ndim = len(center)
    ep_stride = 8 if model_key == "M4_NonParam_TauMean" else 7

    def eval_ep_kinematics(safe_2d):
        B = safe_2d.shape[0]
        if model_key == "M4_NonParam_TauMean":
            dl_mpc = safe_2d[:, 0]
            valid = np.ones(B, dtype=bool)
            kin_list = []
            for k, ed in enumerate(ep_data):
                off = n_glob + ep_stride * k
                Tp = safe_2d[:, off]
                vp_line = safe_2d[:, off + 1]
                dv = safe_2d[:, off + 2]
                vmax = vp_line + dv
                tau, trans, ve = safe_2d[:, off + 3], safe_2d[:, off + 4], safe_2d[:, off + 5]
                amp1, amp2 = safe_2d[:, off + 6], safe_2d[:, off + 7]
                x = dv / np.maximum(ve, 1e-6)
                v_cont = vp_line + np.where(x < 1e-3, 0.5 * dv, ve - dv / np.expm1(np.minimum(x, 500.0)))
                r_cm = v_cont * C_CGS * (ed["days"] * 86400.0)
                N29 = ((r_cm / (dl_mpc * MPC_TO_CM)) ** 2) * 1e22
                valid &= (vmax <= 0.65)
                kin_list.append((Tp, N29, vmax, vp_line, v_cont, tau, trans, ve, amp1, amp2))
            return dl_mpc, valid, kin_list

        theta0 = safe_2d[:, 0] * 1e-11
        v0 = safe_2d[:, 1]
        n_dens = safe_2d[:, 2]
        k_exp = 2.0 / (n_dens - 1.0)
        dl_mpc = (v0 * C_CGS * (t0_days * 86400.0) / theta0) / MPC_TO_CM
        valid = (dl_mpc >= 25.0) & (dl_mpc <= 75.0)

        T0_arr = safe_2d[:, n_glob]
        kin_list = []
        for k, ed in enumerate(ep_data):
            off = n_glob + ep_stride * k
            rt = ed["days"] / t0_days
            Tp = safe_2d[:, off]
            dv = safe_2d[:, off + 1]
            tau, trans, ve = safe_2d[:, off + 2], safe_2d[:, off + 3], safe_2d[:, off + 4]
            amp1, amp2 = safe_2d[:, off + 5], safe_2d[:, off + 6]

            if model_key in ["M0_Baseline_1to4d", "M0b_Baseline_1to3d"]:
                v_cont = v0 * (rt ** (-k_exp))
                v_line = v_cont
            elif model_key == "M1_Stratified_1to4d":
                eta = safe_2d[:, 3]
                v_cont = v0 * (rt ** (-k_exp))
                v_line = eta * v_cont
            elif model_key == "M2_OpacityEvol_1to4d":
                xi = safe_2d[:, 3]
                v_cont = v0 * (rt ** (-k_exp)) * ((Tp / np.maximum(T0_arr, 500.0)) ** (xi / (n_dens - 1.0)))
                v_line = v_cont
            elif model_key == "M3_FloorCapped_1to4d":
                v_fl = safe_2d[:, 3]
                v_cont = np.maximum(v_fl, v0 * (rt ** (-k_exp)))
                v_line = v_cont

            vmax = v_line + dv
            r_cm = v_cont * C_CGS * (ed["days"] * 86400.0)
            N29 = ((r_cm / (dl_mpc * MPC_TO_CM)) ** 2) * 1e22
            valid &= (v_cont >= 0.05) & (v_line >= 0.05) & (vmax <= 0.65)
            kin_list.append((Tp, N29, vmax, v_line, v_cont, tau, trans, ve, amp1, amp2))

        return dl_mpc, valid, kin_list

    def log_prob_vec(theta_2d):
        in_b = np.all((theta_2d >= low_b[None, :]) & (theta_2d <= high_b[None, :]), axis=1)
        if not np.any(in_b):
            return np.full(theta_2d.shape[0], -np.inf, dtype=np.float64)
        safe = np.where(in_b[:, None], theta_2d, center[None, :])
        _, valid, kin_list = eval_ep_kinematics(safe)
        valid &= in_b

        tot_chi2 = np.zeros(theta_2d.shape[0], dtype=np.float64)
        for k, ed in enumerate(ep_data):
            Tp, N29, vmax, v_line, v_cont, tau, trans, ve, amp1, amp2 = kin_list[k]
            if model_key == "M1_Stratified_1to4d":
                mod_t = forward_decoupled_batch_gpu(
                    ed["wave_t"], Tp, N29, vmax, v_line, v_cont, tau, trans, ve, amp1, amp2, ed["days"]
                )
            else:
                th9 = np.column_stack([Tp, N29, vmax, v_line, tau, trans, ve, amp1, amp2])
                mod_t, _, _ = planck_with_mod_batch_gpu(ed["wave_t"], th9, ed["days"], use_nlte=False)
            tot_chi2 += torch.sum(((ed["flux_t"][None, :] - mod_t) / ed["err_t"][None, :]).to(ACCUM_DTYPE) ** 2, dim=1).cpu().numpy()

        ll = -0.5 * tot_chi2
        return np.where(valid & np.isfinite(ll), ll, -np.inf)

    print(f"\n>>> [{model_key}] {title} (ndim={ndim}, N_pix={tot_pix}) 샘플링 시작...")
    rng = np.random.default_rng(2026)
    pos = np.clip(center[None, :] + 0.012 * spans[None, :] * rng.standard_normal((n_walkers, ndim)), low_b + 1e-4 * spans, high_b - 1e-4 * spans)
    sampler = emcee.EnsembleSampler(
        n_walkers, ndim, log_prob_vec, vectorize=True,
        moves=[(emcee.moves.DEMove(), 0.75), (emcee.moves.DESnookerMove(), 0.25)]
    )
    sampler.run_mcmc(pos, n_steps, progress=True)
    post = sampler.get_chain(discard=burn_in, thin=10)
    max_rhat = compute_split_rhat(post)
    flat = post.reshape(-1, ndim)
    np.save(os.path.join(OUT_DIR, f"samples_{model_key}.npy"), flat)

    # 사후 중앙값 기준 적합도 및 AIC / BIC 계산
    med = np.median(flat, axis=0)
    _, _, kin_med = eval_ep_kinematics(med[None, :])
    tot_chi2 = 0.0
    ep_out = []
    for k, ed in enumerate(ep_data):
        Tp, N29, vmax, v_line, v_cont, tau, trans, ve, amp1, amp2 = [x[0] for x in kin_med[k]]
        if model_key == "M1_Stratified_1to4d":
            mod_t = forward_decoupled_batch_gpu(
                ed["wave_t"], np.array([Tp]), np.array([N29]), np.array([vmax]),
                np.array([v_line]), np.array([v_cont]), np.array([tau]),
                np.array([trans]), np.array([ve]), np.array([amp1]), np.array([amp2]), ed["days"]
            )[0]
        else:
            th9 = np.array([[Tp, N29, vmax, v_line, tau, trans, ve, amp1, amp2]])
            mod_t = planck_with_mod_batch_gpu(ed["wave_t"], th9, ed["days"], use_nlte=False)[0]
        c2 = float(torch.sum(((ed["flux_t"][None, :] - mod_t) / ed["err_t"][None, :]).to(ACCUM_DTYPE) ** 2).item())
        tot_chi2 += c2
        ep_out.append({
            "label": ed["label"],
            "days": ed["days"],
            "T_prime": float(Tp),
            "v_cont": float(v_cont),
            "v_line": float(v_line),
            "v_max": float(vmax),
            "N_29": float(N29),
            "tau": float(tau),
            "trans": float(trans),
            "red_chi2": float(c2 / max(1, ed["n_pix"] - ep_stride)),
        })

    dl_all, _, _ = eval_ep_kinematics(flat)
    h0_all = h0_samples_from_dl(dl_all)
    red_chi2 = tot_chi2 / max(1, tot_pix - ndim)
    aic = tot_chi2 + 2.0 * ndim
    bic = tot_chi2 + ndim * np.log(tot_pix)

    out_rec = {
        "model_key": model_key,
        "title": title,
        "ndim": int(ndim),
        "n_pix": int(tot_pix),
        "max_Rhat": float(max_rhat),
        "total_chi2": float(tot_chi2),
        "red_chi2": float(red_chi2),
        "AIC": float(aic),
        "BIC": float(bic),
        "D_L_Mpc": qstats(dl_all),
        "H0_km_s_Mpc": qstats(h0_all),
        "v0_c": qstats(flat[:, 1]) if model_key != "M4_NonParam_TauMean" else None,
        "n_dens": qstats(flat[:, 2]) if model_key != "M4_NonParam_TauMean" else None,
        "extra_param": (
            {"name": "eta_strat", **qstats(flat[:, 3])} if model_key == "M1_Stratified_1to4d" else
            {"name": "xi_opacity", **qstats(flat[:, 3])} if model_key == "M2_OpacityEvol_1to4d" else
            {"name": "v_floor", **qstats(flat[:, 3])} if model_key == "M3_FloorCapped_1to4d" else None
        ),
        "epochs": ep_out,
    }
    print(
        f"  [완료: {model_key}] {time.time()-t0:5.1f}s | Chi2={tot_chi2:7.1f} (Red={red_chi2:.3f}) | "
        f"AIC={aic:7.1f} | BIC={bic:7.1f} | D_L={out_rec['D_L_Mpc']['median']:.2f} Mpc | "
        f"H_0={out_rec['H0_km_s_Mpc']['median']:.2f} (+{out_rec['H0_km_s_Mpc']['err_plus']:.2f}/-{out_rec['H0_km_s_Mpc']['err_minus']:.2f})"
    )
    return out_rec


def plot_comparison_summary(all_res):
    # 4-에포크 모델(M0, M1, M2, M3, M4) 기준 Delta AIC / Delta BIC 계산
    m4ep = [r for r in all_res if r["model_key"] != "M0b_Baseline_1to3d"]
    min_aic = min(r["AIC"] for r in m4ep)
    min_bic = min(r["BIC"] for r in m4ep)
    for r in all_res:
        if r["model_key"] != "M0b_Baseline_1to3d":
            r["delta_AIC"] = float(r["AIC"] - min_aic)
            r["delta_BIC"] = float(r["BIC"] - min_bic)
        else:
            r["delta_AIC"] = None
            r["delta_BIC"] = None

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4), dpi=300)

    # (a) 모델별 광구 속도 진화 곡선
    colors = ["#455A64", "#00897B", "#D81B60", "#FB8C00", "#5E35B1", "#1E88E5"]
    for r, col in zip(all_res, colors):
        t_ep = [e["days"] for e in r["epochs"]]
        vc_ep = [e["v_cont"] for e in r["epochs"]]
        axes[0].plot(t_ep, vc_ep, "o-", color=col, lw=1.8, ms=5.5, label=r["model_key"].replace("_", " "))
        if r["model_key"] == "M1_Stratified_1to4d":
            vl_ep = [e["v_line"] for e in r["epochs"]]
            axes[0].plot(t_ep, vl_ep, "s--", color=col, lw=1.3, ms=4.5, alpha=0.8, label="M1 $v_{\\mathrm{line}}$ (Sr II)")

    t_fid = np.linspace(1.427, 4.403, 50)
    v_fid = np.maximum(0.06, 0.254 - 0.03714 * (t_fid - 1.427))
    axes[0].plot(t_fid, v_fid, "k:", lw=1.4, label="Fiducial Linear $v_\\perp(t)$")
    axes[0].set_xlabel("Time Since Merger [days]", fontsize=10.5)
    axes[0].set_ylabel("Expansion Velocity [$v/c$]", fontsize=10.5)
    axes[0].set_title("(a) Photospheric Velocity Recession Trajectories", fontsize=11, fontweight="bold")
    axes[0].grid(True, ls=":", alpha=0.35)
    axes[0].legend(fontsize=7.3, loc="upper right")

    # (b) 모델별 H_0 비교
    y_pos = np.arange(len(all_res))
    h0_m = [r["H0_km_s_Mpc"]["median"] for r in all_res]
    h0_lo = [r["H0_km_s_Mpc"]["err_minus"] for r in all_res]
    h0_hi = [r["H0_km_s_Mpc"]["err_plus"] for r in all_res]
    lbls = [r["model_key"].replace("_", "\n") for r in all_res]

    axes[1].axvspan(67.4 - 0.5, 67.4 + 0.5, color="#5E35B1", alpha=0.25, label="Planck 2018 ($67.4\\pm0.5$)")
    axes[1].axvspan(73.04 - 1.04, 73.04 + 1.04, color="#FFB300", alpha=0.30, label="SH0ES 2022 ($73.04\\pm1.04$)")
    axes[1].errorbar(h0_m, y_pos, xerr=[h0_lo, h0_hi], fmt="o", color="#D81B60", ms=6.5, lw=1.7, capsize=3)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(lbls, fontsize=8.5)
    axes[1].invert_yaxis()
    axes[1].set_xlim(54, 86)
    axes[1].set_xlabel(r"Hubble Constant $H_0\ [\mathrm{km\ s^{-1}\ Mpc^{-1}}]$", fontsize=10.5)
    axes[1].set_title("(b) Inferred $H_0$ Across Recession Formulations", fontsize=11, fontweight="bold")
    axes[1].grid(True, ls=":", alpha=0.35)
    axes[1].legend(fontsize=8, loc="lower right")

    # (c) 4-에포크 모델들의 Delta AIC & Delta BIC 비교
    x_m = np.arange(len(m4ep))
    d_aic = [r["delta_AIC"] for r in m4ep]
    d_bic = [r["delta_BIC"] for r in m4ep]
    m_names = [r["model_key"].split("_")[0] + "\n" + r["model_key"].split("_")[1] for r in m4ep]

    axes[2].bar(x_m - 0.17, d_aic, width=0.34, color="#1E88E5", label=r"$\Delta\mathrm{AIC}$")
    axes[2].bar(x_m + 0.17, d_bic, width=0.34, color="#E53935", label=r"$\Delta\mathrm{BIC}$")
    axes[2].set_xticks(x_m)
    axes[2].set_xticklabels(m_names, fontsize=8.5)
    axes[2].set_ylabel(r"Information Criterion Excess ($\Delta\mathrm{AIC}, \Delta\mathrm{BIC}$)", fontsize=10)
    axes[2].set_title("(c) Statistical Model Selection (Lower = Preferred)", fontsize=11, fontweight="bold")
    axes[2].grid(True, ls=":", alpha=0.35)
    axes[2].legend(fontsize=8.5)

    plt.tight_layout()
    fig_path = os.path.join(OUT_DIR, "Fig_Model_Comparison_Recession_H0.png")
    plt.savefig(fig_path, dpi=300)
    plt.close(fig)
    print(f"\n[도판 저장 완료] {fig_path}")


def main():
    models = [
        ("M0_Baseline_1to4d", "Baseline Single Power-Law (1-4d)"),
        ("M0b_Baseline_1to3d", "Baseline Single Power-Law (1-3d, Pre-He I)"),
        ("M1_Stratified_1to4d", "Stratified Power-Law (v_line = eta * v_cont)"),
        ("M2_OpacityEvol_1to4d", "Opacity-Evolving Recession (kappa ~ T'^xi)"),
        ("M3_FloorCapped_1to4d", "Floor-Capped Power-Law Recession"),
        ("M4_NonParam_TauMean", "Non-Parametric Tau-Weighted Joint EPM"),
    ]
    all_res = []
    for mk, title in models:
        all_res.append(run_single_model(mk, title))

    plot_comparison_summary(all_res)

    json_path = os.path.join(OUT_DIR, "model_comparison_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_res, f, indent=2)

    tex_path = os.path.join(OUT_DIR, "model_comparison_table.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("% Auto-generated Recession Model Comparison Table\n")
        for r in all_res:
            dl = r["D_L_Mpc"]
            h0 = r["H0_km_s_Mpc"]
            n_str = f"${r['n_dens']['median']:.2f}$" if r["n_dens"] else "$\\cdots$"
            ext = f"{r['extra_param']['name']}={r['extra_param']['median']:.2f}" if r["extra_param"] else "$\\cdots$"
            daic = f"{r['delta_AIC']:.1f}" if r["delta_AIC"] is not None else "$\\cdots$"
            dbic = f"{r['delta_BIC']:.1f}" if r["delta_BIC"] is not None else "$\\cdots$"
            f.write(
                f"{r['model_key'].replace('_', '\\_')} & ${r['red_chi2']:.3f}$ & {daic} & {dbic} & "
                f"${dl['median']:.2f}^{{+{dl['err_plus']:.2f}}}_{{-{dl['err_minus']:.2f}}}$ & "
                f"${h0['median']:.2f}^{{+{h0['err_plus']:.2f}}}_{{-{h0['err_minus']:.2f}}}$ & {n_str} & {ext} \\\\\n"
            )
    print(f"[요약 저장 완료] {json_path} & {tex_path}")


if __name__ == "__main__":
    main()
