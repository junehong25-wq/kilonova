#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Day 2 (+2.42d, OB2) 단독 피팅의 (v_phot, v_e) 축퇴 및 EPM 거리 편향 진단 스크립트
1. 2D Profile Likelihood Landscape: chi2(v_phot, v_e) 격자 스캔 (GPU 배치 최적화)
2. 두 축퇴 해 (저속-두꺼운 대기 vs 고속-얇은 대기) 스펙트럼 및 잔차 정량 비교
3. 제약 조건별 Day 2 단독 MCMC (무제약 vs v_e <= 0.07c vs <v>_tau) D_L, H_0 비교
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
    Z_COSMIC_MEAN, Z_COSMIC_ERR, Q0_DECEL
)
from src.continuum import DEVICE, COMPUTE_DTYPE, ACCUM_DTYPE
from src.models import planck_with_mod_batch_gpu

warnings.filterwarnings("ignore")

OUT_DIR = os.path.join(PROJECT_ROOT, "output_results", "Day2_Degeneracy_Diagnostic")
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


def load_ob2_spectrum():
    p_cfg = PHASES_CONFIG[1]  # Phase +2.42d (OB2)
    filename = p_cfg["filename"]
    local_path = os.path.join(CACHE_DIR, filename)
    if not os.path.exists(local_path):
        for sdir in [
            "output_results/Recession_Model_Comparison/data_cache",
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
            req = urllib.request.Request(p_cfg["url"], headers={"User-Agent": "Mozilla/5.0"})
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
    w_fit, f_fit, e_fit = w[mask], f[mask], e[mask]
    eff_err = np.maximum(e_fit, 0.05 * np.abs(f_fit))
    step = max(1, len(w_fit) // 1200)
    return {
        "cfg": p_cfg,
        "days": float(p_cfg["days"]),
        "wave": w_fit[::step],
        "flux": f_fit[::step],
        "err": eff_err[::step],
        "wave_t": torch.tensor(w_fit[::step], device=DEVICE, dtype=COMPUTE_DTYPE),
        "flux_t": torch.tensor(f_fit[::step], device=DEVICE, dtype=COMPUTE_DTYPE),
        "err_t": torch.tensor(eff_err[::step], device=DEVICE, dtype=COMPUTE_DTYPE),
    }


def calc_v_tau_mean(vphot, vmax, ve):
    dv = np.maximum(vmax - vphot, 1e-6)
    x = dv / np.maximum(ve, 1e-6)
    return vphot + np.where(x < 1e-3, 0.5 * dv, ve - dv / np.expm1(np.minimum(x, 500.0)))


def calc_dl_mpc(v_c, n29, days):
    theta_rad = np.sqrt(np.maximum(n29, 1e-12) * 1e-22)
    r_cm = (v_c * C_CGS) * (days * 86400.0)
    return (r_cm / theta_rad) / MPC_TO_CM


def h0_from_dl(dl_arr):
    rng = np.random.default_rng(2026)
    z_samp = rng.normal(Z_COSMIC_MEAN, Z_COSMIC_ERR, size=len(dl_arr))
    c_kms = C_CGS * 1e-5
    return (c_kms * z_samp / dl_arr) * (1.0 + 0.5 * (1.0 - Q0_DECEL) * z_samp)


@torch.no_grad()
def scan_2d_profile_likelihood(ob2, n_vp=24, n_ve=20, n_iters=28, pop_size=48, n_elite=8):
    """(v_phot, v_e) 2D 격자 전체에 대해 나머지 7개 파라미터를 GPU 벡터화 진화 탐색으로 프로파일링"""
    t0 = time.time()
    days = ob2["days"]
    b = ob2["cfg"]["bounds"]

    vp_grid = np.linspace(0.10, 0.27, n_vp)
    ve_grid = np.linspace(0.02, 0.22, n_ve)
    VP, VE = np.meshgrid(vp_grid, ve_grid, indexing="ij")
    G = n_vp * n_ve
    vp_flat = VP.ravel()
    ve_flat = VE.ravel()

    # 7개 자유 파라미터: [T', N29, dv_max, tau, trans, amp1, amp2]
    low7 = np.array([b[0][0], b[1][0], 0.04, b[4][0], b[5][0], b[7][0], b[8][0]], dtype=np.float64)
    high7 = np.array([b[0][1], b[1][1], 0.30, b[4][1], b[5][1], b[7][1], b[8][1]], dtype=np.float64)
    span7 = high7 - low7

    mu = np.tile(0.5 * (low7 + high7), (G, 1))
    std = np.tile(0.35 * span7, (G, 1))

    best_chi2 = np.full(G, np.inf, dtype=np.float64)
    best_th9 = np.zeros((G, 9), dtype=np.float64)

    rng = np.random.default_rng(2026)
    print(f">>> [1단계] 2D Profile Likelihood 스캔 시작 ({n_vp}x{n_ve}={G} 격자, GPU 배치 최적화)...")

    for it in range(n_iters):
        cand7 = mu[:, None, :] + std[:, None, :] * rng.standard_normal((G, pop_size, 7))
        cand7 = np.clip(cand7, low7[None, None, :], high7[None, None, :])

        # vmax = min(0.62, vp + dv_max)
        vp_exp = np.repeat(vp_flat[:, None], pop_size, axis=1)
        ve_exp = np.repeat(ve_flat[:, None], pop_size, axis=1)
        vmax_exp = np.minimum(0.62, vp_exp + cand7[:, :, 2])

        th9_batch = np.stack([
            cand7[:, :, 0],  # T'
            cand7[:, :, 1],  # N29
            vmax_exp,        # vmax
            vp_exp,          # vphot
            cand7[:, :, 3],  # tau
            cand7[:, :, 4],  # trans
            ve_exp,          # ve
            cand7[:, :, 5],  # amp1
            cand7[:, :, 6],  # amp2
        ], axis=-1).reshape(-1, 9)

        mod_t, _, _ = planck_with_mod_batch_gpu(ob2["wave_t"], th9_batch, days, use_nlte=False)
        chi2_flat = torch.sum(
            ((ob2["flux_t"][None, :] - mod_t) / ob2["err_t"][None, :]).to(ACCUM_DTYPE) ** 2,
            dim=1
        ).cpu().numpy()
        chi2_gk = chi2_flat.reshape(G, pop_size)

        idx_sort = np.argsort(chi2_gk, axis=1)
        for g in range(G):
            top_idx = idx_sort[g, :n_elite]
            c_min = chi2_gk[g, top_idx[0]]
            if c_min < best_chi2[g]:
                best_chi2[g] = c_min
                best_th9[g] = th9_batch[g * pop_size + top_idx[0]]
            elites = cand7[g, top_idx, :]
            mu[g] = np.mean(elites, axis=0)
            std[g] = np.maximum(np.std(elites, axis=0), 0.004 * span7)

    print(f"  [스캔 완료] {time.time() - t0:.1f}s | 전역 최소 Chi2 = {best_chi2.min():.2f}")
    return {
        "vp_grid": vp_grid,
        "ve_grid": ve_grid,
        "VP": VP,
        "VE": VE,
        "chi2_map": best_chi2.reshape(n_vp, n_ve),
        "th9_map": best_th9.reshape(n_vp, n_ve, 9),
    }


def run_day2_mcmc(ob2, mode="unconstrained", n_walkers=64, n_steps=4000, burn_in=2000):
    days = ob2["days"]
    b = list(ob2["cfg"]["bounds"])
    g = list(ob2["cfg"]["init_guess"])

    if mode == "thin_envelope":
        # 물리적 얇은 대기 제약: v_e <= 0.07c, v_phot >= 0.18c
        b[3] = (0.18, 0.30)
        b[6] = (0.02, 0.07)
        g[3] = 0.220
        g[6] = 0.050

    low_b = np.array([x[0] for x in b], dtype=np.float64)
    high_b = np.array([x[1] for x in b], dtype=np.float64)
    spans = high_b - low_b
    center = np.clip(np.array(g, dtype=np.float64), low_b + 0.02 * spans, high_b - 0.02 * spans)
    ndim = 9

    def log_prob_vec(th_2d):
        in_b = np.all((th_2d >= low_b[None, :]) & (th_2d <= high_b[None, :]), axis=1)
        phys = (th_2d[:, 2] > th_2d[:, 3] + 0.02) & (th_2d[:, 2] <= 0.62)
        valid = in_b & phys
        if not np.any(valid):
            return np.full(th_2d.shape[0], -np.inf, dtype=np.float64)
        safe = np.where(valid[:, None], th_2d, center[None, :])
        mod_t, _, _ = planck_with_mod_batch_gpu(ob2["wave_t"], safe, days, use_nlte=False)
        chi2 = torch.sum(
            ((ob2["flux_t"][None, :] - mod_t) / ob2["err_t"][None, :]).to(ACCUM_DTYPE) ** 2,
            dim=1
        ).cpu().numpy()
        ll = -0.5 * chi2
        return np.where(valid & np.isfinite(ll), ll, -np.inf)

    rng = np.random.default_rng(2026)
    pos = np.clip(
        center[None, :] + 0.015 * spans[None, :] * rng.standard_normal((n_walkers, ndim)),
        low_b + 1e-4 * spans,
        high_b - 1e-4 * spans
    )
    sampler = emcee.EnsembleSampler(
        n_walkers, ndim, log_prob_vec, vectorize=True,
        moves=[(emcee.moves.DEMove(), 0.75), (emcee.moves.DESnookerMove(), 0.25)]
    )
    sampler.run_mcmc(pos, n_steps, progress=True)
    flat = sampler.get_chain(discard=burn_in, thin=5, flat=True)
    return flat


def summarize_samples(flat, days):
    vp = flat[:, 3]
    vmax = flat[:, 2]
    ve = flat[:, 6]
    n29 = flat[:, 1]
    v_tau = calc_v_tau_mean(vp, vmax, ve)
    dl_vp = calc_dl_mpc(vp, n29, days)
    dl_vtau = calc_dl_mpc(v_tau, n29, days)
    h0_vp = h0_from_dl(dl_vp)
    h0_vtau = h0_from_dl(dl_vtau)

    def q(a):
        p16, p50, p84 = np.percentile(a, [16, 50, 84])
        return {"med": float(p50), "lo": float(p50 - p16), "hi": float(p84 - p50)}

    return {
        "T_prime": q(flat[:, 0]),
        "N_29": q(n29),
        "v_phot": q(vp),
        "v_e": q(ve),
        "tau": q(flat[:, 4]),
        "trans": q(flat[:, 5]),
        "v_tau_mean": q(v_tau),
        "DL_from_vphot": q(dl_vp),
        "DL_from_vtau": q(dl_vtau),
        "H0_from_vphot": q(h0_vp),
        "H0_from_vtau": q(h0_vtau),
        "dl_vp_samples": dl_vp,
        "dl_vtau_samples": dl_vtau,
    }


def main():
    ob2 = load_ob2_spectrum()
    days = ob2["days"]
    n_pix = len(ob2["wave"])

    # 1. 2D Profile Likelihood 스캔
    scan = scan_2d_profile_likelihood(ob2)
    chi2_map = scan["chi2_map"]
    dchi2_map = chi2_map - chi2_map.min()
    th9_map = scan["th9_map"]
    VP, VE = scan["VP"], scan["VE"]

    # 전역 최소점 vs 얇은 대기(v_e <= 0.07c) 최소점 추출
    idx_glob = np.unravel_index(np.argmin(chi2_map), chi2_map.shape)
    th_glob = th9_map[idx_glob]
    chi2_glob = float(chi2_map[idx_glob])

    thin_mask = VE <= 0.071
    chi2_thin_masked = np.where(thin_mask, chi2_map, np.inf)
    idx_thin = np.unravel_index(np.argmin(chi2_thin_masked), chi2_map.shape)
    th_thin = th9_map[idx_thin]
    chi2_thin = float(chi2_map[idx_thin])

    # 등거리선(D_L) 계산을 위한 맵
    DL_vp_map = calc_dl_mpc(VP, th9_map[:, :, 1], days)
    Vtau_map = calc_v_tau_mean(VP, th9_map[:, :, 2], VE)
    DL_vtau_map = calc_dl_mpc(Vtau_map, th9_map[:, :, 1], days)

    print("\n" + "=" * 78)
    print(" [Day 2 (+2.42d) 2D Profile Likelihood 두 축퇴 해 정밀 대조]")
    print("=" * 78)
    for name, th, c2 in [
        ("A. 무제약 전역 최소 (깊은 광구 + 두꺼운 대기)", th_glob, chi2_glob),
        ("B. 얇은 대기 물리해 (v_e <= 0.07c 제약)", th_thin, chi2_thin),
    ]:
        vt = calc_v_tau_mean(th[3], th[2], th[6])
        dl1 = calc_dl_mpc(th[3], th[1], days)
        dl2 = calc_dl_mpc(vt, th[1], days)
        print(f" {name}:")
        print(
            f"   Chi2 = {c2:.2f} (Red.Chi2 = {c2/(n_pix-9):.3f}, Delta_Chi2 = +{c2-chi2_glob:.2f}) | "
            f"T' = {th[0]:.0f} K | N_29 = {th[1]:.3f}"
        )
        print(
            f"   v_phot = {th[3]:.3f}c | v_e = {th[6]:.3f}c | v_max = {th[2]:.3f}c | "
            f"tau = {th[4]:.2f} | trans = {th[5]:.2f}"
        )
        print(
            f"   -> <v>_tau = {vt:.3f}c | D_L(v_phot) = {dl1:.2f} Mpc | D_L(<v>_tau) = {dl2:.2f} Mpc"
        )
    print("=" * 78)

    # 2. 제약 조건별 Day 2 단독 MCMC 실행
    print("\n>>> [2단계] Day 2 단독 MCMC 비교 (Unconstrained vs Thin-Envelope v_e <= 0.07c)...")
    flat_unc = run_day2_mcmc(ob2, mode="unconstrained")
    flat_thin = run_day2_mcmc(ob2, mode="thin_envelope")

    sum_unc = summarize_samples(flat_unc, days)
    sum_thin = summarize_samples(flat_thin, days)

    # 3. 4패널 진단 도판 생성
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 11.2), dpi=300)

    # Panel (a): 2D Delta Chi2 Contour + Iso-DL curves
    ax = axes[0, 0]
    levels_c2 = [0.0, 2.3, 6.18, 11.83, 25.0, 50.0, 100.0]
    cf = ax.contourf(VP, VE, np.clip(dchi2_map, 0, 100), levels=levels_c2, cmap="YlGnBu_r", alpha=0.88)
    cs = ax.contour(VP, VE, dchi2_map, levels=[2.3, 6.18, 11.83], colors=["#D81B60", "#FB8C00", "#5E35B1"], linewidths=1.5)
    ax.clabel(cs, fmt={2.3: "1$\\sigma$", 6.18: "2$\\sigma$", 11.83: "3$\\sigma$"}, fontsize=8.5)

    cs_dl = ax.contour(VP, VE, DL_vp_map, levels=[25.0, 35.0, 40.7, 44.5], colors="black", linestyles="--", linewidths=1.1)
    ax.clabel(cs_dl, fmt=lambda x: f"$D_L={x:.1f}$ Mpc", fontsize=8)

    ax.scatter([th_glob[3]], [th_glob[6]], color="#D81B60", s=95, marker="*", zorder=6,
               label=f"Unconstrained Min ($v_{{\\mathrm{{phot}}}}={th_glob[3]:.3f}c, v_e={th_glob[6]:.3f}c$)")
    ax.scatter([th_thin[3]], [th_thin[6]], color="#00897B", s=80, marker="D", zorder=6,
               label=f"Thin-Envelope Min ($v_{{\\mathrm{{phot}}}}={th_thin[3]:.3f}c, v_e={th_thin[6]:.3f}c$)")
    ax.axhline(0.07, color="#00897B", ls=":", lw=1.2)
    plt.colorbar(cf, ax=ax, label=r"$\Delta\chi^2 = \chi^2(v_{\mathrm{phot}}, v_e) - \chi^2_{\min}$")
    ax.set_xlabel(r"Photospheric Inner Boundary Velocity $v_{\mathrm{phot}}\ [c]$", fontsize=10.5)
    ax.set_ylabel(r"Optical-Depth Scale Velocity $v_e\ [c]$", fontsize=10.5)
    ax.set_title("(a) Day 2 (+2.42d) $(v_{\\mathrm{phot}}, v_e)$ Degeneracy Valley", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, loc="upper right")

    # Panel (b): 두 축퇴 해의 합성 스펙트럼 비교
    ax = axes[0, 1]
    with torch.no_grad():
        mod_glob = planck_with_mod_batch_gpu(ob2["wave_t"], th_glob[None, :], days, use_nlte=False)[0][0].cpu().numpy()
        mod_thin = planck_with_mod_batch_gpu(ob2["wave_t"], th_thin[None, :], days, use_nlte=False)[0][0].cpu().numpy()

    w_aa = ob2["wave"]
    f_obs = ob2["flux"] * 1e16
    ax.fill_between(w_aa, (ob2["flux"] - ob2["err"]) * 1e16, (ob2["flux"] + ob2["err"]) * 1e16,
                    color="gray", alpha=0.25, label="VLT/X-shooter (+2.42d) $\\pm 1\\sigma_{\\mathrm{eff}}$")
    ax.plot(w_aa, f_obs, color="#424242", lw=0.9, alpha=0.75)
    ax.plot(w_aa, mod_glob * 1e16, color="#D81B60", lw=1.9,
            label=f"Sol A: $v_{{\\mathrm{{phot}}}}={th_glob[3]:.3f}c, v_e={th_glob[6]:.3f}c$ ($\\chi^2_\\nu={chi2_glob/(n_pix-9):.3f}$)")
    ax.plot(w_aa, mod_thin * 1e16, color="#00897B", ls="--", lw=1.9,
            label=f"Sol B: $v_{{\\mathrm{{phot}}}}={th_thin[3]:.3f}c, v_e={th_thin[6]:.3f}c$ ($\\chi^2_\\nu={chi2_thin/(n_pix-9):.3f}$)")
    ax.set_xlim(4000, 16500)
    ax.set_xlabel(r"Rest Wavelength $\lambda\ [\mathrm{\AA}]$", fontsize=10.5)
    ax.set_ylabel(r"Flux Density $F_\lambda\ [10^{-16}\ \mathrm{erg\ s^{-1}\ cm^{-2}\ \mathrm{\AA}^{-1}}]$", fontsize=10)
    ax.set_title("(b) Near-Identical Spectral Fit Across Degenerate Valley", fontsize=11, fontweight="bold")
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(fontsize=8.2, loc="upper right")

    # Panel (c): 계곡 바닥을 따라 v_phot 변화 vs <v>_tau 불변성
    ax = axes[1, 0]
    best_ve_idx = np.argmin(chi2_map, axis=1)
    vp_valley = scan["vp_grid"]
    ve_valley = scan["ve_grid"][best_ve_idx]
    vtau_valley = [calc_v_tau_mean(vp_valley[i], th9_map[i, best_ve_idx[i], 2], ve_valley[i]) for i in range(len(vp_valley))]
    dl_vp_valley = [calc_dl_mpc(vp_valley[i], th9_map[i, best_ve_idx[i], 1], days) for i in range(len(vp_valley))]
    dl_vt_valley = [calc_dl_mpc(vtau_valley[i], th9_map[i, best_ve_idx[i], 1], days) for i in range(len(vp_valley))]

    ax.plot(vp_valley, dl_vp_valley, "o-", color="#D81B60", lw=1.8, ms=4.5, label=r"$D_L$ from $v_{\mathrm{phot}}$ (biased when $v_e$ inflates)")
    ax.plot(vp_valley, dl_vt_valley, "s-", color="#1E88E5", lw=1.8, ms=4.5, label=r"$D_L$ from $\langle v \rangle_\tau$ (invariant $\sim 41$ Mpc)")
    ax.axhspan(40.7 - 2.5, 40.7 + 2.5, color="#78909C", alpha=0.22, label="NGC 4993 SBF ($40.7\\pm2.5$ Mpc)")
    ax.axhline(42.17, color="#00897B", ls="--", lw=1.5, label="Multi-Epoch Joint M0 ($42.17$ Mpc)")
    ax.set_xlabel(r"Photospheric Boundary Velocity $v_{\mathrm{phot}}\ [c]$", fontsize=10.5)
    ax.set_ylabel(r"Inferred Luminosity Distance $D_L\ [\mathrm{Mpc}]$", fontsize=10.5)
    ax.set_title("(c) Why $\\langle v \\rangle_\\tau$ Remains Invariant Along the Valley", fontsize=11, fontweight="bold")
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(fontsize=8, loc="upper left")

    # Panel (d): Day 2 MCMC D_L 사후분포 비교
    ax = axes[1, 1]
    bins = np.linspace(20, 56, 55)
    ax.hist(sum_unc["dl_vp_samples"], bins=bins, density=True, alpha=0.50, color="#D81B60",
            label=f"Day 2 Unconstrained ($v_{{\\mathrm{{phot}}}}$): ${sum_unc['DL_from_vphot']['med']:.1f}$ Mpc")
    ax.hist(sum_unc["dl_vtau_samples"], bins=bins, density=True, alpha=0.50, color="#1E88E5",
            label=f"Day 2 Unconstrained ($\\langle v \\rangle_\\tau$): ${sum_unc['DL_from_vtau']['med']:.1f}$ Mpc")
    ax.hist(sum_thin["dl_vp_samples"], bins=bins, density=True, alpha=0.55, color="#00897B",
            label=f"Day 2 Thin-Envelope ($v_e\\leq 0.07c$): ${sum_thin['DL_from_vphot']['med']:.1f}$ Mpc")
    ax.axvline(42.17, color="black", ls="--", lw=1.7, label="Joint Hydrodynamic M0 ($42.17$ Mpc)")
    ax.axvspan(40.7 - 2.5, 40.7 + 2.5, color="#78909C", alpha=0.2)
    ax.set_xlabel(r"Luminosity Distance $D_L\ [\mathrm{Mpc}]$", fontsize=10.5)
    ax.set_ylabel("Posterior Probability Density", fontsize=10.5)
    ax.set_title("(d) Resolving the Day 2 Distance Bias", fontsize=11, fontweight="bold")
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(fontsize=8, loc="upper left")

    plt.tight_layout()
    fig_path = os.path.join(OUT_DIR, "Fig_Day2_Degeneracy_Diagnostic.png")
    plt.savefig(fig_path, dpi=300)
    plt.close(fig)

    summary = {
        "solution_A_unconstrained_grid": {
            "chi2": chi2_glob,
            "red_chi2": chi2_glob / (n_pix - 9),
            "v_phot": float(th_glob[3]),
            "v_e": float(th_glob[6]),
            "v_tau_mean": float(calc_v_tau_mean(th_glob[3], th_glob[2], th_glob[6])),
            "DL_vphot_Mpc": float(calc_dl_mpc(th_glob[3], th_glob[1], days)),
            "DL_vtau_Mpc": float(calc_dl_mpc(calc_v_tau_mean(th_glob[3], th_glob[2], th_glob[6]), th_glob[1], days)),
        },
        "solution_B_thin_envelope_grid": {
            "chi2": chi2_thin,
            "red_chi2": chi2_thin / (n_pix - 9),
            "delta_chi2": float(chi2_thin - chi2_glob),
            "v_phot": float(th_thin[3]),
            "v_e": float(th_thin[6]),
            "v_tau_mean": float(calc_v_tau_mean(th_thin[3], th_thin[2], th_thin[6])),
            "DL_vphot_Mpc": float(calc_dl_mpc(th_thin[3], th_thin[1], days)),
            "DL_vtau_Mpc": float(calc_dl_mpc(calc_v_tau_mean(th_thin[3], th_thin[2], th_thin[6]), th_thin[1], days)),
        },
        "mcmc_unconstrained": {k: v for k, v in sum_unc.items() if not k.endswith("_samples")},
        "mcmc_thin_envelope": {k: v for k, v in sum_thin.items() if not k.endswith("_samples")},
    }
    json_path = os.path.join(OUT_DIR, "day2_diagnostic_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[저장 완료] {fig_path}")
    print(f"[저장 완료] {json_path}")


if __name__ == "__main__":
    main()
