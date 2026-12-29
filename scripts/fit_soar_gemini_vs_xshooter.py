#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
fit_soar_gemini_vs_xshooter.py
SOAR/GHTS + Gemini-S/FLAMINGOS-2 (day1.5, day2.5, day4.5) 독립 스펙트럼에 대해
1) Current Relativistic BB + Sr II P Cygni (p=3.0)
2) TK-EATS-BB (k=0.463, ell=1.0) + Sr II P Cygni (p=3.0)
을 피팅하여 VLT/X-shooter Hydro_nfree_p3fix 결과와 교차 검증합니다.
"""

import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import constants
from scipy.optimize import least_squares

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float64

# 물리 상수
H_SI = float(constants.h)
C_SI = float(constants.c)
K_SI = float(constants.k)
HC_OVER_K = (H_SI * C_SI) / K_SI
TWO_HC2 = 2.0 * H_SI * (C_SI ** 2)
MPC_TO_M = 3.085677581491367e22
DAY_TO_S = 86400.0
C_KM_S = C_SI * 1e-3
Z_COSMIC = 0.00986
Q0 = -0.53
Z_HOST = 0.00978  # Gemini dered-sca가 관측계일 경우 보정 옵션

# Sr II 삼중항 (rest wavelength [A], LTE 상대 강도)
SRII_LAM = np.array([10036.65, 10327.311, 10914.887])
SRII_WT  = np.array([0.16, 1.00, 0.72])

# Gauss-Legendre 적분 노드
_xi64, _wi64 = np.polynomial.legendre.leggauss(64)
GL_X = torch.tensor(0.5 * (_xi64 + 1.0), device=DEVICE, dtype=DTYPE)
GL_W = torch.tensor(0.5 * _wi64, device=DEVICE, dtype=DTYPE)


def load_2col_spectrum(path, wmin, wmax, z_corr=0.0):
    arr = np.loadtxt(path)
    w = arr[:, 0] / (1.0 + z_corr)
    f = arr[:, 1]
    # 양 끝단 드롭/0값/비정상 값 제거
    mask = np.isfinite(w) & np.isfinite(f) & (w >= wmin) & (w <= wmax) & (f > 5e-18)
    # 텔루릭 흡수대 마스킹
    mask &= ~((w >= 13100.0) & (w <= 14450.0))
    mask &= ~((w >= 17500.0) & (w <= 19250.0))
    return w[mask], f[mask]


def load_combined_epoch(soar_path, gem_path, gem_z_corr=Z_HOST):
    w_s, f_s = load_2col_spectrum(soar_path, 4000.0, 7920.0, z_corr=0.0)
    w_g, f_g = load_2col_spectrum(gem_path, 9120.0, 17850.0, z_corr=gem_z_corr)
    w = np.concatenate([w_s, w_g])
    f = np.concatenate([f_s, f_g])
    idx = np.argsort(w)
    w, f = w[idx], f[idx]
    src = np.concatenate([np.zeros(len(w_s)), np.ones(len(w_g))])[idx]
    return w, f, src


@torch.no_grad()
def f_surf_current(wave_m_t, T_p, beta):
    bt = torch.tensor(float(np.clip(beta, 1e-5, 0.85)), device=DEVICE, dtype=DTYPE)
    gamma = torch.rsqrt(1.0 - bt ** 2)
    delta = gamma * (1.0 + bt * GL_X)
    ang_w = gamma * ((GL_X + bt) / (delta ** 3)) * GL_W
    x = torch.clamp(HC_OVER_K / (wave_m_t[:, None] * delta[None, :] * T_p), 1e-6, 700.0)
    b_lam = TWO_HC2 / ((wave_m_t[:, None] ** 5) * torch.expm1(x))
    return 2.0 * np.pi * torch.sum(b_lam * ang_w[None, :], dim=-1)


def solve_t_limb_bisect(b0, k, t_obs_d, t0_d=1.427):
    lo, hi = float(t_obs_d), float(6.0 * t_obs_d)
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        bt = min(0.95, b0 * ((mid / t0_d) ** (-k)))
        if mid * (1.0 - (1.0 - k) * (bt ** 2)) - t_obs_d < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@torch.no_grad()
def f_surf_tk_eats(wave_m_t, T_loc0, beta0, t_obs_d, t0_d=1.427, k=0.463, ell=1.0):
    b0 = float(np.clip(beta0, 1e-5, 0.80))
    t_limb = solve_t_limb_bisect(b0, k, t_obs_d, t0_d)
    b_limb = min(0.95, b0 * ((t_limb / t0_d) ** (-k)))
    mu_min = (1.0 - k) * b_limb

    mu = mu_min + (1.0 - mu_min) * GL_X
    dmu_w = (1.0 - mu_min) * GL_W

    t_arr = t_obs_d / torch.clamp(1.0 - mu * b_limb, min=0.05)
    for _ in range(20):
        bt = torch.clamp(b0 * ((t_arr / t0_d) ** (-k)), 1e-6, 0.95)
        g_val = t_arr * (1.0 - mu * bt) - t_obs_d
        g_der = 1.0 - mu * (1.0 - k) * bt
        t_arr = torch.clamp(t_arr - torch.clamp(g_val / torch.clamp(g_der, min=1e-4), -0.3 * t_arr, 0.3 * t_arr), min=0.05 * t_obs_d)

    bt = torch.clamp(b0 * ((t_arr / t0_d) ** (-k)), 1e-6, 0.95)
    gamma = torch.rsqrt(1.0 - bt ** 2)
    delta = 1.0 / (gamma * (1.0 - mu * bt))

    # T_loc0를 해당 에포크 t_obs_d 기준의 고유 온도로 정규화
    alpha_r = 0.5 * (1.0 - k) + 0.25 * ell
    T_loc = T_loc0 * ((t_arr / t_obs_d) ** (-alpha_r))

    area_fac = ((t_arr / t_obs_d) ** (2.0 * (1.0 - k))) * ((mu - (1.0 - k) * bt) / (1.0 - mu * (1.0 - k) * bt))
    ang_w = torch.clamp(area_fac, min=0.0) * dmu_w

    x = torch.clamp(HC_OVER_K / (wave_m_t[:, None] * delta[None, :] * T_loc[None, :]), 1e-6, 700.0)
    b_lam = TWO_HC2 / ((wave_m_t[:, None] ** 5) * torch.expm1(x))
    return 2.0 * np.pi * torch.sum(b_lam * ang_w[None, :], dim=-1)


@torch.no_grad()
def srii_pcygni_factor(wave_aa_t, v_phot, v_max, tau0, eta_em, p_idx=3.0):
    """Elementary SN / Sobolev power-law (tau ~ (v/v_phot)^-p) 삼중항 근사"""
    vp = float(v_phot)
    vm = max(vp + 0.02, float(v_max))
    prof_abs = torch.zeros_like(wave_aa_t)
    prof_em  = torch.zeros_like(wave_aa_t)

    # 충격 매개변수 64점 적분 (z: 시선 방향 속도 성분, y: 횡단 속도 성분)
    b_grid = GL_X * vm  # [0, vmax]
    bw = GL_W * vm

    for lam0, wt in zip(SRII_LAM, SRII_WT):
        # 도플러 편이: v_z = (1 - lam/lam0) * c -> 양수면 청색편이(앞쪽)
        vz = 1.0 - (wave_aa_t / lam0)
        # 1) 흡수(광구 앞쪽: b <= vp, vz > 0)
        in_disk = (b_grid[None, :] <= vp)
        r_abs = torch.sqrt(b_grid[None, :] ** 2 + vz[:, None] ** 2)
        valid_a = in_disk & (vz[:, None] > 0.0) & (r_abs >= vp) & (r_abs <= vm)
        tau_a = torch.where(valid_a, (tau0 * wt) * ((r_abs / vp) ** (-p_idx)), torch.zeros_like(r_abs))
        trans_a = torch.where(in_disk, torch.exp(-tau_a), torch.zeros_like(tau_a))
        # 면적 가중 평균 투과율 (2 b db / vp^2)
        abs_mean = torch.sum(trans_a * (2.0 * b_grid[None, :] * bw[None, :]) / (vp ** 2), dim=-1)
        prof_abs += (abs_mean - 1.0)

        # 2) 방출(광구 바깥: r >= vp, 광구 뒷면 가림 제외)
        r_em = torch.sqrt(b_grid[None, :] ** 2 + vz[:, None] ** 2)
        occluded = (b_grid[None, :] < vp) & (vz[:, None] < 0.0)
        valid_e = (~occluded) & (r_em >= vp) & (r_em <= vm)
        tau_e = torch.where(valid_e, (tau0 * wt) * ((r_em / vp) ** (-p_idx)), torch.zeros_like(r_em))
        # 희석 인자 W(r) = 0.5 * (1 - sqrt(1 - (vp/r)^2))
        ratio_sq = torch.clamp((vp / torch.clamp(r_em, min=vp)) ** 2, 0.0, 1.0)
        W_r = 0.5 * (1.0 - torch.sqrt(1.0 - ratio_sq))
        em_term = W_r * (1.0 - torch.exp(-tau_e)) * (2.0 * b_grid[None, :] * bw[None, :]) / (vp ** 2)
        prof_em += torch.sum(torch.where(valid_e, em_term, torch.zeros_like(em_term)), dim=-1)

    return torch.clamp(1.0 + prof_abs + eta_em * prof_em, min=0.05)


def model_flux_np(wave_aa_t, wave_m_t, params, t_obs_d, mode="current", p_idx=3.0):
    DL_mpc, T_p, vp, vm, tau0, eta, A1 = params
    # N_29 = 1e22 * (vp * c * t / D_L)^2
    R_m = vp * C_SI * (t_obs_d * DAY_TO_S)
    theta_11 = (R_m / (DL_mpc * MPC_TO_M)) * 1e11
    N_29 = theta_11 ** 2

    if mode == "current":
        f_surf = f_surf_current(wave_m_t, T_p, vp)
    else:
        f_surf = f_surf_tk_eats(wave_m_t, T_p, vp, t_obs_d=t_obs_d, k=0.463, ell=1.0)

    f_cont = (N_29 * 1e-29) * f_surf
    pc_fac = srii_pcygni_factor(wave_aa_t, vp, vm, tau0, eta, p_idx=p_idx)
    nir_g = A1 * 1e-16 * torch.exp(-0.5 * ((wave_aa_t - 15500.0) / 580.0) ** 2)
    return (f_cont * pc_fac + nir_g).cpu().numpy()


def fit_epoch(w, f, t_obs_d, init, bounds, mode="current"):
    w_aa_t = torch.tensor(w, device=DEVICE, dtype=DTYPE)
    w_m_t  = torch.tensor(w * 1e-10, device=DEVICE, dtype=DTYPE)
    err = 0.05 * np.abs(f)

    def res(p):
        if p[3] <= p[2] + 0.02:
            return np.full_like(f, 1e3)
        mod = model_flux_np(w_aa_t, w_m_t, p, t_obs_d, mode=mode)
        return (f - mod) / err

    sol = least_squares(res, init, bounds=bounds, max_nfev=120)
    mod_best = model_flux_np(w_aa_t, w_m_t, sol.x, t_obs_d, mode=mode)
    chi2 = float(np.sum(((f - mod_best) / err) ** 2))
    red_chi2 = chi2 / max(1, len(f) - len(init))
    DL = float(sol.x[0])
    H0 = (C_KM_S * Z_COSMIC / DL) * (1.0 + 0.5 * (1.0 - Q0) * Z_COSMIC)
    return sol.x, mod_best, chi2, red_chi2, H0


def main():
    out_dir = os.path.join(os.getcwd(), "output_results", "SOAR_Gemini_CrossVal")
    os.makedirs(out_dir, exist_ok=True)

    epochs = [
        ("day1.5 (+1.47d)", 1.47,
         "ext_spectra/nicholl/nicholl_optical_spectra/gw170817_day1.5_SOAR_restframe_dered.txt",
         "ext_spectra/gemini/final/gw170817-gemini-day1.5-dered-sca.dat",
         [45.0, 4400.0, 0.275, 0.45, 1.2, 0.1, 0.05],
         ([25.0, 3600.0, 0.15, 0.28, 0.1, 0.0, 0.0], [65.0, 6000.0, 0.36, 0.58, 5.0, 3.0, 0.6]),
         {"label": "X-shooter OB1 (+1.43d)", "vp": 0.277, "T": 4342.0, "DL": 45.60, "H0": 65.3}),
        ("day2.5 (+2.46d)", 2.46,
         "ext_spectra/nicholl/nicholl_optical_spectra/gw170817_day2.5_SOAR_restframe_dered.txt",
         "ext_spectra/gemini/final/gw170817-gemini-day2.5-dered-sca.dat",
         [45.0, 3350.0, 0.220, 0.42, 1.1, 1.8, 0.20],
         ([25.0, 2600.0, 0.12, 0.25, 0.1, 0.0, 0.0], [65.0, 4500.0, 0.32, 0.55, 5.0, 12.0, 0.8]),
         {"label": "X-shooter OB2 (+2.42d)", "vp": 0.217, "T": 3323.0, "DL": 45.60, "H0": 65.3}),
        ("day4.5 (+4.49d)", 4.49,
         "ext_spectra/nicholl/nicholl_optical_spectra/gw170817_day4.5_SOAR_restframe_dered.txt",
         "ext_spectra/gemini/final/gw170817-gemini-day4.5-dered-sca.dat",
         [45.0, 2600.0, 0.165, 0.28, 0.6, 8.0, 0.22],
         ([25.0, 2000.0, 0.10, 0.20, 0.05, 0.5, 0.0], [65.0, 3500.0, 0.26, 0.45, 4.0, 35.0, 0.9]),
         {"label": "X-shooter OB4 (+4.40d)", "vp": 0.164, "T": 2600.0, "DL": 45.60, "H0": 65.3}),
    ]

    print(f"=== [SOAR+Gemini vs. VLT/X-shooter Cross-Validation] Device={DEVICE} ===\n")
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=220)

    for ax, (name, td, sp, gp, init, bnds, ref) in zip(axes, epochs):
        if not (os.path.exists(sp) and os.path.exists(gp)):
            print(f"[SKIP] {name}: 파일 없음")
            continue

        w, f, src = load_combined_epoch(sp, gp, gem_z_corr=Z_HOST)
        # 속도 균형을 위해 4포인트 간격 서브샘플링
        w_sub, f_sub = w[::2], f[::2]

        p_cur, m_cur, c2_cur, rc2_cur, H0_cur = fit_epoch(w_sub, f_sub, td, init, bnds, mode="current")
        p_eats, m_eats, c2_eats, rc2_eats, H0_eats = fit_epoch(w_sub, f_sub, td, init, bnds, mode="tk_eats")

        print(f"--- {name} (N={len(w_sub)} pts) ---")
        print(f"  X-shooter ref : D_L={ref['DL']:.2f} Mpc | H0={ref['H0']:.1f} | vp={ref['vp']:.3f}c | T'={ref['T']:.0f} K")
        print(f"  Current BB    : D_L={p_cur[0]:.2f} Mpc | H0={H0_cur:.1f} | vp={p_cur[2]:.3f}c | T'={p_cur[1]:.0f} K | tau0={p_cur[4]:.2f} | eta={p_cur[5]:.2f} | chi2_r={rc2_cur:.3f}")
        print(f"  TK-EATS-BB    : D_L={p_eats[0]:.2f} Mpc | H0={H0_eats:.1f} | vp={p_eats[2]:.3f}c | T'={p_eats[1]:.0f} K | tau0={p_eats[4]:.2f} | eta={p_eats[5]:.2f} | chi2_r={rc2_eats:.3f}\n")

        ax.plot(w[src == 0], f[src == 0] * 1e16, color="#78909C", lw=0.7, alpha=0.85, label="SOAR/GHTS")
        ax.plot(w[src == 1], f[src == 1] * 1e16, color="#455A64", lw=0.7, alpha=0.85, label="Gemini/F2")
        ax.plot(w_sub, m_cur * 1e16, color="#B71C1C", lw=1.6, ls="--",
                label=f"Current ($D_L={p_cur[0]:.1f}$, $v={p_cur[2]:.3f}c$)")
        ax.plot(w_sub, m_eats * 1e16, color="#1B365D", lw=1.8,
                label=f"TK-EATS ($D_L={p_eats[0]:.1f}$, $v={p_eats[2]:.3f}c$)")
        ax.axvline(10327.0, color="gray", ls=":", lw=0.8)
        ax.set_xlim(3900, 17900)
        ax.set_title(f"AT2017gfo {name}", fontweight="bold")
        ax.set_xlabel(r"Rest Wavelength [$\mathrm{\AA}$]")
        if ax is axes[0]:
            ax.set_ylabel(r"$F_\lambda$ [$10^{-16}\ \mathrm{erg\,s^{-1}\,cm^{-2}\,\AA^{-1}}$]")
        ax.legend(fontsize=7.6, loc="upper right")
        ax.grid(True, alpha=0.25)

    plt.tight_layout()
    out_png = os.path.join(out_dir, "Fig_SOAR_Gemini_CrossVal.png")
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    print(f"--> 완료! 시각화 저장: {out_png}")


if __name__ == "__main__":
    main()
