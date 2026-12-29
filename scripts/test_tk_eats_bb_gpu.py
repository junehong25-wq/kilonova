#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
test_tk_eats_bb_gpu.py
1) t_obs = 0.48d에서의 EATS 방출 시각 퍼짐(t_front vs t_limb) 정량 확인
2) 현재 calc_f_surf vs TK-EATS-BB (후퇴 k, 열진화 결합 ell, 충격 냉각 f_sh, 색 의존 열화 깊이 eta_R, 가장자리 감광 u_LD) 비교
3) Fisher 행렬 비교:
   - Case 1: 0.53d 광학 단독 (Model A)
   - Case 2: 0.53d 광학+UV 저잡음(1%) 단독 (Model A 이상적 조건)
   - Case 3: 1.43-4.40d X-shooter + P Cygni 앵커 (Model B)
   - Case 4: 0.53d 연속광 + 1.43-4.40d P Cygni 동시 결합 (TK-EATS-BB Joint)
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

H_SI = float(constants.h)
C_SI = float(constants.c)
K_SI = float(constants.k)
HC_OVER_K = (H_SI * C_SI) / K_SI
TWO_HC2 = 2.0 * H_SI * (C_SI ** 2)

_xi64, _wi64 = np.polynomial.legendre.leggauss(64)
GL_X = torch.tensor(0.5 * (_xi64 + 1.0), device=DEVICE, dtype=DTYPE)
GL_W = torch.tensor(0.5 * _wi64, device=DEVICE, dtype=DTYPE)


def solve_t_limb_bisect(b0, k, t_obs_d, t0_d):
    """t * [1 - (1 - k) * beta(t)^2] = t_obs 이분법 해 (안정적 수렴 보장)"""
    lo = float(t_obs_d)
    hi = float(6.0 * t_obs_d)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        bt = min(0.95, b0 * ((mid / t0_d) ** (-k)))
        val = mid * (1.0 - (1.0 - k) * (bt ** 2)) - t_obs_d
        if val < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@torch.no_grad()
def solve_eats_time_grid(b0, k, t_obs_d, t0_d):
    """정확한 후퇴 EATS 격자 (mu, t_arr, bt, mu_min) 반환"""
    k_c = float(np.clip(k, 0.0, 0.90))
    b0_c = float(np.clip(b0, 1e-6, 0.85))
    t_limb = solve_t_limb_bisect(b0_c, k_c, t_obs_d, t0_d)
    b_limb = min(0.95, b0_c * ((t_limb / t0_d) ** (-k_c)))
    mu_min = (1.0 - k_c) * b_limb

    mu = mu_min + (1.0 - mu_min) * GL_X
    dmu_w = (1.0 - mu_min) * GL_W

    t_arr = t_obs_d / torch.clamp(1.0 - mu * b_limb, min=0.05)
    for _ in range(25):
        bt = torch.clamp(b0_c * ((t_arr / t0_d) ** (-k_c)), 1e-6, 0.95)
        g_val = t_arr * (1.0 - mu * bt) - t_obs_d
        g_der = 1.0 - mu * (1.0 - k_c) * bt
        step = torch.clamp(g_val / torch.clamp(g_der, min=1e-4), -0.3 * t_arr, 0.3 * t_arr)
        t_arr = torch.clamp(t_arr - step, min=0.05 * t_obs_d)

    bt = torch.clamp(b0_c * ((t_arr / t0_d) ** (-k_c)), 1e-6, 0.95)
    return mu, dmu_w, t_arr, bt, mu_min, t_limb, b_limb


@torch.no_grad()
def f_surf_tk_eats(
    wave_m_t, T0, beta0, t_obs_d, t0_d=1.427,
    k=0.463, ell=1.0,
    f_sh=0.0, alpha_sh=0.80,
    eta_R=0.0, q_T=0.25, lam_ref_aa=7000.0,
    u_LD=0.0,
):
    """
    TK-EATS-BB:
      - alpha_r = (1 - k)/2 + ell/4 (L_bol ~ t^-ell 에너지 보존 결합)
      - 선택적 충격 냉각 전환항 f_sh, alpha_sh (T_loc(t0) = T0 보존)
      - 색 의존 열화 깊이 v_th ~ (lam'/lam_ref)^(-eta_R), T_th ~ (lam'/lam_ref)^(q_T * eta_R)
      - 가장자리 감광 f_LD(mu')
    """
    mu, dmu_w, t_arr, bt, _, _, _ = solve_eats_time_grid(beta0, k, t_obs_d, t0_d)
    gamma = torch.rsqrt(1.0 - bt ** 2)
    delta = 1.0 / (gamma * (1.0 - mu * bt))
    t_rat = t_arr / t0_d

    alpha_r = 0.5 * (1.0 - k) + 0.25 * ell
    T_loc = T0 * (
        (1.0 - f_sh) * (t_rat ** (-4.0 * alpha_r))
        + f_sh * (t_rat ** (-4.0 * alpha_sh))
    ) ** 0.25

    area_fac = (t_rat ** (2.0 * (1.0 - k))) * ((mu - (1.0 - k) * bt) / (1.0 - mu * (1.0 - k) * bt))
    ang_w = torch.clamp(area_fac, min=0.0) * dmu_w

    mu_p = torch.clamp((mu - bt) / (1.0 - bt * mu), 0.0, 1.0)
    ld_w = (1.0 - u_LD * (1.0 - mu_p)) / (1.0 - u_LD / 3.0)

    # 공변 파장 lam' = delta * lam
    lam_ref_m = lam_ref_aa * 1e-10
    lam_ratio = (wave_m_t[:, None] * delta[None, :]) / lam_ref_m

    if eta_R != 0.0:
        T_eff_wm = delta[None, :] * T_loc[None, :] * (lam_ratio ** (q_T * eta_R))
        chr_area_wm = lam_ratio ** (-2.0 * eta_R)
    else:
        T_eff_wm = delta[None, :] * T_loc[None, :]
        chr_area_wm = 1.0

    x = torch.clamp(HC_OVER_K / (wave_m_t[:, None] * T_eff_wm), 1e-6, 700.0)
    b_lam = TWO_HC2 / ((wave_m_t[:, None] ** 5) * torch.expm1(x))
    return 2.0 * np.pi * torch.sum(b_lam * chr_area_wm * (ang_w * ld_w)[None, :], dim=-1)


@torch.no_grad()
def f_surf_current(wave_m_t, T_p, beta):
    beta_t = torch.tensor(beta, device=DEVICE, dtype=DTYPE)
    gamma = torch.rsqrt(1.0 - beta_t ** 2)
    delta = gamma * (1.0 + beta_t * GL_X)
    ang_w = gamma * ((GL_X + beta_t) / (delta ** 3)) * GL_W
    x = torch.clamp(HC_OVER_K / (wave_m_t[:, None] * delta[None, :] * T_p), 1e-6, 700.0)
    b_lam = TWO_HC2 / ((wave_m_t[:, None] ** 5) * torch.expm1(x))
    return 2.0 * np.pi * torch.sum(b_lam * ang_w[None, :], dim=-1)


def best_single_bb_res(wave_aa, flux_np, T_guess=5500.0):
    wm = wave_aa * 1e-10
    def r_fn(p):
        sc, T = np.exp(p[0]), np.exp(p[1])
        x = np.clip(HC_OVER_K / (wm * T), 1e-6, 700.0)
        bb = sc * np.pi * TWO_HC2 / ((wm ** 5) * np.expm1(x))
        return (flux_np - bb) / np.maximum(flux_np, 1e-30)
    sol = least_squares(r_fn, [0.0, np.log(T_guess)])
    sc, T = np.exp(sol.x[0]), np.exp(sol.x[1])
    x = np.clip(HC_OVER_K / (wm * T), 1e-6, 700.0)
    bb = sc * np.pi * TWO_HC2 / ((wm ** 5) * np.expm1(x))
    return (flux_np / bb - 1.0) * 100.0, T


def fisher_multiepoch(epochs_spec, theta0, prior_sig=None, param_names=None):
    """
    theta = [ln N0, ln T0, beta0, k, ell]
    epochs_spec: list of (wave_aa, t_obs_d, sigma_frac)
    prior_sig: dict {idx: sigma} (예: P Cygni 속도 제약)
    """
    eps = 1e-4
    def eval_logf(th):
        lnN0, lnT0, b0, k, ell = th
        T0 = float(np.exp(lnT0))
        outs = []
        for w_aa, t_d, sfrac in epochs_spec:
            wt = torch.tensor(w_aa * 1e-10, device=DEVICE, dtype=DTYPE)
            f = f_surf_tk_eats(wt, T0, b0, t_obs_d=t_d, t0_d=1.427, k=k, ell=ell).cpu().numpy()
            outs.append((lnN0 + np.log(np.maximum(f, 1e-45))) / sfrac)
        return np.concatenate(outs)

    cols = []
    for j in range(len(theta0)):
        tp, tm = theta0.copy(), theta0.copy()
        tp[j] += eps
        tm[j] -= eps
        cols.append((eval_logf(tp) - eval_logf(tm)) / (2.0 * eps))
    J = np.column_stack(cols)
    FIM = J.T @ J
    if prior_sig:
        for idx, sig in prior_sig.items():
            FIM[idx, idx] += 1.0 / (sig ** 2)

    cov = np.linalg.pinv(FIM)
    sig = np.sqrt(np.maximum(np.diag(cov), 0.0))
    rho_Tb = float(cov[1, 2] / max(1e-30, sig[1] * sig[2]))
    return sig, rho_Tb, float(np.linalg.cond(FIM))


def main():
    out_dir = os.path.join(os.getcwd(), "output_results", "TK_EATS_BB")
    os.makedirs(out_dir, exist_ok=True)

    # 1) 0.48d vs 1.43d 방출 시각 퍼짐 진단
    print("=== [1] EATS 방출 시각·속도 분포 (beta0=0.277, k=0.463, t0=1.427d) ===")
    for t_obs in (0.48, 0.53, 1.427, 2.417, 4.403):
        mu, _, t_arr, bt, mu_min, t_limb, b_limb = solve_eats_time_grid(0.277, 0.463, t_obs, 1.427)
        t_f, b_f = float(t_arr[-1]), float(bt[-1])
        span_hr = (t_f - t_limb) * 24.0
        print(f"  t_obs={t_obs:5.2f}d | t_limb={t_limb:.3f}d (b={b_limb:.3f}c) -> t_front={t_f:.3f}d (b={b_f:.3f}c) | 폭={span_hr:5.2f}h ({(t_f/t_limb-1)*100:4.1f}%) | mu_min={mu_min:.3f}")

    # 2) 개형 비교 (1.43d & 0.53d)
    w_opt = np.linspace(4000.0, 21500.0, 320)
    w_05 = np.linspace(3800.0, 9500.0, 180)
    w_uv = np.linspace(2000.0, 21500.0, 360)
    wt_opt = torch.tensor(w_opt * 1e-10, device=DEVICE, dtype=DTYPE)
    wt_05 = torch.tensor(w_05 * 1e-10, device=DEVICE, dtype=DTYPE)

    f_cur = f_surf_current(wt_opt, 4342.0, 0.277).cpu().numpy()
    f_tk_base = f_surf_tk_eats(wt_opt, 4342.0, 0.277, 1.427, k=0.463, ell=1.0).cpu().numpy()
    f_tk_ld = f_surf_tk_eats(wt_opt, 4342.0, 0.277, 1.427, k=0.463, ell=1.0, u_LD=0.6).cpu().numpy()
    f_tk_chr = f_surf_tk_eats(wt_opt, 4342.0, 0.277, 1.427, k=0.463, ell=1.0, eta_R=0.10, q_T=0.25).cpu().numpy()
    f_tk_05 = f_surf_tk_eats(wt_05, 4342.0, 0.277, 0.53, k=0.463, ell=1.0, f_sh=0.0).cpu().numpy()
    f_tk_05sh = f_surf_tk_eats(wt_05, 4342.0, 0.277, 0.53, k=0.463, ell=1.0, f_sh=0.35, alpha_sh=0.90).cpu().numpy()

    r_cur, t_cur = best_single_bb_res(w_opt, f_cur, 5300.0)
    r_base, t_base = best_single_bb_res(w_opt, f_tk_base, 5300.0)
    r_ld, t_ld = best_single_bb_res(w_opt, f_tk_ld, 5400.0)
    r_chr, t_chr = best_single_bb_res(w_opt, f_tk_chr, 5300.0)
    r_05, t_05 = best_single_bb_res(w_05, f_tk_05, 9000.0)
    r_05sh, t_05sh = best_single_bb_res(w_05, f_tk_05sh, 10000.0)

    print("\n=== [2] 단일 온도 흑체 대비 개형 편차 (peak-to-valley %) ===")
    print(f"  1.43d Current (no EATS)       : T_eff={t_cur:.0f} K, p2v={r_cur.max()-r_cur.min():.2f}%")
    print(f"  1.43d TK-EATS base (ell=1.0)  : T_eff={t_base:.0f} K, p2v={r_base.max()-r_base.min():.2f}%")
    print(f"  1.43d TK-EATS + LD (u=0.6)    : T_eff={t_ld:.0f} K, p2v={r_ld.max()-r_ld.min():.2f}%")
    print(f"  1.43d TK-EATS + Chr (eta=.10) : T_eff={t_chr:.0f} K, p2v={r_chr.max()-r_chr.min():.2f}%")
    print(f"  0.53d TK-EATS (3800-9500 A)   : T_eff={t_05:.0f} K, p2v={r_05.max()-r_05.min():.2f}%")
    print(f"  0.53d TK-EATS + shock (f=.35) : T_eff={t_05sh:.0f} K, p2v={r_05sh.max()-r_05sh.min():.2f}%")

    # 3) Fisher 정보 행렬 비교: A 단독(0.53d) vs B(1.43-4.40d) vs Joint(0.53+1.43-4.40d)
    th0 = np.array([0.0, np.log(4342.0), 0.277, 0.463, 1.0])
    # 단일 에포크(0.53d)는 k, ell이 미구속이므로 사전 제약(고정 수준)하에 (lnN, lnT, beta)만 비교
    s1, r1, c1 = fisher_multiepoch([(w_05, 0.53, 0.05)], th0, prior_sig={3: 1e-4, 4: 1e-4})
    s2, r2, c2 = fisher_multiepoch([(w_uv, 0.53, 0.01)], th0, prior_sig={3: 1e-4, 4: 1e-4})
    # 모델 B (1.43-4.40d + P Cygni 속도 앵커 beta0 ±0.005, k ±0.005)
    b_epochs = [(w_opt, 1.427, 0.05), (w_opt, 2.417, 0.05), (w_opt, 3.413, 0.05), (w_opt, 4.403, 0.05)]
    s3, r3, c3 = fisher_multiepoch(b_epochs, th0, prior_sig={2: 0.005, 3: 0.005})
    # 동시 결합 TK-EATS-BB (0.53d 연속광 + 1.43-4.40d + P Cygni 앵커)
    j_epochs = [(w_05, 0.53, 0.05)] + b_epochs
    s4, r4, c4 = fisher_multiepoch(j_epochs, th0, prior_sig={2: 0.005, 3: 0.005})

    print("\n=== [3] Fisher 행렬(CRLB) 1-sigma 오차 비교 [lnN0, lnT0, beta0, k, ell] ===")
    rows = [
        ("A단독: 0.53d 광학 (sig=5%, k,ell고정)", s1, r1, c1),
        ("A단독: 0.53d UV-NIR (sig=1%, k,ell고정)", s2, r2, c2),
        ("B단독: 1.43-4.40d + P Cygni 앵커", s3, r3, c3),
        ("Joint: 0.53d + 1.43-4.40d TK-EATS-BB", s4, r4, c4),
    ]
    print(f"  {'Scenario':40s} | {'sig(lnT0)':>9s} | {'sig(b0)':>8s} | {'sig(ell)':>8s} | {'rho(T,b)':>8s} | {'cond(F)':>9s}")
    for name, s, r, c in rows:
        print(f"  {name:40s} | {s[1]:9.4f} | {s[2]:8.4f} | {s[4]:8.4f} | {r:8.4f} | {c:9.2e}")

    # 4) 시각화
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=220)
    ax1.axhline(0.0, color="gray", ls="--", lw=0.8)
    ax1.plot(w_opt, r_cur, color="#B71C1C", lw=1.7, ls="--", label=r"Current code (1.43d, no EATS)")
    ax1.plot(w_opt, r_base, color="#1B365D", lw=2.0, label=r"TK-EATS-BB base (1.43d, $\ell=1.0$)")
    ax1.plot(w_opt, r_ld, color="#2E7D32", lw=1.6, label=r"TK-EATS-BB + LD ($u_{\mathrm{LD}}=0.6$)")
    ax1.plot(w_opt, r_chr, color="#6A1B9A", lw=1.8, ls="-.", label=r"TK-EATS-BB + Chr ($\eta_R=0.10$)")
    ax1.plot(w_05, r_05sh, color="#EF6C00", lw=1.8, label=r"TK-EATS-BB 0.53d + shock ($f_{\mathrm{sh}}=0.35$)")
    ax1.axhspan(-5.0, 5.0, color="gray", alpha=0.09, label=r"$\pm 5\%$ error floor")
    ax1.set_xlim(3800, 21500)
    ax1.set_ylim(-5.5, 5.5)
    ax1.set_xlabel(r"Rest Wavelength [$\mathrm{\AA}$]")
    ax1.set_ylabel("Residual vs. Best Single BB [%]")
    ax1.set_title("TK-EATS-BB Spectral Shape Deviations", fontweight="bold")
    ax1.legend(fontsize=7.4, loc="upper center")
    ax1.grid(True, alpha=0.25)

    names_s = ["0.53d Opt\n(A, 5%)", "0.53d UV-NIR\n(A, 1%)", "1.4-4.4d\n(B+P Cygni)", "0.53+1.4-4.4d\n(Joint TK-EATS)"]
    sig_T_pct = [s1[1] * 100, s2[1] * 100, s3[1] * 100, s4[1] * 100]
    sig_b_arr = [min(s1[2], 1.5), min(s2[2], 1.5), s3[2], s4[2]]
    x_pos = np.arange(len(names_s))
    ax2.bar(x_pos - 0.18, np.minimum(sig_T_pct, 100.0), width=0.34, color="#1B365D", label=r"$\sigma(T_0)/T_0$ [%] (capped 100%)")
    ax2_r = ax2.twinx()
    ax2_r.bar(x_pos + 0.18, [v * 100 for v in sig_b_arr], width=0.34, color="#D84315", alpha=0.85, label=r"$\sigma(\beta_0)\times 100$ [c %] (capped 150%)")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(names_s, fontsize=8.5)
    ax2.set_ylabel(r"Temperature 1$\sigma$ Uncertainty [%]", color="#1B365D")
    ax2_r.set_ylabel(r"Velocity 1$\sigma$ Uncertainty [$\times 10^{-2}c$]", color="#D84315")
    ax2.set_title("Sequential (A) vs. Joint (TK-EATS-BB) Precision", fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.25)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=7.6, loc="upper right")

    plt.tight_layout()
    out_png = os.path.join(out_dir, "Fig_TK_EATS_Validation.png")
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    print(f"\n--> 완료! 그래프 저장: {out_png}")


if __name__ == "__main__":
    main()
