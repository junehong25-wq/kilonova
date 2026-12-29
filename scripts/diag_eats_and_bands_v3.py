#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
diag_eats_and_bands_v3.py
v3_patched 동일 데이터/격자에서
  1) EATS 시간 영점 비교: origin(u>1, 현재) vs no_eats(u=1) vs apex(u<=1, Sneppen식)
  2) Leave-One-Band-Out 비교: 어떤 마스크 대역이 DL -1.82 Mpc 이동을 만들었는지 분리
(기존 Baseline med_theta에서 출발하는 고속 MAP 진단, 약 1~2분)
"""

import os, sys, json
import numpy as np
import torch
from scipy.optimize import least_squares

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import run_hydro_nfree_tkeats_v3_patched_gpu as v3

BASE_DIR = "output_results/Hydro_TKEATS_v2_hires_GPU"
BASE_JSON = os.path.join(BASE_DIR, "conv_p_summary.json")

DEVICE = v3.DEVICE
DTYPE = v3.DTYPE


@torch.no_grad()
def f_surf_variant(wave_m_t, T_p, beta_phot, k_eats, ell=1.0, mode="origin"):
    """mode: 'origin' (u>1, 현재), 'u1' (u=1 고정), 'apex' (u<=1, Sneppen식 정점 기준)"""
    bt0 = float(np.clip(beta_phot, 1e-5, 0.80))
    if mode == "u1":
        # 일반 상대론적 흑체 (EATS 면적/온도 변조 제거)
        bt = torch.tensor(bt0, device=DEVICE, dtype=DTYPE)
        gamma = torch.rsqrt(1.0 - bt ** 2)
        mu = bt + (1.0 - bt) * v3.GL_MU_N
        dmu_w = (1.0 - bt) * v3.GL_MU_W
        delta = 1.0 / (gamma * (1.0 - mu * bt))
        x = torch.clamp(v3.HC_OVER_K / (wave_m_t[:, None] * delta[None, :] * T_p), 1e-6, 700.0)
        b_lam = v3.TWO_HC2 / ((wave_m_t[:, None] ** 5) * torch.expm1(x))
        ang_w = ((mu - bt) / (1.0 - mu * bt)) * dmu_w  # projected factor
        # 표준 SR 구면 흑체 (mu' in [0,1])
        mup = v3.GL_MU_N
        d_mup = gamma * (1.0 + bt * mup)
        w_mup = gamma * ((mup + bt) / (d_mup ** 3)) * v3.GL_MU_W
        x2 = torch.clamp(v3.HC_OVER_K / (wave_m_t[:, None] * d_mup[None, :] * T_p), 1e-6, 700.0)
        b2 = v3.TWO_HC2 / ((wave_m_t[:, None] ** 5) * torch.expm1(x2))
        return (2.0 * np.pi * torch.sum(b2 * w_mup[None, :], dim=-1))[None, :]

    # origin: u[1 - mu*beta(u)] = 1 (현재 v3_patched)
    # apex  : u[1 - mu*beta(u)] = 1 - bt0  (mu=1에서 u=1, limb에서 u<1)
    rhs = 1.0 if mode == "origin" else (1.0 - bt0)
    k = float(np.clip(k_eats, 0.0, 0.85))
    lo, hi = 0.05, 6.0
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        bm = min(0.95, bt0 * (mid ** (-k)))
        if mid * (1.0 - (1.0 - k) * (bm ** 2)) - rhs < 0.0:
            lo = mid
        else:
            hi = mid
    u_limb = 0.5 * (lo + hi)
    b_limb = min(0.95, bt0 * (u_limb ** (-k)))
    mu_min = (1.0 - k) * b_limb

    mu = mu_min + (1.0 - mu_min) * v3.GL_MU_N
    dmu_w = (1.0 - mu_min) * v3.GL_MU_W

    u = rhs / torch.clamp(1.0 - mu * b_limb, min=0.05)
    for _ in range(20):
        bt = torch.clamp(bt0 * (u ** (-k)), 1e-6, 0.95)
        g_val = u * (1.0 - mu * bt) - rhs
        g_der = 1.0 - mu * (1.0 - k) * bt
        u = torch.clamp(u - torch.clamp(g_val / torch.clamp(g_der, min=1e-4), -0.3 * u, 0.3 * u), min=0.05)

    # apex 온도 기준
    u_apex = rhs / max(1e-5, (1.0 - bt0))
    for _ in range(20):
        ba = min(0.95, bt0 * (u_apex ** (-k)))
        gv = u_apex * (1.0 - ba) - rhs
        gd = 1.0 - (1.0 - k) * ba
        u_apex = max(0.05, u_apex - np.clip(gv / max(gd, 1e-4), -0.3 * u_apex, 0.3 * u_apex))

    bt = torch.clamp(bt0 * (u ** (-k)), 1e-6, 0.95)
    gamma = torch.rsqrt(1.0 - bt ** 2)
    delta = 1.0 / (gamma * (1.0 - mu * bt))
    alpha_r = 0.5 * (1.0 - k) + 0.25 * ell
    u_rel = u / max(u_apex, 1e-6)
    T_loc = T_p * (u_rel ** (-alpha_r))

    area_fac = (u ** (2.0 * (1.0 - k))) * ((mu - (1.0 - k) * bt) / (1.0 - mu * (1.0 - k) * bt))
    ang_w = torch.clamp(area_fac, min=0.0) * dmu_w

    x = torch.clamp(v3.HC_OVER_K / (wave_m_t[:, None] * delta[None, :] * T_loc[None, :]), 1e-6, 700.0)
    b_lam = v3.TWO_HC2 / ((wave_m_t[:, None] ** 5) * torch.expm1(x))
    return (2.0 * np.pi * torch.sum(b_lam * ang_w[None, :], dim=-1))[None, :]


def load_datasets(extra_masks=()):
    ds = []
    for p in v3.PHASES:
        local_file = os.path.join(BASE_DIR, p["file"])
        w_c, f_c, e_c, _, _ = v3.load_clean_spectrum(p["url"], local_file)
        err = np.maximum(e_c, 0.05 * np.abs(f_c))
        w, f, e = w_c[::v3.SUBSAMPLE_STEP], f_c[::v3.SUBSAMPLE_STEP], err[::v3.SUBSAMPLE_STEP]
        m = np.ones_like(w, dtype=bool)
        for lo, hi in extra_masks:
            m &= ~((w >= lo) & (w <= hi))
        w, f, e = w[m], f[m], e[m]
        ds.append({
            "days": float(p["days"]),
            "w": w, "f": f, "e": e,
            "w_aa_t": torch.tensor(w, device=DEVICE, dtype=DTYPE),
            "w_m_t": torch.tensor(w * 1e-10, device=DEVICE, dtype=DTYPE),
        })
    return ds


def run_map(datasets, init_theta, eats_mode="origin", tag=""):
    def eval_res(th):
        th0, v0, n_idx = th[0], th[1], th[2]
        k = 2.0 / (n_idx - 1.0)
        dl_stat = (v0 * v3.C_CGS * v3.T0_SEC) / (th0 * 1e-11) / v3.MPC_TO_CM
        parts = []
        for m, d in enumerate(datasets):
            days = d["days"]
            vp = v0 * ((days / v3.T0_DAYS) ** (-k))
            th_m = th0 * ((days / v3.T0_DAYS) ** (1.0 - k))
            n29 = th_m ** 2
            off = 3 + 6 * m
            tp, vm, tau0, eta, a1, a2 = th[off:off + 6]
            vals = (tp, n29, vp, vm, tau0, eta, 3.0, a1, a2)
            with torch.no_grad():
                f_full, _, _ = v3.synthesize_batch_gpu(
                    d["w_aa_t"], d["w_m_t"],
                    *[torch.tensor([float(v)], device=DEVICE, dtype=DTYPE) for v in vals],
                    k_eats=float(k),
                )
                if eats_mode != "origin":
                    # 연속광만 variant로 치환 (P-Cygni 비율 유지)
                    vals_c = (tp, n29, vp, vm, 0.0, 0.0, 3.0, 0.0, 0.0)
                    f_c_orig, _, _ = v3.synthesize_batch_gpu(
                        d["w_aa_t"], d["w_m_t"],
                        *[torch.tensor([float(v)], device=DEVICE, dtype=DTYPE) for v in vals_c],
                        k_eats=float(k),
                    )
                    ratio = f_full[0] / torch.clamp(f_c_orig[0], min=1e-30)
                    f_c_new = f_surf_variant(d["w_m_t"], tp, vp, k, ell=1.0, mode=eats_mode)[0] * (n29 * 1e-29)
                    mod = (f_c_new * ratio).cpu().numpy()
                else:
                    mod = f_full[0].cpu().numpy()
            parts.append((d["f"] - mod) / d["e"])
        return np.concatenate(parts)

    lo = np.array(init_theta) * 0.5
    hi = np.array(init_theta) * 1.5
    lo[0], hi[0] = 0.3, 1.5
    lo[1], hi[1] = 0.16, 0.36
    lo[2], hi[2] = 3.2, 12.0
    for m in range(4):
        off = 3 + 6 * m
        lo[off:off+6] = [1500.0, 0.20, 0.05, 0.0, 0.0, 0.0]
        hi[off:off+6] = [7000.0, 0.65, 5.0, 60.0, 1.5, 1.5]
    x0 = np.clip(np.asarray(init_theta, dtype=np.float64), lo + 1e-5, hi - 1e-5)

    sol = least_squares(eval_res, x0, bounds=(lo, hi), x_scale="jac", diff_step=1e-4, max_nfev=45)
    th0, v0, n_idx = sol.x[0], sol.x[1], sol.x[2]
    dl = (v0 * v3.C_CGS * v3.T0_SEC) / (th0 * 1e-11) / v3.MPC_TO_CM
    h0 = (v3.C_CGS * 1e-5 * v3.Z_COSMIC_MEAN / dl) * (1.0 + 0.5 * (1.0 - v3.Q0_DECEL) * v3.Z_COSMIC_MEAN)
    npix = sum(len(d["w"]) for d in datasets)
    chi2 = float(np.sum(sol.fun ** 2))
    print(f"[{tag:<24s}] N={npix:5d} | chi2={chi2:8.1f} (r={chi2/max(1,npix-27):.3f}) | "
          f"n={n_idx:.3f} | v0={v0:.4f}c | DL={dl:.2f} Mpc | H0={h0:.2f}")
    return dl, h0, n_idx, chi2


def main():
    with open(BASE_JSON) as f:
        d_base = json.load(f)["Hydro_nfree_p3fix_TKEATS_v2"]
    init_theta = d_base["med_theta"]

    print("=== [1] EATS 시간 영점 분리 진단 (동일 v3_patched 데이터) ===")
    ds_base = load_datasets()
    dl_orig, _, _, _ = run_map(ds_base, init_theta, "origin", "A: origin (u>1, 현재)")
    dl_u1, _, _, _ = run_map(ds_base, init_theta, "u1", "B: no_eats (u=1, SR BB)")
    dl_apex, _, _, _ = run_map(ds_base, init_theta, "apex", "C: apex (u<=1, Sneppen)")
    print(f"  => Delta DL (origin - u=1)  = {dl_orig - dl_u1:+.2f} Mpc")
    print(f"  => Delta DL (origin - apex) = {dl_orig - dl_apex:+.2f} Mpc\n")

    print("=== [2] 대역별 1개씩 제외 (Leave-One-Band-Out) ===")
    band_sets = [
        ("LOBO: O2 (6850/7580)", [(6850, 6960), (7580, 7720)]),
        ("LOBO: H2O ext (13.1/17.5)", [(13100, 14550), (17500, 19400)]),
        ("LOBO: J-gap (11500-13100)", [(11500, 13100)]),
        ("LOBO: SrII wing (9250/11100)", [(9250, 9850), (11100, 11600)]),
    ]
    for label, masks in band_sets:
        dl_m, _, _, _ = run_map(load_datasets(masks), init_theta, "origin", label)
        print(f"  => Delta DL vs Baseline     = {dl_m - dl_orig:+.2f} Mpc")


if __name__ == "__main__":
    main()
