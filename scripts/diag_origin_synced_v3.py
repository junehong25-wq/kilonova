#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
diag_origin_synced_v3.py
연속광 EATS 정점 방출 시점(t_em,apex = u_apex * t_obs)과
선 복사전달 광구 기저 속도(v_line)의 시점 동기화 효과 검증 스크립트.

비교 케이스 (전체 대역 및 J-gap 제외 2조건):
  - A: origin        (현재 v3_patched: 연속광 origin EATS, 선 v_phot = vp(t_obs))
  - B: origin_synced (연속광 origin EATS, 선 v_phot = v_apex = vp * u_apex^-k)
  - C: u=1           (표준 SR 구면 흑체, EATS 제거)
"""

import os
import sys
import json
import numpy as np
import torch
from scipy.optimize import least_squares

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import run_hydro_nfree_tkeats_v3_patched_gpu as v3
import diag_eats_and_bands_v3 as diag

BASE_JSON = "output_results/Hydro_TKEATS_v2_hires_GPU/conv_p_summary.json"
DEVICE = v3.DEVICE
DTYPE = v3.DTYPE


def solve_u_apex(bt0, k, rhs=1.0):
    """정면(mu=1)에서 u * (1 - bt0 * u^-k) = rhs 해를 구함."""
    bt0 = float(np.clip(bt0, 1e-5, 0.80))
    u = rhs / max(1e-5, 1.0 - bt0)
    for _ in range(30):
        bt = min(0.95, bt0 * (u ** (-k)))
        gv = u * (1.0 - bt) - rhs
        gd = 1.0 - (1.0 - k) * bt
        u = max(0.05, u - float(np.clip(gv / max(gd, 1e-4), -0.3 * u, 0.3 * u)))
    return float(u)


def run_map_mode(datasets, init_theta, mode="origin", tag=""):
    """
    mode:
      - 'origin'        : 현재 v3_patched 그대로
      - 'origin_synced' : 연속광은 origin EATS 유지, 선 복사전달(P-Cygni 비율)만 v_apex 사용
      - 'u1'            : 연속광을 표준 SR 구면 흑체(u=1)로 치환
    """
    def eval_res(th):
        th0, v0, n_idx = th[0], th[1], th[2]
        k = 2.0 / (n_idx - 1.0)
        parts = []
        for m, d in enumerate(datasets):
            days = d["days"]
            vp = v0 * ((days / v3.T0_DAYS) ** (-k))
            th_m = th0 * ((days / v3.T0_DAYS) ** (1.0 - k))
            n29 = th_m ** 2
            off = 3 + 6 * m
            tp, vm, tau0, eta, a1, a2 = th[off:off + 6]

            with torch.no_grad():
                if mode == "origin":
                    vals = (tp, n29, vp, vm, tau0, eta, 3.0, a1, a2)
                    f_full, _, _ = v3.synthesize_batch_gpu(
                        d["w_aa_t"], d["w_m_t"],
                        *[torch.tensor([float(v)], device=DEVICE, dtype=DTYPE) for v in vals],
                        k_eats=float(k),
                    )
                    mod = f_full[0].cpu().numpy()

                elif mode == "origin_synced":
                    # 1) 연속광: 기존 origin EATS (t_obs, vp 기준)
                    vals_c = (tp, n29, vp, vm, 0.0, 0.0, 3.0, 0.0, 0.0)
                    f_c_orig, _, _ = v3.synthesize_batch_gpu(
                        d["w_aa_t"], d["w_m_t"],
                        *[torch.tensor([float(v)], device=DEVICE, dtype=DTYPE) for v in vals_c],
                        k_eats=float(k),
                    )
                    # 2) 선 복사전달: 정점 방출 시점의 감속 속도 v_apex 로 동기화
                    u_apex = solve_u_apex(vp, k, rhs=1.0)
                    v_apex = vp * (u_apex ** (-k))
                    vm_sync = max(vm, v_apex + 1e-3)

                    vals_line_full = (tp, n29, v_apex, vm_sync, tau0, eta, 3.0, a1, a2)
                    vals_line_cont = (tp, n29, v_apex, vm_sync, 0.0, 0.0, 3.0, 0.0, 0.0)
                    f_l_full, _, _ = v3.synthesize_batch_gpu(
                        d["w_aa_t"], d["w_m_t"],
                        *[torch.tensor([float(v)], device=DEVICE, dtype=DTYPE) for v in vals_line_full],
                        k_eats=float(k),
                    )
                    f_l_cont, _, _ = v3.synthesize_batch_gpu(
                        d["w_aa_t"], d["w_m_t"],
                        *[torch.tensor([float(v)], device=DEVICE, dtype=DTYPE) for v in vals_line_cont],
                        k_eats=float(k),
                    )
                    ratio = f_l_full[0] / torch.clamp(f_l_cont[0], min=1e-30)
                    mod = (f_c_orig[0] * ratio).cpu().numpy()

                elif mode == "u1":
                    vals = (tp, n29, vp, vm, tau0, eta, 3.0, a1, a2)
                    vals_c = (tp, n29, vp, vm, 0.0, 0.0, 3.0, 0.0, 0.0)
                    f_full, _, _ = v3.synthesize_batch_gpu(
                        d["w_aa_t"], d["w_m_t"],
                        *[torch.tensor([float(v)], device=DEVICE, dtype=DTYPE) for v in vals],
                        k_eats=float(k),
                    )
                    f_c_orig, _, _ = v3.synthesize_batch_gpu(
                        d["w_aa_t"], d["w_m_t"],
                        *[torch.tensor([float(v)], device=DEVICE, dtype=DTYPE) for v in vals_c],
                        k_eats=float(k),
                    )
                    ratio = f_full[0] / torch.clamp(f_c_orig[0], min=1e-30)
                    f_c_new = diag.f_surf_variant(
                        d["w_m_t"], tp, vp, k, ell=1.0, mode="u1"
                    )[0] * (n29 * 1e-29)
                    mod = (f_c_new * ratio).cpu().numpy()

            parts.append((d["f"] - mod) / d["e"])
        return np.concatenate(parts)

    lo = np.array(init_theta, dtype=np.float64) * 0.5
    hi = np.array(init_theta, dtype=np.float64) * 1.5
    lo[0], hi[0] = 0.3, 1.5
    lo[1], hi[1] = 0.16, 0.36
    lo[2], hi[2] = 3.2, 12.0
    for m in range(4):
        off = 3 + 6 * m
        lo[off:off + 6] = [1500.0, 0.20, 0.05, 0.0, 0.0, 0.0]
        hi[off:off + 6] = [7000.0, 0.65, 5.0, 60.0, 1.5, 1.5]
    x0 = np.clip(np.asarray(init_theta, dtype=np.float64), lo + 1e-5, hi - 1e-5)

    sol = least_squares(eval_res, x0, bounds=(lo, hi), x_scale="jac", diff_step=1e-4, max_nfev=45)
    th0, v0, n_idx = sol.x[0], sol.x[1], sol.x[2]
    dl = (v0 * v3.C_CGS * v3.T0_SEC) / (th0 * 1e-11) / v3.MPC_TO_CM
    h0 = (v3.C_CGS * 1e-5 * v3.Z_COSMIC_MEAN / dl) * (1.0 + 0.5 * (1.0 - v3.Q0_DECEL) * v3.Z_COSMIC_MEAN)
    npix = sum(len(d["w"]) for d in datasets)
    chi2 = float(np.sum(sol.fun ** 2))
    print(
        f"[{tag:<24s}] N={npix:5d} | chi2={chi2:8.1f} (r={chi2/max(1,npix-27):.3f}) | "
        f"n={n_idx:.3f} | v0={v0:.4f}c | DL={dl:.2f} Mpc | H0={h0:.2f}"
    )
    return {"dl": dl, "h0": h0, "n": n_idx, "v0": v0, "chi2": chi2, "x": sol.x}


def main():
    with open(BASE_JSON, "r", encoding="utf-8") as f:
        init_theta = json.load(f)["Hydro_nfree_p3fix_TKEATS_v2"]["med_theta"]

    suites = [
        ("전체 대역 (Baseline Mask)", ()),
        ("J-gap (11500-13100 A) 제외", [(11500, 13100)]),
    ]

    for title, masks in suites:
        print(f"\n=== {title} ===")
        ds = diag.load_datasets(masks)
        r_orig = run_map_mode(ds, init_theta, "origin", "A: origin (v_phot=vp)")
        r_sync = run_map_mode(ds, init_theta, "origin_synced", "B: origin_synced")
        r_u1 = run_map_mode(ds, init_theta, "u1", "C: u=1 (SR BB)")
        print(f"  => sync - origin : dDL={r_sync['dl']-r_orig['dl']:+.2f} Mpc, "
              f"dH0={r_sync['h0']-r_orig['h0']:+.2f}, dchi2={r_sync['chi2']-r_orig['chi2']:+.1f}")
        print(f"  => sync - u=1    : dDL={r_sync['dl']-r_u1['dl']:+.2f} Mpc, "
              f"dH0={r_sync['h0']-r_u1['h0']:+.2f}, dchi2={r_sync['chi2']-r_u1['chi2']:+.1f}")


if __name__ == "__main__":
    main()
