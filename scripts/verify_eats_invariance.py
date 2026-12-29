#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
verify_eats_invariance.py
1) 동일 물리적 광구 표면에서 origin(u>1) vs apex(w<=1, t_ref=t_em,apex, beta_ref=beta_apex)의
   연속광 플럭스가 기계 정밀도(~1e-15) 수준으로 완전히 일치하는지 검증
2) OB1-OB4 각 에포크의 u_apex, t_em,apex, v_apex vs vp(선 복사전달 입력값), 반경 비율 출력
3) diag_eats_and_bands_v3.py에서 apex에 t_obs를 그대로 넣었을 때 생기는 DL 축소 비율 확인
"""

import os, sys, json
import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import run_hydro_nfree_tkeats_v3_patched_gpu as v3
from diag_eats_and_bands_v3 import f_surf_variant

DEVICE = v3.DEVICE
DTYPE = v3.DTYPE


def solve_u_apex(bt0, k, rhs=1.0):
    u = rhs / max(1e-5, 1.0 - bt0)
    for _ in range(30):
        bt = min(0.95, bt0 * (u ** (-k)))
        gv = u * (1.0 - bt) - rhs
        gd = 1.0 - (1.0 - k) * bt
        u = max(0.05, u - np.clip(gv / max(gd, 1e-4), -0.3 * u, 0.3 * u))
    return float(u)


def main():
    base_json = "output_results/Hydro_TKEATS_v2_hires_GPU/conv_p_summary.json"
    with open(base_json, "r", encoding="utf-8") as f:
        d = json.load(f)["Hydro_nfree_p3fix_TKEATS_v2"]

    mt = d["med_theta"]
    th0, v0, n_idx = mt[0], mt[1], mt[2]
    k = 2.0 / (n_idx - 1.0)
    dl_base = d["D_L_stat_Mpc"]["median"]

    wave_aa = np.array([5000.0, 8000.0, 10327.0, 15000.0, 20000.0])
    wave_m_t = torch.tensor(wave_aa * 1e-10, device=DEVICE, dtype=DTYPE)

    print("=== [1] 좌표 불변성 검증 (동일 물리적 광구 표면) ===")
    tp_ob1 = mt[3]
    # A: origin (t_obs = 1.427 d, beta_0 = v0)
    f_orig = f_surf_variant(wave_m_t, tp_ob1, v0, k, ell=1.0, mode="origin")[0].cpu().numpy()

    # B: 동일한 물리적 정점을 apex 좌표로 재표현 (t_ref = u_apex * t_obs, beta_ref = v0 * u_apex^-k)
    u_apex = solve_u_apex(v0, k, rhs=1.0)
    beta_apex = v0 * (u_apex ** (-k))
    area_scale = u_apex ** (2.0 * (1.0 - k))  # (theta_apex / theta_0)^2

    f_apex_same_surf = f_surf_variant(wave_m_t, tp_ob1, beta_apex, k, ell=1.0, mode="apex")[0].cpu().numpy()
    f_apex_matched = f_apex_same_surf * area_scale

    # C: diag_eats_and_bands_v3.py에서 했던 방식 (t_obs 그대로, beta_0 그대로 apex 대입)
    f_apex_unmatched = f_surf_variant(wave_m_t, tp_ob1, v0, k, ell=1.0, mode="apex")[0].cpu().numpy()

    print(f"OB1: v0={v0:.4f}c, k={k:.4f}, u_apex={u_apex:.4f}, beta_apex={beta_apex:.4f}c, "
          f"R_orig/R_apex={u_apex**(1-k):.4f}, area_scale={area_scale:.4f}")
    print(f"  max_rel_err(origin vs apex_matched)   = {np.max(np.abs(f_orig - f_apex_matched) / f_orig):.3e}")
    print(f"  ratio(origin / apex_unmatched) @1.03um= {f_orig[2] / f_apex_unmatched[2]:.4f}")
    print(f"  예상 DL_apex (unmatched 단순 스케일)  = {dl_base / (u_apex ** (1.0 - k)):.2f} Mpc\n")

    print("=== [2] OB1-OB4 에포크별 연속광 정점 시점 vs 선 복사전달 입력 속도 ===")
    print(f"{'Epoch':<5} {'t_obs[d]':>8} {'u_apex':>7} {'t_em,ap[d]':>10} {'vp(t_obs)':>10} {'v(u_apex)':>10} {'v차이[%]':>8} {'R비율':>7}")
    for m, p in enumerate(v3.PHASES):
        td = float(p["days"])
        vp = v0 * ((td / v3.T0_DAYS) ** (-k))
        ua = solve_u_apex(vp, k, rhs=1.0)
        va = vp * (ua ** (-k))
        dv_pct = 100.0 * (va - vp) / vp
        print(f"OB{m+1:<3} {td:8.3f} {ua:7.4f} {td*ua:10.3f} {vp:10.4f} {va:10.4f} {dv_pct:+8.2f} {ua**(1-k):7.4f}")

    print("\n=== [3] 파장별 플럭스 비율 (origin / apex_matched vs origin / apex_unmatched) ===")
    for i, w in enumerate(wave_aa):
        print(f"  {w:7.1f} A : matched={f_orig[i]/f_apex_matched[i]:.12f} | unmatched={f_orig[i]/f_apex_unmatched[i]:.4f}")


if __name__ == "__main__":
    main()
