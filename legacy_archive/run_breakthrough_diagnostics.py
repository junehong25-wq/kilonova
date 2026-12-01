#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Breakthrough 1a, 3, 4 통합 정량 진단 스크립트
- 기존 GPU_10Epoch_Relativistic_PureLTE_SrII 결과를 수정하지 않고 읽기 전용으로 분석
"""

import os
import sys
import glob
import json
import numpy as np
import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config.settings import (
    C_CGS, MPC_TO_CM,
    LAM_SR_10036_AA, LAM_SR_10327_AA, LAM_SR_10914_AA,
    Z_COSMIC_MEAN, Z_COSMIC_ERR, Q0_DECEL
)
from src.continuum import DEVICE, DTYPE
from src.models import calc_combined_pcygni_batch_gpu

BASE_DIR = os.path.join(PROJECT_ROOT, "output_results", "GPU_10Epoch_Relativistic_PureLTE_SrII")
SUMMARY_PATH = os.path.join(BASE_DIR, "fit_summary_10epochs.json")
OUT_JSON = os.path.join(BASE_DIR, "breakthrough_diagnostics.json")

# Sr II 삼중항 광학두께 가중 유효 정지 파장 [Å]
LAM_EFF_AA = 0.12 * LAM_SR_10036_AA + 0.82 * LAM_SR_10327_AA + 0.06 * LAM_SR_10914_AA


def calc_v_tau_mean(vphot, vmax, ve):
    """지수 광학두께 프로파일 exp(-(v - vphot)/ve) 가중 평균 속도 <v>_tau"""
    L = np.maximum(vmax - vphot, 1e-6)
    x = L / np.maximum(ve, 1e-6)
    # 수치 안정성을 위해 작은 x는 테일러 전개(L/2), 큰 x는 정확식 사용
    delta_v = np.where(
        x < 1e-3,
        0.5 * L,
        ve - L / np.expm1(np.minimum(x, 500.0))
    )
    return vphot + delta_v


def dl_from_v(v_c, N_29, days):
    """비순환 EPM 광도거리 [Mpc] = (v * c * t) / sqrt(N_29 * 1e-22)"""
    r_cm = v_c * C_CGS * (days * 86400.0)
    theta_rad = np.sqrt(np.maximum(N_29, 1e-8) * 1e-22)
    return (r_cm / theta_rad) / MPC_TO_CM


def h0_from_dl(dl_med, dl_err):
    """허블 상수 H0 [km/s/Mpc] 및 1-sigma 오차 전파"""
    c_kms = C_CGS * 1e-5
    cosmo_corr = 1.0 + 0.5 * (1.0 - Q0_DECEL) * Z_COSMIC_MEAN
    h0 = (c_kms * Z_COSMIC_MEAN / dl_med) * cosmo_corr
    rel_err = np.sqrt((dl_err / dl_med) ** 2 + (Z_COSMIC_ERR / Z_COSMIC_MEAN) ** 2)
    return h0, h0 * rel_err


def find_samples_file(days):
    candidates = [
        os.path.join(BASE_DIR, f"samples_{days:.3f}d.npy"),
        os.path.join(BASE_DIR, f"samples_{days:.2f}d.npy"),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    # 패턴 탐색 폴백
    for p in sorted(glob.glob(os.path.join(BASE_DIR, "samples_*.npy"))):
        try:
            tag = os.path.basename(p).replace("samples_", "").replace("d.npy", "")
            if abs(float(tag) - days) < 0.03:
                return p
        except Exception:
            pass
    return None


def main():
    with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    rows = raw if isinstance(raw, list) else raw.get("epochs", raw.get("results", []))

    # 흡수 최소점 탐색용 고해상도 파장 그리드 (5 Å 간격)
    wave_fine = np.linspace(6200.0, 11200.0, 1001)
    wave_t = torch.as_tensor(wave_fine, device=DEVICE, dtype=DTYPE)
    trough_mask = (wave_fine >= 6500.0) & (wave_fine <= 10200.0)

    diag_epochs = []

    print("\n" + "=" * 116)
    print(" [1단계: 돌파구 1a — 비순환(Non-Circular) EPM 속도별 광도거리 비교 (Pure LTE + Sr II)]")
    print("=" * 116)
    print(f"{'Phase':<14} | {'v_ref':>7} | {'v_phot':>7} | {'<v>_tau':>7} | {'v_trough':>8} | "
          f"{'DL(ref)':>8} | {'DL(phot)':>8} | {'DL(tau)':>8} | {'DL(trough)':>10} | {'trans':>7} | {'Rhat':>6}")
    print("-" * 116)

    rng = np.random.default_rng(42)

    for r in rows:
        days = float(r["days"])
        label = r.get("label", f"+{days:.2f}d")
        params = r.get("parameters", {})
        v_ref = max(0.06, 0.254 - 0.03714 * (days - 1.427))
        rhat = float(r.get("max_Rhat", r.get("gelman_rubin_max", r.get("rhat_max", np.nan))))
        red_chi2 = float(r.get("reduced_chi2", np.nan))

        sfile = find_samples_file(days)
        if sfile is not None:
            flat = np.load(sfile)
            n_sub = min(400, len(flat))
            idx = rng.choice(len(flat), size=n_sub, replace=False)
            sub = flat[idx]
        else:
            # .npy가 없을 경우 중앙값 단일점 폴백
            sub = np.array([[
                params["T_prime"]["median"], params["N_29"]["median"],
                params["vmax"]["median"], params["vphot"]["median"],
                params["tau"]["median"], params["trans"]["median"],
                params["ve"]["median"], params["amp1"]["median"], params["amp2"]["median"]
            ]], dtype=np.float64)

        T_arr, N_arr = sub[:, 0], sub[:, 1]
        vmax_arr, vphot_arr = sub[:, 2], sub[:, 3]
        tau_arr, trans_arr, ve_arr = sub[:, 4], sub[:, 5], sub[:, 6]

        # GPU 배치로 실제 합성 Sr II P-Cygni 프로파일 생성 -> 흡수골 최저 파장 추출
        th_t = torch.as_tensor(sub, device=DEVICE, dtype=DTYPE)
        with torch.no_grad():
            pcyg_t = calc_combined_pcygni_batch_gpu(
                wave_t, th_t[:, 2], th_t[:, 3], th_t[:, 4], th_t[:, 5], th_t[:, 6],
                days, use_nlte=False
            )
        pcyg_np = pcyg_t.cpu().numpy()

        # 흡수 최소점 파장 -> 특수상대론적 도플러 속도 v_trough/c
        sub_pcyg = pcyg_np[:, trough_mask]
        min_idx = np.argmin(sub_pcyg, axis=1)
        lam_min = wave_fine[trough_mask][min_idx]
        v_trough_arr = (LAM_EFF_AA**2 - lam_min**2) / (LAM_EFF_AA**2 + lam_min**2)
        v_tau_arr = calc_v_tau_mean(vphot_arr, vmax_arr, ve_arr)

        # 각 속도 정의별 비순환 EPM 거리 사후분포
        dl_ref_arr = dl_from_v(np.full_like(N_arr, v_ref), N_arr, days)
        dl_phot_arr = dl_from_v(vphot_arr, N_arr, days)
        dl_tau_arr = dl_from_v(v_tau_arr, N_arr, days)
        dl_trough_arr = dl_from_v(v_trough_arr, N_arr, days)

        def stats(arr):
            p16, p50, p84 = np.percentile(arr, [16, 50, 84])
            return float(p50), float(0.5 * (p84 - p16)), float(p50 - p16), float(p84 - p50)

        vp_m, vp_s, _, _ = stats(vphot_arr)
        vt_m, vt_s, _, _ = stats(v_tau_arr)
        vtr_m, vtr_s, _, _ = stats(v_trough_arr)
        dl_ref_m, dl_ref_s, _, _ = stats(dl_ref_arr)
        dl_ph_m, dl_ph_s, _, _ = stats(dl_phot_arr)
        dl_ta_m, dl_ta_s, _, _ = stats(dl_tau_arr)
        dl_tr_m, dl_tr_s, _, _ = stats(dl_trough_arr)
        tr_m, tr_s, _, _ = stats(trans_arr)
        T_m, T_s, _, _ = stats(T_arr)
        N_m, N_s, _, _ = stats(N_arr)

        print(f"{label:<14} | {v_ref:6.3f}c | {vp_m:6.3f}c | {vt_m:6.3f}c | {vtr_m:7.3f}c | "
              f"{dl_ref_m:8.2f} | {dl_ph_m:8.2f} | {dl_ta_m:8.2f} | {dl_tr_m:10.2f} | {tr_m:7.2f} | {rhat:6.3f}")

        diag_epochs.append({
            "label": label, "days": days, "red_chi2": red_chi2, "max_Rhat": rhat,
            "T_prime": T_m, "N_29": N_m, "trans": tr_m,
            "v_ref": v_ref, "v_phot": vp_m, "v_phot_err": vp_s,
            "v_tau_mean": vt_m, "v_tau_err": vt_s,
            "v_trough": vtr_m, "v_trough_err": vtr_s,
            "lam_min_AA": float(np.median(lam_min)),
            "DL_ref": [dl_ref_m, dl_ref_s],
            "DL_phot": [dl_ph_m, dl_ph_s],
            "DL_tau": [dl_ta_m, dl_ta_s],
            "DL_trough": [dl_tr_m, dl_tr_s],
        })

    # 1~4일차 광구기 요약 및 결합 거리 / H0 비교
    early = diag_epochs[:4]
    print("\n" + "=" * 95)
    print(" [초기 광구기(1~4일차) 속도 정의별 결합 D_L 및 H_0 비교 (단순 평균 ± 표준편차 / 역분산 가중)]")
    print("=" * 95)
    for key, name in [
        ("DL_ref", "v_ref (기준 궤적)"),
        ("DL_phot", "v_phot (내측 쉘 경계)"),
        ("DL_tau", "<v>_tau (광학두께 가중 평균)"),
        ("DL_trough", "v_trough (실제 흡수 최소점)"),
    ]:
        vals = np.array([e[key][0] for e in early])
        errs = np.maximum(np.array([e[key][1] for e in early]), 0.1)
        mean_u, std_u = float(np.mean(vals)), float(np.std(vals, ddof=1))
        w = 1.0 / (errs ** 2)
        mean_w = float(np.sum(w * vals) / np.sum(w))
        err_w = float(np.sqrt(1.0 / np.sum(w)))
        h0_u, h0_ue = h0_from_dl(mean_u, max(std_u / np.sqrt(len(vals)), err_w))
        print(f"  * {name:<26}: 에포크별={np.round(vals, 2)} | 단순평균={mean_u:.2f}±{std_u:.2f} Mpc "
              f"| 가중평균={mean_w:.2f}±{err_w:.2f} Mpc | H0={h0_u:.1f}±{h0_ue:.1f}")

    # 돌파구 4: 연속광 횡단 속도 v_perp(t) -> 유체역학 밀도 기울기 n 및 비대칭 지수 Upsilon(t)
    print("\n" + "=" * 95)
    print(" [돌파구 4 — 연속광 횡단 속도 v_perp(t) 멱법칙 밀도 지수 n 및 층화/비대칭 지도 Upsilon(t)]")
    print("=" * 95)
    t_early = np.array([e["days"] for e in early])
    N_early = np.array([e["N_29"] for e in early])
    for dl_fid, tag in [(43.8, "EPM 43.8 Mpc"), (40.7, "SBF 40.7 Mpc")]:
        v_perp_cont = (dl_fid * MPC_TO_CM * np.sqrt(N_early * 1e-22)) / (t_early * 86400.0 * C_CGS)
        slope, intercept = np.polyfit(np.log(t_early), np.log(v_perp_cont), 1)
        k_rec = -slope
        n_dens = 1.0 + 2.0 / k_rec if k_rec > 0 else np.nan
        print(f"  [{tag}] v_perp_cont(1~4d) = {np.round(v_perp_cont, 4)} c")
        print(f"      -> 멱법칙 후퇴 지수 k = {k_rec:.3f} (v_perp ~ t^(-{k_rec:.3f})) => 외곽 밀도 기울기 n = {n_dens:.2f} (rho ~ v^(-{n_dens:.2f}))")
        ups_ph = (v_perp_cont - np.array([e["v_phot"] for e in early])) / (v_perp_cont + np.array([e["v_phot"] for e in early]))
        ups_tr = (v_perp_cont - np.array([e["v_trough"] for e in early])) / (v_perp_cont + np.array([e["v_trough"] for e in early]))
        print(f"      -> Upsilon(v_phot)   (1~4d) = {np.round(ups_ph, 3)}")
        print(f"      -> Upsilon(v_trough) (1~4d) = {np.round(ups_tr, 3)}")

    # 돌파구 3: trans(t) = 1.0 교차 시점 (t_eq) 계산
    t_all = np.array([e["days"] for e in diag_epochs[:5]])
    tr_all = np.array([e["trans"] for e in diag_epochs[:5]])
    t_eq = None
    for i in range(len(t_all) - 1):
        if tr_all[i] <= 1.0 <= tr_all[i + 1]:
            frac = (np.log10(1.0) - np.log10(max(tr_all[i], 1e-4))) / (np.log10(tr_all[i + 1]) - np.log10(max(tr_all[i], 1e-4)))
            t_eq = float(t_all[i] + frac * (t_all[i + 1] - t_all[i]))
            break
    print("\n" + "=" * 95)
    print(f" [돌파구 3 — trans(t) 상전이 임계 시점 (순수 산란 trans=1.0 통과)]: t_eq = +{t_eq:.2f} d" if t_eq else " [돌파구 3] t_eq 미검출")
    print("=" * 95)

    out_payload = {"t_eq_trans1": t_eq, "epochs": diag_epochs}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    print(f"\n[저장 완료] {OUT_JSON}\n")


if __name__ == "__main__":
    main()
