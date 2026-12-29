#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
fit_soar_gemini_vs_xshooter_v3.py
패치된 v3 GPU 물리 엔진(run_hydro_nfree_tkeats_v3_patched_gpu.synthesize_batch_gpu)을
직접 import하여 SOAR/GHTS + Gemini-S/FLAMINGOS-2 (+1.47d, +2.46d, +4.49d) 스펙트럼과
VLT/X-shooter Hydro_nfree_p3fix_TKEATS_v2 기준 결과를 교차 검증합니다.

수행 검증 3종:
  1) Out-of-sample (0 free params): X-shooter v3 중앙값 -> SOAR+Gemini 실제 시각 전파 평가
  2) Per-epoch independent fit    : 에포크별 독립 피팅 (k_eats = k_Xsh, actual t_obs_d)
  3) Joint 3-epoch hydro fit      : 공유 (D_L, v0, n) + 동적 k_eats=2/(n-1)
                                    (기본 마스크 & 강화 텔루릭 마스크 2종)
"""

import os
import sys
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import run_hydro_nfree_tkeats_v3_patched_gpu as v3

assert hasattr(v3, "synthesize_batch_gpu"), "v3.synthesize_batch_gpu 를 찾을 수 없습니다."

DEVICE = v3.DEVICE
DTYPE = v3.DTYPE
C_CGS = float(v3.C_CGS)
MPC_TO_CM = float(v3.MPC_TO_CM)
T0_DAYS = float(v3.T0_DAYS)   # 1.427 d (X-shooter OB1 기준)
DAY_TO_S = 86400.0
Z_HOST = 0.00978

# 검증 완료된 X-shooter v3_patched (Hydro_nfree_p3fix_TKEATS_v2) 폴백 참조값
FALLBACK_XSH = {
    "source": "fallback_conv_p_summary_v3",
    "D_L_stat_Mpc": 47.79201235444616,
    "D_L_tot_Mpc": 47.80874181864225,
    "D_L_tot_err": 1.340,
    "H0_km_s_Mpc": 62.285933383654836,
    "n_idx": 5.531740434912029,
    "k_idx": 0.4413315433055742,
    "v0_c": 0.2734185066406724,
    "epochs": {
        "OB1": {"days": 1.427, "T_p": 4264.389576847891, "vp": 0.2734185066406724,
                "vm": 0.47754484707274353, "tau0": 1.2056027319909774,
                "eta": 0.0018108566035486711, "A1": 0.0882603905554925},
        "OB2": {"days": 2.417, "T_p": 3264.8168226268476, "vp": 0.21669957269678986,
                "vm": 0.6018130112259412, "tau0": 1.019159874614314,
                "eta": 3.4471698768143, "A1": 0.26938115502406956},
        "OB4": {"days": 4.403, "T_p": 2556.1368724927756, "vp": 0.16635775193834557,
                "vm": 0.2639607368035347, "tau0": 0.4765415686601042,
                "eta": 25.96437176594521, "A1": 0.2449342208942114},
    },
}


def load_xshooter_ref():
    cand = os.path.join(os.getcwd(), "output_results", "Hydro_TKEATS_v2_hires_GPU", "conv_p_summary.json")
    if os.path.exists(cand):
        with open(cand, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if "Hydro_nfree_p3fix_TKEATS_v2" in raw:
            d = raw["Hydro_nfree_p3fix_TKEATS_v2"]
            mt = d["med_theta"]
            eps = d["epochs"]
            return {
                "source": cand,
                "D_L_stat_Mpc": float(d["D_L_stat_Mpc"]["median"]),
                "D_L_tot_Mpc": float(d["D_L_tot_Mpc"]["median"]),
                "D_L_tot_err": 0.5 * (float(d["D_L_tot_Mpc"]["err_plus"]) + float(d["D_L_tot_Mpc"]["err_minus"])),
                "H0_km_s_Mpc": float(d["H0_km_s_Mpc"]["median"]),
                "n_idx": float(d["n_index"]["median"]),
                "k_idx": float(d["k_index"]["median"]),
                "v0_c": float(d["v0_c"]["median"]),
                "epochs": {
                    "OB1": {"days": float(eps[0]["days"]), "T_p": float(mt[3]), "vp": float(eps[0]["v_phot_c"]["median"]),
                            "vm": float(mt[4]), "tau0": float(mt[5]), "eta": float(mt[6]), "A1": float(mt[7])},
                    "OB2": {"days": float(eps[1]["days"]), "T_p": float(mt[9]), "vp": float(eps[1]["v_phot_c"]["median"]),
                            "vm": float(mt[10]), "tau0": float(mt[11]), "eta": float(mt[12]), "A1": float(mt[13])},
                    "OB4": {"days": float(eps[3]["days"]), "T_p": float(mt[21]), "vp": float(eps[3]["v_phot_c"]["median"]),
                            "vm": float(mt[22]), "tau0": float(mt[23]), "eta": float(mt[24]), "A1": float(mt[25])},
                },
            }
    return FALLBACK_XSH


def apply_telluric_mask(w, strong=False):
    if strong:
        bands = [
            (6850.0, 6960.0), (7580.0, 7720.0),
            (9250.0, 9850.0), (11100.0, 11600.0),
            (13100.0, 14550.0), (17500.0, 19400.0),
        ]
    else:
        bands = [(13100.0, 14450.0), (17500.0, 19250.0)]
    m = np.ones_like(w, dtype=bool)
    for lo, hi in bands:
        m &= ~((w >= lo) & (w <= hi))
    return m


def load_2col_spectrum(path, wmin, wmax, z_corr=0.0, strong_tell=False):
    arr = np.loadtxt(path)
    w = arr[:, 0] / (1.0 + z_corr)
    f = arr[:, 1]
    mask = np.isfinite(w) & np.isfinite(f) & (w >= wmin) & (w <= wmax) & (f > 5e-18)
    mask &= apply_telluric_mask(w, strong=strong_tell)
    return w[mask], f[mask]


def load_combined_epoch(soar_path, gem_path, gem_z_corr=Z_HOST, strong_tell=False):
    w_s, f_s = load_2col_spectrum(soar_path, 4000.0, 7920.0, z_corr=0.0, strong_tell=strong_tell)
    w_g, f_g = load_2col_spectrum(gem_path, 9120.0, 17850.0, z_corr=gem_z_corr, strong_tell=strong_tell)
    w = np.concatenate([w_s, w_g])
    f = np.concatenate([f_s, f_g])
    idx = np.argsort(w)
    src = np.concatenate([np.zeros(len(w_s)), np.ones(len(w_g))])[idx]
    return w[idx], f[idx], src


def compute_n29(v_phot, t_obs_d, dl_mpc):
    return float(((v_phot * C_CGS * t_obs_d * DAY_TO_S) / (dl_mpc * MPC_TO_CM)) ** 2 * 1e22)


@torch.no_grad()
def eval_v3_single(wave_aa_t, wave_m_t, T_p, n29, vp, vm, tau0, eta, amp1, k_eats, p_idx=3.0):
    vals = (T_p, n29, vp, vm, tau0, eta, p_idx, amp1, 0.0)
    f_t, _, _ = v3.synthesize_batch_gpu(
        wave_aa_t, wave_m_t,
        *[torch.tensor([float(v)], device=DEVICE, dtype=DTYPE) for v in vals],
        k_eats=float(k_eats),
    )
    return f_t[0].cpu().numpy()


def prop_h0_stats(dl_val, dl_sigma_stat, rng):
    if not np.isfinite(dl_sigma_stat) or dl_sigma_stat <= 0.0:
        dl_stat_s = np.full(20000, float(dl_val))
    else:
        dl_stat_s = np.clip(rng.normal(float(dl_val), float(dl_sigma_stat), size=20000), 5.0, 200.0)
    dl_tot_s, h0_s = v3.compute_h0_from_dl_stat(dl_stat_s, rng)

    def q(a):
        p16, p50, p84 = np.percentile(a, [16, 50, 84])
        return {"median": float(p50), "err_minus": float(p50 - p16), "err_plus": float(p84 - p50)}

    return q(dl_tot_s), q(h0_s)


def fit_independent_epoch(ep, k_ref, rng):
    ref = ep["ref"]
    vp0 = ref["vp"] * ((ep["days"] / ref["days"]) ** (-k_ref))
    dv0 = max(0.05, min(0.42, ref["vm"] - ref["vp"]))
    init = np.array([47.8, ref["T_p"], vp0, dv0, ref["tau0"], max(1e-3, ref["eta"]), ref["A1"]], dtype=np.float64)
    lo = np.array([25.0, ep["T_bounds"][0], 0.08, 0.02, 0.05, 0.0, 0.0], dtype=np.float64)
    hi = np.array([65.0, ep["T_bounds"][1], 0.36, 0.45, 5.0, ep["eta_max"], 1.5], dtype=np.float64)
    init = np.clip(init, lo + 1e-4 * (hi - lo), hi - 1e-4 * (hi - lo))

    w_aa_t, w_m_t = ep["w_aa_t"], ep["w_m_t"]
    f, err = ep["f_sub"], ep["err_sub"]

    def res(p):
        dl, tp, vp, dv, tau0, eta, a1 = p
        vm = vp + dv
        pen = 0.0
        if vm > 0.65:
            pen = 500.0 * (vm - 0.65)
            vm = 0.65
        n29 = compute_n29(vp, ep["days"], dl)
        mod = eval_v3_single(w_aa_t, w_m_t, tp, n29, vp, vm, tau0, eta, a1, k_eats=k_ref)
        r = (f - mod) / err
        if pen > 0.0:
            r = r + np.sign(np.where(r == 0, 1.0, r)) * pen
        return r

    sol = least_squares(res, init, bounds=(lo, hi), x_scale="jac", diff_step=1e-4, max_nfev=160)
    dl, tp, vp, dv, tau0, eta, a1 = sol.x
    vm = min(0.65, vp + dv)
    n29 = compute_n29(vp, ep["days"], dl)
    mod = eval_v3_single(w_aa_t, w_m_t, tp, n29, vp, vm, tau0, eta, a1, k_eats=k_ref)
    chi2 = float(np.sum(((f - mod) / err) ** 2))
    dof = max(1, len(f) - len(init))

    cov = np.linalg.pinv(sol.jac.T @ sol.jac)
    sig = np.sqrt(np.maximum(np.diag(cov), 0.0))
    dl_tot, h0 = prop_h0_stats(dl, sig[0], rng)

    return {
        "n_pix": int(len(f)),
        "chi2": chi2,
        "red_chi2": float(chi2 / dof),
        "D_L_stat_Mpc": float(dl),
        "D_L_stat_err": float(sig[0]),
        "D_L_tot_Mpc": dl_tot,
        "H0_km_s_Mpc": h0,
        "T_p_K": float(tp),
        "v_phot_c": float(vp),
        "v_max_c": float(vm),
        "N_29": float(n29),
        "tau0": float(tau0),
        "eta_em": float(eta),
        "amp1": float(a1),
        "k_eats_fixed": float(k_ref),
        "model_flux": mod,
    }


def fit_joint_hydro(eps, xsh, rng):
    """공유 (D_L, v0_at_1.427d, n_idx) + 에포크별 (T_p, dv, tau0, eta, amp1), 동적 k_eats=2/(n-1)."""
    init_list = [xsh["D_L_stat_Mpc"], xsh["v0_c"], xsh["n_idx"]]
    lo_list = [25.0, 0.16, 3.4]   # n>=3.4 -> k<=0.833 (calc_f_surf clamp 0.85 내부)
    hi_list = [65.0, 0.36, 12.0]  # n<=12  -> k>=0.182

    for ep in eps:
        ref = ep["ref"]
        dv0 = max(0.05, min(0.42, ref["vm"] - ref["vp"]))
        init_list += [ref["T_p"], dv0, ref["tau0"], max(1e-3, ref["eta"]), ref["A1"]]
        lo_list += [ep["T_bounds"][0], 0.02, 0.05, 0.0, 0.0]
        hi_list += [ep["T_bounds"][1], 0.45, 5.0, ep["eta_max"], 1.5]

    lo = np.array(lo_list, dtype=np.float64)
    hi = np.array(hi_list, dtype=np.float64)
    init = np.clip(np.array(init_list, dtype=np.float64), lo + 1e-4 * (hi - lo), hi - 1e-4 * (hi - lo))

    def res(p):
        dl, v0, n_idx = p[0], p[1], p[2]
        k_dyn = 2.0 / (n_idx - 1.0)
        parts = []
        for i, ep in enumerate(eps):
            off = 3 + 5 * i
            tp, dv, tau0, eta, a1 = p[off:off + 5]
            vp = v0 * ((ep["days"] / T0_DAYS) ** (-k_dyn))
            vm = vp + dv
            pen = 0.0
            if vp < 0.05:
                pen += 500.0 * (0.05 - vp)
                vp = 0.05
            if vm > 0.65:
                pen += 500.0 * (vm - 0.65)
                vm = 0.65
            n29 = compute_n29(vp, ep["days"], dl)
            mod = eval_v3_single(ep["w_aa_t"], ep["w_m_t"], tp, n29, vp, vm, tau0, eta, a1, k_eats=k_dyn)
            r = (ep["f_sub"] - mod) / ep["err_sub"]
            if pen > 0.0:
                r = r + np.sign(np.where(r == 0, 1.0, r)) * pen
            parts.append(r)
        return np.concatenate(parts)

    sol = least_squares(res, init, bounds=(lo, hi), x_scale="jac", diff_step=1e-4, max_nfev=180)
    dl, v0, n_idx = sol.x[0], sol.x[1], sol.x[2]
    k_dyn = 2.0 / (n_idx - 1.0)

    cov = np.linalg.pinv(sol.jac.T @ sol.jac)
    sig = np.sqrt(np.maximum(np.diag(cov), 0.0))
    dl_tot, h0 = prop_h0_stats(dl, sig[0], rng)

    total_chi2, total_pix = 0.0, 0
    ep_out, mods = [], []
    for i, ep in enumerate(eps):
        off = 3 + 5 * i
        tp, dv, tau0, eta, a1 = sol.x[off:off + 5]
        vp = max(0.05, v0 * ((ep["days"] / T0_DAYS) ** (-k_dyn)))
        vm = min(0.65, vp + dv)
        n29 = compute_n29(vp, ep["days"], dl)
        mod = eval_v3_single(ep["w_aa_t"], ep["w_m_t"], tp, n29, vp, vm, tau0, eta, a1, k_eats=k_dyn)
        c2 = float(np.sum(((ep["f_sub"] - mod) / ep["err_sub"]) ** 2))
        total_chi2 += c2
        total_pix += len(ep["f_sub"])
        mods.append(mod)
        ep_out.append({
            "name": ep["name"], "days": ep["days"], "n_pix": int(len(ep["f_sub"])),
            "chi2": c2, "T_p_K": float(tp), "v_phot_c": float(vp), "v_max_c": float(vm),
            "N_29": float(n29), "tau0": float(tau0), "eta_em": float(eta), "amp1": float(a1),
        })

    dof = max(1, total_pix - len(init))
    return {
        "ndim": int(len(init)),
        "total_pixels": int(total_pix),
        "total_chi2": float(total_chi2),
        "global_reduced_chi2": float(total_chi2 / dof),
        "D_L_stat_Mpc": float(dl),
        "D_L_stat_err": float(sig[0]),
        "D_L_tot_Mpc": dl_tot,
        "H0_km_s_Mpc": h0,
        "v0_at_1427d_c": float(v0),
        "v0_err": float(sig[1]),
        "n_idx": float(n_idx),
        "n_err": float(sig[2]),
        "k_dyn": float(k_dyn),
        "epochs": ep_out,
        "model_fluxes": mods,
    }


def main():
    out_dir = os.path.join(os.getcwd(), "output_results", "SOAR_Gemini_CrossVal_v3_GPU")
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(2026)

    xsh = load_xshooter_ref()
    print(f"=== [SOAR+Gemini vs. X-shooter v3_patched Cross-Validation] Device={DEVICE} ===")
    print(f"    X-shooter 기준 소스: {xsh['source']}")
    print(f"    X-shooter ref: D_L={xsh['D_L_tot_Mpc']:.2f}±{xsh['D_L_tot_err']:.2f} Mpc | "
          f"H0={xsh['H0_km_s_Mpc']:.2f} | n={xsh['n_idx']:.3f} | k={xsh['k_idx']:.4f} | v0={xsh['v0_c']:.4f}c\n")

    specs = [
        ("day1.5 (+1.47d)", 1.47, "OB1",
         "ext_spectra/nicholl/nicholl_optical_spectra/gw170817_day1.5_SOAR_restframe_dered.txt",
         "ext_spectra/gemini/final/gw170817-gemini-day1.5-dered-sca.dat",
         (3400.0, 6000.0), 5.0),
        ("day2.5 (+2.46d)", 2.46, "OB2",
         "ext_spectra/nicholl/nicholl_optical_spectra/gw170817_day2.5_SOAR_restframe_dered.txt",
         "ext_spectra/gemini/final/gw170817-gemini-day2.5-dered-sca.dat",
         (2500.0, 4600.0), 15.0),
        ("day4.5 (+4.49d)", 4.49, "OB4",
         "ext_spectra/nicholl/nicholl_optical_spectra/gw170817_day4.5_SOAR_restframe_dered.txt",
         "ext_spectra/gemini/final/gw170817-gemini-day4.5-dered-sca.dat",
         (1900.0, 3600.0), 50.0),
    ]

    summary = {"xshooter_ref": xsh, "out_of_sample": {}, "independent_epochs": {}, "joint_hydro": {}}

    for mask_name, strong_flag in [("standard_mask", False), ("strong_tellmask", True)]:
        eps = []
        for name, td, xkey, sp, gp, tb, emax in specs:
            if not (os.path.exists(sp) and os.path.exists(gp)):
                print(f"[SKIP] {name}: 파일 없음 ({sp} / {gp})")
                continue
            w, f, src = load_combined_epoch(sp, gp, gem_z_corr=Z_HOST, strong_tell=strong_flag)
            w_sub, f_sub, src_sub = w[::2], f[::2], src[::2]
            err_sub = 0.05 * np.abs(f_sub)
            eps.append({
                "name": name, "days": td, "xkey": xkey, "ref": xsh["epochs"][xkey],
                "w_full": w, "f_full": f, "src_full": src,
                "w_sub": w_sub, "f_sub": f_sub, "err_sub": err_sub, "src_sub": src_sub,
                "w_aa_t": torch.tensor(w_sub, device=DEVICE, dtype=DTYPE),
                "w_m_t": torch.tensor(w_sub * 1e-10, device=DEVICE, dtype=DTYPE),
                "T_bounds": tb, "eta_max": emax,
            })

        if not eps:
            print(f"[ERROR] {mask_name}: 유효 스펙트럼 없음")
            continue

        print(f"================ [{mask_name}] ================")

        # 1) Out-of-sample (0 free params)
        oos_mods = {}
        if mask_name == "standard_mask":
            for ep in eps:
                ref = ep["ref"]
                vp_p = xsh["v0_c"] * ((ep["days"] / T0_DAYS) ** (-xsh["k_idx"]))
                dv_p = ref["vm"] - ref["vp"]
                vm_p = min(0.65, vp_p + dv_p)
                n29_p = compute_n29(vp_p, ep["days"], xsh["D_L_stat_Mpc"])
                mod_oos = eval_v3_single(ep["w_aa_t"], ep["w_m_t"], ref["T_p"], n29_p, vp_p, vm_p,
                                         ref["tau0"], ref["eta"], ref["A1"], k_eats=xsh["k_idx"])
                chi2_oos = float(np.sum(((ep["f_sub"] - mod_oos) / ep["err_sub"]) ** 2))
                rc2_oos = chi2_oos / max(1, len(ep["f_sub"]))
                oos_mods[ep["name"]] = mod_oos
                summary["out_of_sample"][ep["name"]] = {
                    "n_pix": int(len(ep["f_sub"])), "chi2": chi2_oos, "red_chi2": float(rc2_oos),
                    "vp_prop": float(vp_p), "T_p_xsh": float(ref["T_p"]),
                }
                print(f"  [Out-of-sample] {ep['name']}: chi2_r={rc2_oos:.3f} (N={len(ep['f_sub'])}, vp_prop={vp_p:.4f}c)")

        # 2) Independent per-epoch fits (standard mask만)
        ind_mods = {}
        if mask_name == "standard_mask":
            for ep in eps:
                res_i = fit_independent_epoch(ep, xsh["k_idx"], rng)
                ind_mods[ep["name"]] = res_i.pop("model_flux")
                summary["independent_epochs"][ep["name"]] = res_i
                print(f"  [Indep v3]      {ep['name']}: D_L={res_i['D_L_tot_Mpc']['median']:.2f}±{res_i['D_L_tot_Mpc']['err_plus']:.2f} Mpc | "
                      f"H0={res_i['H0_km_s_Mpc']['median']:.2f} | vp={res_i['v_phot_c']:.4f}c | "
                      f"T'={res_i['T_p_K']:.0f}K | eta={res_i['eta_em']:.3f} | chi2_r={res_i['red_chi2']:.3f}")

        # 3) Joint 3-epoch hydro fit (dynamic k_eats)
        res_j = fit_joint_hydro(eps, xsh, rng)
        j_mods = res_j.pop("model_fluxes")
        summary["joint_hydro"][mask_name] = res_j
        print(f"  [Joint 3ep {mask_name}] D_L={res_j['D_L_tot_Mpc']['median']:.2f}"
              f"(+{res_j['D_L_tot_Mpc']['err_plus']:.2f}/-{res_j['D_L_tot_Mpc']['err_minus']:.2f}) Mpc | "
              f"H0={res_j['H0_km_s_Mpc']['median']:.2f}"
              f"(+{res_j['H0_km_s_Mpc']['err_plus']:.2f}/-{res_j['H0_km_s_Mpc']['err_minus']:.2f}) | "
              f"v0={res_j['v0_at_1427d_c']:.4f}c | n={res_j['n_idx']:.3f} | k={res_j['k_dyn']:.4f} | "
              f"chi2_r={res_j['global_reduced_chi2']:.3f}\n")

        # 도판 출력 (standard_mask 기준 3x2 패널: 스펙트럼 + 정규화 잔차)
        if mask_name == "standard_mask":
            fig, axes = plt.subplots(2, len(eps), figsize=(5.6 * len(eps), 6.8), dpi=220,
                                     gridspec_kw={"height_ratios": [2.2, 1.0]}, sharex="col")
            if len(eps) == 1:
                axes = axes[:, None]
            for col, (ep, mj) in enumerate(zip(eps, j_mods)):
                ax, axr = axes[0, col], axes[1, col]
                w, f, src = ep["w_full"], ep["f_full"], ep["src_full"]
                ws, fs, es = ep["w_sub"], ep["f_sub"], ep["err_sub"]
                mi = ind_mods[ep["name"]]
                mo = oos_mods[ep["name"]]

                ax.plot(w[src == 0], f[src == 0] * 1e16, color="#90A4AE", lw=0.65, alpha=0.85, label="SOAR/GHTS")
                ax.plot(w[src == 1], f[src == 1] * 1e16, color="#455A64", lw=0.65, alpha=0.85, label="Gemini/F2")
                ax.plot(ws, mo * 1e16, color="#2E7D32", lw=1.1, ls=":", label="X-sh v3 pred (0 free)")
                ax.plot(ws, mi * 1e16, color="#B71C1C", lw=1.3, ls="--",
                        label=f"Indep v3 ($D_L$={summary['independent_epochs'][ep['name']]['D_L_stat_Mpc']:.1f})")
                ax.plot(ws, mj * 1e16, color="#1B365D", lw=1.6,
                        label=f"Joint v3 ($D_L$={res_j['D_L_stat_Mpc']:.1f}, $n$={res_j['n_idx']:.2f})")
                ax.axvline(10327.0, color="gray", ls=":", lw=0.8)
                ax.set_title(f"AT2017gfo {ep['name']}", fontweight="bold")
                if col == 0:
                    ax.set_ylabel(r"$F_\lambda$ [$10^{-16}\ \mathrm{erg\,s^{-1}\,cm^{-2}\,\AA^{-1}}$]")
                    axr.set_ylabel(r"$(F_{\mathrm{obs}}-F_{\mathrm{mod}})/\sigma$")
                ax.legend(fontsize=7.0, loc="upper right")
                ax.grid(True, alpha=0.25)

                axr.axhline(0.0, color="k", lw=0.7)
                axr.plot(ws, (fs - mo) / es, color="#2E7D32", lw=0.6, alpha=0.55)
                axr.plot(ws, (fs - mj) / es, color="#1B365D", lw=0.75, alpha=0.9)
                axr.set_ylim(-5.0, 5.0)
                axr.set_xlim(3900, 17900)
                axr.set_xlabel(r"Rest Wavelength [$\mathrm{\AA}$]")
                axr.grid(True, alpha=0.25)

            plt.tight_layout()
            out_png = os.path.join(out_dir, "Fig_SOAR_Gemini_CrossVal_v3.png")
            fig.savefig(out_png, dpi=220)
            plt.close(fig)
            print(f"--> 시각화 저장: {out_png}")

    out_json = os.path.join(out_dir, "crossval_v3_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"--> 요약 JSON 저장: {out_json}")


if __name__ == "__main__":
    main()
