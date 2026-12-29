#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
fit_soar_gemini_vs_xshooter_v3_emp.py
패치된 v3 GPU 엔진을 직접 import하여 SOAR/GHTS + Gemini-S/FLAMINGOS-2 교차검증을
국소 차분 MAD 기반 경험적 오차 모델로 재실행합니다.
  - err = sqrt(sigma_emp^2 + (0.05 * f_smooth)^2)
  - SOAR vs Gemini 개별 chi2_r 및 파장대별 (F_obs / F_Xsh_pred) 비율 진단
  - (A) SOAR+Gemini 통합 검증 (OOS, Indep, Joint 3ep)
  - (B) Gemini/F2 단독 (고신호 NIR) 검증 (OOS, Indep, Joint 3ep)
"""

import os
import sys
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import median_filter
from scipy.optimize import least_squares

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import run_hydro_nfree_tkeats_v3_patched_gpu as v3
from fit_soar_gemini_vs_xshooter_v3 import (
    load_xshooter_ref, apply_telluric_mask, compute_n29,
    eval_v3_single, prop_h0_stats, DEVICE, DTYPE, T0_DAYS, Z_HOST,
)


def estimate_segment_err(w_seg, f_seg, n_bins_target=6, sys_frac=0.05):
    """연속 파장 세그먼트에서 1차 차분 MAD로 픽셀 잡음 sigma_emp를 추정하고
    중앙값 평활 플럭스 기반 5% 계통오차 바닥과 제곱합 결합."""
    m = len(w_seg)
    if m < 8:
        f_sm = np.maximum(np.median(f_seg), 0.0)
        sig_e = np.full(m, max(1e-18, 0.2 * f_sm))
        return np.sqrt(sig_e ** 2 + (sys_frac * f_sm) ** 2), sig_e

    df_abs = np.abs(np.diff(f_seg))
    pad_df = np.r_[df_abs[0], df_abs]

    n_bins = max(1, min(n_bins_target, m // 25))
    edges = np.linspace(0, m, n_bins + 1, dtype=int)
    centers, vals = [], []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if hi <= lo:
            continue
        sig_b = 1.4826 * np.median(pad_df[lo:hi]) / np.sqrt(2.0)
        centers.append(0.5 * (w_seg[lo] + w_seg[hi - 1]))
        vals.append(sig_b)
    if len(centers) == 1:
        sig_emp = np.full(m, vals[0])
    else:
        sig_emp = np.interp(w_seg, centers, vals)

    win = min(31, m if m % 2 == 1 else max(1, m - 1))
    f_sm = np.maximum(median_filter(f_seg, size=win, mode="nearest"), 0.0)
    err_tot = np.sqrt(sig_emp ** 2 + (sys_frac * f_sm) ** 2)
    err_tot = np.maximum(err_tot, 1e-19)
    return err_tot, sig_emp


def load_2col_with_emp_err(path, wmin, wmax, z_corr=0.0, strong_tell=False, gap_aa=50.0):
    arr = np.loadtxt(path)
    w = arr[:, 0] / (1.0 + z_corr)
    f = arr[:, 1]
    mask = np.isfinite(w) & np.isfinite(f) & (w >= wmin) & (w <= wmax) & (f > 0.0)
    mask &= apply_telluric_mask(w, strong=strong_tell)
    w, f = w[mask], f[mask]
    idx = np.argsort(w)
    w, f = w[idx], f[idx]

    if len(w) == 0:
        return w, f, np.array([]), np.array([])

    # 텔루릭 등 50 A 이상 갭을 기준으로 세그먼트 분리 후 노이즈 추정
    breaks = np.where(np.diff(w) > gap_aa)[0] + 1
    segs = np.split(np.arange(len(w)), breaks)
    err_out = np.zeros_like(f)
    sig_out = np.zeros_like(f)
    for sg in segs:
        e_s, s_s = estimate_segment_err(w[sg], f[sg])
        err_out[sg] = e_s
        sig_out[sg] = s_s
    return w, f, err_out, sig_out


def load_combined_emp(soar_path, gem_path, gem_z_corr=Z_HOST, strong_tell=False, include_soar=True):
    w_g, f_g, e_g, s_g = load_2col_with_emp_err(gem_path, 9120.0, 17850.0, z_corr=gem_z_corr, strong_tell=strong_tell)
    if not include_soar:
        return w_g, f_g, e_g, s_g, np.ones(len(w_g))
    w_s, f_s, e_s, s_s = load_2col_with_emp_err(soar_path, 4000.0, 7920.0, z_corr=0.0, strong_tell=strong_tell)
    w = np.concatenate([w_s, w_g])
    f = np.concatenate([f_s, f_g])
    e = np.concatenate([e_s, e_g])
    s = np.concatenate([s_s, s_g])
    src = np.concatenate([np.zeros(len(w_s)), np.ones(len(w_g))])
    idx = np.argsort(w)
    return w[idx], f[idx], e[idx], s[idx], src[idx]


def band_diagnostics(w, f, err, src, mod):
    out = {}
    for sname, sflag in [("SOAR", 0), ("Gemini", 1)]:
        m = (src == sflag)
        if np.any(m):
            c2 = float(np.sum(((f[m] - mod[m]) / err[m]) ** 2))
            out[sname] = {
                "n": int(np.sum(m)),
                "chi2_r": float(c2 / np.sum(m)),
                "med_ratio_obs_over_mod": float(np.median(f[m] / np.maximum(mod[m], 1e-30))),
                "med_rel_err": float(np.median(err[m] / np.maximum(np.abs(mod[m]), 1e-30))),
            }
    bands = [("4000-5500", 4000, 5500), ("5500-7920", 5500, 7920),
             ("9120-11500", 9120, 11500), ("11500-13100", 11500, 13100),
             ("14450-17500", 14450, 17500)]
    out["bands"] = {}
    for bname, lo, hi in bands:
        m = (w >= lo) & (w <= hi)
        if np.sum(m) >= 5:
            out["bands"][bname] = {
                "n": int(np.sum(m)),
                "med_ratio": float(np.median(f[m] / np.maximum(mod[m], 1e-30))),
                "chi2_r": float(np.mean(((f[m] - mod[m]) / err[m]) ** 2)),
            }
    return out


def fit_indep(ep, k_ref, rng):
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
        vm_raw = vp + dv
        pen = 500.0 * max(0.0, vm_raw - 0.65)
        vm = min(0.65, vm_raw)
        n29 = compute_n29(vp, ep["days"], dl)
        mod = eval_v3_single(w_aa_t, w_m_t, tp, n29, vp, vm, tau0, eta, a1, k_eats=k_ref)
        return np.append((f - mod) / err, pen)

    sol = least_squares(res, init, bounds=(lo, hi), x_scale="jac", diff_step=1e-4, max_nfev=200)
    dl, tp, vp, dv, tau0, eta, a1 = sol.x
    vm = min(0.65, vp + dv)
    n29 = compute_n29(vp, ep["days"], dl)
    mod = eval_v3_single(w_aa_t, w_m_t, tp, n29, vp, vm, tau0, eta, a1, k_eats=k_ref)
    chi2 = float(np.sum(((f - mod) / err) ** 2))
    dof = max(1, len(f) - len(init))

    jac_spec = sol.jac[:-1]
    cov = np.linalg.pinv(jac_spec.T @ jac_spec)
    sig = np.sqrt(np.maximum(np.diag(cov), 0.0))
    dl_tot, h0 = prop_h0_stats(dl, sig[0], rng)

    return {
        "n_pix": int(len(f)), "chi2": chi2, "red_chi2": float(chi2 / dof),
        "D_L_stat_Mpc": float(dl), "D_L_stat_err": float(sig[0]),
        "D_L_tot_Mpc": dl_tot, "H0_km_s_Mpc": h0,
        "T_p_K": float(tp), "v_phot_c": float(vp), "v_max_c": float(vm),
        "N_29": float(n29), "tau0": float(tau0), "eta_em": float(eta), "amp1": float(a1),
        "diag": band_diagnostics(ep["w_sub"], f, err, ep["src_sub"], mod),
        "model_flux": mod,
    }


def fit_joint(eps, xsh, rng):
    init_list = [xsh["D_L_stat_Mpc"], xsh["v0_c"], xsh["n_idx"]]
    lo_list = [25.0, 0.16, 3.4]
    hi_list = [65.0, 0.36, 12.0]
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
        parts, pens = [], []
        for i, ep in enumerate(eps):
            off = 3 + 5 * i
            tp, dv, tau0, eta, a1 = p[off:off + 5]
            vp_raw = v0 * ((ep["days"] / T0_DAYS) ** (-k_dyn))
            vm_raw = vp_raw + dv
            pens.append(500.0 * max(0.0, 0.05 - vp_raw))
            pens.append(500.0 * max(0.0, vm_raw - 0.65))
            vp = max(0.05, vp_raw)
            vm = min(0.65, vm_raw)
            n29 = compute_n29(vp, ep["days"], dl)
            mod = eval_v3_single(ep["w_aa_t"], ep["w_m_t"], tp, n29, vp, vm, tau0, eta, a1, k_eats=k_dyn)
            parts.append((ep["f_sub"] - mod) / ep["err_sub"])
        parts.append(np.array(pens))
        return np.concatenate(parts)

    sol = least_squares(res, init, bounds=(lo, hi), x_scale="jac", diff_step=1e-4, max_nfev=220)
    dl, v0, n_idx = sol.x[0], sol.x[1], sol.x[2]
    k_dyn = 2.0 / (n_idx - 1.0)

    n_pens = 2 * len(eps)
    jac_spec = sol.jac[:-n_pens]
    cov = np.linalg.pinv(jac_spec.T @ jac_spec)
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
            "diag": band_diagnostics(ep["w_sub"], ep["f_sub"], ep["err_sub"], ep["src_sub"], mod),
        })

    dof = max(1, total_pix - len(init))
    return {
        "ndim": int(len(init)), "total_pixels": int(total_pix),
        "total_chi2": float(total_chi2), "global_reduced_chi2": float(total_chi2 / dof),
        "D_L_stat_Mpc": float(dl), "D_L_stat_err": float(sig[0]),
        "D_L_tot_Mpc": dl_tot, "H0_km_s_Mpc": h0,
        "v0_at_1427d_c": float(v0), "v0_err": float(sig[1]),
        "n_idx": float(n_idx), "n_err": float(sig[2]), "k_dyn": float(k_dyn),
        "epochs": ep_out, "model_fluxes": mods,
    }


def main():
    out_dir = os.path.join(os.getcwd(), "output_results", "SOAR_Gemini_CrossVal_v3_EmpErr")
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(2026)

    xsh = load_xshooter_ref()
    print(f"=== [SOAR+Gemini Cross-Validation v3 | Empirical MAD Noise + 5% Smooth Floor] Device={DEVICE} ===")
    print(f"    X-shooter ref: D_L={xsh['D_L_tot_Mpc']:.2f}±{xsh['D_L_tot_err']:.2f} Mpc | "
          f"H0={xsh['H0_km_s_Mpc']:.2f} | v0={xsh['v0_c']:.4f}c | n={xsh['n_idx']:.3f}\n")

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

    summary = {"xshooter_ref": xsh, "datasets": {}}

    for mode_key, include_soar in [("SOAR_plus_Gemini", True), ("Gemini_NIR_only", False)]:
        print(f"\n==================== [{mode_key}] ====================")
        eps = []
        for name, td, xkey, sp, gp, tb, emax in specs:
            if not (os.path.exists(gp) and (not include_soar or os.path.exists(sp))):
                print(f"[SKIP] {name}: 파일 없음")
                continue
            w, f, e, s_emp, src = load_combined_emp(sp, gp, gem_z_corr=Z_HOST, strong_tell=False, include_soar=include_soar)
            w_sub, f_sub, e_sub, src_sub = w[::2], f[::2], e[::2], src[::2]
            eps.append({
                "name": name, "days": td, "xkey": xkey, "ref": xsh["epochs"][xkey],
                "w_full": w, "f_full": f, "e_full": e, "src_full": src,
                "w_sub": w_sub, "f_sub": f_sub, "err_sub": e_sub, "src_sub": src_sub,
                "w_aa_t": torch.tensor(w_sub, device=DEVICE, dtype=DTYPE),
                "w_m_t": torch.tensor(w_sub * 1e-10, device=DEVICE, dtype=DTYPE),
                "T_bounds": tb, "eta_max": emax,
            })

        block = {"out_of_sample": {}, "independent_epochs": {}, "joint_hydro": {}}
        oos_mods, ind_mods = {}, {}

        # 1) Out-of-sample 진단 (SOAR vs Gemini 분리 + 파장대별 비율)
        for ep in eps:
            ref = ep["ref"]
            vp_p = xsh["v0_c"] * ((ep["days"] / T0_DAYS) ** (-xsh["k_idx"]))
            vm_p = min(0.65, vp_p + (ref["vm"] - ref["vp"]))
            n29_p = compute_n29(vp_p, ep["days"], xsh["D_L_stat_Mpc"])
            mo = eval_v3_single(ep["w_aa_t"], ep["w_m_t"], ref["T_p"], n29_p, vp_p, vm_p,
                                ref["tau0"], ref["eta"], ref["A1"], k_eats=xsh["k_idx"])
            c2 = float(np.sum(((ep["f_sub"] - mo) / ep["err_sub"]) ** 2))
            rc2 = c2 / max(1, len(ep["f_sub"]))
            dg = band_diagnostics(ep["w_sub"], ep["f_sub"], ep["err_sub"], ep["src_sub"], mo)
            oos_mods[ep["name"]] = mo
            block["out_of_sample"][ep["name"]] = {"n_pix": len(ep["f_sub"]), "chi2": c2, "red_chi2": rc2, "diag": dg}

            parts_s = []
            for sk in ("SOAR", "Gemini"):
                if sk in dg:
                    parts_s.append(f"{sk}: chi2_r={dg[sk]['chi2_r']:.2f}, obs/pred={dg[sk]['med_ratio_obs_over_mod']:.2f}, err={dg[sk]['med_rel_err']*100:.1f}%")
            print(f"  [OOS]   {ep['name']}: total chi2_r={rc2:.3f} | " + " | ".join(parts_s))
            if mode_key == "SOAR_plus_Gemini":
                bline = " ".join([f"{bk}:{bv['med_ratio']:.2f}(c2r={bv['chi2_r']:.1f})" for bk, bv in dg["bands"].items()])
                print(f"          bands -> {bline}")

        # 2) Independent fits
        for ep in eps:
            ri = fit_indep(ep, xsh["k_idx"], rng)
            ind_mods[ep["name"]] = ri.pop("model_flux")
            block["independent_epochs"][ep["name"]] = ri
            print(f"  [Indep] {ep['name']}: D_L={ri['D_L_tot_Mpc']['median']:.2f}(+{ri['D_L_tot_Mpc']['err_plus']:.2f}/-{ri['D_L_tot_Mpc']['err_minus']:.2f}) | "
                  f"H0={ri['H0_km_s_Mpc']['median']:.2f} | vp={ri['v_phot_c']:.4f}c | T'={ri['T_p_K']:.0f}K | "
                  f"eta={ri['eta_em']:.3f} | chi2_r={ri['red_chi2']:.3f}")

        # 3) Joint 3ep hydro fit
        rj = fit_joint(eps, xsh, rng)
        j_mods = rj.pop("model_fluxes")
        block["joint_hydro"] = rj
        print(f"  [Joint] {mode_key}: D_L={rj['D_L_tot_Mpc']['median']:.2f}(+{rj['D_L_tot_Mpc']['err_plus']:.2f}/-{rj['D_L_tot_Mpc']['err_minus']:.2f}) | "
              f"H0={rj['H0_km_s_Mpc']['median']:.2f}(+{rj['H0_km_s_Mpc']['err_plus']:.2f}/-{rj['H0_km_s_Mpc']['err_minus']:.2f}) | "
              f"v0={rj['v0_at_1427d_c']:.4f}c | n={rj['n_idx']:.3f} | k={rj['k_dyn']:.4f} | chi2_r={rj['global_reduced_chi2']:.3f}")

        summary["datasets"][mode_key] = block

        # 도판 저장
        fig, axes = plt.subplots(2, len(eps), figsize=(5.6 * len(eps), 6.8), dpi=220,
                                 gridspec_kw={"height_ratios": [2.2, 1.0]}, sharex="col")
        if len(eps) == 1:
            axes = axes[:, None]
        for col, (ep, mj) in enumerate(zip(eps, j_mods)):
            ax, axr = axes[0, col], axes[1, col]
            w, f, src = ep["w_full"], ep["f_full"], ep["src_full"]
            ws, fs, es = ep["w_sub"], ep["f_sub"], ep["err_sub"]
            mi, mo = ind_mods[ep["name"]], oos_mods[ep["name"]]

            if include_soar:
                ax.plot(w[src == 0], f[src == 0] * 1e16, color="#B0BEC5", lw=0.6, alpha=0.75, label="SOAR/GHTS")
            ax.plot(w[src == 1], f[src == 1] * 1e16, color="#455A64", lw=0.65, alpha=0.85, label="Gemini/F2")
            ax.plot(ws, mo * 1e16, color="#2E7D32", lw=1.15, ls=":",
                    label=f"X-sh v3 pred ($\\chi^2_r$={block['out_of_sample'][ep['name']]['red_chi2']:.2f})")
            ax.plot(ws, mi * 1e16, color="#B71C1C", lw=1.35, ls="--",
                    label=f"Indep ($D_L$={block['independent_epochs'][ep['name']]['D_L_stat_Mpc']:.1f})")
            ax.plot(ws, mj * 1e16, color="#1B365D", lw=1.65,
                    label=f"Joint ($D_L$={rj['D_L_stat_Mpc']:.1f}, $n$={rj['n_idx']:.2f})")
            ax.axvline(10327.0, color="gray", ls=":", lw=0.8)
            ax.set_title(f"AT2017gfo {ep['name']} [{mode_key}]", fontweight="bold")
            if col == 0:
                ax.set_ylabel(r"$F_\lambda$ [$10^{-16}\ \mathrm{erg\,s^{-1}\,cm^{-2}\,\AA^{-1}}$]")
                axr.set_ylabel(r"$(F_{\mathrm{obs}}-F_{\mathrm{mod}})/\sigma_{\mathrm{emp}}$")
            ax.legend(fontsize=7.0, loc="upper right")
            ax.grid(True, alpha=0.25)

            axr.axhline(0.0, color="k", lw=0.7)
            axr.plot(ws, (fs - mo) / es, color="#2E7D32", lw=0.6, alpha=0.55)
            axr.plot(ws, (fs - mj) / es, color="#1B365D", lw=0.75, alpha=0.9)
            axr.set_ylim(-5.0, 5.0)
            axr.set_xlim(3900 if include_soar else 9000, 17900)
            axr.set_xlabel(r"Rest Wavelength [$\mathrm{\AA}$]")
            axr.grid(True, alpha=0.25)

        plt.tight_layout()
        out_png = os.path.join(out_dir, f"Fig_CrossVal_v3_Emp_{mode_key}.png")
        fig.savefig(out_png, dpi=220)
        plt.close(fig)
        print(f"--> 도판 저장: {out_png}")

    out_json = os.path.join(out_dir, "crossval_v3_emp_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n--> 요약 JSON 저장: {out_json}")


if __name__ == "__main__":
    main()
