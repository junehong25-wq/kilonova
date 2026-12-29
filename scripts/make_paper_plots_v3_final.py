#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
make_paper_plots_v3_final.py
v3_patched 최종 결과 및 민감도/2ep/외부 교차검증 결과로부터
ApJ 투고용 도판 세트(PDF + PNG)와 OB1-OB4 파장대별 잔차 진단표를 생성합니다.
  - Fig1_Spectra_Residuals_v3.{pdf,png}  : 4-에포크 스펙트럼 적합 + 연속광 + 정규화 잔차
  - Fig2_Evolution_4ep_vs_2ep_v3.{pdf,png}: v_phot/v_trough/<v>_tau, T', log10(eta_em), N_29 진화
  - Fig3_H0_Comparison_v3.{pdf,png}      : 문헌 H0 vs v3_patched 민감도/교차검증 스위트
  - Fig4_Global_Corner_v3.{pdf,png}      : 전역 5D (theta0, v0, n, D_L,tot, H0) 코너플롯 (4ep vs 2ep)
  - FigA1..A4_Corner_OB{1..4}_v3.{pdf,png}: 에포크별 6D (T', vmax, tau0, eta, A1, A2) 코너플롯
  - ob4_residual_bands.json              : OB1-OB4 파장대별 chi2, chi2_r, 잔차 중앙값, obs/mod
"""

import os
import sys
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import MaxNLocator
from scipy.ndimage import gaussian_filter

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import run_hydro_nfree_tkeats_v3_patched_gpu as v3

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "stix",
    "axes.linewidth": 0.9,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "legend.frameon": True,
    "legend.framealpha": 0.9,
})

BASE_DIR = "output_results/Hydro_TKEATS_v2_hires_GPU"
SENS_ELL08_DIR = "output_results/Hydro_TKEATS_v3_Sens_ell08_GPU"
SENS_ELL12_DIR = "output_results/Hydro_TKEATS_v3_Sens_ell12_GPU"
SENS_TELL_DIR = "output_results/Hydro_TKEATS_v3_Sens_tellmask_GPU"
SENS_2EP_DIR = "output_results/Hydro_TKEATS_v3_Sens_2ep_GPU"
XVAL_JSON = "output_results/SOAR_Gemini_CrossVal_v3_EmpErr/crossval_v3_emp_summary.json"
OUT_DIR = "output_results/Paper_Figures_v3_Final"


def load_first_summary(path):
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    key = next(iter(raw.keys()))
    return key, raw[key]


def contour_levels_2d(H, fracs=(0.683, 0.954)):
    flat = np.sort(H.ravel())[::-1]
    total = float(flat.sum())
    if total <= 0.0:
        return []
    cdf = np.cumsum(flat) / total
    lvls = []
    for fr in fracs:
        idx = int(np.searchsorted(cdf, fr))
        idx = min(idx, len(flat) - 1)
        lvls.append(float(flat[idx]))
    # ascending order: [95%, 68%]
    lvls = sorted(set(lvls))
    return [l for l in lvls if l > 0.0]


def fmt_val_err(arr):
    p16, p50, p84 = np.percentile(arr, [16.0, 50.0, 84.0])
    em, ep = p50 - p16, p84 - p50
    span = max(em, ep, 1e-12)
    if span >= 10.0:
        nd = 1
    elif span >= 0.5:
        nd = 2
    elif span >= 0.05:
        nd = 3
    elif span >= 0.005:
        nd = 4
    else:
        nd = 4
    return f"${p50:.{nd}f}^{{+{ep:.{nd}f}}}_{{-{em:.{nd}f}}}$"


def plot_corner(samples, labels, out_base, title=None,
                overlay=None, primary_label="4-epoch ($\\ell=1.0$)",
                overlay_label="2-epoch (OB1+OB2)", dpi=260):
    rng = np.random.default_rng(2026)
    s1 = samples
    if len(s1) > 60000:
        s1 = s1[rng.choice(len(s1), size=60000, replace=False)]
    s2 = overlay
    if s2 is not None and len(s2) > 60000:
        s2 = s2[rng.choice(len(s2), size=60000, replace=False)]

    nd = s1.shape[1]
    fig, axes = plt.subplots(nd, nd, figsize=(2.15 * nd + 0.6, 2.15 * nd + 0.6))
    plt.subplots_adjust(wspace=0.08, hspace=0.08, left=0.10, right=0.97, bottom=0.10, top=0.92)

    lims = []
    for j in range(nd):
        if s2 is not None:
            comb = np.concatenate([s1[:, j], s2[:, j]])
            lo, hi = np.percentile(comb, [0.3, 99.7])
        else:
            lo, hi = np.percentile(s1[:, j], [0.2, 99.8])
        pad = 0.08 * max(hi - lo, 1e-12)
        lims.append((lo - pad, hi + pad))

    for i in range(nd):
        for j in range(nd):
            ax = axes[i, j]
            if i < j:
                ax.axis("off")
                continue

            if i == j:
                bins = np.linspace(lims[j][0], lims[j][1], 42)
                ax.hist(s1[:, j], bins=bins, density=True, histtype="stepfilled",
                        color="#1B365D", alpha=0.28, edgecolor="none")
                ax.hist(s1[:, j], bins=bins, density=True, histtype="step",
                        color="#1B365D", lw=1.3)
                p16, p50, p84 = np.percentile(samples[:, j], [16.0, 50.0, 84.0])
                for qv in (p16, p50, p84):
                    ax.axvline(qv, color="#1B365D", ls="--" if qv != p50 else "-", lw=0.85, alpha=0.85)
                if s2 is not None:
                    ax.hist(s2[:, j], bins=bins, density=True, histtype="step",
                            color="#B71C1C", lw=1.3, ls="--")
                ax.set_xlim(lims[j])
                ax.set_yticks([])
                ax.set_title(fmt_val_err(samples[:, j]), fontsize=8.2, pad=3, color="#1B365D")
            else:
                nb = 44
                xedges = np.linspace(lims[j][0], lims[j][1], nb + 1)
                yedges = np.linspace(lims[i][0], lims[i][1], nb + 1)
                xc = 0.5 * (xedges[:-1] + xedges[1:])
                yc = 0.5 * (yedges[:-1] + yedges[1:])

                H1, _, _ = np.histogram2d(s1[:, j], s1[:, i], bins=[xedges, yedges])
                H1 = gaussian_filter(H1.T, sigma=1.15)
                lv1 = contour_levels_2d(H1, (0.683, 0.954))
                if len(lv1) >= 1:
                    hmax = float(H1.max()) * 1.01
                    if len(lv1) == 2 and lv1[1] > lv1[0]:
                        ax.contourf(xc, yc, H1, levels=[lv1[0], lv1[1], hmax],
                                    colors=["#90A4AE", "#1B365D"], alpha=0.42)
                        ax.contour(xc, yc, H1, levels=lv1, colors=["#1B365D", "#0D1B2A"], linewidths=[0.85, 1.25])
                    elif hmax > lv1[0]:
                        ax.contourf(xc, yc, H1, levels=[lv1[0], hmax], colors=["#1B365D"], alpha=0.35)
                        ax.contour(xc, yc, H1, levels=lv1, colors=["#1B365D"], linewidths=1.1)

                if s2 is not None:
                    H2, _, _ = np.histogram2d(s2[:, j], s2[:, i], bins=[xedges, yedges])
                    H2 = gaussian_filter(H2.T, sigma=1.15)
                    lv2 = contour_levels_2d(H2, (0.683, 0.954))
                    if len(lv2) == 2 and lv2[1] > lv2[0]:
                        ax.contour(xc, yc, H2, levels=lv2, colors=["#B71C1C", "#7F0000"],
                                   linestyles=["--", "-"], linewidths=[0.95, 1.2])
                    elif len(lv2) == 1:
                        ax.contour(xc, yc, H2, levels=lv2, colors=["#B71C1C"], linestyles="--", linewidths=1.1)

                ax.set_xlim(lims[j])
                ax.set_ylim(lims[i])

            ax.xaxis.set_major_locator(MaxNLocator(nbins=3, prune="both"))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3, prune="both"))
            ax.tick_params(labelsize=7.5)
            if i < nd - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(labels[j], fontsize=9.2)
                for tick in ax.get_xticklabels():
                    tick.set_rotation(32)
            if j == 0 and i > 0:
                ax.set_ylabel(labels[i], fontsize=9.2)
            elif j > 0:
                ax.set_yticklabels([])

    if s2 is not None:
        h1 = plt.Line2D([0], [0], color="#1B365D", lw=1.8, label=primary_label)
        h2 = plt.Line2D([0], [0], color="#B71C1C", lw=1.6, ls="--", label=overlay_label)
        fig.legend(handles=[h1, h2], loc="upper right", bbox_to_anchor=(0.95, 0.92), fontsize=9.5)
    if title:
        fig.suptitle(title, fontsize=12.0, fontweight="bold", y=0.97)

    fig.savefig(f"{out_base}.pdf")
    fig.savefig(f"{out_base}.png", dpi=dpi)
    plt.close(fig)
    print(f"[저장] {out_base}.{{pdf,png}}")


@torch.no_grad()
def make_fig1_and_ob4_diag(d_base):
    mt = np.asarray(d_base["med_theta"], dtype=np.float64)
    th0_med, v0_med, n_med = mt[0], mt[1], mt[2]
    k_med = 2.0 / (n_med - 1.0)

    fig = plt.figure(figsize=(14.4, 9.2))
    outer = gridspec.GridSpec(2, 2, wspace=0.16, hspace=0.26, left=0.065, right=0.985, top=0.93, bottom=0.075)

    diag_all = {}
    band_defs = [
        ("4000-5330", 4000.0, 5330.0),
        ("5740-6850", 5740.0, 6850.0),
        ("6960-7580", 6960.0, 7580.0),
        ("7720-9250", 7720.0, 9250.0),
        ("9250-9800", 9250.0, 9800.0),
        ("9800-10800_SrII", 9800.0, 10800.0),
        ("10800-11500_HeI", 10800.0, 11500.0),
        ("11500-13100_Jgap", 11500.0, 13100.0),
        ("14450-17500_H", 14450.0, 17500.0),
        ("19250-21500_K", 19250.0, 21500.0),
    ]
    masked_spans = [(5330.0, 5740.0), (13100.0, 14450.0), (17500.0, 19250.0)]

    for m in range(4):
        p = v3.PHASES[m]
        local_file = os.path.join(BASE_DIR, p["file"])
        w_c, f_c, e_c, w_raw, f_raw = v3.load_clean_spectrum(p["url"], local_file)
        eff_err = np.maximum(e_c, 0.05 * np.abs(f_c))
        w = w_c[::v3.SUBSAMPLE_STEP]
        f = f_c[::v3.SUBSAMPLE_STEP]
        err = eff_err[::v3.SUBSAMPLE_STEP]

        days = float(p["days"])
        vp = v0_med * ((days / v3.T0_DAYS) ** (-k_med))
        th = th0_med * ((days / v3.T0_DAYS) ** (1.0 - k_med))
        n29 = th ** 2
        off = 3 + 6 * m
        tp, vm, tau0, eta, a1, a2 = mt[off:off + 6]

        w_aa_t = torch.tensor(w, device=v3.DEVICE, dtype=v3.DTYPE)
        w_m_t = torch.tensor(w * 1e-10, device=v3.DEVICE, dtype=v3.DTYPE)
        vals_full = (tp, n29, vp, vm, tau0, eta, 3.0, a1, a2)
        vals_cont = (tp, n29, vp, vm, 0.0, 0.0, 3.0, 0.0, 0.0)

        f_mod_t, _, _ = v3.synthesize_batch_gpu(
            w_aa_t, w_m_t, *[torch.tensor([float(v)], device=v3.DEVICE, dtype=v3.DTYPE) for v in vals_full],
            k_eats=float(k_med),
        )
        f_cont_t, _, _ = v3.synthesize_batch_gpu(
            w_aa_t, w_m_t, *[torch.tensor([float(v)], device=v3.DEVICE, dtype=v3.DTYPE) for v in vals_cont],
            k_eats=float(k_med),
        )
        f_mod = f_mod_t[0].cpu().numpy()
        f_cont = f_cont_t[0].cpu().numpy()
        res_sig = (f - f_mod) / err
        chi2_eval = float(np.sum(res_sig ** 2))
        chi2_json = float(d_base["epochs"][m]["chi2"])

        bands_out = {}
        for bname, lo, hi in band_defs:
            mk = (w >= lo) & (w < hi)
            if np.sum(mk) < 5:
                continue
            bands_out[bname] = {
                "n_pix": int(np.sum(mk)),
                "chi2": float(np.sum(res_sig[mk] ** 2)),
                "chi2_frac_pct": float(100.0 * np.sum(res_sig[mk] ** 2) / max(chi2_eval, 1e-12)),
                "chi2_r": float(np.mean(res_sig[mk] ** 2)),
                "med_res_sig": float(np.median(res_sig[mk])),
                "med_obs_over_mod": float(np.median(f[mk] / np.maximum(f_mod[mk], 1e-30))),
            }
        diag_all[f"OB{m+1}"] = {
            "days": days, "n_pix": int(len(w)),
            "chi2_recomputed": chi2_eval, "chi2_json": chi2_json,
            "bands": bands_out,
        }

        print(f"[OB{m+1} +{days:.2f}d] chi2_eval={chi2_eval:.2f} (json={chi2_json:.2f}) | N={len(w)}")
        for bn, bv in bands_out.items():
            if bv["chi2_r"] >= 1.1 or m == 3:
                print(f"    {bn:<17s}: chi2={bv['chi2']:6.1f} ({bv['chi2_frac_pct']:4.1f}%) | "
                      f"c2r={bv['chi2_r']:.2f} | med_res={bv['med_res_sig']:+.2f}σ | obs/mod={bv['med_obs_over_mod']:.3f}")

        inner = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[m], height_ratios=[2.4, 1.0], hspace=0.05)
        ax = fig.add_subplot(inner[0])
        axr = fig.add_subplot(inner[1], sharex=ax)

        for idx_s, (lo, hi) in enumerate(masked_spans):
            ax.axvspan(lo, hi, color="#CFD8DC", alpha=0.45, zorder=0, label=("Masked gap/telluric" if idx_s == 0 else None))
            axr.axvspan(lo, hi, color="#CFD8DC", alpha=0.45, zorder=0)

        ax.plot(w, f * 1e16, color="#607D8B", lw=0.6, alpha=0.75, label="VLT/X-shooter")
        ax.plot(w, f_cont * 1e16, color="#2E7D32", lw=1.0, ls="--", alpha=0.85, label="TK-EATS-BB cont.")
        ax.plot(w, f_mod * 1e16, color="#1B365D", lw=1.4, label=f"Full fit ($\\chi^2$={chi2_json:.0f})")
        for lam_sr in v3.SR_LINES_AA:
            ax.axvline(lam_sr, color="#B71C1C", ls=":", lw=0.65, alpha=0.55)
        ax.set_title(
            f"OB{m+1} (+{days:.2f} d) | $T'={tp:.0f}$ K, $v_{{\\mathrm{{phot}}}}={vp:.3f}c$, $\\eta_{{\\mathrm{{em}}}}={eta:.3g}$",
            fontsize=10.0, fontweight="bold",
        )
        if m in (0, 2):
            ax.set_ylabel(r"$F_\lambda$ [$10^{-16}\ \mathrm{erg\,s^{-1}\,cm^{-2}\,\AA^{-1}}$]", fontsize=9.2)
            axr.set_ylabel(r"$(F_{\mathrm{obs}}-F_{\mathrm{mod}})/\sigma$", fontsize=8.8)
        ax.tick_params(labelbottom=False, labelsize=8.3)
        ax.legend(fontsize=7.3, loc="upper right")
        ax.grid(True, alpha=0.22)

        axr.axhline(0.0, color="k", lw=0.75)
        axr.axhline(2.0, color="gray", ls=":", lw=0.6)
        axr.axhline(-2.0, color="gray", ls=":", lw=0.6)
        axr.plot(w, res_sig, color="#1B365D", lw=0.6, alpha=0.88)
        axr.set_ylim(-4.5, 4.5)
        axr.set_xlim(3900.0, 21600.0)
        if m in (2, 3):
            axr.set_xlabel(r"Rest Wavelength [$\mathrm{\AA}$]", fontsize=9.5)
        axr.tick_params(labelsize=8.2)
        axr.grid(True, alpha=0.22)

    fig.suptitle(
        r"AT2017gfo VLT/X-shooter Spectra & Patched TK-EATS-BB Fits ($n=5.532$, $D_{L,\mathrm{tot}}=47.81\pm1.34$ Mpc, $H_0=62.29$)",
        fontsize=12.2, fontweight="bold", y=0.975,
    )
    out_base = os.path.join(OUT_DIR, "Fig1_Spectra_Residuals_v3")
    fig.savefig(f"{out_base}.pdf")
    fig.savefig(f"{out_base}.png", dpi=300)
    plt.close(fig)
    print(f"[저장] {out_base}.{{pdf,png}}")

    with open(os.path.join(OUT_DIR, "ob4_residual_bands.json"), "w", encoding="utf-8") as f:
        json.dump(diag_all, f, indent=2)
    print(f"[저장] {os.path.join(OUT_DIR, 'ob4_residual_bands.json')}")


def make_fig2_evolution(d_base, d_2ep):
    eps4 = d_base["epochs"]
    eps2 = d_2ep["epochs"]
    t4 = np.array([e["days"] for e in eps4])
    t2 = np.array([e["days"] for e in eps2])

    vp4 = np.array([e["v_phot_c"]["median"] for e in eps4])
    vp4_lo = np.array([e["v_phot_c"]["err_minus"] for e in eps4])
    vp4_hi = np.array([e["v_phot_c"]["err_plus"] for e in eps4])
    vt4 = np.array([e["v_trough_c"] for e in eps4])
    vm_tau4 = np.array([e["v_tau_mean_c"] for e in eps4])

    vp2 = np.array([e["v_phot_c"]["median"] for e in eps2])
    vp2_lo = np.array([e["v_phot_c"]["err_minus"] for e in eps2])
    vp2_hi = np.array([e["v_phot_c"]["err_plus"] for e in eps2])

    t_grid = np.linspace(1.35, 4.65, 200)
    v4_curve = d_base["v0_c"]["median"] * ((t_grid / v3.T0_DAYS) ** (-d_base["k_index"]["median"]))
    v2_curve = d_2ep["v0_c"]["median"] * ((t_grid / v3.T0_DAYS) ** (-d_2ep["k_index"]["median"]))

    T4 = np.array([e["T_prime_K"]["median"] for e in eps4])
    T4_lo = np.array([e["T_prime_K"]["err_minus"] for e in eps4])
    T4_hi = np.array([e["T_prime_K"]["err_plus"] for e in eps4])
    T2 = np.array([e["T_prime_K"]["median"] for e in eps2])
    T2_lo = np.array([e["T_prime_K"]["err_minus"] for e in eps2])
    T2_hi = np.array([e["T_prime_K"]["err_plus"] for e in eps2])
    slope_T, inter_T = np.polyfit(np.log(t4 / v3.T0_DAYS), np.log(T4), 1)
    T_fit = np.exp(inter_T) * ((t_grid / v3.T0_DAYS) ** slope_T)

    eta4 = np.array([e["eta_em"]["median"] for e in eps4])
    eta4_lo = np.array([e["eta_em"]["err_minus"] for e in eps4])
    eta4_hi = np.array([e["eta_em"]["err_plus"] for e in eps4])
    eta2 = np.array([e["eta_em"]["median"] for e in eps2])
    eta2_lo = np.array([e["eta_em"]["err_minus"] for e in eps2])
    eta2_hi = np.array([e["eta_em"]["err_plus"] for e in eps2])

    n29_4 = np.array([e["N_29"]["median"] for e in eps4])
    n29_4_e = np.array([0.5 * (e["N_29"]["err_minus"] + e["N_29"]["err_plus"]) for e in eps4])
    n29_2 = np.array([e["N_29"]["median"] for e in eps2])
    n29_2_e = np.array([0.5 * (e["N_29"]["err_minus"] + e["N_29"]["err_plus"]) for e in eps2])

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2))
    ax = axes[0, 0]
    ax.plot(t_grid, v4_curve, color="#1B365D", lw=1.6, label=f"4ep $v_{{\\mathrm{{phot}}}}$ ($n={d_base['n_index']['median']:.2f}$)")
    ax.plot(t_grid, v2_curve, color="#B71C1C", lw=1.4, ls="--", label=f"2ep $v_{{\\mathrm{{phot}}}}$ ($n={d_2ep['n_index']['median']:.2f}$, extrap.)")
    ax.errorbar(t4, vp4, yerr=[vp4_lo, vp4_hi], fmt="o", color="#1B365D", ms=6, capsize=3)
    ax.errorbar(t2 + 0.04, vp2, yerr=[vp2_lo, vp2_hi], fmt="s", color="#B71C1C", ms=5.5, capsize=3)
    ax.plot(t4, vt4, "^:", color="#00695C", lw=1.1, ms=5.5, label=r"$v_{\mathrm{trough}}$ (4ep)")
    ax.plot(t4, vm_tau4, "D-.", color="#E65100", lw=1.1, ms=5.0, label=r"$\langle v \rangle_\tau$ (4ep)")
    ax.set_ylabel("Velocity [$c$]", fontsize=10.5)
    ax.set_title("(a) Characteristic Velocity Evolution", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper right")
    ax.grid(True, alpha=0.25)

    ax = axes[0, 1]
    ax.plot(t_grid, T_fit, color="#1B365D", lw=1.3, ls=":", alpha=0.85,
            label=f"4ep power law ($T' \\propto t^{{{slope_T:.2f}}}$)")
    ax.errorbar(t4, T4, yerr=[T4_lo, T4_hi], fmt="o", color="#1B365D", ms=6.5, capsize=3, label="4ep (OB1--OB4)")
    ax.errorbar(t2 + 0.04, T2, yerr=[T2_lo, T2_hi], fmt="s", color="#B71C1C", ms=5.8, capsize=3, label="2ep (OB1+OB2)")
    ax.set_ylabel(r"Apex Temperature $T'$ [K]", fontsize=10.5)
    ax.set_title("(b) Comoving Temperature Cooling", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.2, loc="upper right")
    ax.grid(True, alpha=0.25)

    ax = axes[1, 0]
    ax.axhline(1.0, color="k", ls="--", lw=1.0, alpha=0.7, label=r"Pure resonant scattering ($\eta_{\mathrm{em}}=1$)")
    ax.errorbar(t4, eta4, yerr=[np.minimum(eta4_lo, eta4 * 0.9), eta4_hi], fmt="o-", color="#1B365D",
                ms=6.5, capsize=3, lw=1.4, label="4ep (OB1--OB4)")
    ax.errorbar(t2 + 0.04, eta2, yerr=[np.minimum(eta2_lo, eta2 * 0.9), eta2_hi], fmt="s--", color="#B71C1C",
                ms=5.8, capsize=3, lw=1.2, label="2ep (OB1+OB2)")
    ax.set_yscale("log")
    ax.set_ylim(5e-4, 80.0)
    ax.set_xlabel("Time Since Merger [days]", fontsize=10.5)
    ax.set_ylabel(r"Emission Scale Factor $\eta_{\mathrm{em}}$", fontsize=10.5)
    ax.set_title(r"(c) Transition from LTT Suppression to Late-Time Excess", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.8, loc="lower right")
    ax.grid(True, which="both", alpha=0.22)

    ax = axes[1, 1]
    ax.errorbar(t4, n29_4, yerr=n29_4_e, fmt="o-", color="#1B365D", ms=6.5, capsize=3, lw=1.4, label="4ep (OB1--OB4)")
    ax.errorbar(t2 + 0.04, n29_2, yerr=n29_2_e, fmt="s--", color="#B71C1C", ms=5.8, capsize=3, lw=1.2, label="2ep (OB1+OB2)")
    ax.set_xlabel("Time Since Merger [days]", fontsize=10.5)
    ax.set_ylabel(r"$N_{29} = (\theta_{\mathrm{phot}} / 10^{-11}\ \mathrm{rad})^2$", fontsize=10.5)
    ax.set_title("(d) Angular-Area Normalization Growth", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.2, loc="upper left")
    ax.grid(True, alpha=0.25)

    for a in axes.ravel():
        a.set_xlim(1.25, 4.65)
        a.set_xticks([1.43, 2.42, 3.41, 4.40])

    fig.suptitle("Physical Parameter Evolution: 4-Epoch vs. 2-Epoch Hydrodynamic TK-EATS Fits", fontsize=12.4, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_base = os.path.join(OUT_DIR, "Fig2_Evolution_4ep_vs_2ep_v3")
    fig.savefig(f"{out_base}.pdf")
    fig.savefig(f"{out_base}.png", dpi=300)
    plt.close(fig)
    print(f"[저장] {out_base}.{{pdf,png}}")


def make_fig3_h0(d_base, d_e08, d_e12, d_tell, d_2ep, xval):
    def h0_tup(d):
        h = d["H0_km_s_Mpc"]
        return float(h["median"]), float(h["err_minus"]), float(h["err_plus"])

    gem_j = xval["datasets"]["Gemini_NIR_only"]["joint_hydro"]["H0_km_s_Mpc"]
    rows = [
        ("Planck 2018 (CMB, $\\Lambda$CDM)", 67.4, 0.5, 0.5, "#455A64", "lit"),
        ("SH0ES 2022 (Riess et al. 2022)", 73.04, 1.04, 1.04, "#C62828", "lit"),
        ("GW170817 Siren (Abbott et al. 2017)", 70.0, 8.0, 12.0, "#6A1B9A", "lit"),
        ("Sneppen et al. 2023a (Nature, 2ep)", 65.6, 3.4, 3.4, "#00695C", "lit"),
        ("Sneppen et al. 2023b (A&A, 2ep)", 67.0, 3.6, 3.6, "#00838F", "lit"),
        ("This work: 4ep Baseline ($\\ell=1.0$)", *h0_tup(d_base), "#1B365D", "ours"),
        ("This work: 4ep ($\\ell=0.8$)", *h0_tup(d_e08), "#3949AB", "sens"),
        ("This work: 4ep ($\\ell=1.2$)", *h0_tup(d_e12), "#3949AB", "sens"),
        ("This work: Strong telluric mask", *h0_tup(d_tell), "#1565C0", "sens"),
        ("This work: 2ep (OB1+OB2, $\\ell=1.0$)", *h0_tup(d_2ep), "#B71C1C", "sens"),
        ("This work: Gemini/F2 NIR Joint 3ep", float(gem_j["median"]), float(gem_j["err_minus"]), float(gem_j["err_plus"]), "#E65100", "xval"),
    ]

    fig, ax = plt.subplots(figsize=(9.6, 6.2))
    ax.axvspan(67.4 - 0.5, 67.4 + 0.5, color="#90A4AE", alpha=0.28, label=r"Planck 2018 ($67.4\pm0.5$)")
    ax.axvspan(73.04 - 1.04, 73.04 + 1.04, color="#EF9A9A", alpha=0.28, label=r"SH0ES 2022 ($73.04\pm1.04$)")

    y_pos = np.arange(len(rows))[::-1]
    for y, (lbl, m, em, ep, col, grp) in zip(y_pos, rows):
        mk = "D" if grp == "ours" else ("o" if grp == "lit" else "s")
        ms = 8.0 if grp == "ours" else 6.2
        lw = 2.3 if grp == "ours" else 1.5
        ax.errorbar(m, y, xerr=[[em], [ep]], fmt=mk, color=col, ms=ms, elinewidth=lw, capsize=3.5)
        ax.text(m + ep + 0.65, y, f"${m:.2f}^{{+{ep:.2f}}}_{{-{em:.2f}}}$" if grp != "lit" else f"${m:.1f}^{{+{ep:.1f}}}_{{-{em:.1f}}}$",
                va="center", fontsize=8.0, color=col if grp == "ours" else "#263238")

    ax.axhline(len(rows) - 5.5, color="gray", ls="--", lw=0.9, alpha=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9.0)
    ax.set_xlim(54.0, 86.5)
    ax.set_xlabel(r"Hubble Constant $H_0$ [$\mathrm{km\,s^{-1}\,Mpc^{-1}}$]", fontsize=11.0)
    ax.set_title(r"$H_0$ Comparison: Literature vs. Patched TK-EATS-BB Suite (AT2017gfo)", fontsize=11.8, fontweight="bold")
    ax.legend(fontsize=8.3, loc="lower right")
    ax.grid(True, axis="x", alpha=0.25)

    plt.tight_layout()
    out_base = os.path.join(OUT_DIR, "Fig3_H0_Comparison_v3")
    fig.savefig(f"{out_base}.pdf")
    fig.savefig(f"{out_base}.png", dpi=300)
    plt.close(fig)
    print(f"[저장] {out_base}.{{pdf,png}}")


def derive_global_5d(samples, rng):
    th0, v0, n_s = samples[:, 0], samples[:, 1], samples[:, 2]
    dl_stat = (v0 * v3.C_CGS * v3.T0_SEC) / (th0 * 1e-11) / v3.MPC_TO_CM
    dl_tot, h0 = v3.compute_h0_from_dl_stat(dl_stat, rng)
    return np.column_stack([th0, v0, n_s, dl_tot, h0])


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    _, d_base = load_first_summary(os.path.join(BASE_DIR, "conv_p_summary.json"))
    _, d_e08 = load_first_summary(os.path.join(SENS_ELL08_DIR, "conv_p_summary.json"))
    _, d_e12 = load_first_summary(os.path.join(SENS_ELL12_DIR, "conv_p_summary.json"))
    _, d_tell = load_first_summary(os.path.join(SENS_TELL_DIR, "conv_p_summary.json"))
    _, d_2ep = load_first_summary(os.path.join(SENS_2EP_DIR, "conv_p_summary.json"))
    with open(XVAL_JSON, "r", encoding="utf-8") as f:
        xval = json.load(f)

    s_base = np.load(os.path.join(BASE_DIR, "Hydro_nfree_p3fix_TKEATS_v2", "joint_samples.npy"))
    s_2ep = np.load(os.path.join(SENS_2EP_DIR, "Hydro_nfree_p3fix_TKEATS_v3_2ep", "joint_samples.npy"))

    assert np.allclose(np.median(s_base, axis=0), d_base["med_theta"], rtol=1e-4, atol=1e-5), "4ep 샘플/JSON 불일치"
    assert np.allclose(np.median(s_2ep, axis=0), d_2ep["med_theta"], rtol=1e-4, atol=1e-5), "2ep 샘플/JSON 불일치"
    print(f"[검증 OK] s_base shape={s_base.shape}, s_2ep shape={s_2ep.shape}")

    make_fig1_and_ob4_diag(d_base)
    make_fig2_evolution(d_base, d_2ep)
    make_fig3_h0(d_base, d_e08, d_e12, d_tell, d_2ep, xval)

    rng = np.random.default_rng(2026)
    g4 = derive_global_5d(s_base, rng)
    g2 = derive_global_5d(s_2ep, rng)
    g_labels = [
        r"$\theta_0$ [$10^{-11}$ rad]",
        r"$v_0$ [$c$]",
        r"$n$",
        r"$D_{L,\mathrm{tot}}$ [Mpc]",
        r"$H_0$ [km s$^{-1}$ Mpc$^{-1}$]",
    ]
    plot_corner(g4, g_labels, os.path.join(OUT_DIR, "Fig4_Global_Corner_v3"),
                title="Global Posterior Distributions: 4-Epoch Baseline vs. 2-Epoch (OB1+OB2)",
                overlay=g2, primary_label="4-epoch (OB1--OB4, $n=5.53$)",
                overlay_label="2-epoch (OB1+OB2, $n=8.64$)", dpi=300)

    for m in range(4):
        off = 3 + 6 * m
        sub = s_base[:, off:off + 6]
        ep_lbls = [
            rf"$T'_{{\mathrm{{OB{m+1}}}}}$ [K]",
            rf"$v_{{\max,\mathrm{{OB{m+1}}}}}$ [$c$]",
            rf"$\tau_{{0,\mathrm{{OB{m+1}}}}}$",
            rf"$\eta_{{\mathrm{{em,OB{m+1}}}}}$",
            rf"$A_{{1,\mathrm{{OB{m+1}}}}}$",
            rf"$A_{{2,\mathrm{{OB{m+1}}}}}$",
        ]
        plot_corner(sub, ep_lbls, os.path.join(OUT_DIR, f"FigA{m+1}_Corner_OB{m+1}_v3"),
                    title=f"Appendix Corner Plot: OB{m+1} (+{v3.PHASES[m]['days']:.2f} d) — 4-Epoch Baseline",
                    dpi=220)

    print(f"\n--> 전체 도판 및 진단 완료! 저장 폴더: {OUT_DIR}")


if __name__ == "__main__":
    main()
