#!/usr/bin/env python
# -*- coding: utf-8 -*-
import glob, json, os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import constants

import run_hydro_nfree_tkeats_v2_hires_gpu as v2mod

C_CGS = constants.c * 100.0
C_KM_S = constants.c * 1e-3
MPC_TO_CM = 3.085677581491367e24
T0_SEC = 1.427 * 86400.0
Z_COSMIC = 0.00986
SIG_Z = 0.00049
Q0 = -0.53
SIG_SYS_DL = 0.028

OUT_DIR = "output_results/Hydro_TKEATS_v2_hires_GPU/paper_plots"
os.makedirs(OUT_DIR, exist_ok=True)

SUM_PATH = "output_results/Hydro_TKEATS_v2_hires_GPU/conv_p_summary.json"
NPY_HITS = sorted(glob.glob("output_results/Hydro_TKEATS_v2_hires_GPU/**/joint_samples.npy", recursive=True))
assert NPY_HITS, "v2 joint_samples.npy를 찾지 못했습니다."
SAMPLES = np.load(NPY_HITS[0])
with open(SUM_PATH, "r", encoding="utf-8") as f:
    SUMMARY = json.load(f)["Hydro_nfree_p3fix_TKEATS_v2"]

print(f"--> Loaded samples: {NPY_HITS[0]} shape={SAMPLES.shape}")

# ---------------------------------------------------------
# 1) Fig 1: 4-에포크 스펙트럼 피팅 + 잔차
# ---------------------------------------------------------
def plot_fig1_spectra():
    ob_files = [
        "output/OB1_1.43d.dat", "output/OB2_2.42d.dat",
        "output/OB3_3.41d.dat", "output/OB4_4.40d.dat"
    ]
    days = [1.427, 2.417, 3.413, 4.403]
    labels = ["+1.43 d (OB1)", "+2.42 d (OB2)", "+3.41 d (OB3)", "+4.40 d (OB4)"]
    med = np.array(SUMMARY["med_theta"], dtype=np.float64)
    th0_11, v0, n_idx = med[0], med[1], med[2]
    k_exp = 2.0 / (n_idx - 1.0)
    dl_mpc = (v0 * C_CGS * T0_SEC) / (th0_11 * 1e-11) / MPC_TO_CM
    ep_all = med[3:].reshape(4, 6)

    fig, axes = plt.subplots(4, 2, figsize=(12.5, 11.5), dpi=200,
                             gridspec_kw={"width_ratios": [3.2, 1.0], "hspace": 0.28, "wspace": 0.12})
    for m in range(4):
        path = ob_files[m]
        if not os.path.exists(path):
            hits = [h for h in sorted(glob.glob(f"**/*OB{m+1}*.dat", recursive=True))
                    if "output_results" not in h and "venv" not in h]
            path = hits[0]
        arr = np.loadtxt(path)
        w, fl = arr[:, 0].astype(np.float64), arr[:, 1].astype(np.float64)
        er = arr[:, 3].astype(np.float64) if arr.shape[1] >= 4 else np.zeros_like(fl)
        ok = np.isfinite(w) & np.isfinite(fl) & (fl > 0)
        w, fl, er = w[ok], fl[ok], er[ok]
        if w.max() < 3000.0:
            w *= 10.0
        mask = ((w >= 4000.0) & (w <= 21500.0)
                & ~((w > 13100.0) & (w < 14450.0))
                & ~((w > 17500.0) & (w < 19250.0))
                & ~((w > 5330.0) & (w < 5740.0)))
        w, fl, er = w[mask], fl[mask], er[mask]
        idx = np.argsort(w)
        w, fl, er = w[idx][::10], fl[idx][::10], er[idx][::10]
        er = np.maximum(np.where(np.isfinite(er), er, 0.0), 0.05 * np.abs(fl))

        t_rat = days[m] / 1.427
        vp = v0 * (t_rat ** (-k_exp))
        n29 = (th0_11 ** 2) * (t_rat ** (2.0 * (1.0 - k_exp)))
        wt = torch.tensor(w, device=v2mod.DEVICE, dtype=v2mod.DTYPE)
        wmt = wt * 1e-10
        f_mod, f_cont, _ = v2mod.synthesize_batch_gpu(
            wt, wmt,
            torch.tensor([ep_all[m, 0]], device=v2mod.DEVICE, dtype=v2mod.DTYPE),
            torch.tensor([n29], device=v2mod.DEVICE, dtype=v2mod.DTYPE),
            torch.tensor([vp], device=v2mod.DEVICE, dtype=v2mod.DTYPE),
            torch.tensor([ep_all[m, 1]], device=v2mod.DEVICE, dtype=v2mod.DTYPE),
            torch.tensor([ep_all[m, 2]], device=v2mod.DEVICE, dtype=v2mod.DTYPE),
            torch.tensor([ep_all[m, 3]], device=v2mod.DEVICE, dtype=v2mod.DTYPE),
            torch.tensor([3.0], device=v2mod.DEVICE, dtype=v2mod.DTYPE),
            torch.tensor([ep_all[m, 4]], device=v2mod.DEVICE, dtype=v2mod.DTYPE),
            torch.tensor([ep_all[m, 5]], device=v2mod.DEVICE, dtype=v2mod.DTYPE),
            k_eats=torch.tensor([k_exp], device=v2mod.DEVICE, dtype=v2mod.DTYPE),
        )
        fm = f_mod[0].cpu().numpy()
        fc = f_cont[0].cpu().numpy()
        res_sig = (fl - fm) / er

        ax_s, ax_r = axes[m, 0], axes[m, 1]
        ax_s.plot(w / 1e4, fl / 1e-16, color="#90A4AE", lw=0.7, alpha=0.85, label="X-shooter" if m == 0 else None)
        ax_s.plot(w / 1e4, fm / 1e-16, color="#D32F2F", lw=1.35, label="TK-EATS-BB v2 (hires) fit" if m == 0 else None)
        ax_s.plot(w / 1e4, fc / 1e-16, color="#1976D2", ls="--", lw=1.1, label="Continuum" if m == 0 else None)
        ax_s.text(0.02, 0.84, f"{labels[m]}  |  $T'$={ep_all[m,0]:.0f} K, $v_{{ph}}$={vp:.3f}c, $\\eta_{{em}}$={ep_all[m,3]:.2f}",
                  transform=ax_s.transAxes, fontsize=8.5, bbox=dict(fc="white", alpha=0.75, ec="none"))
        ax_s.set_ylabel(r"$F_\lambda$ [$10^{-16}$ cgs]", fontsize=9)
        ax_s.grid(alpha=0.2)
        if m == 0:
            ax_s.legend(loc="upper right", fontsize=8.2, frameon=True)
        if m == 3:
            ax_s.set_xlabel(r"Wavelength [$\mu$m]", fontsize=10)

        ax_r.axhline(0, color="k", lw=0.8)
        ax_r.scatter(w / 1e4, res_sig, s=2.2, color="#37474F", alpha=0.5)
        ax_r.set_ylim(-5, 5)
        ax_r.set_ylabel(r"Res. [$\sigma$]", fontsize=8.5)
        ax_r.grid(alpha=0.2)
        if m == 0:
            ax_r.set_title("Residuals", fontsize=9.5)
        if m == 3:
            ax_r.set_xlabel(r"Wavelength [$\mu$m]", fontsize=10)

    fig.suptitle(rf"AT2017gfo Joint 4-Epoch Fit: TK-EATS-BB v2 (hires) ($D_L$={dl_mpc:.2f} Mpc, $n$={n_idx:.2f}, $p$=3.0)",
                 fontsize=12.5, fontweight="bold", y=0.995)
    out = os.path.join(OUT_DIR, "Fig1_Spectral_Fits_v2.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"--> Saved: {out}")

# ---------------------------------------------------------
# 2) Fig 2: 파라미터 시간 진화
# ---------------------------------------------------------
def plot_fig2_evolution():
    eps = SUMMARY["epochs"]
    t = np.array([e["days"] for e in eps])
    vp = np.array([e["v_phot_c"]["median"] for e in eps])
    vpe = [[e["v_phot_c"]["err_minus"] for e in eps], [e["v_phot_c"]["err_plus"] for e in eps]]
    vt = np.array([e["v_trough_c"] for e in eps])
    vm = np.array([e["v_tau_mean_c"] for e in eps])
    Tp = np.array([e["T_prime_K"]["median"] for e in eps])
    Tpe = [[e["T_prime_K"]["err_minus"] for e in eps], [e["T_prime_K"]["err_plus"] for e in eps]]
    eta = np.array([e["eta_em"]["median"] for e in eps])
    etae = [[e["eta_em"]["err_minus"] for e in eps], [e["eta_em"]["err_plus"] for e in eps]]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=200)
    axes[0].errorbar(t, vp, yerr=vpe, fmt="s-", color="#1565C0", capsize=3.5, lw=1.8, label=r"$v_{\mathrm{phot}}$")
    axes[0].plot(t, vt, "o--", color="#00897B", lw=1.4, label=r"$v_{\mathrm{trough}}$")
    axes[0].plot(t, vm, "^:", color="#F57C00", lw=1.4, label=r"$\langle v \rangle_\tau$ ($p=3$)")
    axes[0].set_xlabel("Time post-merger [days]"); axes[0].set_ylabel("Velocity [$c$]")
    axes[0].set_title("Kinematic Evolution"); axes[0].legend(fontsize=8.5); axes[0].grid(alpha=0.25)

    axes[1].errorbar(t, Tp, yerr=Tpe, fmt="s-", color="#D32F2F", capsize=3.5, lw=1.8)
    axes[1].set_xlabel("Time post-merger [days]"); axes[1].set_ylabel(r"$T'$ [K]")
    axes[1].set_title("Comoving Apex Temperature"); axes[1].grid(alpha=0.25)

    axes[2].errorbar(t, eta, yerr=etae, fmt="s-", color="#6A1B9A", capsize=3.5, lw=1.8)
    axes[2].axhline(1.0, color="gray", ls="--", lw=1.0, label="Pure scattering")
    axes[2].set_yscale("log")
    axes[2].set_xlabel("Time post-merger [days]"); axes[2].set_ylabel(r"$\eta_{\mathrm{em}}$ (log)")
    axes[2].set_title("Emission Scaling Factor"); axes[2].legend(fontsize=8.5); axes[2].grid(alpha=0.25)

    plt.tight_layout()
    out = os.path.join(OUT_DIR, "Fig2_Param_Evolution_v2.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"--> Saved: {out}")

# ---------------------------------------------------------
# 3) Fig 3: H0 문헌 비교
# ---------------------------------------------------------
def plot_fig3_h0():
    entries = [
        ("Planck 2018 (CMB, ΛCDM)", 67.36, 0.54, 0.54, "#5E35B1", "lit"),
        ("ACT (CMB)", 67.90, 1.50, 1.50, "#7E57C2", "lit"),
        ("SPT-3G (CMB)", 68.80, 1.50, 1.50, "#9575CD", "lit"),
        ("GW170817 Siren (Abbott+17)", 70.00, 12.00, 8.00, "#00897B", "lit"),
        ("GW170817 + VLBI", 68.30, 4.60, 4.50, "#26A69A", "lit"),
        ("Sneppen+23 (AT2017gfo EPM)", 65.60, 3.40, 3.40, "#F57C00", "lit"),
        ("SH0ES (Riess+22, Cepheid+SNe)", 73.04, 1.04, 1.04, "#D32F2F", "lit"),
        ("This work: Baseline (static BB)", 65.32, 3.78, 3.68, "#455A64", "ours"),
        ("This work: TK-EATS-BB v1 (center u)", 63.75, 3.70, 3.59, "#1E88E5", "ours"),
        ("This work: TK-EATS-BB v2 (hires) (apex u, dyn k)",
         SUMMARY["H0_km_s_Mpc"]["median"],
         SUMMARY["H0_km_s_Mpc"]["err_plus"],
         SUMMARY["H0_km_s_Mpc"]["err_minus"], "#B71C1C", "ours"),
    ]
    fig, ax = plt.subplots(figsize=(9.5, 5.8), dpi=220)
    ax.axvspan(67.36 - 0.54, 67.36 + 0.54, color="#5E35B1", alpha=0.14, label="Planck 2018 (1σ)")
    ax.axvspan(73.04 - 1.04, 73.04 + 1.04, color="#D32F2F", alpha=0.12, label="SH0ES 2022 (1σ)")
    y_pos = np.arange(len(entries))[::-1]
    ax.axhline(len(entries) - 7 - 0.5, color="#90A4AE", ls="--", lw=0.9)
    for y, (lbl, m, up, lo, col, grp) in zip(y_pos, entries):
        ax.errorbar(m, y, xerr=[[lo], [up]], fmt="s" if grp == "ours" else "o",
                    color=col, ecolor=col, markersize=7.5 if grp == "ours" else 6.2,
                    elinewidth=2.1 if grp == "ours" else 1.7, capsize=4.0, zorder=4)
        ax.text(m + up + 0.45, y, f"{m:.1f} (+{up:.1f}/-{lo:.1f})", va="center",
                fontsize=8.2, color=col, fontweight="bold" if grp == "ours" else "normal")
    ax.set_yticks(y_pos); ax.set_yticklabels([e[0] for e in entries], fontsize=9.0)
    ax.set_xlabel(r"$H_0\ [\mathrm{km\,s^{-1}\,Mpc^{-1}}]$", fontsize=11)
    ax.set_title(r"$H_0$ Comparison: AT2017gfo Models vs. Literature", fontweight="bold", fontsize=12)
    ax.set_xlim(57.5, 89.0); ax.grid(axis="x", alpha=0.25); ax.legend(loc="lower right", fontsize=8.5)
    plt.tight_layout()
    out = os.path.join(OUT_DIR, "Fig3_H0_Literature_v2.png")
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"--> Saved: {out}")

# ---------------------------------------------------------
# 4) Fig 4 (전역 코너플롯) & Fig A1-A4 (에포크별 코너플롯)
# ---------------------------------------------------------
def plot_corners():
    try:
        import corner
    except ImportError:
        print("corner 패키지가 없어 코너플롯을 건너뜁니다. (pip install corner)")
        return
    # 메모리·속도 안정화를 위해 최대 80,000 샘플 서브샘플링
    rng = np.random.default_rng(2026)
    s = SAMPLES[rng.choice(len(SAMPLES), size=min(80000, len(SAMPLES)), replace=False)]

    th0, v0, n_idx = s[:, 0], s[:, 1], s[:, 2]
    dl_stat = (v0 * C_CGS * T0_SEC) / (th0 * 1e-11) / MPC_TO_CM
    dl_tot = dl_stat * (1.0 + SIG_SYS_DL * rng.standard_normal(len(dl_stat)))
    zc = np.clip(Z_COSMIC + SIG_Z * rng.standard_normal(len(dl_stat)), 1e-4, None)
    h0 = (C_KM_S * zc / dl_tot) * (1.0 + 0.5 * (1.0 - Q0) * zc)

    g_data = np.column_stack([th0, v0, n_idx, dl_tot, h0])
    g_labels = [r"$\theta_0$ [$10^{-11}$ rad]", r"$v_0$ [$c$]", r"$n$", r"$D_{L,\mathrm{tot}}$ [Mpc]", r"$H_0$ [km/s/Mpc]"]
    fig = corner.corner(g_data, labels=g_labels, show_titles=True, title_fmt=".3f", quantiles=[0.16, 0.5, 0.84], color="#1565C0")
    out_g = os.path.join(OUT_DIR, "Fig4_Corner_Global_v2.png")
    fig.savefig(out_g, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"--> Saved: {out_g}")

    ep_names = ["OB1", "OB2", "OB3", "OB4"]
    for m, ename in enumerate(ep_names):
        c0 = 3 + 6 * m
        ep_data = s[:, c0:c0 + 6]
        ep_labels = [r"$T'$ [K]", r"$v_{\max}$ [$c$]", r"$\tau_0$", r"$\eta_{\mathrm{em}}$", r"$A_1$", r"$A_2$"]
        fig = corner.corner(ep_data, labels=ep_labels, show_titles=True, title_fmt=".3f", quantiles=[0.16, 0.5, 0.84], color="#37474F")
        fig.suptitle(f"Appendix: {ename} Posterior Corner (TK-EATS-BB v2 (hires))", y=1.02, fontweight="bold")
        out_e = os.path.join(OUT_DIR, f"FigA{m+1}_Corner_{ename}_v2.png")
        fig.savefig(out_e, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"--> Saved: {out_e}")

if __name__ == "__main__":
    plot_fig1_spectra()
    plot_fig2_evolution()
    plot_fig3_h0()
    plot_corners()
    print(f"\n=== 모든 논문용 플롯 출력 완료: {OUT_DIR} ===")
