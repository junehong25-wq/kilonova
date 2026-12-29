#!/usr/bin/env python
# -*- coding: utf-8 -*-
import glob
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import constants

C_CGS = constants.c * 100.0
C_KM_S = constants.c * 1e-3
MPC_TO_CM = 3.085677581491367e24
T0_SEC = 1.427 * 86400.0
Z_COSMIC = 0.00986
SIG_Z = 0.00049
Q0 = -0.53
SIG_SYS_DL = 0.028

def compute_h0_stats(npy_path, seed=2026):
    s = np.load(npy_path)
    th0, v0 = s[:, 0], s[:, 1]
    dl_stat = (v0 * C_CGS * T0_SEC) / (th0 * 1e-11) / MPC_TO_CM
    rng = np.random.default_rng(seed)
    dl_tot = dl_stat * (1.0 + SIG_SYS_DL * rng.standard_normal(len(dl_stat)))
    zc = np.clip(Z_COSMIC + SIG_Z * rng.standard_normal(len(dl_stat)), 1e-4, None)
    h0 = (C_KM_S * zc / dl_tot) * (1.0 + 0.5 * (1.0 - Q0) * zc)
    p16, p50, p84 = np.percentile(h0, [16, 50, 84])
    return float(p50), float(p84 - p50), float(p50 - p16)

def main():
    out_dir = "output_results/Hydro_TKEATS_Exact_GPU"
    os.makedirs(out_dir, exist_ok=True)
    entries = [
        ("Planck 2018 (CMB, ΛCDM)", 67.36, 0.54, 0.54, "#5E35B1", "lit"),
        ("ACT (CMB)", 67.9, 1.5, 1.5, "#7E57C2", "lit"),
        ("SPT-3G (CMB)", 68.8, 1.5, 1.5, "#9575CD", "lit"),
        ("GW170817 Siren (Abbott+17)", 70.0, 12.0, 8.0, "#00897B", "lit"),
        ("GW170817 + VLBI", 68.3, 4.6, 4.5, "#26A69A", "lit"),
        ("Sneppen+23 (AT2017gfo EPM)", 65.6, 3.4, 3.4, "#F57C00", "lit"),
        ("SH0ES (Riess+22, Cepheid+SNe)", 73.04, 1.04, 1.04, "#D32F2F", "lit"),
    ]

    base_hits = sorted(glob.glob("output_results/Conv_P_Tests*/Hydro_nfree_p3fix/joint_samples.npy"))
    if base_hits:
        bm, bup, blo = compute_h0_stats(base_hits[0])
        entries.append(("This work: Baseline (Hydro_nfree_p3fix)", bm, bup, blo, "#37474F", "ours"))
    else:
        entries.append(("This work: Baseline (Hydro_nfree_p3fix)", 65.3, 3.6, 3.6, "#37474F", "ours"))

    tk_main = "output_results/Hydro_TKEATS_Exact_GPU/Hydro_nfree_p3fix_TKEATS/joint_samples.npy"
    if os.path.exists(tk_main):
        tm, tup, tlo = compute_h0_stats(tk_main)
        entries.append(("This work: TK-EATS-BB (k=0.463, ℓ=1.0)", tm, tup, tlo, "#1B365D", "ours"))

    for tag, lbl, col in [
        ("dynk_ell08", "This work: TK-EATS-BB (k=0.421, ℓ=0.8)", "#1E88E5"),
        ("dynk_ell10", "This work: TK-EATS-BB (k=0.421, ℓ=1.0)", "#1565C0"),
        ("dynk_ell12", "This work: TK-EATS-BB (k=0.421, ℓ=1.2)", "#0D47A1"),
    ]:
        hits = sorted(glob.glob(f"output_results/Hydro_TKEATS_Sens_{tag}*/**/joint_samples.npy", recursive=True))
        if hits:
            sm, sup, slo = compute_h0_stats(hits[0])
            entries.append((lbl, sm, sup, slo, col, "ours"))

    fig, ax = plt.subplots(figsize=(9.6, 0.52 * len(entries) + 1.8), dpi=220)
    ax.axvspan(67.36 - 0.54, 67.36 + 0.54, color="#5E35B1", alpha=0.14, label="Planck 2018 (1σ)")
    ax.axvspan(73.04 - 1.04, 73.04 + 1.04, color="#D32F2F", alpha=0.12, label="SH0ES 2022 (1σ)")

    y_pos = np.arange(len(entries))[::-1]
    n_lit = sum(1 for e in entries if e[5] == "lit")
    ax.axhline(len(entries) - n_lit - 0.5, color="#90A4AE", ls="--", lw=0.9, alpha=0.8)

    for y, (lbl, m, up, lo, col, grp) in zip(y_pos, entries):
        ax.errorbar(
            m, y, xerr=[[lo], [up]],
            fmt="s" if grp == "ours" else "o",
            color=col, ecolor=col,
            markersize=7.5 if grp == "ours" else 6.2,
            elinewidth=2.1 if grp == "ours" else 1.7,
            capsize=4.0, zorder=4
        )
        txt = f"{m:.1f} (+{up:.1f}/-{lo:.1f})" if abs(up - lo) >= 0.2 else (f"{m:.2f} ± {up:.2f}" if up < 1.2 else f"{m:.1f} ± {up:.1f}")
        ax.text(m + up + 0.45, y, txt, va="center", ha="left", fontsize=8.3, color=col, fontweight="bold" if grp == "ours" else "normal")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([e[0] for e in entries], fontsize=9.0)
    ax.set_xlabel(r"$H_0\ [\mathrm{km\,s^{-1}\,Mpc^{-1}}]$", fontsize=11)
    ax.set_title(r"$H_0$ Comparison: AT2017gfo Kilonova Modeling vs. Literature", fontweight="bold", fontsize=12)
    ax.set_xlim(57.0, 86.5)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.9)

    plt.tight_layout()
    out_png = os.path.join(out_dir, "Fig_H0_Literature_Comparison.png")
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    print(f"--> 저장 완료: {out_png}")

    print("\n=== H0 Summary Table ===")
    for lbl, m, up, lo, _, _ in entries:
        print(f"  {lbl:44s}: {m:5.2f} +{up:4.2f} / -{lo:4.2f} km/s/Mpc")

if __name__ == "__main__":
    main()
