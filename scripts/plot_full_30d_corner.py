#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

BASE_DIR = os.path.join(os.getcwd(), "output_results", "Paper_Final_GPU")
SHORTS = ["OB1", "OB2", "OB3", "OB4"]

def render_full_corner(samples, labels, out_path, title):
    t0 = time.time()
    n_dim = samples.shape[1]
    fig, axes = plt.subplots(n_dim, n_dim, figsize=(1.55 * n_dim, 1.55 * n_dim), dpi=160)
    plt.subplots_adjust(wspace=0.06, hspace=0.06)

    for i in range(n_dim):
        for j in range(n_dim):
            ax = axes[i, j]
            if j > i:
                ax.axis("off")
                continue

            if i == j:
                x = samples[:, i]
                q16, q50, q84 = np.percentile(x, [16, 50, 84])
                lo, hi = np.percentile(x, [0.5, 99.5])
                if hi <= lo:
                    lo, hi = x.min() - 1e-4, x.max() + 1e-4
                ax.hist(x, bins=26, range=(lo, hi), density=True, color="#1B365D", alpha=0.38, edgecolor="#1B365D", lw=0.7)
                ax.axvline(q16, color="#D32F2F", ls="--", lw=0.8)
                ax.axvline(q50, color="#111111", ls="-", lw=1.0)
                ax.axvline(q84, color="#D32F2F", ls="--", lw=0.8)
                ax.set_xlim(lo, hi)
                ax.set_yticks([])
                fmt = ".0f" if abs(q50) >= 100 else (".2f" if abs(q50) >= 10 else ".3f")
                ax.set_title(rf"{labels[i]}: ${q50:{fmt}}$", fontsize=6.5, pad=2)
            else:
                x, y = samples[:, j], samples[:, i]
                xlo, xhi = np.percentile(x, [0.5, 99.5])
                ylo, yhi = np.percentile(y, [0.5, 99.5])
                if xhi <= xlo:
                    xlo, xhi = x.min() - 1e-4, x.max() + 1e-4
                if yhi <= ylo:
                    ylo, yhi = y.min() - 1e-4, y.max() + 1e-4
                H, xedges, yedges = np.histogram2d(x, y, bins=22, range=[[xlo, xhi], [ylo, yhi]])
                H = gaussian_filter(H.T, sigma=1.0)
                xc = 0.5 * (xedges[:-1] + xedges[1:])
                yc = 0.5 * (yedges[:-1] + yedges[1:])
                ax.pcolormesh(xedges, yedges, H, cmap="Blues", shading="auto")

                H_flat = np.sort(H.ravel())[::-1]
                cdf = np.cumsum(H_flat) / max(1e-12, np.sum(H_flat))
                lev68 = float(H_flat[np.searchsorted(cdf, 0.68)])
                lev95 = float(H_flat[np.searchsorted(cdf, 0.95)])
                if lev95 < lev68:
                    ax.contour(xc, yc, H, levels=[lev95, lev68], colors=["#1B365D", "#0D1B2A"], linewidths=[0.6, 0.9])
                ax.set_xlim(xlo, xhi)
                ax.set_ylim(ylo, yhi)

            if i < n_dim - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(labels[j], fontsize=7.5)
                ax.tick_params(axis="x", labelsize=5.5, rotation=45)

            if j > 0 or i == 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(labels[i], fontsize=7.5)
                ax.tick_params(axis="y", labelsize=5.5)

    fig.suptitle(title, fontsize=16, fontweight="bold", y=0.996)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"--> 저장 완료 ({time.time() - t0:.1f}s): {out_path}")

def main():
    # 1) SharedDL_1to4d (30D 전체)
    sh4_npy = os.path.join(BASE_DIR, "SharedDL_1to4d", "joint_samples.npy")
    if os.path.exists(sh4_npy):
        s30 = np.load(sh4_npy)
        labels_30 = [r"$D_{L,\mathrm{stat}}$", r"$p$"]
        for sh in SHORTS:
            labels_30.extend([
                rf"$T'_{{{sh}}}$",
                rf"$v_{{\mathrm{{phot}},{sh}}}$",
                rf"$v_{{\max,{sh}}}$",
                rf"$\tau_{{0,{sh}}}$",
                rf"$\eta_{{\mathrm{{em}},{sh}}}$",
                rf"$A_{{1,{sh}}}$",
                rf"$A_{{2,{sh}}}$",
            ])
        render_full_corner(
            s30, labels_30,
            os.path.join(BASE_DIR, "SharedDL_1to4d", "Corner_Full30D_SharedDL_1to4d.png"),
            "Full 30-Dimensional Joint Posterior Corner Plot (Shared-D_L 1–4d)"
        )

    # 2) Hydro_1to4d_nfree (28D 전체)
    hy4_npy = os.path.join(BASE_DIR, "Hydro_1to4d_nfree", "joint_samples.npy")
    if os.path.exists(hy4_npy):
        s28 = np.load(hy4_npy)
        labels_28 = [r"$\theta_{0,11}$", r"$v_0$", r"$n$", r"$p$"]
        for sh in SHORTS:
            labels_28.extend([
                rf"$T'_{{{sh}}}$",
                rf"$v_{{\max,{sh}}}$",
                rf"$\tau_{{0,{sh}}}$",
                rf"$\eta_{{\mathrm{{em}},{sh}}}$",
                rf"$A_{{1,{sh}}}$",
                rf"$A_{{2,{sh}}}$",
            ])
        render_full_corner(
            s28, labels_28,
            os.path.join(BASE_DIR, "Hydro_1to4d_nfree", "Corner_Full28D_Hydro_1to4d_nfree.png"),
            "Full 28-Dimensional Joint Posterior Corner Plot (Hydro n-free 1–4d)"
        )

if __name__ == "__main__":
    main()
