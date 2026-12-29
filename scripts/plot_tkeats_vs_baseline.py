#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
plot_tkeats_vs_baseline.py
저장된 joint_samples.npy(MCMC 재실행 없음)에서
TK-EATS-BB vs. 기존 Hydro_nfree_p3fix 스펙트럼 및 잔차 비교 그림 생성
"""

import glob
import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import run_conv_p_tests_gpu as base_mod
import run_hydro_nfree_tkeats_gpu as tk_mod

DEVICE = base_mod.DEVICE
DTYPE = base_mod.DTYPE
EP_NAMES = ["OB1 (+1.43d)", "OB2 (+2.42d)", "OB3 (+3.41d)", "OB4 (+4.40d)"]
T_EPOCHS = np.array([1.427, 2.417, 3.413, 4.403], dtype=np.float64)


def load_datasets_safe():
    ob_files = [
        "output/OB1_1.43d.dat",
        "output/OB2_2.42d.dat",
        "output/OB3_3.41d.dat",
        "output/OB4_4.40d.dat",
    ]
    datasets = []
    for i, path in enumerate(ob_files):
        if not os.path.exists(path):
            hits = sorted(glob.glob(f"**/*OB{i+1}*.dat", recursive=True))
            hits = [h for h in hits if "output_results" not in h and "venv" not in h]
            path = hits[0]
        arr = np.loadtxt(path)
        w = arr[:, 0].astype(np.float64)
        f = arr[:, 1].astype(np.float64)
        if np.nanmedian(w) < 3000.0:
            w *= 10.0
        err_obs = arr[:, 3].astype(np.float64) if arr.shape[1] >= 4 else np.zeros_like(f)
        mask = np.isfinite(w) & np.isfinite(f) & (w >= 4000.0) & (w <= 21500.0) & (f > 0.0)
        mask &= ~((w >= 5330.0) & (w <= 5740.0))
        mask &= ~((w >= 13100.0) & (w <= 14450.0))
        mask &= ~((w >= 17500.0) & (w <= 19250.0))
        w, f, err_obs = w[mask], f[mask], err_obs[mask]
        idx = np.argsort(w)
        step = getattr(base_mod, "SUBSAMPLE_STEP", 10)
        w, f, err_obs = w[idx][::step], f[idx][::step], err_obs[idx][::step]
        err = np.maximum(np.where(np.isfinite(err_obs), err_obs, 0.0), 0.05 * np.abs(f))
        datasets.append({
            "wave": w, "flux": f, "err": err,
            "days": float(T_EPOCHS[i]), "label": EP_NAMES[i],
            "wave_raw": arr[:, 0], "flux_raw": arr[:, 1],
        })
    return datasets


def eval_model_epochs(mod, datasets, med):
    model = mod.HydroJointGPUModel(datasets, [0, 1, 2, 3], fixed_n=None, p_mode="fixed", fixed_p=3.0)
    th0, v0, n_val = float(med[0]), float(med[1]), float(med[model.n_col])
    k_val = 2.0 / (n_val - 1.0)
    t0_d = float(T_EPOCHS[0])

    preds, chi2_tot, n_pix = [], 0.0, 0
    for i, d in enumerate(datasets):
        t_rat = float(T_EPOCHS[i]) / t0_d
        vp = v0 * (t_rat ** (-k_val))
        N29 = (th0 ** 2) * (t_rat ** (2.0 * (1.0 - k_val)))
        base = 3 + 6 * i
        T_p, vmax, tau0, eta, A1, A2 = [float(x) for x in med[base:base + 6]]

        w_aa_t = torch.tensor(d["wave"], device=DEVICE, dtype=DTYPE)
        w_m_t = torch.tensor(d["wave"] * 1e-10, device=DEVICE, dtype=DTYPE)

        f_mod_t = mod.synthesize_batch_gpu(
            w_aa_t, w_m_t,
            torch.tensor([T_p], device=DEVICE, dtype=DTYPE),
            torch.tensor([N29], device=DEVICE, dtype=DTYPE),
            torch.tensor([vp], device=DEVICE, dtype=DTYPE),
            torch.tensor([vmax], device=DEVICE, dtype=DTYPE),
            torch.tensor([tau0], device=DEVICE, dtype=DTYPE),
            torch.tensor([eta], device=DEVICE, dtype=DTYPE),
            torch.tensor([3.0], device=DEVICE, dtype=DTYPE),
            torch.tensor([A1], device=DEVICE, dtype=DTYPE),
            torch.tensor([A2], device=DEVICE, dtype=DTYPE),
        )[0]
        f_mod = f_mod_t.squeeze().cpu().numpy()
        preds.append(f_mod)
        chi2_tot += float(np.sum(((d["flux"] - f_mod) / d["err"]) ** 2))
        n_pix += len(d["wave"])
    return preds, chi2_tot, n_pix


def main():
    out_dir = "output_results/Hydro_TKEATS_Exact_GPU"
    os.makedirs(out_dir, exist_ok=True)
    datasets = load_datasets_safe()

    tk_samp = "output_results/Hydro_TKEATS_Exact_GPU/Hydro_nfree_p3fix_TKEATS/joint_samples.npy"
    med_tk = np.median(np.load(tk_samp), axis=0)
    preds_tk, chi2_tk, npix = eval_model_epochs(tk_mod, datasets, med_tk)
    print(f"[TK-EATS-BB] chi2 = {chi2_tk:.1f} / {npix} (chi2_r = {chi2_tk / max(1, npix - 27):.3f})")

    base_hits = sorted(glob.glob("output_results/Conv_P_Tests*/Hydro_nfree_p3fix/joint_samples.npy"))
    has_base = len(base_hits) > 0
    if has_base:
        med_b = np.median(np.load(base_hits[0]), axis=0)
        preds_b, chi2_b, _ = eval_model_epochs(base_mod, datasets, med_b)
        print(f"[Baseline  ] chi2 = {chi2_b:.1f} / {npix} (chi2_r = {chi2_b / max(1, npix - 27):.3f})")
        print(f"[Δchi2     ] TK-EATS - Baseline = {chi2_tk - chi2_b:+.1f}")
    else:
        print("[안내] 기존 Hydro_nfree_p3fix joint_samples.npy 미발견 -> TK-EATS-BB 단독으로 그립니다.")

    fig, axes = plt.subplots(2, 4, figsize=(17.5, 7.6), dpi=220,
                             gridspec_kw={"height_ratios": [2.2, 1.0], "hspace": 0.12})

    for i, d in enumerate(datasets):
        ax_t, ax_b = axes[0, i], axes[1, i]
        w, f, e = d["wave"], d["flux"], d["err"]
        ax_t.plot(w, f * 1e16, color="#78909C", lw=0.65, alpha=0.85, label="VLT/X-shooter")
        ax_t.plot(w, preds_tk[i] * 1e16, color="#1B365D", lw=1.6, label=f"TK-EATS-BB ($T'={med_tk[3+6*i]:.0f}$ K)")
        if has_base:
            ax_t.plot(w, preds_b[i] * 1e16, color="#B71C1C", lw=1.3, ls="--", label=f"Current ($T'={med_b[3+6*i]:.0f}$ K)")

        ax_b.axhline(0.0, color="#111111", lw=0.8, ls="--")
        ax_b.axhspan(-1.0, 1.0, color="gray", alpha=0.15)
        ax_b.plot(w, (f - preds_tk[i]) / e, color="#1B365D", lw=0.6, alpha=0.85)
        if has_base:
            ax_b.plot(w, (f - preds_b[i]) / e, color="#B71C1C", lw=0.55, alpha=0.65, ls="--")

        ax_t.set_title(EP_NAMES[i], fontweight="bold")
        ax_t.set_xlim(4000, 21500)
        ax_t.tick_params(labelbottom=False)
        ax_t.grid(True, alpha=0.25)
        ax_t.legend(fontsize=7.6, loc="upper right")
        ax_b.set_xlim(4000, 21500)
        ax_b.set_ylim(-5.0, 5.0)
        ax_b.set_xlabel(r"Rest Wavelength [$\mathrm{\AA}$]")
        ax_b.grid(True, alpha=0.25)
        if i == 0:
            ax_t.set_ylabel(r"$F_\lambda$ [$10^{-16}\ \mathrm{erg\,s^{-1}\,cm^{-2}\,\AA^{-1}}$]")
            ax_b.set_ylabel(r"$(F - M)/\sigma$")

    plt.tight_layout()
    out_png = os.path.join(out_dir, "Fig_TKEATS_vs_Baseline_Fit.png")
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    print(f"--> 저장 완료: {out_png}")


if __name__ == "__main__":
    main()
