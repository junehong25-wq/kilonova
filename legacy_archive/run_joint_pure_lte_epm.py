#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
3단계 (돌파구 1b): 비순환(Non-Circular) 다중 에포크 공유 (D_L, v_0, n) GPU Joint MCMC
- 하드코딩된 v_ref 및 외부 거리 Prior 완전 제거
- 유체역학 광구 후퇴 v(t) = v_0 * (t / t_0)^(-2/(n-1))을 연속광(beta, N_29)과 Sr II P-Cygni(v_phot)에 동시 결합
- Joint-3Epoch (1~3d) 및 Joint-4Epoch (1~4d) 순차 실행 및 비교
"""

import os
import sys
import ssl
import shutil
import urllib.request
import json
import time
import warnings
import numpy as np
import pandas as pd
import torch
import emcee

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config.settings import (
    PHASES_CONFIG, C_CGS, MPC_TO_CM,
    Z_COSMIC_MEAN, Z_COSMIC_ERR, Q0_DECEL
)
from src.continuum import DEVICE, COMPUTE_DTYPE, ACCUM_DTYPE
from src.models import planck_with_mod_batch_gpu

warnings.filterwarnings("ignore")

OUT_DIR = os.path.join(PROJECT_ROOT, "output_results", "Joint_NonCircular_PureLTE_EPM")
os.makedirs(OUT_DIR, exist_ok=True)

N_WALKERS = 128
N_STEPS = 12000
BURN_IN = 6000
THIN_STEP = 10


def load_data(url, local_filename="temp_spectrum.dat"):
    os.makedirs(os.path.dirname(os.path.abspath(local_filename)), exist_ok=True)
    fname = os.path.basename(local_filename)
    if not os.path.exists(local_filename):
        search_dirs = [
            "output_results/Ablation_Relativistic_PureLTE",
            "output",
            "output_results/Case1_withLTT_PureLTE",
            "output_results/GPU_10Epoch_Relativistic_PureLTE_SrII",
            "output_results/GPU_10Epoch_Relativistic_NLTE",
            "data",
            "."
        ]
        for sdir in search_dirs:
            cand = os.path.join(PROJECT_ROOT, sdir, fname)
            if os.path.exists(cand):
                shutil.copy(cand, local_filename)
                break
        if not os.path.exists(local_filename):
            ctx = ssl.create_default_context()
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, context=ctx) as resp, open(local_filename, "wb") as out_f:
                out_f.write(resp.read())

    df = pd.read_csv(local_filename, sep=r"\s+", comment="#", header=None, on_bad_lines="skip")
    w = pd.to_numeric(df[0], errors="coerce").values
    f = pd.to_numeric(df[1], errors="coerce").values
    e = pd.to_numeric(df[3], errors="coerce").values
    ok = ~np.isnan(w) & ~np.isnan(f) & ~np.isnan(e) & (f > 0)
    w, f, e = w[ok], f[ok], e[ok]
    if w.max() < 3000:
        w = w * 10.0
    mask = (
        (w >= 3800.0) & (w <= 21500.0)
        & ~((w > 13100.0) & (w < 14400.0))
        & ~((w > 17550.0) & (w < 19200.0))
        & ~((w > 5330.0) & (w < 5740.0))
    )
    return w[mask], f[mask], e[mask]


def compute_split_rhat(chain_3d):
    n_steps, n_walkers, ndim = chain_3d.shape
    half = n_steps // 2
    split = np.concatenate([chain_3d[:half], chain_3d[half:2 * half]], axis=1)
    chain_means = np.mean(split, axis=0)
    chain_vars = np.var(split, axis=0, ddof=1)
    W = np.mean(chain_vars, axis=0)
    B = half * np.var(chain_means, axis=0, ddof=1)
    var_hat = ((half - 1.0) / half) * W + (1.0 / half) * B
    rhat = np.sqrt(np.maximum(var_hat, 1e-30) / np.maximum(W, 1e-30))
    return float(np.max(rhat)), rhat.tolist()


def h0_samples_from_dl(dl_samples):
    rng = np.random.default_rng(2026)
    z_samp = rng.normal(Z_COSMIC_MEAN, Z_COSMIC_ERR, size=len(dl_samples))
    c_kms = C_CGS * 1e-5
    cosmo_corr = 1.0 + 0.5 * (1.0 - Q0_DECEL) * z_samp
    return (c_kms * z_samp / dl_samples) * cosmo_corr


def run_joint_fit(tag, n_epochs):
    t_start = time.time()
    cfgs = PHASES_CONFIG[:n_epochs]
    t0_days = cfgs[0]["days"]

    ep_data = []
    for p_cfg in cfgs:
        local_file = os.path.join(OUT_DIR, p_cfg["filename"])
        wave, flux, err = load_data(p_cfg["url"], local_file)
        eff_err = np.maximum(err, 0.05 * np.abs(flux))
        step = max(1, len(wave) // 1200)
        x_f, y_f, e_f = wave[::step], flux[::step], eff_err[::step]
        ep_data.append({
            "label": p_cfg["label"],
            "days": float(p_cfg["days"]),
            "wave_t": torch.tensor(x_f, device=DEVICE, dtype=COMPUTE_DTYPE),
            "flux_t": torch.tensor(y_f, device=DEVICE, dtype=COMPUTE_DTYPE),
            "err_t": torch.tensor(e_f, device=DEVICE, dtype=COMPUTE_DTYPE),
            "n_pix": len(x_f),
        })

    param_names = ["D_L", "v0", "n_dens"]
    low_list = [25.0, 0.16, 2.5]
    high_list = [65.0, 0.36, 12.0]
    init_list = [43.5, 0.250, 5.1]

    for k, p_cfg in enumerate(cfgs):
        b = p_cfg["bounds"]
        g = p_cfg["init_guess"]
        idx_s = k + 1
        param_names += [f"T_{idx_s}", f"dv_{idx_s}", f"tau_{idx_s}", f"trans_{idx_s}",
                        f"ve_{idx_s}", f"amp1_{idx_s}", f"amp2_{idx_s}"]
        low_list += [b[0][0], 0.03, b[4][0], b[5][0], b[6][0], b[7][0], b[8][0]]
        high_list += [b[0][1], 0.32, b[4][1], b[5][1], b[6][1], b[7][1], b[8][1]]
        dv_init = np.clip(g[2] - g[3], 0.06, 0.22)
        init_list += [g[0], dv_init, g[4], max(b[5][0] + 0.01, g[5]), g[6], g[7], g[8]]

    low_b = np.array(low_list, dtype=np.float64)
    high_b = np.array(high_list, dtype=np.float64)
    spans = high_b - low_b
    center = np.array(init_list, dtype=np.float64)
    ndim = len(param_names)

    print("\n" + "=" * 105)
    print(f" [3단계: {tag} 비순환 Joint MCMC 가동 | ndim={ndim}, Walkers={N_WALKERS}, Steps={N_STEPS}]")
    print("=" * 105)

    def log_prob_vec(theta_2d):
        in_b = np.all((theta_2d >= low_b[None, :]) & (theta_2d <= high_b[None, :]), axis=1)
        if not np.any(in_b):
            return np.full(theta_2d.shape[0], -np.inf, dtype=np.float64)

        safe = np.where(in_b[:, None], theta_2d, center[None, :])
        dl_mpc = safe[:, 0]
        v0 = safe[:, 1]
        n_dens = safe[:, 2]
        k_exp = 2.0 / (n_dens - 1.0)

        total_chi2 = np.zeros(theta_2d.shape[0], dtype=np.float64)
        valid_kin = in_b.copy()

        for k, ed in enumerate(ep_data):
            days = ed["days"]
            off = 3 + 7 * k
            T_k = safe[:, off + 0]
            dv_k = safe[:, off + 1]
            tau_k = safe[:, off + 2]
            tr_k = safe[:, off + 3]
            ve_k = safe[:, off + 4]
            a1_k = safe[:, off + 5]
            a2_k = safe[:, off + 6]

            vp_k = v0 * ((days / t0_days) ** (-k_exp))
            vmax_k = vp_k + dv_k
            valid_kin &= (vp_k >= 0.05) & (vmax_k <= 0.65)

            r_cm = vp_k * C_CGS * (days * 86400.0)
            theta_rad = r_cm / (dl_mpc * MPC_TO_CM)
            N29_k = (theta_rad ** 2) * 1e22

            th9 = np.column_stack([T_k, N29_k, vmax_k, vp_k, tau_k, tr_k, ve_k, a1_k, a2_k])
            mod_t, _, _ = planck_with_mod_batch_gpu(ed["wave_t"], th9, days, use_nlte=False)
            diff = (ed["flux_t"][None, :] - mod_t) / ed["err_t"][None, :]
            chi2_k = torch.sum(diff.to(ACCUM_DTYPE) ** 2, dim=1).cpu().numpy()
            total_chi2 += chi2_k

        ll = -0.5 * total_chi2
        return np.where(valid_kin & np.isfinite(ll), ll, -np.inf)

    rng = np.random.default_rng(2026)
    pos = center[None, :] + 0.025 * spans[None, :] * rng.standard_normal((N_WALKERS, ndim))
    pos = np.clip(pos, low_b[None, :] + 1e-4 * spans[None, :], high_b[None, :] - 1e-4 * spans[None, :])

    moves = [(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)]
    sampler = emcee.EnsembleSampler(N_WALKERS, ndim, log_prob_vec, vectorize=True, moves=moves)
    sampler.run_mcmc(pos, N_STEPS, progress=True)

    post_chain = sampler.get_chain(discard=BURN_IN, thin=THIN_STEP)
    max_rhat, _ = compute_split_rhat(post_chain)
    flat = post_chain.reshape(-1, ndim)
    np.save(os.path.join(OUT_DIR, f"samples_{tag}.npy"), flat)

    dl_s = flat[:, 0]
    v0_s = flat[:, 1]
    n_s = flat[:, 2]
    h0_s = h0_samples_from_dl(dl_s)

    def qstats(arr):
        p16, p50, p84 = np.percentile(arr, [16, 50, 84])
        return float(p50), float(p50 - p16), float(p84 - p50)

    dl_m, dl_lo, dl_hi = qstats(dl_s)
    v0_m, v0_lo, v0_hi = qstats(v0_s)
    n_m, n_lo, n_hi = qstats(n_s)
    h0_m, h0_lo, h0_hi = qstats(h0_s)

    med = np.median(flat, axis=0)
    k_med = 2.0 / (med[2] - 1.0)
    ep_summary = []
    tot_chi2 = 0.0
    tot_pix = 0
    for k, ed in enumerate(ep_data):
        days = ed["days"]
        off = 3 + 7 * k
        vp_k = med[1] * ((days / t0_days) ** (-k_med))
        vmax_k = vp_k + med[off + 1]
        N29_k = ((vp_k * C_CGS * (days * 86400.0)) / (med[0] * MPC_TO_CM)) ** 2 * 1e22
        th9 = np.array([[med[off], N29_k, vmax_k, vp_k, med[off + 2], med[off + 3], med[off + 4], med[off + 5], med[off + 6]]])
        mod_t, _, _ = planck_with_mod_batch_gpu(ed["wave_t"], th9, days, use_nlte=False)
        c2 = float(torch.sum(((ed["flux_t"][None, :] - mod_t) / ed["err_t"][None, :]).to(ACCUM_DTYPE) ** 2).item())
        tot_chi2 += c2
        tot_pix += ed["n_pix"]
        ep_summary.append({
            "label": ed["label"], "days": days,
            "T_prime": float(med[off]), "v_phot_coupled": float(vp_k),
            "v_max": float(vmax_k), "N_29": float(N29_k),
            "tau": float(med[off + 2]), "trans": float(med[off + 3]),
            "red_chi2": float(c2 / max(1, ed["n_pix"] - 7)),
        })

    tot_red_chi2 = tot_chi2 / max(1, tot_pix - ndim)
    dt_min = (time.time() - t_start) / 60.0

    print(f"\n>>> [{tag} 최종 결과] ({dt_min:.1f}분 소요 | max_Rhat={max_rhat:.4f} | Joint Red.Chi2={tot_red_chi2:.3f})")
    print(f"    * 비순환 광도거리 D_L  = {dl_m:.2f} (+{dl_hi:.2f} / -{dl_lo:.2f}) Mpc")
    print(f"    * 허블 상수 H_0        = {h0_m:.2f} (+{h0_hi:.2f} / -{h0_lo:.2f}) km/s/Mpc")
    print(f"    * 초기 광구 속도 v_0   = {v0_m:.4f} (+{v0_hi:.4f} / -{v0_lo:.4f}) c  (at +1.43d)")
    print(f"    * 외곽 밀도 지수 n     = {n_m:.2f} (+{n_hi:.2f} / -{n_lo:.2f})  (rho ~ v^(-n), k={2.0/(n_m-1.0):.3f})")
    for es in ep_summary:
        print(f"      - {es['label']:<18}: v_coupled={es['v_phot_coupled']:.3f}c | vmax={es['v_max']:.3f}c | "
              f"T'={es['T_prime']:.0f}K | trans={es['trans']:.2f} | RedChi2={es['red_chi2']:.3f}")

    return {
        "tag": tag,
        "n_epochs": n_epochs,
        "max_Rhat": float(max_rhat),
        "joint_red_chi2": float(tot_red_chi2),
        "D_L_Mpc": {"median": dl_m, "err_minus": dl_lo, "err_plus": dl_hi},
        "H0_km_s_Mpc": {"median": h0_m, "err_minus": h0_lo, "err_plus": h0_hi},
        "v0_c": {"median": v0_m, "err_minus": v0_lo, "err_plus": v0_hi},
        "n_dens": {"median": n_m, "err_minus": n_lo, "err_plus": n_hi},
        "epochs": ep_summary,
    }


def main():
    res_3 = run_joint_fit("Joint_3Epoch_1to3d", 3)
    res_4 = run_joint_fit("Joint_4Epoch_1to4d", 4)
    out_path = os.path.join(OUT_DIR, "joint_noncircular_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"Joint_3Epoch": res_3, "Joint_4Epoch": res_4}, f, indent=2)
    print(f"\n[3단계 완료] 저장: {out_path}\n")


if __name__ == "__main__":
    main()
