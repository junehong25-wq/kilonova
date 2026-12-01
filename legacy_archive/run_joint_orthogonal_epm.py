#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
직교 재매개변수화 [theta0_1e11, v0, n_dens] 기반 비순환 Joint MCMC
- (D_L, v0) 대각선 축퇴를 제거하여 Gelman-Rubin max_Rhat < 1.05 수렴 달성
"""

import os, sys, json, time, warnings
import numpy as np
import torch
import emcee

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config.settings import PHASES_CONFIG, C_CGS, MPC_TO_CM, Z_COSMIC_MEAN, Z_COSMIC_ERR, Q0_DECEL
from src.continuum import DEVICE, COMPUTE_DTYPE, ACCUM_DTYPE
from src.models import planck_with_mod_batch_gpu
from scripts.run_joint_pure_lte_epm import load_data, compute_split_rhat, h0_samples_from_dl

warnings.filterwarnings("ignore")

OUT_DIR = os.path.join(PROJECT_ROOT, "output_results", "Joint_NonCircular_PureLTE_EPM")
N_WALKERS = 128
N_STEPS = 20000
BURN_IN = 10000
THIN_STEP = 10


def run_orthogonal_joint(tag, n_epochs):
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

    # 직교 전역 파라미터: theta0_1e11 = theta(t0) * 1e11 [rad], v0 [c], n_dens
    # (N_29(t0) = 0.52 -> theta0 = sqrt(0.52e-22) = 7.21e-12 rad -> theta0_1e11 = 0.721)
    low_list = [0.45, 0.16, 2.5]
    high_list = [1.10, 0.36, 12.0]
    init_list = [0.721, 0.255, 5.38]

    for k, p_cfg in enumerate(cfgs):
        b = p_cfg["bounds"]
        g = p_cfg["init_guess"]
        low_list += [b[0][0], 0.03, b[4][0], b[5][0], b[6][0], b[7][0], b[8][0]]
        high_list += [b[0][1], 0.32, b[4][1], b[5][1], b[6][1], b[7][1], b[8][1]]
        dv_init = np.clip(g[2] - g[3], 0.06, 0.22)
        init_list += [g[0], dv_init, g[4], max(b[5][0] + 0.01, g[5]), g[6], g[7], g[8]]

    low_b = np.array(low_list, dtype=np.float64)
    high_b = np.array(high_list, dtype=np.float64)
    spans = high_b - low_b
    center = np.array(init_list, dtype=np.float64)
    ndim = len(center)

    print("\n" + "=" * 105)
    print(f" [직교 재매개변수화 {tag} 가동 | ndim={ndim}, Walkers={N_WALKERS}, Steps={N_STEPS}]")
    print("=" * 105)

    def log_prob_vec(theta_2d):
        in_b = np.all((theta_2d >= low_b[None, :]) & (theta_2d <= high_b[None, :]), axis=1)
        if not np.any(in_b):
            return np.full(theta_2d.shape[0], -np.inf, dtype=np.float64)

        safe = np.where(in_b[:, None], theta_2d, center[None, :])
        theta0 = safe[:, 0] * 1e-11
        v0 = safe[:, 1]
        n_dens = safe[:, 2]
        k_exp = 2.0 / (n_dens - 1.0)

        # 파생 광도거리 D_L = v0 * c * t0 / theta0
        dl_mpc = (v0 * C_CGS * (t0_days * 86400.0) / theta0) / MPC_TO_CM
        valid_kin = in_b & (dl_mpc >= 20.0) & (dl_mpc <= 80.0)

        total_chi2 = np.zeros(theta_2d.shape[0], dtype=np.float64)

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

            ratio_t = days / t0_days
            vp_k = v0 * (ratio_t ** (-k_exp))
            vmax_k = vp_k + dv_k
            valid_kin &= (vp_k >= 0.05) & (vmax_k <= 0.65)

            theta_k = theta0 * (ratio_t ** (1.0 - k_exp))
            N29_k = (theta_k ** 2) * 1e22

            th9 = np.column_stack([T_k, N29_k, vmax_k, vp_k, tau_k, tr_k, ve_k, a1_k, a2_k])
            mod_t, _, _ = planck_with_mod_batch_gpu(ed["wave_t"], th9, days, use_nlte=False)
            diff = (ed["flux_t"][None, :] - mod_t) / ed["err_t"][None, :]
            total_chi2 += torch.sum(diff.to(ACCUM_DTYPE) ** 2, dim=1).cpu().numpy()

        ll = -0.5 * total_chi2
        return np.where(valid_kin & np.isfinite(ll), ll, -np.inf)

    rng = np.random.default_rng(2026)
    pos = center[None, :] + 0.015 * spans[None, :] * rng.standard_normal((N_WALKERS, ndim))
    pos = np.clip(pos, low_b[None, :] + 1e-4 * spans[None, :], high_b[None, :] - 1e-4 * spans[None, :])

    moves = [(emcee.moves.DEMove(), 0.7), (emcee.moves.DESnookerMove(), 0.3)]
    sampler = emcee.EnsembleSampler(N_WALKERS, ndim, log_prob_vec, vectorize=True, moves=moves)
    sampler.run_mcmc(pos, N_STEPS, progress=True)

    post_chain = sampler.get_chain(discard=BURN_IN, thin=THIN_STEP)
    max_rhat, _ = compute_split_rhat(post_chain)
    flat = post_chain.reshape(-1, ndim)
    np.save(os.path.join(OUT_DIR, f"samples_orth_{tag}.npy"), flat)

    theta0_s = flat[:, 0] * 1e-11
    v0_s = flat[:, 1]
    n_s = flat[:, 2]
    dl_s = (v0_s * C_CGS * (t0_days * 86400.0) / theta0_s) / MPC_TO_CM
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
    tot_chi2, tot_pix = 0.0, 0
    ep_summary = []
    for k, ed in enumerate(ep_data):
        days = ed["days"]
        off = 3 + 7 * k
        ratio_t = days / t0_days
        vp_k = med[1] * (ratio_t ** (-k_med))
        vmax_k = vp_k + med[off + 1]
        N29_k = ((med[0] * 1e-11) * (ratio_t ** (1.0 - k_med))) ** 2 * 1e22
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
    print(f"\n>>> [직교 {tag} 결과] ({(time.time()-t_start)/60.0:.1f}분 | max_Rhat={max_rhat:.4f} | Joint Red.Chi2={tot_red_chi2:.3f})")
    print(f"    * 비순환 광도거리 D_L  = {dl_m:.2f} (+{dl_hi:.2f} / -{dl_lo:.2f}) Mpc")
    print(f"    * 허블 상수 H_0        = {h0_m:.2f} (+{h0_hi:.2f} / -{h0_lo:.2f}) km/s/Mpc")
    print(f"    * 초기 광구 속도 v_0   = {v0_m:.4f} (+{v0_hi:.4f} / -{v0_lo:.4f}) c")
    print(f"    * 외곽 밀도 지수 n     = {n_m:.2f} (+{n_hi:.2f} / -{n_lo:.2f})")

    return {
        "tag": tag, "max_Rhat": float(max_rhat), "joint_red_chi2": float(tot_red_chi2),
        "D_L_Mpc": {"median": dl_m, "err_minus": dl_lo, "err_plus": dl_hi},
        "H0_km_s_Mpc": {"median": h0_m, "err_minus": h0_lo, "err_plus": h0_hi},
        "v0_c": {"median": v0_m, "err_minus": v0_lo, "err_plus": v0_hi},
        "n_dens": {"median": n_m, "err_minus": n_lo, "err_plus": n_hi},
        "epochs": ep_summary,
    }


if __name__ == "__main__":
    r3 = run_orthogonal_joint("Joint_3Epoch_1to3d", 3)
    r4 = run_orthogonal_joint("Joint_4Epoch_1to4d", 4)
    out = os.path.join(OUT_DIR, "joint_orthogonal_summary.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"Joint_3Epoch": r3, "Joint_4Epoch": r4}, f, indent=2)
    print(f"\n[저장 완료] {out}\n")
