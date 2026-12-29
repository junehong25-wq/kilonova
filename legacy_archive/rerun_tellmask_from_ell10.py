#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
rerun_tellmask_from_ell10.py
비수렴했던 dynk_tellmask를 dynk_ell10 수렴 사후분포(joint_samples.npy) 중앙값으로
재초기화하고, 추가 텔루릭 경계(12400-12700 Å, 16800-17550 Å)를 마스킹하여
2단계 GPU MCMC를 깨끗하게 재실행합니다.
"""

import glob
import json
import os
import time
import numpy as np
import emcee
from scipy import constants

# 1) dynk_ell10 스크립트 기반으로 tellmask 스크립트 자동 확보
ELL10_PY = "run_hydro_tkeats_dynk_ell10.py"
TMASK_PY = "run_hydro_tkeats_dynk_tellmask.py"

if not os.path.exists(TMASK_PY):
    with open(ELL10_PY, "r", encoding="utf-8") as f:
        src = f.read()
    target = "& ~((wave > 13100.0) & (wave < 14450.0))"
    extra = (
        "& ~((wave > 12400.0) & (wave < 12700.0))\n"
        "        & ~((wave > 13100.0) & (wave < 14450.0))\n"
        "        & ~((wave > 16800.0) & (wave < 17550.0))"
    )
    assert target in src, "13100-14450 마스킹 라인을 찾지 못했습니다."
    src = src.replace(target, extra, 1).replace("dynk_ell10", "dynk_tellmask")
    compile(src, TMASK_PY, "exec")
    with open(TMASK_PY, "w", encoding="utf-8") as f:
        f.write(src)
    print(f"--> 자동 생성 완료: {TMASK_PY}")

import run_hydro_tkeats_dynk_tellmask as tm_mod

C_CGS = constants.c * 100.0
C_KM_S = constants.c * 1e-3
MPC_TO_CM = 3.085677581491367e24
T0_SEC = 1.427 * 86400.0
Z_COSMIC = 0.00986
SIG_Z = 0.00049
Q0 = -0.53
SIG_SYS_DL = 0.028


def split_rhat(chain):
    # chain shape: (n_steps, n_walkers, ndim)
    n, m, d = chain.shape
    half = n // 2
    s1, s2 = chain[:half], chain[half:2 * half]
    split = np.concatenate([s1, s2], axis=1)  # (half, 2m, d)
    chain_means = split.mean(axis=0)
    chain_vars = split.var(axis=0, ddof=1)
    B = half * chain_means.var(axis=0, ddof=1)
    W = chain_vars.mean(axis=0)
    var_hat = ((half - 1.0) / half) * W + (1.0 / half) * B
    return np.sqrt(np.where(W > 0, var_hat / W, 1.0))


def pct(x):
    p16, p50, p84 = np.percentile(x, [16, 50, 84])
    return float(p50), float(p84 - p50), float(p50 - p16)


def main():
    t_start = time.time()

    # 2) dynk_ell10 수렴 사후분포 중앙값 로드 (스마트 초기값)
    ell10_hits = sorted(
        glob.glob("output_results/Hydro_TKEATS_Sens_dynk_ell10*/**/joint_samples.npy", recursive=True)
    )
    if not ell10_hits:
        raise FileNotFoundError("dynk_ell10 joint_samples.npy를 찾지 못했습니다.")
    s_ell10 = np.load(ell10_hits[0])
    init_med = np.median(s_ell10, axis=0)
    init_std = np.std(s_ell10, axis=0)
    ndim = len(init_med)
    print(f"=== [Init] Loaded {ell10_hits[0]} | ndim={ndim} | init v0={init_med[1]:.4f} c, n={init_med[2]:.3f} ===")

    # 3) 추가 텔루릭 마스킹 적용된 데이터셋 로드
    ob_files = [
        "output/OB1_1.43d.dat",
        "output/OB2_2.42d.dat",
        "output/OB3_3.41d.dat",
        "output/OB4_4.40d.dat",
    ]
    ep_names = ["OB1 (+1.43d)", "OB2 (+2.42d)", "OB3 (+3.41d)", "OB4 (+4.40d)"]
    t_epochs = [1.427, 2.417, 3.413, 4.403]
    step = getattr(tm_mod, "SUBSAMPLE_STEP", 10)

    datasets = []
    for i, path in enumerate(ob_files):
        if not os.path.exists(path):
            hits = sorted(glob.glob(f"**/*OB{i+1}*.dat", recursive=True))
            hits = [h for h in hits if "output_results" not in h and "venv" not in h]
            path = hits[0]
        arr = np.loadtxt(path)
        w_raw, f_raw = arr[:, 0].astype(np.float64), arr[:, 1].astype(np.float64)
        e_raw = arr[:, 3].astype(np.float64) if arr.shape[1] >= 4 else np.zeros_like(f_raw)
        valid = np.isfinite(w_raw) & np.isfinite(f_raw) & (f_raw > 0.0)
        wave, flux, err_obs = w_raw[valid], f_raw[valid], e_raw[valid]
        if wave.max() < 3000.0:
            wave *= 10.0

        mask = (
            (wave >= 4000.0) & (wave <= 21500.0)
            & ~((wave > 12400.0) & (wave < 12700.0))
            & ~((wave > 13100.0) & (wave < 14450.0))
            & ~((wave > 16800.0) & (wave < 17550.0))
            & ~((wave > 17500.0) & (wave < 19250.0))
            & ~((wave > 5330.0) & (wave < 5740.0))
        )
        wave, flux, err_obs = wave[mask], flux[mask], err_obs[mask]
        idx = np.argsort(wave)
        wave, flux, err_obs = wave[idx][::step], flux[idx][::step], err_obs[idx][::step]
        err = np.maximum(np.where(np.isfinite(err_obs), err_obs, 0.0), 0.05 * np.abs(flux))
        datasets.append({
            "wave": wave, "flux": flux, "err": err,
            "days": float(t_epochs[i]), "label": ep_names[i],
        })
        print(f"  - {ep_names[i]}: 피팅 픽셀 수 = {len(wave)}")

    n_pix_tot = sum(len(d["wave"]) for d in datasets)
    model = tm_mod.HydroJointGPUModel(datasets, [0, 1, 2, 3], fixed_n=None, p_mode="fixed", fixed_p=3.0)

    # 4) 워커 초기화 (dynk_ell10 중앙값 주변 좁은 구름)
    n_walkers = 128
    rng = np.random.default_rng(202612)
    scale = np.maximum(0.5 * init_std, 1e-4 * np.maximum(np.abs(init_med), 1.0))
    p0 = init_med[None, :] + rng.normal(0.0, 1.0, size=(n_walkers, ndim)) * scale[None, :]

    # 초기 logP 유한성 보정
    lp0 = model.log_prob_batch(p0)
    bad = ~np.isfinite(lp0)
    if np.any(bad):
        p0[bad] = init_med[None, :] + rng.normal(0.0, 0.1, size=(int(np.sum(bad)), ndim)) * scale[None, :]

    # 5) 2단계 GPU MCMC (Phase 1: 2000, Phase 2: 10000)
    moves = [(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)]
    sampler1 = emcee.EnsembleSampler(n_walkers, ndim, model.log_prob_batch, vectorize=True, moves=moves)
    print(f"\n=== [Phase 1] 2000 steps | Walkers={n_walkers} | ndim={ndim}D ===")
    state1 = sampler1.run_mcmc(p0, 2000, progress=True)
    lp1 = state1.log_prob
    print(f"  -> Phase 1 완료 | Acc={sampler1.acceptance_fraction.mean():.3f} | dLogP(max-med)={lp1.max()-np.median(lp1):.2f}")

    # Phase 2: 최고 우도 워커 상위 50% 기반으로 재중심화 후 10000 step
    good_idx = np.argsort(lp1)[n_walkers // 2:]
    p2_init = state1.coords[rng.choice(good_idx, size=n_walkers, replace=True)]
    p2_init += rng.normal(0.0, 0.05, size=p2_init.shape) * scale[None, :]

    sampler2 = emcee.EnsembleSampler(n_walkers, ndim, model.log_prob_batch, vectorize=True, moves=moves)
    print("\n=== [Phase 2] 10000 steps (장기 수렴 안정화) ===")
    sampler2.run_mcmc(p2_init, 10000, progress=True)

    chain = sampler2.get_chain(discard=2500)  # (7500, 128, 27)
    rhat = split_rhat(chain)
    acc2 = float(sampler2.acceptance_fraction.mean())
    rhat_med, rhat_max = float(np.median(rhat)), float(np.max(rhat))
    worst_idx = int(np.argmax(rhat))

    flat_samples = chain.reshape(-1, ndim)
    lp_flat = sampler2.get_log_prob(discard=2500).reshape(-1)
    best_chi2 = float(-2.0 * np.max(lp_flat))
    red_chi2 = best_chi2 / max(1, n_pix_tot - ndim)
    bic = best_chi2 + ndim * np.log(n_pix_tot)

    # 6) 저장 및 요약 출력
    out_dir = "output_results/Hydro_TKEATS_Sens_dynk_tellmask_rerun_GPU/Hydro_nfree_p3fix_TKEATS_dynk_tellmask_rerun"
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "joint_samples.npy"), flat_samples)

    th0_s, v0_s, n_s = flat_samples[:, 0], flat_samples[:, 1], flat_samples[:, 2]
    dl_stat_s = (v0_s * C_CGS * T0_SEC) / (th0_s * 1e-11) / MPC_TO_CM
    rng2 = np.random.default_rng(2026)
    dl_tot_s = dl_stat_s * (1.0 + SIG_SYS_DL * rng2.standard_normal(len(dl_stat_s)))
    zc = np.clip(Z_COSMIC + SIG_Z * rng2.standard_normal(len(dl_stat_s)), 1e-4, None)
    h0_s = (C_KM_S * zc / dl_tot_s) * (1.0 + 0.5 * (1.0 - Q0) * zc)

    dl_m, dl_p, dl_mi = pct(dl_tot_s)
    h0_m, h0_p, h0_mi = pct(h0_s)
    v0_m, v0_p, v0_mi = pct(v0_s)
    n_m, n_p, n_mi = pct(n_s)
    elapsed_m = (time.time() - t_start) / 60.0

    summary = {
        "elapsed_min": round(elapsed_m, 2),
        "total_pixels": n_pix_tot,
        "acc_phase2": acc2,
        "rhat_med": rhat_med,
        "rhat_max": rhat_max,
        "rhat_worst_idx": worst_idx,
        "chi2_min": best_chi2,
        "reduced_chi2": red_chi2,
        "BIC": bic,
        "n_median": n_m,
        "v0_median": v0_m,
        "D_L_tot_Mpc": [dl_m, dl_p, dl_mi],
        "H0_km_s_Mpc": [h0_m, h0_p, h0_mi],
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n======================================================================")
    print(f"[dynk_tellmask_rerun] ({elapsed_m:.1f}m) Acc={acc2:.3f} | Rhat(med/max)={rhat_med:.3f}/{rhat_max:.3f} (idx={worst_idx})")
    print(f"  pixels={n_pix_tot} | RedChi2={red_chi2:.3f} | BIC={bic:.1f}")
    print(f"  v0     = {v0_m:.4f} +{v0_p:.4f} / -{v0_mi:.4f} c")
    print(f"  n      = {n_m:.3f} +{n_p:.3f} / -{n_mi:.3f}")
    print(f"  DL,tot = {dl_m:.2f} +{dl_p:.2f} / -{dl_mi:.2f} Mpc")
    print(f"  H0     = {h0_m:.2f} +{h0_p:.2f} / -{h0_mi:.2f} km/s/Mpc")
    print(f"--> 저장 완료: {out_dir}")


if __name__ == "__main__":
    main()
