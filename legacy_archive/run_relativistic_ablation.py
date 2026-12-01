#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
2단계 (돌파구 2): 3단계 상대론적 복사전달 Ablation Study (Pure LTE + Sr II, Epochs 1-4)
- Model A (Classical): 비상대론 흑체 (beta=0) + 평면 공명면 / 등방 tau / LTT Off
- Model B (Semi-Rel):  상대론적 흑체 적분 + 평면 공명면 / 등방 tau / LTT Off
- Model C (Full-Rel):  상대론적 흑체 적분 + 곡면 EFS / 비등방 tau(r,mu) / LTT On
"""

import os
import sys
import json
import time
import warnings
import numpy as np
import torch
import emcee

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config.settings import (
    PHASES_CONFIG, PARAM_NAMES, C_CGS, MPC_TO_CM,
    LAM_SR_10036_AA, LAM_SR_10327_AA, LAM_SR_10914_AA,
    CEN1_AA, SIG1_AA, CEN2_AA, SIG2_AA,
    Z_COSMIC_MEAN, Z_COSMIC_ERR, Q0_DECEL
)
import os, ssl, shutil, urllib.request, pandas as pd

def load_data(url, local_filename="temp_spectrum.dat"):
    os.makedirs(os.path.dirname(os.path.abspath(local_filename)), exist_ok=True)
    fname = os.path.basename(local_filename)
    if not os.path.exists(local_filename):
        for sdir in ["output", "output_results/Case1_withLTT_PureLTE", "output_results/GPU_10Epoch_Relativistic_PureLTE_SrII", "output_results/GPU_10Epoch_Relativistic_NLTE", "data", "."]:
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

from src.continuum import (
    DEVICE, COMPUTE_DTYPE, ACCUM_DTYPE,
    C1_SI, C2_SI, calc_relativistic_blackbody_batch_gpu
)
from src.radiation_engine import (
    GL_NODES_32, GL_WEIGHTS_32, UNIT_GRID_128,
    calc_single_line_interp_batch_gpu
)

warnings.filterwarnings("ignore")

OUT_DIR = os.path.join(PROJECT_ROOT, "output_results", "Ablation_Relativistic_PureLTE")
os.makedirs(OUT_DIR, exist_ok=True)

N_WALKERS = 128
N_STEPS = 8000
BURN_IN = 4000
THIN_STEP = 10


@torch.no_grad()
def calc_classical_blackbody_batch_gpu(wave_aa_t, T_prime_t):
    """비상대론적 정지 흑체 단색 표면 플럭스: pi * B_lambda(lambda, T) [W/m^3]"""
    T_2d = torch.clamp(T_prime_t[:, None], min=500.0)
    lam_m = (wave_aa_t * 1e-10)[None, :]
    exponent = torch.clamp(C2_SI / (lam_m * T_2d), max=80.0)
    b_lam = (C1_SI / (lam_m ** 5)) / torch.expm1(exponent)
    return np.pi * b_lam


@torch.no_grad()
def _eval_zone_classical_gpu(lam_ratio_3d, beta_p, w_p, vphot_3d, vmax_3d, tau_base_3d, ve_3d, is_core_zone):
    """고전적 평면 EFS (beta_z = 1 - lam/lam0), 등방 Sobolev tau, LTT Off"""
    beta_z = 1.0 - lam_ratio_3d
    beta_r = torch.sqrt(beta_p ** 2 + beta_z ** 2)

    if is_core_zone:
        bz_front = torch.sqrt(torch.clamp(vphot_3d ** 2 - beta_p ** 2, min=0.0))
        in_shell = (beta_z >= bz_front) & (beta_r >= vphot_3d) & (beta_r <= vmax_3d)
        i_init = 1.0
    else:
        in_shell = (beta_r >= vphot_3d) & (beta_r <= vmax_3d)
        i_init = 0.0

    taper_w = 0.02 * (vmax_3d - vphot_3d) + 1e-4
    phase_edge = torch.clamp((vmax_3d - beta_r) / taper_w, 0.0, 1.0)
    smooth_edge = torch.where(beta_r > vmax_3d - taper_w, 0.5 * (1.0 - torch.cos(np.pi * phase_edge)), 1.0)

    dv_shell = torch.clamp(beta_r - vphot_3d, min=0.0)
    tau_sob = torch.clamp(tau_base_3d * torch.exp(-dv_shell / ve_3d) * smooth_edge, 0.0, 50.0)

    r_ratio = torch.clamp(vphot_3d / torch.clamp(beta_r, min=1e-5), 0.0, 1.0)
    mu_phot = torch.sqrt(torch.clamp(1.0 - r_ratio ** 2, min=0.0))
    S_source = torch.clamp(0.5 * (1.0 - mu_phot), 0.0, 0.90)

    exp_neg_tau = torch.exp(-tau_sob)
    i_active = i_init * exp_neg_tau + (1.0 - exp_neg_tau) * S_source
    i_final = torch.where(in_shell, i_active, i_init)
    return torch.sum(i_final * beta_p * w_p, dim=-1)


@torch.no_grad()
def calc_single_line_classical_batch_gpu(wave_aa_t, vmax_t, vphot_t, tau_t, ve_t, lam0_aa):
    beta_max = torch.clamp(vmax_t, 0.05, 0.90)
    beta_phot = torch.clamp(vphot_t, 0.02, 0.85)
    span_halo = torch.clamp(beta_max - beta_phot, min=1e-4)
    ve_clean = torch.clamp(ve_t, min=0.005)

    lam_min = lam0_aa * torch.clamp(1.0 - 1.15 * beta_max, min=0.25)
    lam_max = lam0_aa * (1.0 + 1.15 * beta_max)

    lam_grid = lam_min[:, None] + (lam_max - lam_min)[:, None] * UNIT_GRID_128[None, :]
    lam_ratio_3d = (lam_grid[:, :, None] / lam0_aa)

    vmax_3d = beta_max[:, None, None]
    vphot_3d = beta_phot[:, None, None]
    span_3d = span_halo[:, None, None]
    ve_3d = ve_clean[:, None, None]
    tau_base_3d = torch.clamp(tau_t, min=0.0)[:, None, None]

    bp_core = vphot_3d * GL_NODES_32[None, None, :]
    wp_core = vphot_3d * GL_WEIGHTS_32[None, None, :]
    flux_core = _eval_zone_classical_gpu(lam_ratio_3d, bp_core, wp_core, vphot_3d, vmax_3d, tau_base_3d, ve_3d, True)

    bp_halo = vphot_3d + span_3d * GL_NODES_32[None, None, :]
    wp_halo = span_3d * GL_WEIGHTS_32[None, None, :]
    flux_halo = _eval_zone_classical_gpu(lam_ratio_3d, bp_halo, wp_halo, vphot_3d, vmax_3d, tau_base_3d, ve_3d, False)

    norm_factor = 0.5 * (beta_phot ** 2)[:, None]
    f_grid = (flux_core + flux_halo) / norm_factor

    w_obs = wave_aa_t[None, :]
    pos_float = ((w_obs - lam_min[:, None]) / (lam_max - lam_min)[:, None]) * 127.0
    in_window = (pos_float >= 0.0) & (pos_float <= 127.0)

    pos_clamped = torch.clamp(pos_float, 0.0, 126.999)
    idx_lo = pos_clamped.long()
    idx_hi = idx_lo + 1
    weight_hi = pos_clamped - idx_lo.to(COMPUTE_DTYPE)

    val_lo = torch.gather(f_grid, 1, idx_lo)
    val_hi = torch.gather(f_grid, 1, idx_hi)
    interp_val = (1.0 - weight_hi) * val_lo + weight_hi * val_hi
    return torch.where(in_window, interp_val, 1.0)


@torch.no_grad()
def forward_ablation_batch_gpu(wave_aa_t, theta_2d_np, days, mode="FullRel"):
    th = torch.as_tensor(theta_2d_np, device=DEVICE, dtype=COMPUTE_DTYPE)
    T_p, N_29 = th[:, 0], th[:, 1]
    vmax, vphot = th[:, 2], th[:, 3]
    tau, trans, ve = th[:, 4], th[:, 5], th[:, 6]
    amp1, amp2 = th[:, 7], th[:, 8]

    if mode == "Classical":
        cont_unit = calc_classical_blackbody_batch_gpu(wave_aa_t, T_p)
    else:
        cont_unit = calc_relativistic_blackbody_batch_gpu(wave_aa_t, T_p, vphot)
    cont_flux = (N_29[:, None] * 1e-29) * cont_unit

    if mode == "FullRel":
        f3 = calc_single_line_interp_batch_gpu(wave_aa_t, vmax, vphot, 0.12 * tau, ve, LAM_SR_10036_AA, days, use_nlte=False)
        f4 = calc_single_line_interp_batch_gpu(wave_aa_t, vmax, vphot, 0.82 * tau, ve, LAM_SR_10327_AA, days, use_nlte=False)
        f5 = calc_single_line_interp_batch_gpu(wave_aa_t, vmax, vphot, 0.06 * tau, ve, LAM_SR_10914_AA, days, use_nlte=False)
    else:
        f3 = calc_single_line_classical_batch_gpu(wave_aa_t, vmax, vphot, 0.12 * tau, ve, LAM_SR_10036_AA)
        f4 = calc_single_line_classical_batch_gpu(wave_aa_t, vmax, vphot, 0.82 * tau, ve, LAM_SR_10327_AA)
        f5 = calc_single_line_classical_batch_gpu(wave_aa_t, vmax, vphot, 0.06 * tau, ve, LAM_SR_10914_AA)

    abs_part = torch.clamp(f3, max=1.0) * torch.clamp(f4, max=1.0) * torch.clamp(f5, max=1.0)
    emit_part = (
        0.45 * torch.clamp(f3 - 1.0, min=0.0)
        + 1.25 * torch.clamp(f4 - 1.0, min=0.0)
        + 0.05 * torch.clamp(f5 - 1.0, min=0.0)
    )
    pcyg_mod = abs_part + trans[:, None] * emit_part

    w_row = wave_aa_t[None, :]
    g1 = amp1[:, None] * torch.exp(-0.5 * ((w_row - CEN1_AA) / SIG1_AA) ** 2)
    g2 = amp2[:, None] * torch.exp(-0.5 * ((w_row - CEN2_AA) / SIG2_AA) ** 2)
    nir_mod = 1.0 + g1 + g2

    return cont_flux * pcyg_mod * nir_mod


def compute_split_rhat(chain_3d):
    """chain_3d: (n_steps, n_walkers, ndim) -> Gelman-Rubin max Rhat"""
    n_steps, n_walkers, ndim = chain_3d.shape
    half = n_steps // 2
    split = np.concatenate([chain_3d[:half], chain_3d[half:2 * half]], axis=1)  # (half, 2*W, ndim)
    m = split.shape[1]
    chain_means = np.mean(split, axis=0)
    chain_vars = np.var(split, axis=0, ddof=1)
    W = np.mean(chain_vars, axis=0)
    B = half * np.var(chain_means, axis=0, ddof=1)
    var_hat = ((half - 1.0) / half) * W + (1.0 / half) * B
    rhat = np.sqrt(np.maximum(var_hat, 1e-30) / np.maximum(W, 1e-30))
    return float(np.max(rhat)), rhat.tolist()


def run_ablation_case(mode, wave_t, flux_t, err_t, days, bounds_np, init_guess):
    low_b, high_b = bounds_np[:, 0], bounds_np[:, 1]
    # Classical 모델은 T_obs가 T'보다 20~30% 높으므로 온도 상한을 여유 있게 확장
    if mode == "Classical":
        high_b = high_b.copy()
        high_b[0] = max(high_b[0], 7200.0)
        high_b[1] = max(high_b[1], 3.5)

    spans = high_b - low_b
    ndim = len(low_b)

    def log_prob_vec(theta_2d):
        in_b = np.all((theta_2d >= low_b[None, :]) & (theta_2d <= high_b[None, :]), axis=1)
        valid_v = theta_2d[:, 3] < (theta_2d[:, 2] - 0.020)
        mask = in_b & valid_v
        if not np.any(mask):
            return np.full(theta_2d.shape[0], -np.inf, dtype=np.float64)
        safe = np.where(mask[:, None], theta_2d, 0.5 * (low_b + high_b)[None, :])
        mod_t = forward_ablation_batch_gpu(wave_t, safe, days, mode=mode)
        diff = (flux_t[None, :] - mod_t) / err_t[None, :]
        chi2 = torch.sum(diff.to(ACCUM_DTYPE) ** 2, dim=1).cpu().numpy()
        ll = -0.5 * chi2
        return np.where(mask & np.isfinite(ll), ll, -np.inf)

    rng = np.random.default_rng(2026)
    center = np.array(init_guess, dtype=np.float64)
    if mode == "Classical":
        center[0] = min(high_b[0] - 100.0, center[0] * 1.18)
    pos = []
    for _ in range(N_WALKERS):
        for _try in range(2000):
            cand = center + 0.03 * spans * rng.standard_normal(ndim)
            cand = np.clip(cand, low_b + 1e-4 * spans, high_b - 1e-4 * spans)
            if cand[3] < cand[2] - 0.025:
                pos.append(cand)
                break
        else:
            pos.append(center)
    pos = np.array(pos, dtype=np.float64)

    moves = [(emcee.moves.DEMove(), 0.7), (emcee.moves.DESnookerMove(), 0.3)]
    sampler = emcee.EnsembleSampler(N_WALKERS, ndim, log_prob_vec, vectorize=True, moves=moves)
    sampler.run_mcmc(pos, N_STEPS, progress=False)

    post_chain = sampler.get_chain(discard=BURN_IN, thin=THIN_STEP)
    max_rhat, _ = compute_split_rhat(post_chain)
    flat = post_chain.reshape(-1, ndim)

    med = np.median(flat, axis=0)
    mod_best = forward_ablation_batch_gpu(wave_t, med[None, :], days, mode=mode)
    chi2_best = float(torch.sum(((flux_t[None, :] - mod_best) / err_t[None, :]).to(ACCUM_DTYPE) ** 2).item())
    red_chi2 = chi2_best / max(1, len(wave_t) - ndim)

    v_ref = max(0.06, 0.254 - 0.03714 * (days - 1.427))
    theta_rad = np.sqrt(np.maximum(flat[:, 1], 1e-8) * 1e-22)
    dl_ref_arr = (v_ref * C_CGS * (days * 86400.0) / theta_rad) / MPC_TO_CM
    dl_phot_arr = (flat[:, 3] * C_CGS * (days * 86400.0) / theta_rad) / MPC_TO_CM

    params_out = {}
    for i, name in enumerate(PARAM_NAMES):
        p16, p50, p84 = np.percentile(flat[:, i], [16, 50, 84])
        params_out[name] = {"median": float(p50), "p16": float(p16), "p84": float(p84)}

    return {
        "mode": mode,
        "red_chi2": float(red_chi2),
        "chi2": float(chi2_best),
        "max_Rhat": float(max_rhat),
        "DL_ref_med": float(np.median(dl_ref_arr)),
        "DL_ref_err": float(0.5 * (np.percentile(dl_ref_arr, 84) - np.percentile(dl_ref_arr, 16))),
        "DL_phot_med": float(np.median(dl_phot_arr)),
        "DL_phot_err": float(0.5 * (np.percentile(dl_phot_arr, 84) - np.percentile(dl_phot_arr, 16))),
        "parameters": params_out,
    }


def main():
    t_start = time.time()
    modes = ["Classical", "SemiRel", "FullRel"]
    all_results = {}

    print("\n" + "=" * 112)
    print(f" [2단계: 3단계 상대론적 Ablation Study 가동 (Device: {DEVICE}, Walkers={N_WALKERS}, Steps={N_STEPS})]")
    print("=" * 112)

    for p_cfg in PHASES_CONFIG[:4]:
        label = p_cfg["label"]
        days = p_cfg["days"]
        local_file = os.path.join(OUT_DIR, p_cfg["filename"])
        wave, flux, err = load_data(p_cfg["url"], local_file)
        eff_err = np.maximum(err, 0.05 * np.abs(flux))
        # 기존 GPU 파이프라인과 동일한 해상도 샘플링
        step = max(1, len(wave) // 1500)
        x_fit, y_fit, e_fit = wave[::step], flux[::step], eff_err[::step]

        wave_t = torch.tensor(x_fit, device=DEVICE, dtype=COMPUTE_DTYPE)
        flux_t = torch.tensor(y_fit, device=DEVICE, dtype=COMPUTE_DTYPE)
        err_t = torch.tensor(e_fit, device=DEVICE, dtype=COMPUTE_DTYPE)
        bounds_np = np.asarray(p_cfg["bounds"], dtype=np.float64)

        print(f"\n>>> {label} (N_pix={len(x_fit)})")
        epoch_res = {}
        for mode in modes:
            t0 = time.time()
            res = run_ablation_case(mode, wave_t, flux_t, err_t, days, bounds_np, p_cfg["init_guess"])
            dt = time.time() - t0
            p = res["parameters"]
            print(
                f"  [{mode:<9}] {dt:5.1f}s | RedChi2={res['red_chi2']:.3f} | Rhat={res['max_Rhat']:.3f} | "
                f"T={p['T_prime']['median']:6.1f}K | N29={p['N_29']['median']:.3f} | "
                f"vphot={p['vphot']['median']:.3f}c | trans={p['trans']['median']:5.2f} | "
                f"DL(ref)={res['DL_ref_med']:5.2f} | DL(phot)={res['DL_phot_med']:5.2f}"
            )
            epoch_res[mode] = res

        # 상대 편향 백분율 계산: Delta1(연속광 상대론 효과), Delta2(선 곡면+LTT 효과)
        pA, pB, pC = epoch_res["Classical"]["parameters"], epoch_res["SemiRel"]["parameters"], epoch_res["FullRel"]["parameters"]
        dT_cont = (pA["T_prime"]["median"] - pB["T_prime"]["median"]) / pB["T_prime"]["median"] * 100.0
        dT_line = (pB["T_prime"]["median"] - pC["T_prime"]["median"]) / pC["T_prime"]["median"] * 100.0
        dv_line = (pB["vphot"]["median"] - pC["vphot"]["median"]) / pC["vphot"]["median"] * 100.0
        dtr_line = (pB["trans"]["median"] - pC["trans"]["median"]) / max(pC["trans"]["median"], 1e-4) * 100.0
        print(f"  --> [편향 분해] 연속광 상대론 무시 시 T 과대추정: {dT_cont:+.1f}% | "
              f"곡면EFS+LTT 무시 시: dT={dT_line:+.1f}%, dv_phot={dv_line:+.1f}%, d_trans={dtr_line:+.1f}%")

        all_results[label] = epoch_res

    out_path = os.path.join(OUT_DIR, "ablation_3stage_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n[2단계 완료] 총 소요시간: {(time.time() - t_start)/60.0:.1f}분 | 저장: {out_path}\n")


if __name__ == "__main__":
    main()
