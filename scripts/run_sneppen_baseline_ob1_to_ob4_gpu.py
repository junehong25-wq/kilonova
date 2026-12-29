#!/usr/bin/env python3
"""
Sneppen et al. (2023a, b) 기준 모델 OB1~OB4 단독 피팅 (GPU float32 고속 버전)
- 연속광: 단일 유효온도 흑체 B_lambda(T_eff) (TK-EATS, 도플러 부스팅 적분 없음)
- 선 복사전달: 비상대론 평면 공명면(Elementary Supernova P Cygni, Noebauer 2017)
- 광학두께: 지수형 tau(v) = tau0 * exp(-(v - v_phot) / v_e)
- 파라미터 (8D): [D_L, T_eff, v_phot, v_max, tau0, v_e, A1, A2]
"""
import json
import os
import sys
import time
import emcee
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
import run_hydro_nfree_tkeats_v3_patched_gpu as base

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = os.path.join(os.getcwd(), "output_results", "Sneppen_Baseline_OB1_to_OB4_GPU")
os.makedirs(OUT_DIR, exist_ok=True)

# 물리 상수 (CGS)
C_CGS = 2.99792458e10
H_CGS = 6.62607015e-27
K_CGS = 1.380649e-16
MPC_TO_CM = 3.085677581491367e24
DAY_TO_SEC = 86400.0

# Sr II 삼중항 (Å) 및 gf 가중치
SR_LAMS = torch.tensor([10036.65, 10327.311, 10914.887], device=DEVICE, dtype=torch.float32)
SR_W = torch.tensor([1.0, 8.1, 4.7], device=DEVICE, dtype=torch.float32)
SR_W = SR_W / SR_W.sum()

# NIR 가우시안 블렌드 (Å)
CEN1, SIG1 = 15500.0, 580.0
CEN2, SIG2 = 20200.0, 800.0

# NGC 4993 우주론 파라미터
Z_COSMIC = 0.00986
Z_COSMIC_ERR = 0.00049
Q0_DECEL = -0.53


def planck_flam_gpu(wave_aa, T_eff):
    """단일 유효온도 흑체 B_lambda [erg s^-1 cm^-2 A^-1 sr^-1], shape (B, W)"""
    lam_cm = wave_aa * 1e-8
    c1 = 2.0 * H_CGS * (C_CGS ** 2)
    c2 = (H_CGS * C_CGS) / K_CGS
    x = c2 / (lam_cm[None, :] * T_eff[:, None])
    x = torch.clamp(x, 1e-4, 80.0)
    return (c1 / (lam_cm[None, :] ** 5) / torch.expm1(x)) * 1e-8


def pcygni_classical_triplet_gpu(wave_aa, v_phot, v_max, tau0, v_e, n_p=32):
    """
    고전 비상대론 평면 공명면 P Cygni (Elementary Supernova)
    z/R_phot = -(lambda - lambda0)/lambda0 / v_phot
    """
    B = v_phot.shape[0]
    W = wave_aa.shape[0]
    prof = torch.ones((B, W), device=DEVICE, dtype=torch.float32)

    # 충돌인자 격자 u = p / v_max in [0, 1]
    u_nodes, u_wts = np.polynomial.legendre.leggauss(n_p)
    u = torch.tensor(0.5 * (u_nodes + 1.0), device=DEVICE, dtype=torch.float32)
    du = torch.tensor(0.5 * u_wts, device=DEVICE, dtype=torch.float32)

    # p_grid: (B, n_p) in velocity units
    p = v_max[:, None] * u[None, :]
    dp_w = (v_max[:, None] * u[None, :] * du[None, :])  # p dp weight

    for lam0, wk in zip(SR_LAMS, SR_W):
        # z = -(lam/lam0 - 1) in velocity units (c=1): (B, W) -> (1, W)
        z = (1.0 - wave_aa / lam0)  # (W,)
        z2 = z[None, :, None] ** 2  # (1, W, 1)
        p2 = (p[:, None, :] ** 2)   # (B, 1, n_p)
        r = torch.sqrt(torch.clamp(p2 + z2, min=1e-12))  # (B, W, n_p)

        vp3 = v_phot[:, None, None]
        vm3 = v_max[:, None, None]
        in_env = (r >= vp3) & (r <= vm3)

        # 광구 뒤쪽 차폐 여부
        occluded = (z[None, :, None] < 0.0) & (p[:, None, :] < vp3)
        active = in_env & (~occluded)

        # 지수형 Sobolev 광학두께
        tau = torch.where(
            active,
            (tau0 * wk)[:, None, None] * torch.exp(-(r - vp3) / v_e[:, None, None]),
            torch.zeros_like(r),
        )
        # 기하학적 희석 인자 W(r)
        ratio = torch.clamp(vp3 / torch.clamp(r, min=1e-6), max=1.0)
        W_r = 0.5 * (1.0 - torch.sqrt(torch.clamp(1.0 - ratio * ratio, min=0.0)))

        # 초기 세기 (원반 위는 1, 밖은 0)
        I0 = (p[:, None, :] <= vp3).float()
        exp_mt = torch.exp(-tau)
        I_emit = I0 * exp_mt + W_r * (1.0 - exp_mt)

        # 정규화 적분: 2 / v_phot^2 * int I p dp
        num = torch.sum(I_emit * dp_w[:, None, :], dim=2)
        f_k = 2.0 * v_max[:, None] * num / torch.clamp(v_phot[:, None] ** 2, min=1e-6)
        prof = prof * f_k

    return prof


@torch.no_grad()
def synth_sneppen_batch(wave_aa, theta_np, days):
    th = torch.tensor(theta_np, device=DEVICE, dtype=torch.float32)
    dl_mpc, T_eff, vp, vm, tau0, ve, a1, a2 = [th[:, i] for i in range(8)]

    t_sec = days * DAY_TO_SEC
    r_cm = vp * C_CGS * t_sec
    theta_rad = r_cm / (dl_mpc * MPC_TO_CM)
    # F_lambda = pi * theta_rad^2 * B_lambda
    cont = np.pi * (theta_rad[:, None] ** 2) * planck_flam_gpu(wave_aa, T_eff)

    # Sr II 평면 공명면 P Cygni
    pcyg = pcygni_classical_triplet_gpu(wave_aa, vp, vm, tau0, ve, n_p=32)

    # NIR 가우시안 블렌드
    g1 = torch.exp(-0.5 * ((wave_aa - CEN1) / SIG1) ** 2)[None, :]
    g2 = torch.exp(-0.5 * ((wave_aa - CEN2) / SIG2) ** 2)[None, :]
    f_mod = cont * (pcyg + a1[:, None] * g1 + a2[:, None] * g2)
    return f_mod


def fit_single_epoch(ep_cfg, local_file, n_walkers=64, n_steps=6000, burn_in=2500):
    t0 = time.time()
    w_c, f_c, e_c, _, _ = base.load_clean_spectrum(ep_cfg["url"], local_file)
    eff_e = np.maximum(e_c, 0.05 * np.abs(f_c))
    step = max(1, len(w_c) // 1000)
    w_t = torch.tensor(w_c[::step], device=DEVICE, dtype=torch.float32)
    f_t = torch.tensor(f_c[::step], device=DEVICE, dtype=torch.float32)
    e_t = torch.tensor(eff_e[::step], device=DEVICE, dtype=torch.float32)

    # [D_L, T_eff, v_phot, v_max, tau0, v_e, A1, A2]
    b_ep = ep_cfg["bounds_ep"]
    low = np.array([25.0, b_ep[0][0], 0.08, 0.22, 0.1, 0.02, 0.0, 0.0], dtype=np.float64)
    high = np.array([75.0, b_ep[0][1] + 400.0, 0.36, 0.65, 8.0, 0.25, 0.8, 0.8], dtype=np.float64)
    p_init = np.array([44.0, ep_cfg["p_init_ep"][0] + 100.0, ep_cfg["p_init_ep"][1],
                       ep_cfg["p_init_ep"][2], ep_cfg["p_init_ep"][3], 0.08,
                       ep_cfg["p_init_ep"][5], ep_cfg["p_init_ep"][6]], dtype=np.float64)
    p_init = np.clip(p_init, low + 1e-4, high - 1e-4)

    def log_prob_vec(theta_2d):
        ok = np.all((theta_2d >= low[None, :]) & (theta_2d <= high[None, :]), axis=1)
        ok &= (theta_2d[:, 3] > theta_2d[:, 2] + 0.03)
        if not np.any(ok):
            return np.full(theta_2d.shape[0], -np.inf)
        safe = np.where(ok[:, None], theta_2d, p_init[None, :])
        mod = synth_sneppen_batch(w_t, safe, ep_cfg["days"])
        chi2 = torch.sum(((f_t[None, :] - mod) / e_t[None, :]) ** 2, dim=1).cpu().numpy()
        ll = -0.5 * chi2
        return np.where(ok & np.isfinite(ll), ll, -np.inf)

    rng = np.random.default_rng(2026)
    ndim = 8
    pos = p_init[None, :] + 0.02 * (high - low)[None, :] * rng.standard_normal((n_walkers, ndim))
    pos = np.clip(pos, low + 1e-4, high - 1e-4)

    moves = [(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)]
    sampler = emcee.EnsembleSampler(n_walkers, ndim, log_prob_vec, vectorize=True, moves=moves)
    sampler.run_mcmc(pos, n_steps, progress=True)

    chain = sampler.get_chain(discard=burn_in, thin=5)
    flat = chain.reshape(-1, ndim)
    dl_s = flat[:, 0]
    z_s = rng.normal(Z_COSMIC, Z_COSMIC_ERR, size=len(dl_s))
    h0_s = (C_CGS * 1e-5 * z_s / dl_s) * (1.0 + 0.5 * (1.0 - Q0_DECEL) * z_s)

    names = ["D_L", "T_eff", "v_phot", "v_max", "tau0", "v_e", "A1", "A2"]
    res = {
        "days": float(ep_cfg["days"]),
        "elapsed_sec": float(time.time() - t0),
        "acc_mean": float(np.mean(sampler.acceptance_fraction)),
        "D_L_Mpc": base.stat_1d(dl_s),
        "H0_km_s_Mpc": base.stat_1d(h0_s),
        "params": {n: base.stat_1d(flat[:, i]) for i, n in enumerate(names)},
    }
    np.save(os.path.join(OUT_DIR, f"samples_{ep_cfg['short']}.npy"), flat)
    return res


def main():
    summary = {}
    print(f"[Sneppen Baseline GPU] device={DEVICE}")
    for p in base.PHASES[:4]:
        print(f"\n=== [{p['short']}] (+{p['days']:.2f}d) ===")
        local_f = os.path.join(OUT_DIR, p["file"])
        r = fit_single_epoch(p, local_f)
        summary[p["short"]] = r
        print(
            f"  DL={r['D_L_Mpc']['median']:.2f}+{r['D_L_Mpc']['err_plus']:.2f}/-{r['D_L_Mpc']['err_minus']:.2f} Mpc | "
            f"H0={r['H0_km_s_Mpc']['median']:.2f} | T_eff={r['params']['T_eff']['median']:.0f} K | "
            f"v_phot={r['params']['v_phot']['median']:.3f}c | {r['elapsed_sec']:.1f}s"
        )
        with open(os.path.join(OUT_DIR, "sneppen_baseline_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n[완료] {OUT_DIR}/sneppen_baseline_summary.json")


if __name__ == "__main__":
    main()
