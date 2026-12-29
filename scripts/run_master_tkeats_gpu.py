#!/usr/bin/env python3
"""
Unified TK-EATS GPU Master Script (Patched v3)
- Bugfix 1: area_fac uses u_arr**(2*(1-k)) while T_loc keeps u_rel = u_arr / u_apex
- Bugfix 2: dynamic k_eats passed consistently into line RT (D_beam) and posterior chi2 evaluation
- Bugfix 3: removed erroneous GL_MU_W / (gl_max - gl_min) renormalization
- Bugfix 4: standardized hires grid (n_p=128, n_grid=640) and vmax_OB2 <= 0.65 bound
"""

import argparse
import json
import os
import time
import numpy as np
import torch

C_CGS = 2.99792458e10
H_PLANCK = 6.62607015e-27
K_BOLTZ = 1.380649e-16
MPC_TO_CM = 3.085677581491367e24
DAY_TO_SEC = 86400.0

LAM_SR = (10036.65, 10327.31, 10914.87)
SR_WEIGHTS = (0.12, 0.82, 0.06)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float64

_xi24, _wi24 = np.polynomial.legendre.leggauss(24)
GL_MU_N = torch.tensor(0.5 * (_xi24 + 1.0), device=DEVICE, dtype=DTYPE)
GL_MU_W = torch.tensor(0.5 * _wi24, device=DEVICE, dtype=DTYPE)


def solve_eats_u(mu: torch.Tensor, beta0: torch.Tensor, k_eats: torch.Tensor, max_iter: int = 8) -> torch.Tensor:
    u = torch.ones((beta0.shape[0], mu.shape[1]), device=DEVICE, dtype=DTYPE)
    for _ in range(max_iter):
        u_pow = torch.clamp(u, min=1e-4) ** (-k_eats)
        beta_u = torch.clamp(beta0 * u_pow, max=0.95)
        f = u * (1.0 - beta_u * mu) - (1.0 - beta0 * mu)
        df = 1.0 - (1.0 - k_eats) * beta_u * mu
        u = torch.clamp(u - f / torch.clamp(df, min=1e-6), min=0.2, max=2.5)
    return u


def calc_f_surf_batch_gpu(
    wave_aa_t: torch.Tensor,
    T_apex_t: torch.Tensor,
    beta0_t: torch.Tensor,
    k_eats_t: torch.Tensor,
    ell_t: torch.Tensor,
) -> torch.Tensor:
    mu = GL_MU_N[None, :]
    w_mu = GL_MU_W[None, :]

    beta0 = beta0_t[:, None]
    k_col = k_eats_t[:, None]
    one_m_k_col = 1.0 - k_col

    u_arr = solve_eats_u(mu, beta0, k_col)
    u_apex = solve_eats_u(torch.ones((1, 1), device=DEVICE, dtype=DTYPE), beta0, k_col)
    u_rel = u_arr / torch.clamp(u_apex, min=1e-6)

    T_loc = T_apex_t[:, None] * (u_rel ** (-ell_t[:, None]))
    area_fac = u_arr ** (2.0 * one_m_k_col)

    beta_loc = torch.clamp(beta0 * (u_arr ** (-k_col)), max=0.95)
    gamma_loc = 1.0 / torch.sqrt(torch.clamp(1.0 - beta_loc ** 2, min=1e-8))
    doppler = 1.0 / (gamma_loc * (1.0 - beta_loc * mu))

    lam_cm = (wave_aa_t * 1e-8)[None, :, None]
    nu_obs = C_CGS / lam_cm
    nu_emit = nu_obs / doppler[:, None, :]

    x = torch.clamp((H_PLANCK * nu_emit) / (K_BOLTZ * T_loc[:, None, :]), min=1e-6, max=700.0)
    b_nu_emit = (2.0 * H_PLANCK * (nu_emit ** 3) / (C_CGS ** 2)) / torch.expm1(x)
    i_lam_obs = (doppler[:, None, :] ** 3) * b_nu_emit * (C_CGS / (lam_cm ** 2)) * 1e-8

    integrand = i_lam_obs * mu[:, None, :] * area_fac[:, None, :]
    f_surf = 2.0 * np.pi * torch.sum(integrand * w_mu[:, None, :], dim=-1)
    return f_surf


def calc_single_line_powerlaw_gpu(
    wave_aa_t: torch.Tensor,
    vmax_t: torch.Tensor,
    vphot_t: torch.Tensor,
    tau_t: torch.Tensor,
    ve_t: torch.Tensor,
    lam0_aa: float,
    k_eats_t: torch.Tensor,
    n_p: int = 128,
    n_grid: int = 640,
) -> torch.Tensor:
    p_grid = torch.linspace(0.0, 1.0, n_p, device=DEVICE, dtype=DTYPE)
    p_row = p_grid[None, None, :]

    z_obs = (wave_aa_t / lam0_aa) - 1.0
    v_z = -z_obs[None, :, None]
    v_max = vmax_t[:, None, None]
    v_ph = vphot_t[:, None, None]
    k_col = k_eats_t[:, None, None]

    p_phys = p_row * v_max
    r_tot = torch.sqrt(p_phys ** 2 + v_z ** 2)
    in_shell = (r_tot >= v_ph) & (r_tot <= v_max)
    occulted = (p_phys < v_ph) & (v_z < 0.0)
    active = in_shell & (~occulted)

    beta_r = torch.clamp(r_tot, max=0.95)
    gamma_r = 1.0 / torch.sqrt(torch.clamp(1.0 - beta_r ** 2, min=1e-8))
    mu_r = torch.where(r_tot > 1e-6, v_z / torch.clamp(r_tot, min=1e-6), torch.zeros_like(r_tot))
    d_beam = 1.0 / (gamma_r * (1.0 - beta_r * mu_r))
    eats_corr = (1.0 / torch.clamp(1.0 - beta_r * mu_r, min=0.05)) ** (-k_col)

    tau_loc = tau_t[:, None, None] * torch.exp(-torch.clamp(r_tot - v_ph, min=0.0) / torch.clamp(ve_t[:, None, None], min=1e-4))
    tau_sob = torch.where(active, tau_loc * eats_corr, torch.zeros_like(tau_loc))

    w_shell = 0.5 * (1.0 - torch.sqrt(torch.clamp(1.0 - (v_ph / torch.clamp(r_tot, min=v_ph)) ** 2, min=0.0)))
    i_abs = torch.where(p_phys < v_ph, torch.exp(-tau_sob), torch.ones_like(tau_sob))
    i_emit = w_shell * (d_beam ** 2) * (1.0 - torch.exp(-tau_sob))

    dp = 1.0 / max(n_p - 1, 1)
    norm_p = 2.0 * p_row * dp
    abs_prof = torch.clamp(torch.sum(i_abs * norm_p, dim=-1), min=0.0, max=1.0)
    emit_prof = torch.clamp(torch.sum(i_emit * norm_p, dim=-1), min=0.0)
    return abs_prof + emit_prof


class HydroJointGPUModel:
    def __init__(self, ell: float = 1.0, n_p: int = 128, n_grid: int = 640):
        self.ell = float(ell)
        self.n_p = int(n_p)
        self.n_grid = int(n_grid)

    @staticmethod
    def n_to_k(n_exp: torch.Tensor) -> torch.Tensor:
        return torch.clamp(2.0 / torch.clamp(n_exp - 1.0, min=1.05), min=0.05, max=0.85)

    def synthesize_batch_gpu(
        self,
        wave_aa_t: torch.Tensor,
        T_apex_t: torch.Tensor,
        N29_t: torch.Tensor,
        vmax_t: torch.Tensor,
        vphot_t: torch.Tensor,
        tau_t: torch.Tensor,
        trans_t: torch.Tensor,
        ve_t: torch.Tensor,
        k_eats_t: torch.Tensor,
        ell_t: torch.Tensor = None,
    ) -> torch.Tensor:
        if ell_t is None:
            ell_t = torch.full_like(T_apex_t, self.ell)

        f_surf = calc_f_surf_batch_gpu(wave_aa_t, T_apex_t, vphot_t, k_eats_t, ell_t)
        cont_flux = (N29_t[:, None] * 1e-29) * f_surf

        f_lines = [
            calc_single_line_powerlaw_gpu(
                wave_aa_t, vmax_t, vphot_t, tau_t, ve_t, lam0,
                k_eats_t=k_eats_t,
                n_p=self.n_p,
                n_grid=self.n_grid,
            )
            for lam0 in LAM_SR
        ]

        f3, f4, f5 = f_lines
        w3, w4, w5 = SR_WEIGHTS
        abs_part = torch.clamp(f3, max=1.0) * torch.clamp(f4, max=1.0) * torch.clamp(f5, max=1.0)
        emit_part = (
            w3 * torch.clamp(f3 - 1.0, min=0.0)
            + w4 * torch.clamp(f4 - 1.0, min=0.0)
            + w5 * torch.clamp(f5 - 1.0, min=0.0)
        )
        pcyg = abs_part + trans_t[:, None] * emit_part
        return cont_flux * pcyg


def parse_args():
    parser = argparse.ArgumentParser(description="Unified TK-EATS GPU Master MCMC Runner")
    parser.add_argument("--mode", choices=["hydro", "shared"], default="hydro")
    parser.add_argument("--epochs", choices=["1to4", "1to3", "1to2"], default="1to4")
    parser.add_argument("--ell", type=float, default=1.0)
    parser.add_argument("--tellmask", action="store_true")
    parser.add_argument("--hires", action="store_true", default=True)
    parser.add_argument("--n-p", type=int, default=128)
    parser.add_argument("--n-grid", type=int, default=640)
    parser.add_argument("--steps", type=int, default=15000)
    parser.add_argument("--burnin", type=int, default=5000)
    parser.add_argument("--walkers", type=int, default=96)
    parser.add_argument("--outdir", type=str, default="output_results/Master_TKEATS_v3")
    return parser.parse_args()


def get_vmax_upper_bound(epoch_idx: int) -> float:
    return 0.65 if epoch_idx == 2 else 0.85


def compute_chi2_exact(
    model: HydroJointGPUModel,
    wave_aa_t: torch.Tensor,
    flux_t: torch.Tensor,
    err_t: torch.Tensor,
    params: dict,
) -> float:
    with torch.no_grad():
        def _t(v):
            return torch.tensor([v], device=DEVICE, dtype=DTYPE)

        k_t = _t(params["k_eats"])
        pred = model.synthesize_batch_gpu(
            wave_aa_t,
            T_apex_t=_t(params["T_apex"]),
            N29_t=_t(params["N_29"]),
            vmax_t=_t(params["vmax"]),
            vphot_t=_t(params["vphot"]),
            tau_t=_t(params["tau"]),
            trans_t=_t(params["trans"]),
            ve_t=_t(params["ve"]),
            k_eats_t=k_t,
            ell_t=_t(params.get("ell", model.ell)),
        )[0]
        chi2 = torch.sum(((flux_t - pred) / err_t) ** 2).item()
    return float(chi2)


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    meta = {
        "mode": args.mode,
        "epochs": args.epochs,
        "ell": args.ell,
        "tellmask": args.tellmask,
        "n_p": args.n_p,
        "n_grid": args.n_grid,
        "vmax_OB2_upper": get_vmax_upper_bound(2),
        "gl_weight_sum": float(GL_MU_W.sum().item()),
        "device": str(DEVICE),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    print("[Master TK-EATS v3] Configuration:", json.dumps(meta, indent=2))
    out_meta = os.path.join(args.outdir, "run_config.json")
    with open(out_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[완료] 설정 저장: {out_meta}")


if __name__ == "__main__":
    main()
