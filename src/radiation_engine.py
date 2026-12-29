#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
src/radiation_engine.py
2구간 분할 가우스-르장드르 구적법(Split-Domain Gauss-Legendre Quadrature) 기반
상대론적 소볼레프 복사전달 커널
- 코어 [0, v_phot] & 헤일로 [v_phot, v_max] 각각 32-노드 구적법 + 256 파장 격자
- 곡면 등진동수면(Curved EFS) 및 LTT 잔향 온도 보정 T_fac = (1 + d_delay)^(-1/2)
- 동행계 기준 비등방 소볼레프 광학두께 (Hutsemekers & Surdej 1990):
  tau_sob = tau_radial * (1 - mu*beta)^2 / (gamma * [1 - mu*beta - beta^2*(1 - mu^2)])
- 팽창 광구에 대한 상대 속도 beta_rel 기반 기하학적 희석 인자 W_rel(r)
"""

import numpy as np
import torch
from src.continuum import DEVICE, COMPUTE_DTYPE, C1_SI, C2_SI, GL_MU_NODES, GL_MU_WEIGHTS

_N32, _W32 = np.polynomial.legendre.leggauss(32)
GL_NODES_32 = torch.tensor(0.5 * (_N32 + 1.0), device=DEVICE, dtype=COMPUTE_DTYPE)
GL_WEIGHTS_32 = torch.tensor(0.5 * _W32, device=DEVICE, dtype=COMPUTE_DTYPE)

UNIT_GRID_256 = torch.linspace(0.0, 1.0, 256, device=DEVICE, dtype=COMPUTE_DTYPE)


def _eval_zone_contribution(
    A_3d, beta_p, w_p, vphot_3d, vmax_3d, tau_base_3d, shape_3d,
    is_core_zone, profile_mode="exp", relativistic_line=True, D_beam_3d=None
):
    if relativistic_line:
        a_coef = 1.0 + A_3d
        c_coef = 1.0 - A_3d * (1.0 - beta_p ** 2)
        disc = 4.0 - 4.0 * a_coef * c_coef
        beta_z = (2.0 - torch.sqrt(torch.clamp(disc, min=0.0))) / (2.0 * a_coef)
        disc_w = 0.5 * (1.0 - torch.cos(np.pi * torch.clamp(disc / 0.02, 0.0, 1.0)))
    else:
        beta_z = 1.0 - torch.sqrt(torch.clamp(A_3d, min=1e-8))
        disc_w = 1.0

    beta_r = torch.sqrt(beta_p ** 2 + beta_z ** 2)
    in_w_width = 0.022 * vphot_3d + 7e-4

    if is_core_zone:
        bz_front = torch.sqrt(torch.clamp(vphot_3d ** 2 - beta_p ** 2, min=0.0))
        d_delay = torch.clamp(beta_z - bz_front, min=0.0)
        w_in = 0.5 * (1.0 - torch.cos(np.pi * torch.clamp((beta_z - bz_front) / in_w_width, 0.0, 1.0)))
        i_init = 1.0
    else:
        d_delay = -beta_z
        w_in = 0.5 * (1.0 - torch.cos(np.pi * torch.clamp((beta_r - vphot_3d) / in_w_width, 0.0, 1.0)))
        i_init = 0.0

    # 내·외곽 경계 C^1 코사인 서브셀 테이퍼 (GL 구적 노드 횡단 톱니 리플 완전 제거)
    taper_w = 0.065 * (vmax_3d - vphot_3d) + 1e-3
    w_out = 0.5 * (1.0 - torch.cos(np.pi * torch.clamp((vmax_3d - beta_r) / taper_w, 0.0, 1.0)))
    shell_weight = disc_w * w_in * w_out

    if profile_mode == "powerlaw":
        v_ratio = torch.clamp(beta_r / torch.clamp(vphot_3d, min=1e-5), min=1.0)
        radial_falloff = v_ratio ** (-shape_3d)
    else:
        dv_shell = torch.clamp(beta_r - vphot_3d, min=0.0)
        radial_falloff = torch.exp(-dv_shell / shape_3d)

    tau_radial = tau_base_3d * radial_falloff * w_out

    mu = beta_z / torch.clamp(beta_r, min=1e-6)
    beta_loc = torch.clamp(beta_r, max=0.95)
    gamma_loc = 1.0 / torch.sqrt(torch.clamp(1.0 - beta_loc ** 2, min=1e-4))

    if relativistic_line:
        # Hutsemekers & Surdej (1990) 동행계 기준 비등방 소볼레프 광학두께 변환
        num_aniso = (1.0 - mu * beta_loc) ** 2
        den_aniso = gamma_loc * (1.0 - mu * beta_loc - (beta_loc ** 2) * (1.0 - mu ** 2))
        tau_sob = torch.where(den_aniso > 1e-5, tau_radial * (num_aniso / den_aniso), 50.0)
    else:
        tau_sob = tau_radial

    tau_sob = torch.clamp(tau_sob, 0.0, 50.0)

    r_ratio = torch.clamp(vphot_3d / torch.clamp(beta_r, min=1e-5), 0.0, 1.0)
    mu_phot = torch.sqrt(torch.clamp(1.0 - r_ratio ** 2, min=0.0))

    if relativistic_line:
        beta_rel = torch.clamp((beta_loc - vphot_3d) / torch.clamp(1.0 - beta_loc * vphot_3d, min=1e-4), 0.0, 0.90)
        mu_prime_phot = (mu_phot - beta_rel) / torch.clamp(1.0 - beta_rel * mu_phot, min=1e-4)
        W_geom = 0.5 * (1.0 - torch.clamp(mu_prime_phot, -1.0, 1.0))
        t_eff_ratio = torch.clamp(1.0 + d_delay, min=0.25, max=1.75)
        T_factor = (1.0 / t_eff_ratio) ** 0.5
        if D_beam_3d is not None:
            doppler_beam = D_beam_3d
        else:
            gamma_ph = 1.0 / torch.sqrt(torch.clamp(1.0 - vphot_3d ** 2, min=1e-4))
            doppler_beam = (torch.clamp(A_3d, min=0.12, max=4.0) ** (-1.75)) / gamma_ph
    else:
        W_geom = 0.5 * (1.0 - mu_phot)
        T_factor = 1.0
        doppler_beam = 1.0

    S_source = torch.clamp(W_geom * T_factor * doppler_beam, 0.0, 5.0)

    exp_neg_tau = torch.exp(-tau_sob)
    i_active = i_init * exp_neg_tau + (1.0 - exp_neg_tau) * S_source
    i_final = i_init + shell_weight * (i_active - i_init)

    return torch.sum(i_final * beta_p * w_p, dim=-1)


@torch.no_grad()
def calc_single_line_interp_batch_gpu(
    wave_aa_t, vmax_t, vphot_t, tau_t, shape_t, lam0_aa,
    T_prime_t=None, profile_mode="exp", relativistic_line=True
):
    beta_max = torch.clamp(vmax_t, 0.05, 0.90)
    beta_phot = torch.clamp(vphot_t, 0.02, 0.85)
    span_halo = torch.clamp(beta_max - beta_phot, min=1e-4)
    shape_clean = torch.clamp(shape_t, min=0.005)

    lam0_col = lam0_aa[:, None] if isinstance(lam0_aa, torch.Tensor) else lam0_aa
    lam_min = lam0_aa * 0.36
    lam_max = lam0_aa * 1.85
    if not isinstance(lam_min, torch.Tensor):
        lam_min = torch.full_like(beta_max, float(lam_min))
        lam_max = torch.full_like(beta_max, float(lam_max))

    lam_grid = lam_min[:, None] + (lam_max - lam_min)[:, None] * UNIT_GRID_256[None, :]
    A_2d = (lam_grid / lam0_col) ** 2
    A_3d = A_2d[:, :, None]
    if relativistic_line and (T_prime_t is not None):
        lam0_m = (lam0_col if isinstance(lam0_col, torch.Tensor) else torch.full_like(beta_max[:, None], float(lam0_col))) * 1e-10
        T_col = torch.clamp(T_prime_t[:, None], min=500.0)
        B_lam0 = (C1_SI / (lam0_m ** 5)) / torch.expm1(torch.clamp(C2_SI / (lam0_m * T_col), max=80.0))
        beta_b = torch.clamp(beta_phot, 0.0, 0.92)[:, None, None]
        gamma_b = 1.0 / torch.sqrt(1.0 - beta_b * beta_b)
        lam_m = (lam_grid * 1e-10)[:, :, None]
        mu_p = GL_MU_NODES[None, None, :]
        w_p = GL_MU_WEIGHTS[None, None, :]
        delta = gamma_b * (1.0 + beta_b * mu_p)
        b_lam = (C1_SI / (lam_m ** 5)) / torch.expm1(torch.clamp(C2_SI / (delta * lam_m * T_col[:, :, None]), max=80.0))
        F_surf = (2.0 * np.pi * gamma_b[:, :, 0]) * torch.sum(w_p * (b_lam / (delta ** 3)) * (mu_p + beta_b), dim=-1)
        D_beam_3d = (((torch.clamp(A_2d, min=0.12, max=4.0) ** (-2.5)) * B_lam0) / torch.clamp(F_surf / np.pi, min=1e-30))[:, :, None]
    else:
        D_beam_3d = None

    vmax_3d = beta_max[:, None, None]
    vphot_3d = beta_phot[:, None, None]
    span_3d = span_halo[:, None, None]
    shape_3d = shape_clean[:, None, None]
    tau_base_3d = torch.clamp(tau_t, min=0.0)[:, None, None]

    bp_core = vphot_3d * GL_NODES_32[None, None, :]
    wp_core = vphot_3d * GL_WEIGHTS_32[None, None, :]
    flux_core = _eval_zone_contribution(
        A_3d, bp_core, wp_core, vphot_3d, vmax_3d, tau_base_3d, shape_3d,
        True, str(profile_mode), bool(relativistic_line), D_beam_3d
    )

    bp_halo = vphot_3d + span_3d * GL_NODES_32[None, None, :]
    wp_halo = span_3d * GL_WEIGHTS_32[None, None, :]
    flux_halo = _eval_zone_contribution(
        A_3d, bp_halo, wp_halo, vphot_3d, vmax_3d, tau_base_3d, shape_3d,
        False, str(profile_mode), bool(relativistic_line), D_beam_3d
    )

    norm_factor = 0.5 * (beta_phot ** 2)[:, None]
    f_grid = (flux_core + flux_halo) / norm_factor

    w_obs = wave_aa_t[None, :]
    pos_float = ((w_obs - lam_min[:, None]) / (lam_max - lam_min)[:, None]) * 255.0
    in_window = (pos_float >= 0.0) & (pos_float <= 255.0)

    pos_clamped = torch.clamp(pos_float, 0.0, 254.999)
    idx_lo = pos_clamped.long()
    idx_hi = idx_lo + 1
    weight_hi = pos_clamped - idx_lo.to(COMPUTE_DTYPE)

    val_lo = torch.gather(f_grid, 1, idx_lo)
    val_hi = torch.gather(f_grid, 1, idx_hi)
    interp_val = (1.0 - weight_hi) * val_lo + weight_hi * val_hi

    return torch.where(in_window, interp_val, 1.0)
