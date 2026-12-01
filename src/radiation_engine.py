#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
src/radiation_engine.py
2구간 분할 가우스-르장드르 구적법(Split-Domain Gauss-Legendre Quadrature) 기반
상대론적 소볼레프 복사전달 커널
- 코어 [0, v_phot] & 헤일로 [v_phot, v_max] 각각 32-노드 구적법 + 256 파장 격자
- 코어·헤일로 공통 EATS 지연 시간 t_em / t_obs = 1 / (1 - beta_z)
- 동행계 기준 비등방 소볼레프 광학두께: (1 - mu*beta)^2 / (gamma * [1 - mu*beta - beta^2*(1 - mu^2)])
- 소스 함수 내부에 방출 변조 계수 trans 직접 통합: S(r) = trans * W_rel(r)
"""

import numpy as np
import torch
from src.continuum import DEVICE, COMPUTE_DTYPE

_N32, _W32 = np.polynomial.legendre.leggauss(32)
GL_NODES_32 = torch.tensor(0.5 * (_N32 + 1.0), device=DEVICE, dtype=COMPUTE_DTYPE)
GL_WEIGHTS_32 = torch.tensor(0.5 * _W32, device=DEVICE, dtype=COMPUTE_DTYPE)

UNIT_GRID_256 = torch.linspace(0.0, 1.0, 256, device=DEVICE, dtype=COMPUTE_DTYPE)


def _eval_zone_contribution(
    A_3d, beta_p, w_p, vphot_3d, vmax_3d, tau_base_3d, trans_3d, shape_3d,
    is_core_zone, profile_mode="exp", relativistic_line=True
):
    if relativistic_line:
        a_coef = 1.0 + A_3d
        c_coef = 1.0 - A_3d * (1.0 - beta_p ** 2)
        disc = 4.0 - 4.0 * a_coef * c_coef
        valid_disc = (disc >= 0.0)
        beta_z = (2.0 - torch.sqrt(torch.clamp(disc, min=0.0))) / (2.0 * a_coef)
    else:
        valid_disc = torch.ones_like(A_3d, dtype=torch.bool)
        beta_z = 1.0 - torch.sqrt(torch.clamp(A_3d, min=1e-8))

    beta_r = torch.sqrt(beta_p ** 2 + beta_z ** 2)

    if is_core_zone:
        bz_front = torch.sqrt(torch.clamp(vphot_3d ** 2 - beta_p ** 2, min=0.0))
        in_shell = valid_disc & (beta_z >= bz_front) & (beta_r >= vphot_3d) & (beta_r <= vmax_3d)
        i_init = 1.0
    else:
        in_shell = valid_disc & (beta_r >= vphot_3d) & (beta_r <= vmax_3d)
        i_init = 0.0

    # 외곽 경계 C^1 테이퍼
    taper_w = 0.02 * (vmax_3d - vphot_3d) + 1e-4
    phase_edge = torch.clamp((vmax_3d - beta_r) / taper_w, 0.0, 1.0)
    smooth_edge = torch.where(
        beta_r > vmax_3d - taper_w,
        0.5 * (1.0 - torch.cos(np.pi * phase_edge)),
        1.0
    )

    if profile_mode == "powerlaw":
        v_ratio = torch.clamp(beta_r / torch.clamp(vphot_3d, min=1e-5), min=1.0)
        radial_falloff = v_ratio ** (-shape_3d)
    else:
        dv_shell = torch.clamp(beta_r - vphot_3d, min=0.0)
        radial_falloff = torch.exp(-dv_shell / shape_3d)

    # EATS 방출 시각 t_em / t_obs = 1 / (1 - beta_z) 에 따른 밀도 희석 보정 (rho ~ t^-3)
    if relativistic_line:
        t_em_ratio = 1.0 / torch.clamp(1.0 - beta_z, min=0.35, max=2.20)
        ltt_density_corr = t_em_ratio ** (-1.0)
    else:
        ltt_density_corr = 1.0

    tau_radial = tau_base_3d * ltt_density_corr * radial_falloff * smooth_edge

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
        mu_prime_phot = (mu_phot - beta_loc) / torch.clamp(1.0 - beta_loc * mu_phot, min=1e-4)
        W_geom = 0.5 * (1.0 - torch.clamp(mu_prime_phot, -1.0, 1.0))
    else:
        W_geom = 0.5 * (1.0 - mu_phot)

    # 소스 함수 내부에 방출 변조 인자 trans 직접 내재화
    S_source = trans_3d * W_geom

    exp_neg_tau = torch.exp(-tau_sob)
    i_active = i_init * exp_neg_tau + (1.0 - exp_neg_tau) * S_source
    i_final = torch.where(in_shell, i_active, i_init)

    return torch.sum(i_final * beta_p * w_p, dim=-1)


@torch.no_grad()
def calc_single_line_interp_batch_gpu(
    wave_aa_t, vmax_t, vphot_t, tau_t, trans_t, shape_t, lam0_aa,
    profile_mode="exp", relativistic_line=True
):
    beta_max = torch.clamp(vmax_t, 0.05, 0.90)
    beta_phot = torch.clamp(vphot_t, 0.02, 0.85)
    span_halo = torch.clamp(beta_max - beta_phot, min=1e-4)
    shape_clean = torch.clamp(shape_t, min=0.005)

    doppler_stretch = torch.sqrt((1.0 + beta_max) / (1.0 - beta_max))
    lam_min = (lam0_aa / doppler_stretch) * 0.85
    lam_max = (lam0_aa * doppler_stretch) * 1.15

    lam_grid = lam_min[:, None] + (lam_max - lam_min)[:, None] * UNIT_GRID_256[None, :]
    A_3d = (lam_grid[:, :, None] / lam0_aa) ** 2

    vmax_3d = beta_max[:, None, None]
    vphot_3d = beta_phot[:, None, None]
    span_3d = span_halo[:, None, None]
    shape_3d = shape_clean[:, None, None]
    tau_base_3d = torch.clamp(tau_t, min=0.0)[:, None, None]
    trans_3d = torch.clamp(trans_t, min=0.0)[:, None, None]

    bp_core = vphot_3d * GL_NODES_32[None, None, :]
    wp_core = vphot_3d * GL_WEIGHTS_32[None, None, :]
    flux_core = _eval_zone_contribution(
        A_3d, bp_core, wp_core, vphot_3d, vmax_3d, tau_base_3d, trans_3d, shape_3d,
        True, str(profile_mode), bool(relativistic_line)
    )

    bp_halo = vphot_3d + span_3d * GL_NODES_32[None, None, :]
    wp_halo = span_3d * GL_WEIGHTS_32[None, None, :]
    flux_halo = _eval_zone_contribution(
        A_3d, bp_halo, wp_halo, vphot_3d, vmax_3d, tau_base_3d, trans_3d, shape_3d,
        False, str(profile_mode), bool(relativistic_line)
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
