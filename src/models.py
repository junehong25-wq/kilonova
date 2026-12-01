#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
src/models.py
정확한 NIST LTE Sr II 삼중항(1.0 : 8.1 : 4.7) 상대론적 분광 합성 모델
- Ad-hoc 라인 가중치 및 하드코딩된 v_ref 완전 제거
- 3단계 상대론적 오차 분해(Classical / SemiRel / FullRel) 및 NIR 민감도 테스트(use_nir=True/False) 지원
"""

import numpy as np
import torch
from config.settings import (
    C_CGS, MPC_TO_CM,
    LAM_SR_10036_AA, LAM_SR_10327_AA, LAM_SR_10914_AA, SR_TRIPLET_WEIGHTS,
    CEN1_AA, SIG1_AA, CEN2_AA, SIG2_AA
)
from src.continuum import DEVICE, DTYPE, calc_relativistic_blackbody_batch_gpu
from src.radiation_engine import calc_single_line_interp_batch_gpu


@torch.no_grad()
def calc_combined_pcygni_batch_gpu(
    wave_aa_t, vmax_t, vphot_t, tau_t, trans_t, shape_t,
    profile_mode="exp", relativistic_line=True
):
    w1, w2, w3 = SR_TRIPLET_WEIGHTS
    f1 = calc_single_line_interp_batch_gpu(
        wave_aa_t, vmax_t, vphot_t, w1 * tau_t, trans_t, shape_t, LAM_SR_10036_AA,
        profile_mode=profile_mode, relativistic_line=relativistic_line
    )
    f2 = calc_single_line_interp_batch_gpu(
        wave_aa_t, vmax_t, vphot_t, w2 * tau_t, trans_t, shape_t, LAM_SR_10327_AA,
        profile_mode=profile_mode, relativistic_line=relativistic_line
    )
    f3 = calc_single_line_interp_batch_gpu(
        wave_aa_t, vmax_t, vphot_t, w3 * tau_t, trans_t, shape_t, LAM_SR_10914_AA,
        profile_mode=profile_mode, relativistic_line=relativistic_line
    )
    return f1 * f2 * f3


@torch.no_grad()
def planck_with_mod_batch_gpu(
    wave_aa_t, theta_2d_np, profile_mode="exp", rel_mode="FullRel",
    v_cont_override_t=None, use_nir=True
):
    if isinstance(theta_2d_np, torch.Tensor):
        th = theta_2d_np if theta_2d_np.ndim == 2 else theta_2d_np[None, :]
    else:
        arr = theta_2d_np if theta_2d_np.ndim == 2 else theta_2d_np[None, :]
        th = torch.as_tensor(arr, device=DEVICE, dtype=DTYPE)

    T_p = th[:, 0]
    N_29 = th[:, 1]
    vmax = th[:, 2]
    vphot = th[:, 3]
    tau = th[:, 4]
    trans = th[:, 5]
    shape_p = th[:, 6]
    amp1 = th[:, 7]
    amp2 = th[:, 8]

    v_cont = vphot if v_cont_override_t is None else v_cont_override_t
    if rel_mode == "Classical":
        cont_beta = torch.zeros_like(v_cont)
        alpha_cool = 0.0
        rel_line = False
    elif rel_mode == "SemiRel":
        cont_beta = v_cont
        alpha_cool = 0.45
        rel_line = False
    else:
        cont_beta = v_cont
        alpha_cool = 0.45
        rel_line = True

    cont_unit = calc_relativistic_blackbody_batch_gpu(wave_aa_t, T_p, cont_beta, alpha_cool=alpha_cool)
    cont_flux = (N_29[:, None] * 1e-29) * cont_unit

    pcyg_mod = calc_combined_pcygni_batch_gpu(
        wave_aa_t, vmax, vphot, tau, trans, shape_p,
        profile_mode=profile_mode, relativistic_line=rel_line
    )

    if use_nir:
        # 광학적으로 얇은 NIR 방출 초과분 덧셈 결합 (연속광 기준 파장 밝기에 비례 스케일링)
        cen_t = torch.tensor([CEN1_AA, CEN2_AA], device=DEVICE, dtype=DTYPE)
        cont_at_cen = calc_relativistic_blackbody_batch_gpu(cen_t, T_p, cont_beta, alpha_cool=alpha_cool) * (N_29[:, None] * 1e-29)
        w_row = wave_aa_t[None, :]
        g1 = (amp1 * cont_at_cen[:, 0])[:, None] * torch.exp(-0.5 * ((w_row - CEN1_AA) / SIG1_AA) ** 2)
        g2 = (amp2 * cont_at_cen[:, 1])[:, None] * torch.exp(-0.5 * ((w_row - CEN2_AA) / SIG2_AA) ** 2)
        model_flux = cont_flux * pcyg_mod + g1 + g2
    else:
        model_flux = cont_flux * pcyg_mod

    return model_flux, cont_flux, pcyg_mod


def calc_epm_distance_mpc(v_c, n29, days):
    """순수 비순환 EPM 광도거리 D_L = (v * c * t) / sqrt(N_29 * 1e-22) [Mpc]"""
    theta_rad = np.sqrt(np.maximum(np.asarray(n29, dtype=np.float64), 1e-12) * 1e-22)
    r_cm = (np.asarray(v_c, dtype=np.float64) * C_CGS) * (float(days) * 86400.0)
    return (r_cm / theta_rad) / MPC_TO_CM
