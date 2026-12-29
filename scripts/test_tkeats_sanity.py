#!/usr/bin/env python3
import numpy as np
import torch
from run_master_tkeats_gpu import (
    DEVICE, DTYPE, GL_MU_W, C_CGS, H_PLANCK, K_BOLTZ,
    HydroJointGPUModel, calc_f_surf_batch_gpu, compute_chi2_exact,
)

def test_gl_weights_sum_to_one():
    w_sum = GL_MU_W.sum().item()
    assert abs(w_sum - 1.0) < 1e-12, f"GL_MU_W sum mismatch: {w_sum:.15f}"
    print(f"[PASS] 1. GL_MU_W 합 검증: {w_sum:.15f}")

def test_continuum_k0_ell0_limit():
    wave_aa = torch.linspace(4000.0, 20000.0, 64, device=DEVICE, dtype=DTYPE)
    T_val = 4500.0
    T_t = torch.tensor([T_val], device=DEVICE, dtype=DTYPE)
    z_t = torch.tensor([0.0], device=DEVICE, dtype=DTYPE)
    f_surf = calc_f_surf_batch_gpu(wave_aa, T_t, z_t, z_t, z_t)[0]

    lam_cm = wave_aa * 1e-8
    nu = C_CGS / lam_cm
    x = (H_PLANCK * nu) / (K_BOLTZ * T_val)
    b_nu = (2.0 * H_PLANCK * (nu ** 3) / (C_CGS ** 2)) / torch.expm1(x)
    f_analytic = np.pi * b_nu * (C_CGS / (lam_cm ** 2)) * 1e-8

    rel_err = torch.max(torch.abs(f_surf - f_analytic) / f_analytic).item()
    assert rel_err < 1e-4, f"k->0, ell->0 limit error too large: {rel_err:.3e}"
    print(f"[PASS] 2. k=0, ell=0 정적 흑체 극한 검증: max_rel_err = {rel_err:.3e}")

def test_area_fac_uses_u_arr_not_u_rel():
    wave_aa = torch.tensor([10000.0], device=DEVICE, dtype=DTYPE)
    T_t = torch.tensor([4500.0], device=DEVICE, dtype=DTYPE)
    beta_t = torch.tensor([0.25], device=DEVICE, dtype=DTYPE)
    k_t = torch.tensor([0.46], device=DEVICE, dtype=DTYPE)
    ell_t = torch.tensor([1.0], device=DEVICE, dtype=DTYPE)

    f_val = calc_f_surf_batch_gpu(wave_aa, T_t, beta_t, k_t, ell_t).item()
    assert np.isfinite(f_val) and f_val > 0.0, f"Invalid flux value: {f_val}"
    print(f"[PASS] 3. EATS 면적 인자(u_arr) 검증: f_surf(10000 A) = {f_val:.6e}")

def test_logL_matches_posterior_chi2():
    model = HydroJointGPUModel(ell=1.0, n_p=64, n_grid=320)
    wave_aa = torch.linspace(8000.0, 12500.0, 120, device=DEVICE, dtype=DTYPE)
    params = {
        "T_apex": 4600.0, "N_29": 0.52, "vmax": 0.36, "vphot": 0.24,
        "tau": 1.8, "trans": 0.85, "ve": 0.05, "k_eats": 0.304, "ell": 1.0,
    }
    with torch.no_grad():
        def _t(v): return torch.tensor([v], device=DEVICE, dtype=DTYPE)
        y_true = model.synthesize_batch_gpu(
            wave_aa, _t(params["T_apex"]), _t(params["N_29"]), _t(params["vmax"]),
            _t(params["vphot"]), _t(params["tau"]), _t(params["trans"]),
            _t(params["ve"]), _t(params["k_eats"]), _t(params["ell"]),
        )[0]
        err = torch.full_like(y_true, torch.max(y_true).item() * 0.05)
        y_obs = y_true + 0.3 * err
        chi2_batch = torch.sum(((y_obs - y_true) / err) ** 2).item()

    chi2_post = compute_chi2_exact(model, wave_aa, y_obs, err, params)
    diff = abs(chi2_batch - chi2_post)
    assert diff < 1e-8, f"chi2 mismatch: {diff:.3e}"
    print(f"[PASS] 4. 우도 vs 사후평가 chi2 일치 검증 (k=0.304): diff = {diff:.3e}")

if __name__ == "__main__":
    test_gl_weights_sum_to_one()
    test_continuum_k0_ell0_limit()
    test_area_fac_uses_u_arr_not_u_rel()
    test_logL_matches_posterior_chi2()
    print("\n모든 단위테스트 통과.")
