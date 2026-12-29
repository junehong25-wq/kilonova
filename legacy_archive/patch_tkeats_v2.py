#!/usr/bin/env python
# -*- coding: utf-8 -*-
import re

with open("run_hydro_nfree_tkeats_gpu.py", "r", encoding="utf-8") as f:
    s = f.read()

# 1) calc_f_surf_batch_gpu 전체 교체: 동적 k 텐서 + 정점 기준 정규화(u_rel = u / u_apex)
new_f_surf = '''def calc_f_surf_batch_gpu(wave_m_t, T_p, beta_phot, k_eats=0.463, ell_eats=1.0):
    """TK-EATS-BB v2 GPU 배치 구현 (동적 k 텐서 + 정점 기준 정규화 u_rel = u / u_apex, 출력 shape: (K, W))"""
    b0 = torch.clamp(beta_phot, 1e-5, 0.85)
    if torch.is_tensor(k_eats):
        k_c = torch.clamp(k_eats, 0.05, 0.85)
    else:
        k_c = torch.full_like(b0, float(k_eats))
    k_col = k_c[:, None]
    one_m_k = 1.0 - k_c
    one_m_k_col = 1.0 - k_col

    # 1) 림 시점 u_limb (벡터화 이분법)
    lo = torch.ones_like(b0)
    hi = torch.full_like(b0, 6.0)
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        bt_mid = torch.clamp(b0 * (mid ** (-k_c)), 1e-6, 0.95)
        val = mid * (1.0 - one_m_k * (bt_mid ** 2)) - 1.0
        lo = torch.where(val < 0.0, mid, lo)
        hi = torch.where(val < 0.0, hi, mid)
    u_limb = 0.5 * (lo + hi)
    b_limb = torch.clamp(b0 * (u_limb ** (-k_c)), 1e-6, 0.95)
    mu_min = one_m_k * b_limb  # (K,)

    # 2) Gauss-Legendre 각도 격자 [mu_min, 1.0]
    gl_min = GL_MU_N.min()
    gl_max = GL_MU_N.max()
    gl_x = (GL_MU_N - gl_min) / (gl_max - gl_min)
    gl_w = GL_MU_W / (gl_max - gl_min)

    mu = mu_min[:, None] + (1.0 - mu_min[:, None]) * gl_x[None, :]        # (K, M)
    dmu_w = (1.0 - mu_min[:, None]) * gl_w[None, :]                       # (K, M)

    # 3) Newton-Raphson: u * [1 - mu * b0 * u^(-k)] = 1
    u_arr = 1.0 / torch.clamp(1.0 - mu * b_limb[:, None], min=0.05)
    b0_col = b0[:, None]
    for _ in range(14):
        bt = torch.clamp(b0_col * (u_arr ** (-k_col)), 1e-6, 0.95)
        g_val = u_arr * (1.0 - mu * bt) - 1.0
        g_der = 1.0 - mu * one_m_k_col * bt
        step = torch.clamp(g_val / torch.clamp(g_der, min=1e-4), -0.3 * u_arr, 0.3 * u_arr)
        u_arr = torch.clamp(u_arr - step, min=0.05)

    # 4) 정점(mu = 1.0) 방출 시점 u_apex 계산 및 상대 시간 u_rel = u / u_apex 정규화
    u_apex = 1.0 / torch.clamp(1.0 - b_limb, min=0.05)
    for _ in range(14):
        bt_a = torch.clamp(b0 * (u_apex ** (-k_c)), 1e-6, 0.95)
        g_val_a = u_apex * (1.0 - bt_a) - 1.0
        g_der_a = 1.0 - one_m_k * bt_a
        step_a = torch.clamp(g_val_a / torch.clamp(g_der_a, min=1e-4), -0.3 * u_apex, 0.3 * u_apex)
        u_apex = torch.clamp(u_apex - step_a, min=0.05)

    u_rel = torch.clamp(u_arr / u_apex[:, None], min=0.05, max=1.05)      # (K, M): limb < 1, apex = 1

    bt = torch.clamp(b0_col * (u_arr ** (-k_col)), 1e-6, 0.95)
    gamma = torch.rsqrt(1.0 - bt ** 2)
    delta = 1.0 / (gamma * (1.0 - mu * bt))                               # (K, M)

    alpha_r = 0.5 * one_m_k_col + 0.25 * float(ell_eats)
    T_loc = T_p[:, None] * (u_rel ** (-alpha_r))                          # (K, M)

    area_fac = (u_rel ** (2.0 * one_m_k_col)) * ((mu - one_m_k_col * bt) / torch.clamp(1.0 - mu * one_m_k_col * bt, min=1e-4))
    ang_w = torch.clamp(area_fac, min=0.0) * dmu_w                        # (K, M)

    denom_t = delta[:, None, :] * T_loc[:, None, :]                       # (K, 1, M)
    x = torch.clamp(HC_OVER_K / (wave_m_t[None, :, None] * denom_t), 1e-6, 700.0)
    b_lam = TWO_HC2 / ((wave_m_t[None, :, None] ** 5) * torch.expm1(x))
    return 2.0 * np.pi * torch.sum(b_lam * ang_w[:, None, :], dim=-1)'''

pat_fn = r"def calc_f_surf_batch_gpu\(wave_m_t, T_p, beta_phot, k_eats=0\.463, ell_eats=1\.0\):.*?return 2\.0 \* np\.pi \* torch\.sum\(b_lam \* ang_w\[:, None, :\], dim=-1\)"
s, n_sub = re.subn(pat_fn, new_f_surf, s, count=1, flags=re.S)
assert n_sub == 1, "calc_f_surf_batch_gpu 교체 실패"

# 2) calc_single_line_powerlaw_gpu 정의와 호출부에 k_eats 전달
s, n_sl_def = re.subn(
    r"(def calc_single_line_powerlaw_gpu\([^)]+)\):",
    lambda m: m.group(0) if "k_eats" in m.group(1) else m.group(1) + ", k_eats=0.463):",
    s, count=1,
)
assert n_sl_def == 1, "calc_single_line_powerlaw_gpu 정의 수정 실패"

old_277 = "    f_surf_grid = calc_f_surf_batch_gpu(lam_grid * 1e-10, T_p, beta_phot)"
new_277 = "    f_surf_grid = calc_f_surf_batch_gpu(lam_grid * 1e-10, T_p, beta_phot, k_eats=k_eats)"
assert old_277 in s, "277번 줄 패턴 미발견"
s = s.replace(old_277, new_277, 1)

# 3) synthesize_batch_gpu 정의 및 내부 호출부 수정
old_syn_def = "def synthesize_batch_gpu(wave_aa_t, wave_m_t, T_p, N_29, v_phot, v_max, tau0, eta_em, p_idx, amp1, amp2):"
new_syn_def = "def synthesize_batch_gpu(wave_aa_t, wave_m_t, T_p, N_29, v_phot, v_max, tau0, eta_em, p_idx, amp1, amp2, k_eats=0.463):"
assert old_syn_def in s, "synthesize_batch_gpu 정의 미발견"
s = s.replace(old_syn_def, new_syn_def, 1)

old_356 = "    f_surf_all = calc_f_surf_batch_gpu(all_wave_m, T_p, v_phot)"
new_356 = "    f_surf_all = calc_f_surf_batch_gpu(all_wave_m, T_p, v_phot, k_eats=k_eats)"
assert old_356 in s, "356번 줄 패턴 미발견"
s = s.replace(old_356, new_356, 1)

# synthesize_batch_gpu 내부 calc_single_line_powerlaw_gpu 호출부에 k_eats=k_eats 추가
s, n_sl_call = re.subn(
    r"(calc_single_line_powerlaw_gpu\([^)]+)\)",
    r"\1, k_eats=k_eats)",
    s, count=1,
)
assert n_sl_call == 1, "calc_single_line_powerlaw_gpu 호출부 수정 실패"

# 4) log_prob_batch에서 synthesize_batch_gpu 호출 시 k_eats=k_exp 전달 (괄호 매칭)
marker = "f_mod, _, _ = synthesize_batch_gpu("
idx_start = s.find(marker)
assert idx_start != -1, "log_prob_batch 내 synthesize_batch_gpu 호출부 미발견"
p_open = idx_start + len(marker) - 1
depth = 0
idx_end = -1
for i in range(p_open, len(s)):
    if s[i] == "(":
        depth += 1
    elif s[i] == ")":
        depth -= 1
        if depth == 0:
            idx_end = i
            break
assert idx_end != -1, "synthesize_batch_gpu 닫는 괄호 미발견"
inner = s[p_open + 1:idx_end].rstrip()
if inner.endswith(","):
    inner_new = inner + " k_eats=k_exp"
else:
    inner_new = inner + ", k_eats=k_exp"
s = s[:p_open + 1] + inner_new + s[idx_end:]

# 5) 출력 경로 및 태그 분리 (기존 결과 보존)
s = s.replace("Hydro_nfree_p3fix_TKEATS", "Hydro_nfree_p3fix_TKEATS_v2")
s = s.replace("Hydro_TKEATS_Exact", "Hydro_TKEATS_v2")

out_py = "run_hydro_nfree_tkeats_v2_gpu.py"
s = re.sub(r"(def calc_single_line_powerlaw_gpu\([^)]*,\s*k_eats=[^,)]+)\s*,\s*k_eats=[^,)]+", r"\1", s)
s = re.sub(r"(def synthesize_batch_gpu\([^)]*,\s*k_eats=[^,)]+)\s*,\s*k_eats=[^,)]+", r"\1", s)
compile(s, out_py, "exec")
with open(out_py, "w", encoding="utf-8") as fp:
    fp.write(s)
print(f"--> 패치 및 문법 검증 완료: {out_py}")
