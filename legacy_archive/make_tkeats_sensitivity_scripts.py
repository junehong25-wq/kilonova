#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
make_tkeats_sensitivity_scripts.py
run_hydro_nfree_tkeats_gpu.py를 기반으로 아래 4개 변형 스크립트를 생성합니다:
  1) dynk_ell10   : k = 2/(n-1) 동적 연동, ell = 1.0
  2) dynk_ell08   : k = 2/(n-1) 동적 연동, ell = 0.8
  3) dynk_ell12   : k = 2/(n-1) 동적 연동, ell = 1.2
  4) dynk_tellmask: k = 2/(n-1) 동적 연동, ell = 1.0 + 텔루릭 경계 마스킹 추가
"""

import re

with open("run_hydro_nfree_tkeats_gpu.py", "r", encoding="utf-8") as f:
    BASE_SRC = f.read()

# KeyError 방지: 단독 실행 시 비교 플롯 건너뛰기
BASE_SRC = BASE_SRC.replace(
    "plot_comparisons(datasets, summaries, dl_store, h0_store, trace_store, out_dir)",
    "print('--> 단독 실행 완료: plot_comparisons 생략')"
)

def make_dynamic_k_src(src, ell_val, tag, extra_telluric_mask=False):
    s = src

    # 1) calc_f_surf_batch_gpu의 k_eats가 텐서(배치별 k)도 받을 수 있도록 패치
    old_k_line = "    k_c = float(k_eats)\n    one_m_k = 1.0 - k_c"
    new_k_line = (
        "    if torch.is_tensor(k_eats):\n"
        "        k_c = torch.clamp(k_eats, 0.05, 0.85)\n"
        "        k_col = k_c[:, None]\n"
        "    else:\n"
        "        k_c = float(k_eats)\n"
        "        k_col = k_c\n"
        "    one_m_k = 1.0 - k_c\n"
        "    one_m_k_col = 1.0 - k_col"
    )
    assert old_k_line in s, "k_c 라인을 찾지 못했습니다."
    s = s.replace(old_k_line, new_k_line, 1)

    # 브로드캐스팅 안전 치환
    s = s.replace(
        "bt_mid = torch.clamp(b0 * (mid ** (-k_c)), 1e-6, 0.95)",
        "bt_mid = torch.clamp(b0 * (mid ** (-k_c)), 1e-6, 0.95)"
    )
    s = s.replace(
        "bt = torch.clamp(b0_col * (u_arr ** (-k_c)), 1e-6, 0.95)",
        "bt = torch.clamp(b0_col * (u_arr ** (-k_col)), 1e-6, 0.95)"
    )
    s = s.replace(
        "g_der = 1.0 - mu * one_m_k * bt",
        "g_der = 1.0 - mu * one_m_k_col * bt"
    )
    s = s.replace(
        "area_fac = (u_arr ** (2.0 * one_m_k)) * ((mu - one_m_k * bt) / torch.clamp(1.0 - mu * one_m_k * bt, min=1e-4))",
        "area_fac = (u_arr ** (2.0 * one_m_k_col)) * ((mu - one_m_k_col * bt) / torch.clamp(1.0 - mu * one_m_k_col * bt, min=1e-4))"
    )
    s = s.replace(
        "alpha_r = 0.5 * one_m_k + 0.25 * float(ell_eats)",
        "alpha_r = 0.5 * one_m_k_col + 0.25 * float(ell_eats)"
    )

    # 기본값 ell 반영 (전역 변수로 동적 k 전달)
    s = s.replace(
        "def calc_f_surf_batch_gpu(wave_m_t, T_p, beta_phot, k_eats=0.463, ell_eats=1.0):",
        f"CURRENT_K_EATS = 0.463\n"
        f"@torch.no_grad()\n"
        f"def calc_f_surf_batch_gpu(wave_m_t, T_p, beta_phot, k_eats=None, ell_eats={ell_val}):\n"
        f"    if k_eats is None:\n"
        f"        k_eats = CURRENT_K_EATS"
    )
    # 중복 @torch.no_grad() 제거
    s = s.replace("@torch.no_grad()\nCURRENT_K_EATS = 0.463\n@torch.no_grad()", "CURRENT_K_EATS = 0.463\n@torch.no_grad()")

    # HydroJointGPUModel.log_prob 내부에서 k_val = 2/(n-1)을 CURRENT_K_EATS에 주입
    pat_k = r"(k_val\s*=\s*2\.0\s*/\s*\([^)]+\))"
    s_new, n_k = re.subn(pat_k, r"\1; globals()['CURRENT_K_EATS'] = float(np.clip(k_val if np.isscalar(k_val) else np.mean(k_val), 0.05, 0.85))", s)
    if n_k == 0:
        print(f"  [안내] {tag}: k_val 자동 연동 패턴 미발견 — 기존 k_eats={0.421} 고정값으로 대체합니다.")
        s_new = s.replace("CURRENT_K_EATS = 0.463", "CURRENT_K_EATS = 0.421")
    s = s_new

    # 2) 추가 텔루릭 경계 마스킹 (12400-12700 A, 16800-17550 A)
    if extra_telluric_mask:
        anchor = "mask &= ~((w >= 13100.0) & (w <= 14450.0))"
        extra = (
            "mask &= ~((w >= 12400.0) & (w <= 12700.0))\n"
            "        mask &= ~((w >= 13100.0) & (w <= 14450.0))\n"
            "        mask &= ~((w >= 16800.0) & (w <= 17550.0))"
        )
        if anchor in s:
            s = s.replace(anchor, extra, 1)
        else:
            # 공백 수가 다른 경우 대비
            s = re.sub(
                r"(13100\.0.*?14450\.0[^\n]*\n)",
                r"\1    # 추가 텔루릭 경계 마스킹\n    mask &= ~((w >= 12400.0) & (w <= 12700.0))\n    mask &= ~((w >= 16800.0) & (w <= 17550.0))\n",
                s, count=1
            )

    # 3) 출력 경로 및 태그 분리
    s = s.replace("Hydro_nfree_p3fix_TKEATS", f"Hydro_nfree_p3fix_TKEATS_{tag}")
    s = s.replace("Hydro_TKEATS_Exact", f"Hydro_TKEATS_Sens_{tag}")

    out_py = f"run_hydro_tkeats_{tag}.py"
    compile(s, out_py, "exec")
    with open(out_py, "w", encoding="utf-8") as fp:
        fp.write(s)
    print(f"생성 완료: {out_py}  (ell={ell_val}, extra_tellmask={extra_telluric_mask})")

cases = [
    (1.0, "dynk_ell10", False),
    (0.8, "dynk_ell08", False),
    (1.2, "dynk_ell12", False),
    (1.0, "dynk_tellmask", True),
]
for ell_val, tag, tmask in cases:
    make_dynamic_k_src(BASE_SRC, ell_val, tag, extra_telluric_mask=tmask)
