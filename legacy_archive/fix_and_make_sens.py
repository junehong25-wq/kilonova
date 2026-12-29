#!/usr/bin/env python
# -*- coding: utf-8 -*-
import re

with open("run_hydro_nfree_tkeats_gpu.py", "r", encoding="utf-8") as f:
    BASE_SRC = f.read()

# 함수 정의(def plot_comparisons)는 건드리지 않고 main() 안의 호출부만 치환
BASE_SRC = re.sub(
    r"(?m)^(\s+)plot_comparisons\(datasets, summaries, dl_store, h0_store, trace_store, out_dir\)\s*$",
    r"\1print('--> 단독 실행 완료: plot_comparisons 생략')",
    BASE_SRC,
    count=1,
)

def make_src(src, ell_val, tag, extra_telluric_mask=False):
    s = src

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

    s = s.replace(
        "bt = torch.clamp(b0_col * (u_arr ** (-k_c)), 1e-6, 0.95)",
        "bt = torch.clamp(b0_col * (u_arr ** (-k_col)), 1e-6, 0.95)",
    )
    s = s.replace(
        "g_der = 1.0 - mu * one_m_k * bt",
        "g_der = 1.0 - mu * one_m_k_col * bt",
    )
    s = s.replace(
        "area_fac = (u_arr ** (2.0 * one_m_k)) * ((mu - one_m_k * bt) / torch.clamp(1.0 - mu * one_m_k * bt, min=1e-4))",
        "area_fac = (u_arr ** (2.0 * one_m_k_col)) * ((mu - one_m_k_col * bt) / torch.clamp(1.0 - mu * one_m_k_col * bt, min=1e-4))",
    )
    s = s.replace(
        "alpha_r = 0.5 * one_m_k + 0.25 * float(ell_eats)",
        "alpha_r = 0.5 * one_m_k_col + 0.25 * float(ell_eats)",
    )

    s = s.replace(
        "def calc_f_surf_batch_gpu(wave_m_t, T_p, beta_phot, k_eats=0.463, ell_eats=1.0):",
        f"CURRENT_K_EATS = 0.421\n"
        f"@torch.no_grad()\n"
        f"def calc_f_surf_batch_gpu(wave_m_t, T_p, beta_phot, k_eats=None, ell_eats={ell_val}):\n"
        f"    if k_eats is None:\n"
        f"        k_eats = CURRENT_K_EATS",
    )
    s = s.replace(
        "@torch.no_grad()\nCURRENT_K_EATS = 0.421\n@torch.no_grad()",
        "CURRENT_K_EATS = 0.421\n@torch.no_grad()",
    )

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
            s = re.sub(
                r"(13100\.0.*?14450\.0[^\n]*\n)",
                r"\1    mask &= ~((w >= 12400.0) & (w <= 12700.0))\n    mask &= ~((w >= 16800.0) & (w <= 17550.0))\n",
                s, count=1,
            )

    s = s.replace("Hydro_nfree_p3fix_TKEATS", f"Hydro_nfree_p3fix_TKEATS_{tag}")
    s = s.replace("Hydro_TKEATS_Exact", f"Hydro_TKEATS_Sens_{tag}")

    out_py = f"run_hydro_tkeats_{tag}.py"
    compile(s, out_py, "exec")
    with open(out_py, "w", encoding="utf-8") as fp:
        fp.write(s)
    print(f"생성 완료: {out_py} (k_eats=0.421, ell={ell_val}, tellmask={extra_telluric_mask})")

for ell_val, tag, tmask in [
    (1.0, "dynk_ell10", False),
    (0.8, "dynk_ell08", False),
    (1.2, "dynk_ell12", False),
    (1.0, "dynk_tellmask", True),
]:
    make_src(BASE_SRC, ell_val, tag, extra_telluric_mask=tmask)
