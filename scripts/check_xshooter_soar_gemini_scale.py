#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
check_xshooter_soar_gemini_scale.py
VLT/X-shooter (OB1, OB2, OB4) vs SOAR/GHTS vs Gemini-S/FLAMINGOS-2
절대 플럭스 스케일, 소광/연속광 오프셋, 파장 좌표계(z) 정합성 점검
"""

import glob
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

Z_HOST = 0.00978


def find_xshooter_files():
    """~/kilonova 하위에서 X-shooter 스펙트럼 파일을 자동 탐색"""
    patterns = [
        "data/**/*OB*.txt", "data/**/*OB*.dat", "data/**/*OB*.ascii",
        "data/**/*1.4*.txt", "data/**/*2.4*.txt", "data/**/*4.4*.txt",
        "**/*xshooter*.txt", "**/*xshooter*.dat", "**/*X-shooter*.txt",
        "**/*OB1*.txt", "**/*OB2*.txt", "**/*OB4*.txt",
        "**/*OB1*.dat", "**/*OB2*.dat", "**/*OB4*.dat",
    ]
    found = []
    for pat in patterns:
        for p in glob.glob(pat, recursive=True):
            if "ext_spectra" in p or "output_results" in p or "venv" in p:
                continue
            if os.path.isfile(p) and p not in found:
                found.append(p)
    return sorted(found)


def match_ob_file(files, keywords):
    for f in files:
        base = os.path.basename(f).lower()
        if any(k.lower() in base for k in keywords):
            return f
    return None


def load_spec_auto(path, wmin=3800.0, wmax=21500.0, z_corr=0.0):
    """2컬럼 이상 공백/쉼표 구분 텍스트 스펙트럼 자동 로드"""
    rows = []
    with open(path, "r", encoding="utf-8", errors="ignore") as fp:
        for line in fp:
            s = line.strip()
            if not s or s.startswith("#") or s.startswith(";"):
                continue
            parts = s.replace(",", " ").split()
            if len(parts) < 2:
                continue
            try:
                w = float(parts[0])
                f = float(parts[1])
            except ValueError:
                continue
            rows.append((w, f))
    arr = np.array(rows, dtype=np.float64)
    if arr.size == 0:
        return np.array([]), np.array([])

    w, f = arr[:, 0], arr[:, 1]
    # nm 단위 파일일 경우 Angstrom으로 자동 변환
    if np.nanmedian(w) < 3000.0:
        w = w * 10.0

    w = w / (1.0 + z_corr)
    mask = np.isfinite(w) & np.isfinite(f) & (w >= wmin) & (w <= wmax) & (f > 1e-18)
    mask &= ~((w >= 13100.0) & (w <= 14450.0))
    mask &= ~((w >= 17500.0) & (w <= 19250.0))
    w, f = w[mask], f[mask]
    idx = np.argsort(w)
    return w[idx], f[idx]


def compute_ratio_stats(w_ext, f_ext, w_xs, f_xs, lo, hi):
    m = (w_ext >= lo) & (w_ext <= hi) & (w_ext >= w_xs.min()) & (w_ext <= w_xs.max())
    if np.sum(m) < 5:
        return None
    f_xs_interp = np.interp(w_ext[m], w_xs, f_xs)
    valid = f_xs_interp > 1e-18
    if np.sum(valid) < 5:
        return None
    ratio = f_ext[m][valid] / f_xs_interp[valid]
    p16, p50, p84 = np.percentile(ratio, [16, 50, 84])
    return w_ext[m][valid], ratio, float(p50), float(p16), float(p84)


def main():
    out_dir = os.path.join(os.getcwd(), "output_results", "SOAR_Gemini_CrossVal")
    os.makedirs(out_dir, exist_ok=True)

    xs_files = find_xshooter_files()
    print("=== 탐색된 X-shooter 후보 파일 ===")
    if not xs_files:
        print("  [주의] 자동 탐색 실패! 아래 X_PATHS 딕셔너리에 직접 경로를 지정해 주세요.")
    else:
        for p in xs_files[:20]:
            print("  -", p)

    # 자동 매칭 실패 시 여기에 직접 경로 입력 가능
    X_PATHS = {
        "day1.5": match_ob_file(xs_files, ["ob1", "1.43", "1.427", "ep1", "epoch1", "day1.4"]),
        "day2.5": match_ob_file(xs_files, ["ob2", "2.42", "2.417", "ep2", "epoch2", "day2.4"]),
        "day4.5": match_ob_file(xs_files, ["ob4", "4.40", "4.403", "ep4", "epoch4", "day4.4"]),
    }

    epochs = [
        ("day1.5", "OB1 (+1.43d) vs day1.5 (+1.47d)",
         "ext_spectra/nicholl/nicholl_optical_spectra/gw170817_day1.5_SOAR_restframe_dered.txt",
         "ext_spectra/gemini/final/gw170817-gemini-day1.5-dered-sca.dat"),
        ("day2.5", "OB2 (+2.42d) vs day2.5 (+2.46d)",
         "ext_spectra/nicholl/nicholl_optical_spectra/gw170817_day2.5_SOAR_restframe_dered.txt",
         "ext_spectra/gemini/final/gw170817-gemini-day2.5-dered-sca.dat"),
        ("day4.5", "OB4 (+4.40d) vs day4.5 (+4.49d)",
         "ext_spectra/nicholl/nicholl_optical_spectra/gw170817_day4.5_SOAR_restframe_dered.txt",
         "ext_spectra/gemini/final/gw170817-gemini-day4.5-dered-sca.dat"),
    ]

    fig, axes = plt.subplots(
        2, 3, figsize=(16.5, 7.6), dpi=220,
        gridspec_kw={"height_ratios": [2.2, 1.0], "hspace": 0.10}
    )

    print("\n=== 플럭스 스케일 비율 점검: External / VLT X-shooter ===")
    for col, (key, title, sp, gp) in enumerate(epochs):
        ax_top = axes[0, col]
        ax_bot = axes[1, col]

        xp = X_PATHS[key]
        print(f"\n--- {title} ---")
        print(f"  X-shooter: {xp}")
        print(f"  SOAR     : {sp}")
        print(f"  Gemini   : {gp}")

        w_s, f_s = load_spec_auto(sp, 3980.0, 7930.0, z_corr=0.0) if os.path.exists(sp) else (np.array([]), np.array([]))
        w_g, f_g = load_spec_auto(gp, 9120.0, 17850.0, z_corr=Z_HOST) if os.path.exists(gp) else (np.array([]), np.array([]))
        w_g0, f_g0 = load_spec_auto(gp, 9120.0, 17850.0, z_corr=0.0) if os.path.exists(gp) else (np.array([]), np.array([]))

        if xp and os.path.exists(xp):
            w_x, f_x = load_spec_auto(xp, 3900.0, 19500.0, z_corr=0.0)
            ax_top.plot(w_x, f_x * 1e16, color="#111111", lw=0.9, alpha=0.85, label="VLT/X-shooter")

            # SOAR / X-shooter 비율
            if w_s.size > 0:
                st_opt = compute_ratio_stats(w_s, f_s, w_x, f_x, 4500.0, 7500.0)
                if st_opt:
                    wr, rr, med, p16, p84 = st_opt
                    print(f"  SOAR/XS (4500-7500 A)      : median={med:.3f} (16-84%: {p16:.3f} ~ {p84:.3f})")
                    ax_bot.plot(wr, rr, color="#1E88E5", lw=0.6, alpha=0.75, label=f"SOAR/XS ({med:.2f})")

            # Gemini / X-shooter 비율 (z_corr 적용)
            if w_g.size > 0:
                for label_b, lo, hi in [("9500-13000 A", 9500.0, 13000.0), ("14500-17500 A", 14500.0, 17500.0)]:
                    st_nir = compute_ratio_stats(w_g, f_g, w_x, f_x, lo, hi)
                    if st_nir:
                        wr, rr, med, p16, p84 = st_nir
                        print(f"  Gemini/XS ({label_b}, z=host): median={med:.3f} (16-84%: {p16:.3f} ~ {p84:.3f})")
                        ax_bot.plot(wr, rr, color="#D81B60", lw=0.7, alpha=0.8,
                                    label=f"Gem/XS ({med:.2f})" if lo < 10000 else None)
                st_z0 = compute_ratio_stats(w_g0, f_g0, w_x, f_x, 9500.0, 13000.0)
                if st_z0:
                    print(f"  Gemini/XS (9500-13000 A, z=0)   : median={st_z0[2]:.3f} (16-84%: {st_z0[3]:.3f} ~ {st_z0[4]:.3f})")
        else:
            print("  [SKIP 비율 계산] X-shooter 파일 경로 미매칭 — 그림에 SOAR/Gemini만 표시합니다.")

        if w_s.size > 0:
            ax_top.plot(w_s, f_s * 1e16, color="#1E88E5", lw=0.65, alpha=0.75, label="SOAR/GHTS")
        if w_g.size > 0:
            ax_top.plot(w_g, f_g * 1e16, color="#D81B60", lw=0.75, alpha=0.85, label="Gemini/F2 (z-corr)")

        ax_top.set_title(title, fontweight="bold", fontsize=11)
        ax_top.set_xlim(3900, 18000)
        ax_top.tick_params(labelbottom=False)
        ax_top.grid(True, alpha=0.25)
        ax_top.legend(fontsize=8.0, loc="upper right")
        if col == 0:
            ax_top.set_ylabel(r"$F_\lambda$ [$10^{-16}\ \mathrm{erg\,s^{-1}\,cm^{-2}\,\AA^{-1}}$]")

        ax_bot.axhline(1.0, color="#111111", ls="--", lw=0.9)
        ax_bot.axhspan(0.95, 1.05, color="gray", alpha=0.18, label=r"$\pm 5\%$")
        ax_bot.set_xlim(3900, 18000)
        ax_bot.set_ylim(0.5, 1.8)
        ax_bot.set_xlabel(r"Rest Wavelength [$\mathrm{\AA}$]")
        ax_bot.grid(True, alpha=0.25)
        ax_bot.legend(fontsize=7.5, loc="upper right")
        if col == 0:
            ax_bot.set_ylabel("Ext / X-shooter")

    plt.tight_layout()
    out_png = os.path.join(out_dir, "Fig_Scale_Check_Xshooter_SOAR_Gemini.png")
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    print(f"\n--> 완료! 시각화 저장: {out_png}")


if __name__ == "__main__":
    main()
