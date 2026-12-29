#!/usr/bin/env python3
import json
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
import run_hydro_nfree_tkeats_v3_patched_gpu as base

OUT_DIR = os.path.join(os.getcwd(), "output_results", "OB1_to_OB4_Fit_GPU")
os.makedirs(OUT_DIR, exist_ok=True)

# NGC 4993 우주론적 파라미터 (논문 식 18 기준)
Z_COSMIC = 0.00986
Z_COSMIC_ERR = 0.00049
Q0_DECEL = -0.53


def dl_to_h0_samples(dl_mpc, rng):
    z_s = rng.normal(Z_COSMIC, Z_COSMIC_ERR, size=len(dl_mpc))
    c_kms = base.C_CGS * 1e-5
    cosmo = 1.0 + 0.5 * (1.0 - Q0_DECEL) * z_s
    return (c_kms * z_s / dl_mpc) * cosmo


def build_hydro_init_indexed(p_idx_list, prev_fs=None):
    full = np.asarray(base.build_hydro_init(prev_fs, None, "fixed"), dtype=np.float64)
    vec = [full[0], full[1], full[2]]
    for idx in p_idx_list:
        s = 3 + 6 * idx
        vec.extend(full[s:s + 6].tolist())
    return np.asarray(vec, dtype=np.float64)


def main():
    rng = np.random.default_rng(2026)

    # OB1 ~ OB4 데이터 로드
    datasets = []
    for p in base.PHASES[:4]:
        local_file = os.path.join(OUT_DIR, p["file"])
        w_clean, f_clean, err_clean, w_raw, f_raw = base.load_clean_spectrum(p["url"], local_file)
        eff_err = np.maximum(err_clean, 0.05 * np.abs(f_clean))
        datasets.append({
            "label": p["label"],
            "short": p["short"],
            "days": p["days"],
            "wave": w_clean[::base.SUBSAMPLE_STEP],
            "flux": f_clean[::base.SUBSAMPLE_STEP],
            "err": eff_err[::base.SUBSAMPLE_STEP],
            "wave_raw": w_raw,
            "flux_raw": f_raw,
        })

    prev_fs = None
    prev_path = os.path.join(os.getcwd(), "output_results", "Paper_Final_GPU", "final_summary.json")
    if os.path.exists(prev_path):
        with open(prev_path, "r", encoding="utf-8") as f:
            prev_fs = json.load(f)

    # OB1~OB4 단독 피팅 4개 + 4-에포크 결합 피팅 1개
    configs = [
        ("Single_OB1", "shared", [0]),
        ("Single_OB2", "shared", [1]),
        ("Single_OB3", "shared", [2]),
        ("Single_OB4", "shared", [3]),
        ("Joint_OB1to4", "hydro", [0, 1, 2, 3]),
    ]

    summary = {}
    print("\n" + "=" * 105)
    print(f"{'Run':<14} | {'Epochs':<16} | {'DL [Mpc]':>15} | {'H0 [km/s/Mpc]':>16} | {'n':>8} | {'v0/vp [c]':>10} | {'Rhat':>6} | {'Time[s]':>7}")
    print("-" * 105)

    for tag, kind, p_idx_list in configs:
        case_dir = os.path.join(OUT_DIR, tag)
        os.makedirs(case_dir, exist_ok=True)

        if kind == "hydro":
            model = base.HydroJointGPUModel(datasets, p_idx_list, fixed_n=None, p_mode="fixed", fixed_p=3.0)
            p0 = base.clip_to_bounds(build_hydro_init_indexed(p_idx_list, prev_fs), model)
        else:
            model = base.SharedDLJointGPUModel(datasets, p_idx_list, p_mode="fixed", fixed_p=3.0)
            p0 = base.clip_to_bounds(np.asarray(base.build_shared_init(prev_fs, p_idx_list), dtype=np.float64), model)

        samples, chain_post, elapsed, diag = base.run_two_phase_mcmc(model, p0, tag)
        np.save(os.path.join(case_dir, "joint_samples.npy"), samples)

        med = np.median(samples, axis=0)
        if kind == "hydro":
            th0_s, v0_s, n_s = samples[:, 0], samples[:, 1], samples[:, 2]
            dl_s = (v0_s * base.C_CGS * base.T0_DAYS * 86400.0 / (th0_s * 1e-11)) / base.MPC_TO_CM
            n_stat = base.stat_1d(n_s)
            v_stat = base.stat_1d(v0_s)
            n_str = f"{n_stat['median']:.3f}"
            v_str = f"{v_stat['median']:.4f}"
        else:
            dl_s = samples[:, 0]
            vp_s = samples[:, 2]  # [DL, T', v_phot, v_max, tau0, eta_em, A1, A2]
            n_stat = None
            v_stat = base.stat_1d(vp_s)
            n_str = "   -   "
            v_str = f"{v_stat['median']:.4f}"

        h0_s = dl_to_h0_samples(dl_s, rng)
        dl_stat = base.stat_1d(dl_s)
        h0_stat = base.stat_1d(h0_s)

        # 에포크별 주요 파라미터 및 N29 환산값 저장
        ep_details = {}
        if kind == "hydro":
            th0_m, v0_m, n_m = med[0], med[1], med[2]
            k_m = 2.0 / (n_m - 1.0)
            for m, idx in enumerate(p_idx_list):
                ep = datasets[idx]
                t_rat = ep["days"] / base.T0_DAYS
                off = 3 + 6 * m
                vp_m = v0_m * (t_rat ** (-k_m))
                n29_m = (th0_m ** 2) * (t_rat ** (2.0 * (1.0 - k_m)))
                ep_details[ep["short"]] = {
                    "days": float(ep["days"]),
                    "T_prime_K": float(med[off + 0]),
                    "v_phot_c": float(vp_m),
                    "v_max_c": float(med[off + 1]),
                    "tau0": float(med[off + 2]),
                    "eta_em": float(med[off + 3]),
                    "A1": float(med[off + 4]),
                    "A2": float(med[off + 5]),
                    "N_29": float(n29_m),
                }
        else:
            ep = datasets[p_idx_list[0]]
            t_sec = ep["days"] * 86400.0
            vp_m = med[2]
            n29_m = (((vp_m * base.C_CGS * t_sec) / (med[0] * base.MPC_TO_CM)) ** 2) * 1e22
            ep_details[ep["short"]] = {
                "days": float(ep["days"]),
                "T_prime_K": float(med[1]),
                "v_phot_c": float(vp_m),
                "v_max_c": float(med[3]),
                "tau0": float(med[4]),
                "eta_em": float(med[5]),
                "A1": float(med[6]),
                "A2": float(med[7]),
                "N_29": float(n29_m),
            }

        summary[tag] = {
            "kind": kind,
            "epochs": [datasets[i]["short"] for i in p_idx_list],
            "ndim": int(model.ndim),
            "elapsed_sec": float(elapsed),
            "acc_mean": float(diag.get("acc_mean", np.nan)),
            "rhat_max": float(diag.get("rhat_max", np.nan)),
            "D_L_stat_Mpc": dl_stat,
            "H0_km_s_Mpc": h0_stat,
            "n_idx": n_stat,
            "v_ref_c": v_stat,
            "params_median": {name: float(val) for name, val in zip(model.param_names, med)},
            "epoch_summary": ep_details,
        }

        ep_str = ",".join(datasets[i]["short"] for i in p_idx_list)
        rhat = float(diag.get("rhat_max", np.nan))
        print(
            f"{tag:<14} | {ep_str:<16} | "
            f"{dl_stat['median']:6.2f}+{dl_stat['err_plus']:4.2f}/-{dl_stat['err_minus']:4.2f} | "
            f"{h0_stat['median']:5.2f}+{h0_stat['err_plus']:4.2f}/-{h0_stat['err_minus']:4.2f} | "
            f"{n_str:>8} | {v_str:>10} | {rhat:6.3f} | {elapsed:7.1f}"
        )

        with open(os.path.join(OUT_DIR, "ob1_to_ob4_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

    print("=" * 105)
    print(f"--> 완료! 요약 저장 경로: {OUT_DIR}/ob1_to_ob4_summary.json")


if __name__ == "__main__":
    main()
