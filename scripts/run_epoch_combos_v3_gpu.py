#!/usr/bin/env python3
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
import run_hydro_nfree_tkeats_v3_patched_gpu as base

OUT_DIR = os.path.join(os.getcwd(), "output_results", "Epoch_Combos_v3_GPU")
os.makedirs(OUT_DIR, exist_ok=True)

def build_hydro_init_indexed(p_idx_list, prev_fs=None):
    """p_idx_list에 맞춰 전역(theta0, v0, n) + 에포크별 6파라미터 초기값을 정확히 조립"""
    full = np.asarray(base.build_hydro_init(prev_fs, None, "fixed"), dtype=np.float64)
    # full = [theta0, v0, n, ep0(6), ep1(6), ep2(6), ep3(6)]
    vec = [full[0], full[1], full[2]]
    for idx in p_idx_list:
        s = 3 + 6 * idx
        vec.extend(full[s:s + 6].tolist())
    return np.asarray(vec, dtype=np.float64)

def build_shared_init_indexed(p_idx_list, prev_fs=None):
    """단독 피팅(SharedDLJointGPUModel)용 초기값 조립: [DL] + ep(7)"""
    vec = np.asarray(base.build_shared_init(prev_fs, p_idx_list), dtype=np.float64)
    return vec

def main():
    rng = np.random.default_rng(2026)
    datasets = []
    for p in base.PHASES:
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

    # 비교할 9개 조합 (단독 4개 + 결합 5개)
    configs = [
        ("Single_OB1",     "shared", [0]),
        ("Single_OB2",     "shared", [1]),
        ("Single_OB3",     "shared", [2]),
        ("Single_OB4",     "shared", [3]),
        ("Joint_12",       "hydro",  [0, 1]),
        ("Joint_34",       "hydro",  [2, 3]),
        ("Joint_123",      "hydro",  [0, 1, 2]),
        ("Joint_134",      "hydro",  [0, 2, 3]),
        ("Joint_1234",     "hydro",  [0, 1, 2, 3]),
    ]

    summary_rows = {}
    for tag, kind, p_idx_list in configs:
        print(f"\n========== [{tag}] ({kind}, epochs={p_idx_list}) ==========")
        case_dir = os.path.join(OUT_DIR, tag)
        os.makedirs(case_dir, exist_ok=True)

        if kind == "hydro":
            model = base.HydroJointGPUModel(datasets, p_idx_list, fixed_n=None, p_mode="fixed", fixed_p=3.0)
            p0 = base.clip_to_bounds(build_hydro_init_indexed(p_idx_list, prev_fs), model)
        else:
            model = base.SharedDLJointGPUModel(datasets, p_idx_list, p_mode="fixed", fixed_p=3.0)
            p0 = base.clip_to_bounds(build_shared_init_indexed(p_idx_list, prev_fs), model)

        samples, chain_post, elapsed, diag = base.run_two_phase_mcmc(model, p0, tag)
        np.save(os.path.join(case_dir, "joint_samples.npy"), samples)
        med = np.median(samples, axis=0)

        # 핵심 요약값 추출
        row = {
            "kind": kind,
            "epochs": [base.PHASES[i]["short"] for i in p_idx_list],
            "ndim": int(model.ndim),
            "elapsed_sec": float(elapsed),
            "acc_mean": float(diag.get("acc_mean", np.nan)),
            "rhat_max": float(diag.get("rhat_max", np.nan)),
            "params_median": {name: float(val) for name, val in zip(model.param_names, med)},
        }

        if kind == "hydro":
            th0_s, v0_s, n_s = samples[:, 0], samples[:, 1], samples[:, 2]
            dl_stat = (v0_s * base.C_CGS * base.T0_DAYS * 86400.0 / (th0_s * 1e-11)) / base.MPC_TO_CM
            row["D_L_stat_Mpc"] = base.stat_1d(dl_stat)
            row["n_idx"] = base.stat_1d(n_s)
            row["v0_c"] = base.stat_1d(v0_s)
        else:
            dl_stat = samples[:, 0]
            row["D_L_stat_Mpc"] = base.stat_1d(dl_stat)

        summary_rows[tag] = row
        with open(os.path.join(OUT_DIR, "epoch_combos_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary_rows, f, indent=2, ensure_ascii=False)

    print(f"\n--> 전체 완료! 결과: {OUT_DIR}/epoch_combos_summary.json")

if __name__ == "__main__":
    main()
