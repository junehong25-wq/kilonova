#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
config/settings.py
물리 상수(SI/CGS), NIST LTE Sr II 삼중항 원자 비중, X-shooter 마스킹 대역 및
AT2017gfo 10개 에포크(+1.43d ~ +10.40d) 10차원 파라미터(Jitter sig_sys 포함) 설정
"""

from scipy import constants

H_PLANCK_SI = constants.h
C_SPEED_SI = constants.c
K_BOLTZ_SI = constants.k

C_CGS = constants.c * 100.0
H_PLANCK = constants.h * 1e7
K_BOLTZ = constants.k * 1e7
MPC_TO_CM = 3.085677581491367e24

# Sr II 4d^2D - 5p^2P^o 근적외선 삼중항 정지 파장 [Å] 및 정확한 NIST LTE 상대 강도 (1.0 : 8.1 : 4.7)
LAM_SR_10036_AA = 10036.65
LAM_SR_10327_AA = 10327.311
LAM_SR_10914_AA = 10914.887
SR_TRIPLET_WEIGHTS = (1.0 / 13.8, 8.1 / 13.8, 4.7 / 13.8)
SR_TRIPLET_EMIT_WEIGHTS = (0.12, 1.00, 0.15)

# 근적외선(NIR) 방출 초과 대역 중심 및 폭 [Å]
CEN1_AA, SIG1_AA = 15500.0, 580.0
CEN2_AA, SIG2_AA = 20200.0, 800.0

# 지구 대기 텔루릭 흡수대 및 VLT/X-shooter UVB-VIS / VIS-NIR 암 접합부 [Å]
TELLURIC_BANDS_AA = [
    (13100.0, 14400.0),
    (17550.0, 19200.0),
]
ARTIFACT_BANDS_AA = [
    (5330.0, 5740.0),
    (9920.0, 10150.0),
]

# 모은하 NGC 4993 우주론적 적색편이 (BORG 특이속도 보정, Mukherjee+2021 / Sneppen+2023a)
Z_COSMIC_MEAN = 0.00986
Z_COSMIC_ERR = 0.00049
Q0_DECEL = -0.53

# EPM 광도거리 체계 오차 예산 (분수 불확실성)
SYS_FLUX_CAL_DL_FRAC = 0.015    # 3% 플럭스 교정 -> 각반경 1.5%
SYS_EXTINCTION_DL_FRAC = 0.0125 # 2.5% E(B-V) 소광 -> 각반경 1.25%
SYS_ASPHERICITY_DL_FRAC = 0.020 # 2.0% 초기 비구형성 상한 (Sneppen+2023a)
SYS_TOTAL_DL_FRAC = (SYS_FLUX_CAL_DL_FRAC**2 + SYS_EXTINCTION_DL_FRAC**2 + SYS_ASPHERICITY_DL_FRAC**2) ** 0.5

# MCMC 하이퍼파라미터
N_WALKERS = 128
N_STEPS = 16000
BURN_IN = 8000
THIN_STEP = 10

PARAM_NAMES = ["T_prime", "N_29", "vmax", "vphot", "tau", "trans", "ve", "amp1", "amp2", "sig_sys"]
LATEX_LABELS = [
    r"$T'\ [\mathrm{K}]$", r"$N_{29}$", r"$v_{\max}\ [c]$", r"$v_{\mathrm{phot}}\ [c]$",
    r"$\tau_0$", r"$\mathrm{trans}$", r"$v_e\ [c]$", r"$A_1$", r"$A_2$", r"$\sigma_{\mathrm{sys}}$"
]

# 파라미터 순서: [T_prime, N_29, vmax, vphot, tau, trans, ve, amp1, amp2, sig_sys]
PHASES_CONFIG = [
    {
        "label": "Phase +1.43d (OB1)", "days": 1.427, "filename": "OB1_1.43d.dat", "is_photospheric": True,
        "url": "https://sid.erda.dk/share_redirect/df1fMhon6Z/dereddened%2Bderedshifted_spectra/AT2017gfo_ENGRAVE_v1.0_XSHOOTER_MJD-57983.969_Phase%2B1.43d_deredz.dat",
        "init_guess": [4450.0, 0.680, 0.415, 0.275, 1.80, 0.020, 0.075, 0.110, 0.360, 0.035],
        "bounds": [(3700.0, 5800.0), (0.30, 1.30), (0.30, 0.44), (0.14, 0.35), (0.10, 8.00), (0.00, 1.20), (0.020, 0.120), (0.00, 0.60), (0.00, 0.90), (0.005, 0.25)],
    },
    {
        "label": "Phase +2.42d (OB2)", "days": 2.417, "filename": "OB2_2.42d.dat", "is_photospheric": True,
        "url": "https://sid.erda.dk/share_redirect/df1fMhon6Z/dereddened%2Bderedshifted_spectra/AT2017gfo_ENGRAVE_v1.0_XSHOOTER_MJD-57984.969_Phase%2B2.42d_deredz.dat",
        "init_guess": [3450.0, 1.150, 0.380, 0.205, 0.85, 0.650, 0.080, 0.120, 0.240, 0.020],
        "bounds": [(2800.0, 4400.0), (0.55, 2.40), (0.24, 0.55), (0.09, 0.30), (0.05, 6.00), (0.00, 6.00), (0.020, 0.120), (0.00, 0.70), (0.00, 0.90), (0.003, 0.25)],
    },
    {
        "label": "Phase +3.41d (OB3)", "days": 3.413, "filename": "OB3_3.41d.dat", "is_photospheric": True,
        "url": "https://sid.erda.dk/share_redirect/df1fMhon6Z/dereddened%2Bderedshifted_spectra/AT2017gfo_ENGRAVE_v1.0_XSHOOTER_MJD-57985.974_Phase%2B3.41d_deredz.dat",
        "init_guess": [2880.0, 1.480, 0.285, 0.185, 0.80, 2.200, 0.080, 0.240, 0.450, 0.025],
        "bounds": [(2400.0, 3700.0), (0.75, 3.00), (0.20, 0.48), (0.07, 0.26), (0.05, 6.00), (0.05, 14.0), (0.020, 0.120), (0.00, 0.90), (0.00, 1.10), (0.003, 0.25)],
    },
    {
        "label": "Phase +4.40d (OB4)", "days": 4.403, "filename": "OB4_4.40d.dat", "is_photospheric": True,
        "url": "https://sid.erda.dk/share_redirect/df1fMhon6Z/dereddened%2Bderedshifted_spectra/AT2017gfo_ENGRAVE_v1.0_XSHOOTER_MJD-57986.974_Phase%2B4.40d_deredz.dat",
        "init_guess": [2660.0, 1.600, 0.245, 0.160, 0.45, 8.500, 0.070, 0.310, 0.480, 0.045],
        "bounds": [(2150.0, 3400.0), (0.80, 3.40), (0.17, 0.44), (0.05, 0.24), (0.03, 5.00), (0.20, 28.0), (0.020, 0.120), (0.00, 1.10), (0.00, 1.30), (0.003, 0.25)],
    },
    {
        "label": "Phase +5.40d (OB5)", "days": 5.400, "filename": "OB5_5.40d.dat", "is_photospheric": False,
        "url": "https://sid.erda.dk/share_redirect/df1fMhon6Z/dereddened%2Bderedshifted_spectra/AT2017gfo_ENGRAVE_v1.0_XSHOOTER_MJD-57987.980_Phase%2B5.40d_deredz.dat",
        "init_guess": [2750.0, 1.300, 0.255, 0.155, 0.40, 6.000, 0.085, 0.300, 0.700, 0.065],
        "bounds": [(1950.0, 3500.0), (0.25, 3.00), (0.15, 0.40), (0.05, 0.23), (0.02, 5.00), (0.20, 24.0), (0.020, 0.22), (0.00, 1.50), (0.00, 1.60), (0.005, 0.25)],
    },
    {
        "label": "Phase +6.40d (OB6)", "days": 6.400, "filename": "OB6_6.40d.dat", "is_photospheric": False,
        "url": "https://sid.erda.dk/share_redirect/df1fMhon6Z/dereddened%2Bderedshifted_spectra/AT2017gfo_ENGRAVE_v1.0_XSHOOTER_MJD-57988.990_Phase%2B6.40d_deredz.dat",
        "init_guess": [2580.0, 1.350, 0.245, 0.145, 0.65, 2.200, 0.085, 0.300, 0.900, 0.070],
        "bounds": [(1850.0, 3500.0), (0.15, 2.60), (0.14, 0.38), (0.05, 0.22), (0.02, 5.00), (0.05, 24.0), (0.012, 0.22), (0.00, 1.80), (0.00, 2.00), (0.005, 0.25)],
    },
    {
        "label": "Phase +7.40d (OB7)", "days": 7.400, "filename": "OB7_7.40d.dat", "is_photospheric": False,
        "url": "https://sid.erda.dk/share_redirect/df1fMhon6Z/dereddened%2Bderedshifted_spectra/AT2017gfo_ENGRAVE_v1.0_XSHOOTER_MJD-57990.000_Phase%2B7.40d_deredz.dat",
        "init_guess": [2650.0, 1.000, 0.235, 0.130, 0.50, 0.900, 0.085, 0.250, 1.150, 0.075],
        "bounds": [(1750.0, 3500.0), (0.05, 2.20), (0.13, 0.36), (0.04, 0.21), (0.01, 4.50), (0.03, 25.0), (0.012, 0.22), (0.00, 2.20), (0.00, 2.50), (0.005, 0.25)],
    },
    {
        "label": "Phase +8.40d (OB8)", "days": 8.400, "filename": "OB8_8.40d.dat", "is_photospheric": False,
        "url": "https://sid.erda.dk/share_redirect/df1fMhon6Z/dereddened%2Bderedshifted_spectra/AT2017gfo_ENGRAVE_v1.0_XSHOOTER_MJD-57991.000_Phase%2B8.40d_deredz.dat",
        "init_guess": [2800.0, 0.500, 0.230, 0.120, 0.50, 0.700, 0.085, 0.280, 1.300, 0.080],
        "bounds": [(1650.0, 3500.0), (0.02, 1.80), (0.12, 0.35), (0.04, 0.20), (0.01, 4.00), (0.03, 28.0), (0.012, 0.22), (0.00, 2.60), (0.00, 3.00), (0.005, 0.25)],
    },
    {
        "label": "Phase +9.40d (OB9)", "days": 9.400, "filename": "OB9_9.40d.dat", "is_photospheric": False,
        "url": "https://sid.erda.dk/share_redirect/df1fMhon6Z/dereddened%2Bderedshifted_spectra/AT2017gfo_ENGRAVE_v1.0_XSHOOTER_MJD-57992.000_Phase%2B9.40d_deredz.dat",
        "init_guess": [2500.0, 0.500, 0.225, 0.120, 0.60, 0.600, 0.085, 0.180, 1.550, 0.085],
        "bounds": [(1550.0, 3500.0), (0.01, 1.50), (0.11, 0.34), (0.04, 0.20), (0.01, 4.00), (0.03, 30.0), (0.012, 0.22), (0.00, 3.00), (0.00, 3.50), (0.005, 0.25)],
    },
    {
        "label": "Phase +10.40d (OB10)", "days": 10.400, "filename": "OB10_10.40d.dat", "is_photospheric": False,
        "url": "https://sid.erda.dk/share_redirect/df1fMhon6Z/dereddened%2Bderedshifted_spectra/AT2017gfo_ENGRAVE_v1.0_XSHOOTER_MJD-57993.000_Phase%2B10.40d_deredz.dat",
        "init_guess": [2250.0, 0.600, 0.210, 0.110, 0.55, 0.650, 0.085, 0.050, 1.650, 0.085],
        "bounds": [(1450.0, 3500.0), (0.005, 1.20), (0.10, 0.33), (0.03, 0.19), (0.005, 4.00), (0.03, 32.0), (0.012, 0.22), (0.00, 3.50), (0.00, 4.00), (0.005, 0.25)],
    },
]
