#!/usr/bin/env bash
set -euo pipefail
cd ~/kilonova

echo "[$(date)] 시작: SOAR+Gemini vs X-shooter v3 외부 교차검증"
python -u scripts/fit_soar_gemini_vs_xshooter_v3.py

echo "[$(date)] 시작: Hydro TK-EATS v3 2-epoch (OB1+OB2) 대조군 MCMC"
python -u scripts/run_hydro_v3_sens_2ep.py

echo "[$(date)] 외부 교차검증 + 2-에포크 대조군 전체 완료"
