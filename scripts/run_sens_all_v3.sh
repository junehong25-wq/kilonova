#!/usr/bin/env bash
set -euo pipefail
cd ~/kilonova

echo "[$(date)] 시작: ell=0.8"
python -u scripts/run_hydro_v3_sens_ell08.py

echo "[$(date)] 시작: ell=1.2"
python -u scripts/run_hydro_v3_sens_ell12.py

echo "[$(date)] 시작: tellmask"
python -u scripts/run_hydro_v3_sens_tellmask.py

echo "[$(date)] v3 민감도 스위트 전체 완료"
