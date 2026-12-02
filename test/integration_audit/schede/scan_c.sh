#!/bin/bash
# Scansione delle manopole numeriche su dW_up/w (schede/scan_c.py), una alla volta.  Da radice di SLIM.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=test/integration_audit
B="WORKERS=10 NTH=300 NW=110 NOMG=32 NWT=28 WT_MAX=200 OMG_MAX=600 NQL=12 NQH=14 QMAX=30 KR=8 NKT=16 WIN_MIN=0 SIG_EMAX=1e7 NUQMAX=1e7 NU=115 NSE=130 NSM=70 SIG_QUAD=simpson"
S=out/report_20261103/mini_sct/da_pipeline/pipe0.90_k8.npz
echo "                           w =     8      18      41      90     200"
prova() {
  printf "%-26s " "$1"
  env $B $2 timeout 600 python3 test/integration_audit/schede/scan_c.py 0.90 $S $3 2>&1 | tail -1
}
prova "base" ""
prova "NOMG 64" "NOMG=64"
prova "NU 230" "NU=230"
prova "NSE 260 NSM 140" "NSE=260 NSM=140"
prova "QMAX 60 NQH 24" "QMAX=60 NQH=24"
prova "OMG_MAX 6000" "OMG_MAX=6000 NOMG=40"
prova "W partner decade" "" 1
prova "G_OC 100" "G_OC=100"
prova "NTH NW fitti" "NTH=600 NW=220"
