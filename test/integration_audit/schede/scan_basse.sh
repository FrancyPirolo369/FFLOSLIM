#!/bin/bash
# W_up a w basse ad alta P: quale manopola la cambia (schede/scan_c.py, un passo senza parte da Sigma(k)).  Da radice di SLIM.  Uso: scan_basse.sh P STATO
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=test/integration_audit
B="WORKERS=10 WMAX=2e5 NTH=300 NW=140 NOMG=32 NWT=56 WT_MAX=200 OMG_MAX=600 NQL=12 NQH=14 QMAX=30 KR=8 NKT=32 WIN_MIN=0 SIG_EMAX=1e7 NUQMAX=1e7 NU=115 NSE=130 NSM=70 SIG_QUAD=simpson"
prova() {
  printf "%-22s " "$1"
  env $B $2 timeout 500 python3 test/integration_audit/schede/scan_c.py "$P" "$S" 2>&1 | tail -1 | cut -c1-92
}
P="$1"; S="$2"
prova "base" ""
prova "NOMG 64" "NOMG=64"
prova "NOMG 128" "NOMG=128"
prova "NU 230" "NU=230"
prova "NSE 260 NSM 140" "NSE=260 NSM=140"
prova "NQL 36" "NQL=36"
prova "NTH 600 NW 280" "NTH=600 NW=280"
prova "delta 1e-5" "DELTA=1e-5"
prova "delta 1e-4" "DELTA=1e-4"
