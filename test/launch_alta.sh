#!/bin/bash
# Linea Matsubara ad alta P, con finestra del massimo aperta fino a Q = 0 e tagli larghi.  Da test/:
#   bash launch_alta.sh                  prima volta, tutte le P: riparte da zero (gli stati vecchi diventano .vecchio)
#   bash launch_alta.sh continua         riprende dagli stati salvati, se un job e' scaduto
#   ALPHA=0.25 bash launch_alta.sh nuovo "0.55 0.60"      solo queste P, da zero, con mescolamento piu' dolce
E="ALL,STOP_TOL=0.001,NIT=60,WT_MAX=200,OMG_MAX=600,SIG_EMAX=700,NUQMAX=700,NU=85,NSE=90,QMAX=15,NQH=10,KR=1.5,WIN_MIN=0,NQL=12,NWT=28,NOMG=32"
[ -n "${ALPHA:-}" ] && E="$E,ALPHA=$ALPHA"
[ "${1:-}" = continua ] || E="$E,FRESH=1,FRESH_LOCALE=1"
if [ -n "${2:-}" ]; then GRUPPI=("$2"); else GRUPPI=("0.65 0.75" "0.70 0.80" "0.85 0.90" "0.95"); fi
for g in "${GRUPPI[@]}"; do
  sbatch --partition=m1,m2,m3,m4,m5,m6,m7 --job-name=sct_alta --export="$E" sct_linea.slurm $g
done
