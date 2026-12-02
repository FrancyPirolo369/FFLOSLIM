#!/bin/bash
# Densita' w contro w3: un passo dallo stato M<P>w (fermo, densita' come la pipeline) con la quadratura di dPi della linea w, di w3,
# e di w3 con un gruppo di manopole riportato al valore di w.  Le uscite si confrontano in locale con schede/dens_passo.py.
# Uso (da test/): P=0.70 bash launch_passo.sh     (DRY=1 per vedere i comandi)
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs ../out/report_20261103/mini_sct/passi
P="${P:-0.70}"
R=out/report_20261103/mini_sct
# ogni variante per esteso (niente chiavi ripetute in --export)
declare -A V=(
  [w]="NW=140,NWD=70,DPI_W=50,DPI_WMIN=1e-11,NKC=30,NKC_DN=0,NTHK=80"
  [w3]="NW=280,NWD=186,DPI_W=500,DPI_WMIN=1e-9,NKC=90,NKC_DN=30,NTHK=40"
  [w3_NW140]="NW=140,NWD=186,DPI_W=500,DPI_WMIN=1e-9,NKC=90,NKC_DN=30,NTHK=40"
  [w3_nodiw]="NW=280,NWD=70,DPI_W=50,DPI_WMIN=1e-11,NKC=90,NKC_DN=30,NTHK=40"
  [w3_kc]="NW=280,NWD=186,DPI_W=500,DPI_WMIN=1e-9,NKC=30,NKC_DN=0,NTHK=40"
  [w3_ang]="NW=280,NWD=186,DPI_W=500,DPI_WMIN=1e-9,NKC=90,NKC_DN=0,NTHK=80"
)
for v in w w3 w3_NW140 w3_nodiw w3_kc w3_ang; do
  c="sbatch --partition=m1,m2,m3,m4,m5,m6,m7 --export=ALL,${V[$v]} passo_mats.slurm $P $R/M${P}w.npz $R/passi/passo_${P}_$v.npz"
  if [ "${DRY:-0}" = 1 ]; then echo "$c"; else $c; fi
done
