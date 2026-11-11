#!/bin/bash
# Ciclo nuovo in Matsubara (sct_poli.py): un job per P, catena automatica.  Da test/:
#   bash launch_poli.sh                                   a vuoto: dice cosa lancerebbe
#   DRY=0 PLIST="0.20 0.70" bash launch_poli.sh            parte dagli stati M<P>w3 (o M<P>w se w3 non c'e')
#   DRY=0 SUF=poliK PLIST="0.80" KR=32 NKT=44 QMAX=60 NQH=20 WT_MAX=2000 NWT=70 bash launch_poli.sh   P alta, campo in k esteso
#   DRY=0 DA=poli SUF=poliL PLIST="0.20" bash launch_poli.sh     parte dallo stato finale di un'altra storia (M<P><DA>.npz)
# Seguire con: bash quadro_poli.sh
set -euo pipefail
cd "$(dirname "$0")"
PLIST="${PLIST:-0.20 0.70}"
R=../out/report_20261103/mini_sct
mkdir -p logs
for P in $PLIST; do
  if [ -n "${DA:-}" ]; then S="$R/M${P}${DA}.npz"; else S="$R/M${P}w3.npz"; [ -s "$S" ] || S="$R/M${P}w.npz"; fi
  [ -s "$S" ] || { echo "  P $P: nessuno stato di partenza, salto"; continue; }
  if [ "${DRY:-1}" = 1 ]; then echo "  DRY: P $P da $S, SUF ${SUF:-poli}"; continue; fi
  sbatch --partition=m1,m2,m3,m4,m5,m6,m7 --job-name=sct_poli --export=ALL sct_poli.slurm "$P" "out/report_20261103/mini_sct/$(basename "$S")" "${SUF:-poli}"
done
