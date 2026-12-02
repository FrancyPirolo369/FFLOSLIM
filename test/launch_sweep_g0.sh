#!/bin/bash
# Spazzata in polarizzazione a g = 0 FISSO, dal lato normale della linea critica (2026-11-02): precursori nella DOS.
#
# g = ln(1/kF a) = 0  ->  shift congelato = -(ln2/2)/(4 pi) = -0.02757945 (g = -4 pi shift - ln2/2), --pair-shift-fixed:
# niente pin di Thouless; la distanza dalla criticita' la misura ogni iterazione (shift fisso meno il massimo di
# ReGamma^-1(Q, 0) della tabella).  g = 0 taglia la linea a P_c ~ 0.406 (fra 0.40 d1e6x, g_c -0.029, e 0.50 v30L, 0.447;
# incerto di ~0.006 perche' il punto 0.40 e' della ricetta precedente):
#   P 0.41 / 0.42 / 0.44 / 0.47 / 0.50 / 0.55  ->  distanza ~2e-3 / 6e-3 / 1.3e-2 / 2.4e-2 / 3.6e-2 / 4.6e-2.
#   0.41 e' a rischio: se g_c(0.41) < 0 e' gia' oltre la linea (si vede alla prima iterazione).
# Ricetta: quella univoca (ricetta.sh) con l'estensione Lambda 13 dei punti 0.50/0.60 (P0p50_v30L, P0p60_v30L).
# Semi: ultimo stato della P0p50_v30L portato a ogni P con test/reseed_regrid.py, in
# ../out/seeds_sweep_g0/<run>/iter000/next_cubes; qui diventano run sorgente in ../out/ con un link simbolico.
# Uso, da test/ su ophfe1:   bash launch_sweep_g0.sh            (a vuoto)
#                            DRY=0 bash launch_sweep_g0.sh      (lancia)
#                            CONTINUE=1 TARGET=12 DRY=0 bash launch_sweep_g0.sh   (allunga)
set -euo pipefail
cd "$(dirname "$0")"
source ./ricetta.sh
EXT="--bubble-lambda 13 --p-nodes 235 --omega-tail-max 520 --w-update-min -500 --w-update-max 500 --sigma-nomega 370"
SHIFT="${SHIFT:--0.02757945}"
RUNS="${RUNS:-P0p41_sg0 P0p42_sg0 P0p44_sg0 P0p47_sg0 P0p50_sg0 P0p55_sg0}"
for r in $RUNS; do
  if [ ! -e "../out/$r" ]; then
    [ -d "../out/seeds_sweep_g0/$r" ] || { echo "manca ../out/seeds_sweep_g0/$r"; exit 1; }
    ln -s "seeds_sweep_g0/$r" "../out/$r"
  fi
done
RECIPE="$(ricetta) $EXT --pair-shift-fixed $SHIFT" SOURCES="$RUNS" SUFFIX="${SUFFIX:-g0}" TARGET="${TARGET:-8}" \
  CPUS="${CPUS:-56}" SLURM_SCRIPT=run.slurm DRY="${DRY:-1}" ./submit_highP_rs.sh | grep -v "^ricetta:"
echo "seguire con:  STATUS_GLOB=\"out/P0p*_g0/loop.log\" bash status.sh"
