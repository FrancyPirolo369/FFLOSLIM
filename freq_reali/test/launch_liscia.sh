#!/bin/bash
# Lancio con la RICETTA LISCIA (16 nov 2026, freq_reali): opzioni da test/ricetta.sh (ricetta_liscia P = ricetta della linea,
# pin sul massimo globale, + riga statica liscia), il ramo in Lambda lo sceglie
# la P letta dal nome della run sorgente (P0p30_x -> 0.30 -> ramo basso, P0p775_x -> 0.775 -> ramo alto).  Il seme di ogni
# run e' l'ultima iterazione completa della run sorgente in ../out/ (submit_highP_rs.sh).
# Variabili:
#   SOURCES   run sorgente in ../out/ (obbligatorio); un seme preparato in locale va prima collegato in ../out/
#   TAGSUF    suffisso del tag nuovo (default S): P0p30_L6tM -> P0p30_L6tMS
#   EXTRA     manopole in piu' (senza virgole), es. EXTRA="--phi-pk-gl 3"
#   TARGET    iterazioni (default 10);  CONTINUE=1 allunga run esistenti fino a TARGET
#   CLUSTER   ophfe1 (default: run.slurm, 56 cpu, solo partizioni matrix non riservate) | leonardo (run_leonardo.slurm, 112)
#   CPUS, SBATCH_EXTRA per cambiare core e opzioni sbatch;  DRY 1 (default) stampa e basta, 0 lancia
# Uso, da test/:
#   SOURCES="P0p30_L6t P0p90_hp10drgtO" bash launch_liscia.sh            (a vuoto: dice ramo e tag di ogni run)
#   SOURCES="P0p30_L6t P0p90_hp10drgtO" DRY=0 bash launch_liscia.sh      (lancia)
set -euo pipefail
cd "$(dirname "$0")"
source ./ricetta.sh
case "${CLUSTER:-ophfe1}" in
  # ophfe1: con la sola --constraint=matrix i job finiscono anche su gpu00-03; --exclude li blocca (BadConstraints)
  ophfe1)   SL=run.slurm;          C="${CPUS:-56}";  X="${SBATCH_EXTRA---partition=m1,m2,m3,m4,m5,m6,m7,m11}" ;;
  leonardo) SL=run_leonardo.slurm; C="${CPUS:-112}"; X="${SBATCH_EXTRA:-}" ;;
  *) echo "CLUSTER = ophfe1 | leonardo" >&2; exit 1 ;;
esac
for s in ${SOURCES:?serve SOURCES, es. SOURCES=\"P0p30_L6t\"}; do
  P=$(p_dal_nome "$s")
  echo "  $s: P = $P, ramo $(ramo_finale "$P")"
  RECIPE="$(ricetta_liscia "$P")" EXTRA="${EXTRA:-}" SOURCES="$s" SUFFIX="${s#*_}${TAGSUF:-S}" TARGET="${TARGET:-10}" CPUS="$C" \
    SLURM_SCRIPT="$SL" SBATCH_EXTRA="$X" DRY="${DRY:-1}" ./submit_highP_rs.sh | grep -v "^ricetta:"
done
echo "seguire con:  STATUS_GLOB=\"out/P0p*_*${TAGSUF:-S}/loop.log\" bash status.sh"
