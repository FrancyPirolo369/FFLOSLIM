#!/bin/bash
# Lancio con la ricetta UNIVOCA (2026-10-26).  La ricetta viene da test/ricetta.sh (unica copia); il seme di ogni run e'
# l'ultima iterazione completa della run sorgente (stessa P, niente regrid), via submit_highP_rs.sh.
# Variabili:
#   SOURCES   run sorgente in ../out/ (obbligatorio), es. "P0p98_m68y P0p97_m67y"
#   TAGSUF    suffisso del tag nuovo (default u): P0p98_m68y -> P0p98_m68yu
#   TARGET    iterazioni (default 1: un passo, prova del codice nuovo)
#   CLUSTER   leonardo (default: run_leonardo.slurm, 112 cpu) | ophfe1 (run.slurm, 56 cpu); CPUS per cambiare i core
#   ALPHA     mescolamento al posto di quello della ricetta (0.4): cambia la strada, non il punto fisso
#   DRY       1 (default) stampa e basta; 0 lancia.  CONTINUE=1 allunga run esistenti fino a TARGET.
# Uso, da test/:
#   SOURCES="P0p98_m68y" bash launch_univoca.sh                     (prova a vuoto)
#   SOURCES="P0p98_m68y" DRY=0 bash launch_univoca.sh               (un passo)
#   CONTINUE=1 TARGET=8 SOURCES="P0p98_m68y" DRY=0 bash launch_univoca.sh
set -euo pipefail
cd "$(dirname "$0")"
source ./ricetta.sh
REC="$(ricetta)"
if [ -n "${ALPHA:-}" ]; then REC="${REC/--alpha 0.4 /--alpha $ALPHA }"; fi
case "${CLUSTER:-leonardo}" in
  leonardo) SL=run_leonardo.slurm; C="${CPUS:-112}" ;;
  ophfe1)   SL=run.slurm;          C="${CPUS:-56}" ;;
  *) echo "CLUSTER = leonardo | ophfe1" >&2; exit 1 ;;
esac
for s in ${SOURCES:?serve SOURCES, es. SOURCES=\"P0p98_m68y\"}; do
  RECIPE="$REC" SOURCES="$s" SUFFIX="${s#*_}${TAGSUF:-u}" TARGET="${TARGET:-1}" CPUS="$C" SLURM_SCRIPT="$SL" \
    DRY="${DRY:-1}" ./submit_highP_rs.sh | grep -v "^ricetta:"
done
echo "seguire con:  STATUS_GLOB=\"out/P0p*_*${TAGSUF:-u}/loop.log\" bash status.sh"
