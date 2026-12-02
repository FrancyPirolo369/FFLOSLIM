#!/bin/bash
# Linea critica a convergenza con la pipeline in frequenze reali, stessa regola a ogni P (ricetta_linea in ricetta.sh).
# COPIA in freq_reali (17 nov 2026): stessa ricetta dell'originale + --sigma-spins-parallel (Sigma dei due spin insieme);
# in questa copia la parte analitica della bolla si calcola solo a |Omega| >= 30 (pairbuild.py).  Tutte e due le cose
# danno gli stessi numeri (test/prove/prova_sigma_parallela.sh, prova_analitica_soglia.py) e tolgono ~16 min a iterazione.
# Le sorgenti si cercano in freq_reali/out; se mancano e ci sono nel bundle (../../out) il collegamento si crea da solo.
# Ogni P riparte dall'ultima iterazione completa della prima sorgente disponibile in ../out; tag P0p75_linv ecc. (TAGSUF per cambiarlo)
# La catena si risottomette da sola fino a TARGET (run.slurm); per fermare una P: scancel -n slim_P0p75_linv
# Uso, da test/:
#   bash launch_linea.sh                  a vuoto: per ogni P dice seme, ramo e cosa lancerebbe
#   DRY=0 bash launch_linea.sh            lancia
#   PLIST="0.75 0.80" DRY=0 bash ...      solo quelle P
#   CONTINUE=1 TARGET=60 DRY=0 bash ...   allunga le run linv gia' esistenti
# Seguire con:  STATUS_GLOB="out/P0p*_linv/loop.log" bash status.sh    oppure  bash quadro.sh
set -euo pipefail
cd "$(dirname "$0")"
source ./ricetta.sh

# P -> sorgenti in ordine di preferenza.  Prima le P alte: sono quelle ancora da decidere.
SEMI=(
  "0.97 P0p97_m67ysgtLO"
  "0.75 P0p75_v30LD P0p75_v30L"
  "0.80 P0p80_v30LD P0p80_v30L"
  "0.85 P0p85_cvugtO"
  "0.90 P0p90_hp10drgtOvs P0p90_hp10drgtO"
  "0.95 P0p95_hp10drsgtL P0p95_hp10drsgt"
  "0.70 P0p70_v30L"
  "0.65 P0p65_v30L"
  "0.60 P0p60_v30L P0p60_d6m"
  "0.50 P0p50_v30L"
  "0.40 P0p40_L6tM P0p40_L6tT"
  "0.30 P0p30_L6tM P0p30_L6tT"
  "0.20 P0p20_L6tM P0p20_L6tT"
  "0.10 P0p10_L6tM P0p10_L6tT"
)

for riga in "${SEMI[@]}"; do
  read -r P sorgenti <<< "$riga"
  if [ -n "${PLIST:-}" ] && ! echo " $PLIST " | grep -q " $P "; then continue; fi
  scelta=""
  for s in $sorgenti; do
    if [ ! -e ../out/"$s" ] && [ -d ../../out/"$s" ]; then mkdir -p ../out && ln -s ../../out/"$s" ../out/"$s"; fi
    if ls ../out/"$s"/iter*/next_cubes/A_komega_spindown_iter*.npz > /dev/null 2>&1; then scelta="$s"; break; fi
  done
  if [ -z "$scelta" ]; then
    echo "  P $P: NESSUNA sorgente con cube fra: $sorgenti"
    continue
  fi
  R="$(ricetta_linea "$P")"
  case "$R" in
    *"--thouless-q-mode global-max"*) ;;
    *) echo "ERRORE: ricetta_linea $P senza global-max: ricetta.sh non aggiornato?" >&2; exit 1 ;;
  esac
  echo "  P $P: ramo $(ramo_finale "$P")"
  RECIPE="$R --sigma-spins-parallel" EXTRA="${EXTRA:-}" SOURCES="$scelta" SUFFIX="${TAGSUF:-linv}" TARGET="${TARGET:-40}" CPUS=56 CONTINUE="${CONTINUE:-0}" \
    SLURM_SCRIPT=run.slurm SBATCH_EXTRA="--partition=m1,m2,m3,m4,m5,m6,m7" DRY="${DRY:-1}" ./submit_highP_rs.sh | grep -v "^ricetta:" || true
done
echo "seguire con:  STATUS_GLOB=\"out/P0p*_${TAGSUF:-linv}/loop.log\" bash status.sh"
