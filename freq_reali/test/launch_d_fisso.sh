#!/bin/bash
# Stati NORMALI in frequenze reali a distanza FISSATA dalla criticita' (18 nov 2026, freq_reali): pin sul massimo con
# --delta d (d >> 1e-6), Gamma^-1 = Gamma_raw^-1 - max_Q ReGamma_raw^-1(Q, 0) - d, d fisso per tutta la run.  A convergenza e'
# la soluzione normale al coupling g(d) = -4 pi (shift + d) - ln2/2 (shift = "shift=" del loop.log, senza d); stabile (d non puo'
# scendere sotto zero), al contrario dello shift fisso (run g40: la Sigma del seme critico si rilassa e scavalca la linea).
# I d vengono da Matsubara (storie poliZp0p088 / poliD): sono quelli che danno g = 0.0877.  Ogni run si ferma a convergenza
# (--stop-tol).  Serve per la N(omega) vera dello stato normale e per il confronto con Matsubara allo stesso d.
# Seme di ogni punto: l'ultimo stato della sua sorgente (terzo campo di TERNE) portato alla P del punto e rivestito alle
# righe alte; lo fa il job stesso alla prima partenza (RESEED_P in run.slurm: sul login non c'e' python).  Sorgenti: la 0.40
# critica (L6tM) solo per 0.42 e 0.45; da 0.50 in su lo stato critico alla STESSA P.  Portare la 0.40 piu' su da' cube con la
# densita' del minoritario sbagliata (+10% a 0.50, +33% a 0.60, +69% a 0.70, +354% a 0.90: prova del 18 nov), lo stato
# critico alla stessa P sta entro 2% (Sigma di un g piu' forte, che si rilassa allontanandosi dalla linea).
# Ricetta: ricetta_linea della P del punto (Lambda 13 da 0.45 in su, Lambda 6 sotto) + --sigma-spins-parallel.
#
# Variabili:  G (default 0.08772 = g_c(0.40) di Matsubara poliKL)
#             SUF (suffisso dei tag, default dfix)   TARGET (tetto, 30)
#             STOP_TOL (3e-3)  CPUS (56)  DRY (1 = a vuoto)
# Uso, da test/ su ophfe1:  bash launch_d_fisso.sh     poi     DRY=0 bash launch_d_fisso.sh
# Seguire:  grep -h "PAIR:\|CONVERGENZA" ../out/P0p*_dfix/loop.log
# Solo bash.
set -euo pipefail
cd "$(dirname "$0")"
source ./ricetta.sh
TERNE="${TERNE:-0.70:2.03e-3:P0p70_v30L 0.80:4.36e-3:P0p80_v30L 0.90:7.51e-3:P0p90_hp10drgtO}"
SUF="${SUF:-dfix}"
TARGET="${TARGET:-30}"
STOP_TOL="${STOP_TOL:-3e-3}"
X="${SBATCH_EXTRA---partition=m1,m2,m3,m4,m5,m6,m7}"
for terna in $TERNE; do
  IFS=: read -r P D SORGENTE <<< "$terna"
  TAG="P${P/./p}_${SUF}"
  if [ -d ../out/"$TAG" ]; then echo "  P $P: ../out/$TAG esiste gia', salto"; continue; fi
  if [ ! -e ../out/"$SORGENTE" ]; then
    if [ -d ../../out/"$SORGENTE" ]; then mkdir -p ../out && ln -s ../../out/"$SORGENTE" ../out/"$SORGENTE"
    else echo "  P $P: manca la sorgente $SORGENTE, salto"; continue; fi
  fi
  up="" down="" it=""
  # IT_SORGENTE (23 nov): seme dall'iterazione NNN della sorgente (es. 015) invece che dall'ultima completa
  for nc in $(ls -d ../out/"$SORGENTE"/iter${IT_SORGENTE:-*}/next_cubes 2>/dev/null | sort -r); do
    u=$(ls "$nc"/A_komega_spinup_iter*.npz 2>/dev/null | head -1 || true)
    d=$(ls "$nc"/A_komega_spindown_iter*.npz 2>/dev/null | head -1 || true)
    if [ -n "$u" ] && [ -n "$d" ] && [ -s "$u" ] && [ -s "$d" ]; then up="$u"; down="$d"; it=$(basename "$(dirname "$nc")"); break; fi
  done
  if [ -z "$up" ]; then echo "  P $P: nessuna cuba completa in $SORGENTE, salto"; continue; fi
  # EXTRA (23 nov): opzioni aggiunte in coda alla ricetta, es. EXTRA="--impi-picchi-omega-max 0.3" (niente virgole)
  R="$(ricetta_linea "$P") --sigma-spins-parallel --delta $D --stop-tol $STOP_TOL ${EXTRA:-}"     # --delta d: vale l'ultimo
  case "$R" in *,*) echo "ERRORE: virgola nella ricetta"; exit 1 ;; esac
  echo "  P $P d $D: $TAG da $SORGENTE $it, ramo $(ramo_finale "$P")"
  [ "${DRY:-1}" = 1 ] && continue
  # shellcheck disable=SC2086
  SBATCH_EXTRA="$X" sbatch --cpus-per-task="${CPUS:-56}" $X \
    --export=ALL,TAG="$TAG",TARGET="$TARGET",RESEED_P="$P",RESEED_UP="${up#../}",RESEED_DN="${down#../}",ARGS="$R --up seeds_warm/$TAG/A_komega_spinup_reseed.npz --down seeds_warm/$TAG/A_komega_spindown_reseed.npz" \
    --job-name="slim_$TAG" run.slurm
done
[ "${DRY:-1}" = 1 ] && echo "(a vuoto: DRY=0 per lanciare)"
echo "seguire con:  STATUS_GLOB=\"out/P0p*_${SUF}/loop.log\" bash status.sh"
