#!/bin/bash
# Punti INDIPENDENTI a coupling g FISSO, a P sopra la critica, tutti insieme (18 nov 2026, freq_reali).
#
# g fisso -> shift congelato = -(g + ln2/2)/(4 pi) (--pair-shift-fixed, niente pin di Thouless): salendo in P sopra P_c(g)
# il massimo di ReGamma^-1(Q, 0) scende da solo, e la distanza d = shift - max la misura ogni iterazione ("DISTANZA: d="
# nel loop.log).  Nessuna regola su d (era la causa dei transitori a g fisso in Matsubara); se d scende sotto MIN_D la run
# si ferma (out/<tag>/SOPRACRITICO).  Ogni run si ferma da sola a convergenza (--stop-tol).
# Seme di ogni punto: l'ultimo stato della sua sorgente (SORGENTI, coppie P:run) portato alla P del punto e rivestito alle
# righe alte; lo fa il job stesso alla prima partenza (RESEED_P in run.slurm: sul login non c'e' python).  Sorgenti: la 0.40
# critica (L6tM) solo per 0.42 e 0.45; da 0.50 in su lo stato critico alla STESSA P.  Portare la 0.40 piu' su da' cube con la
# densita' del minoritario sbagliata (+10% a 0.50, +33% a 0.60, +69% a 0.70, +354% a 0.90: prova del 18 nov), lo stato
# critico alla stessa P sta entro 2% (Sigma di un g piu' forte, che si rilassa allontanandosi dalla linea).
# Ricetta: ricetta_linea della P del punto (Lambda 13 da 0.45 in su, Lambda 6 sotto) + --sigma-spins-parallel.
#
# Variabili:  G (default 0.08772 = g_c(0.40) di Matsubara poliKL)
#             SORGENTI (coppie P:run, default sotto)   SUF (suffisso dei tag, default g40)   TARGET (tetto, 30)
#             STOP_TOL (3e-3)  MIN_D (1e-5)  CPUS (56)  DRY (1 = a vuoto)
# Uso, da test/ su ophfe1:  bash launch_g_fisso.sh     poi     DRY=0 bash launch_g_fisso.sh
# Seguire:  STATUS_GLOB="out/P0p*_g40/loop.log" bash status.sh ;  grep -h DISTANZA ../out/P0p*_g40/loop.log
# Solo bash.
set -euo pipefail
cd "$(dirname "$0")"
source ./ricetta.sh
G="${G:-0.08772}"
SORGENTI="${SORGENTI:-0.42:P0p40_L6tM 0.45:P0p40_L6tM 0.50:P0p50_v30L 0.60:P0p60_v30L 0.70:P0p70_v30L 0.80:P0p80_v30L 0.90:P0p90_hp10drgtO}"
SUF="${SUF:-g40}"
TARGET="${TARGET:-30}"
STOP_TOL="${STOP_TOL:-3e-3}"
MIN_D="${MIN_D:-1e-5}"
X="${SBATCH_EXTRA---partition=m1,m2,m3,m4,m5,m6,m7}"
SHIFT=$(LC_ALL=C awk -v g="$G" 'BEGIN { printf "%.10f", -(g + log(2) / 2) / (4 * atan2(0, -1)) }')
echo "g fisso = $G (shift $SHIFT)"
for coppia in $SORGENTI; do
  P="${coppia%%:*}"; SORGENTE="${coppia#*:}"
  TAG="P${P/./p}_${SUF}"
  if [ -d ../out/"$TAG" ]; then echo "  P $P: ../out/$TAG esiste gia', salto"; continue; fi
  if [ ! -e ../out/"$SORGENTE" ]; then
    if [ -d ../../out/"$SORGENTE" ]; then mkdir -p ../out && ln -s ../../out/"$SORGENTE" ../out/"$SORGENTE"
    else echo "  P $P: manca la sorgente $SORGENTE, salto"; continue; fi
  fi
  up="" down="" it=""
  for nc in $(ls -d ../out/"$SORGENTE"/iter*/next_cubes 2>/dev/null | sort -r); do
    u=$(ls "$nc"/A_komega_spinup_iter*.npz 2>/dev/null | head -1 || true)
    d=$(ls "$nc"/A_komega_spindown_iter*.npz 2>/dev/null | head -1 || true)
    if [ -n "$u" ] && [ -n "$d" ] && [ -s "$u" ] && [ -s "$d" ]; then up="$u"; down="$d"; it=$(basename "$(dirname "$nc")"); break; fi
  done
  if [ -z "$up" ]; then echo "  P $P: nessuna cuba completa in $SORGENTE, salto"; continue; fi
  R="$(ricetta_linea "$P") --sigma-spins-parallel --pair-shift-fixed $SHIFT --stop-tol $STOP_TOL --min-distance $MIN_D"
  case "$R" in *,*) echo "ERRORE: virgola nella ricetta"; exit 1 ;; esac
  echo "  P $P: $TAG da $SORGENTE $it, ramo $(ramo_finale "$P")"
  [ "${DRY:-1}" = 1 ] && continue
  # shellcheck disable=SC2086
  SBATCH_EXTRA="$X" sbatch --cpus-per-task="${CPUS:-56}" $X \
    --export=ALL,TAG="$TAG",TARGET="$TARGET",RESEED_P="$P",RESEED_UP="${up#../}",RESEED_DN="${down#../}",ARGS="$R --up seeds_warm/$TAG/A_komega_spinup_reseed.npz --down seeds_warm/$TAG/A_komega_spindown_reseed.npz" \
    --job-name="slim_$TAG" run.slurm
done
[ "${DRY:-1}" = 1 ] && echo "(a vuoto: DRY=0 per lanciare)"
echo "seguire con:  STATUS_GLOB=\"out/P0p*_${SUF}/loop.log\" bash status.sh"
