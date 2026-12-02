#!/bin/bash
# Punti INDIPENDENTI dal lato normale, ognuno a coupling g = g_c(P) - DG, cioe' staccato dalla linea critica di DG
# (18 nov 2026, freq_reali).  Niente catena in P: tutti i punti girano insieme.
#
# Per ogni P il seme e' l'ultimo stato critico della pipeline a quella stessa P (SORGENTI), e g_c(P) e' lo shift della sua
# ultima iterazione (loop.log, "shift=").  Shift fisso = shift_c + DG/(4 pi)  (g = -4 pi shift - ln2/2): la distanza
# dalla criticita' parte da d ~ DG/(4 pi) (DG 0.05 -> 4e-3 = 4000 delta), dal lato normale.  Seme e punto hanno la stessa P
# e g diverso solo di DG: il transitorio e' piccolo (Sigma si rilassa di poco), non c'e' nessuna regola su d (esce dal
# conto, "DISTANZA: d=" nel loop.log) e se d scende sotto MIN_D la run si ferma da sola (out/<tag>/SOPRACRITICO).
# Ogni run si ferma a convergenza (--stop-tol).  Ricetta: ricetta_linea della sua P + --sigma-spins-parallel.
#
# Variabili:  DG (default 0.05)   SORGENTI ("P:run ...", default sotto)   SUF (suffisso, default st)   TARGET (tetto, 30)
#             STOP_TOL (3e-3)  MIN_D (1e-5)  CPUS (56)  DRY (1 = a vuoto)
# Uso, da test/ su ophfe1:  bash launch_staccati.sh   poi   DRY=0 bash launch_staccati.sh
# Seguire:  STATUS_GLOB="out/P0p*_st/loop.log" bash status.sh ;  grep DISTANZA ../out/P0p*_st/loop.log | tail
# Solo bash: sul login di ophfe1 non c'e' python.
set -euo pipefail
cd "$(dirname "$0")"
source ./ricetta.sh
DG="${DG:-0.05}"
SUF="${SUF:-st}"
TARGET="${TARGET:-30}"
STOP_TOL="${STOP_TOL:-3e-3}"
MIN_D="${MIN_D:-1e-5}"
SORGENTI="${SORGENTI:-0.40:P0p40_L6tM 0.50:P0p50_v30L 0.60:P0p60_v30L 0.70:P0p70_v30L 0.80:P0p80_v30L 0.90:P0p90_hp10drgtO 0.97:P0p97_m67ysgtLO}"
X="${SBATCH_EXTRA---partition=m1,m2,m3,m4,m5,m6,m7}"
echo "DG = $DG (g = g_c(P) - DG, d iniziale ~ $(LC_ALL=C awk -v d="$DG" 'BEGIN { printf "%.1e", d / (4 * atan2(0, -1)) }'))"
for coppia in $SORGENTI; do
  P="${coppia%%:*}"; s="${coppia#*:}"
  TAG="P${P/./p}_${SUF}"
  if [ ! -e ../out/"$s" ]; then
    if [ -d ../../out/"$s" ]; then mkdir -p ../out && ln -s ../../out/"$s" ../out/"$s"
    else echo "  P $P: manca la sorgente $s, salto"; continue; fi
  fi
  if [ -d ../out/"$TAG" ]; then echo "  P $P: ../out/$TAG esiste gia', salto"; continue; fi
  up="" down="" it=""
  for nc in $(ls -d ../out/"$s"/iter*/next_cubes 2>/dev/null | sort -r); do
    u=$(ls "$nc"/A_komega_spinup_iter*.npz 2>/dev/null | head -1 || true)
    d=$(ls "$nc"/A_komega_spindown_iter*.npz 2>/dev/null | head -1 || true)
    if [ -n "$u" ] && [ -n "$d" ] && [ -s "$u" ] && [ -s "$d" ]; then up="$u"; down="$d"; it=$(basename "$(dirname "$nc")"); break; fi
  done
  if [ -z "$up" ]; then echo "  P $P: nessuna cuba completa in $s, salto"; continue; fi
  SC=$(grep -o "PAIR: contact=[^ ]* ([^)]*) shift=[-+0-9.eE]*" ../out/"$s"/loop.log 2>/dev/null | tail -1 | sed 's/.*shift=//' || true)
  if [ -z "$SC" ]; then echo "  P $P: niente shift nel loop.log di $s, salto"; continue; fi
  read -r SHIFT GC G < <(LC_ALL=C awk -v s="$SC" -v dg="$DG" 'BEGIN { pi = atan2(0, -1); sf = s + dg / (4 * pi);
      printf "%.10f %.5f %.5f\n", sf, -4 * pi * s - log(2) / 2, -4 * pi * sf - log(2) / 2 }')
  R="$(ricetta_linea "$P") --sigma-spins-parallel --pair-shift-fixed $SHIFT --stop-tol $STOP_TOL --min-distance $MIN_D"
  case "$R" in *,*) echo "ERRORE: virgola nella ricetta"; exit 1 ;; esac
  echo "  P $P: $TAG da $s $it, g_c $GC -> g $G (shift $SHIFT), ramo $(ramo_finale "$P")"
  [ "${DRY:-1}" = 1 ] && continue
  mkdir -p ../seeds_warm/"$TAG"
  cp "$up" ../seeds_warm/"$TAG"/A_komega_spinup_reseed.npz
  cp "$down" ../seeds_warm/"$TAG"/A_komega_spindown_reseed.npz
  # shellcheck disable=SC2086
  SBATCH_EXTRA="$X" sbatch --cpus-per-task="${CPUS:-56}" $X \
    --export=ALL,TAG="$TAG",TARGET="$TARGET",ARGS="$R --up seeds_warm/$TAG/A_komega_spinup_reseed.npz --down seeds_warm/$TAG/A_komega_spindown_reseed.npz" \
    --job-name="slim_$TAG" run.slurm
done
[ "${DRY:-1}" = 1 ] && echo "(a vuoto: DRY=0 per lanciare)"
echo "seguire con:  STATUS_GLOB=\"out/P0p*_${SUF}/loop.log\" bash status.sh"
