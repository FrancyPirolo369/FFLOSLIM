#!/bin/bash
# Spazzata in polarizzazione a g FISSO (niente pin di Thouless), tutta SOPRA la P critica: dall'alto (P0 = P della sorgente,
# default 0.90) scendendo per le P fisse di LISTA (default 0.80 0.70 0.60 0.50 0.45), poi passi adattivi fino a ~0.001 da P_c
# (18 nov 2026, freq_reali).
#
# g fisso -> shift congelato = -(g + ln2/2)/(4 pi) (--pair-shift-fixed; g = -4 pi shift - ln2/2 come in tutta la pipeline).
# Ogni P parte dall'ultimo stato della P precedente (continuazione, test/reseed_regrid.py + test/dress_seed.py, dentro
# run.slurm) e si ferma da sola a convergenza (--stop-tol); la P successiva la sceglie test/scaletta_g.py dalle distanze
# d = shift - max ReGamma^-1(Q, 0) gia' misurate: retta d(P) sugli ultimi due punti, P nuova a meta' strada dalla P_c
# stimata, passo fra 0.002 e 0.05 e mai oltre l'80% della distanza.  La scaletta finisce quando d < LADDER_DSTOP (3e-4) (P_c si estrapola dagli ultimi punti).
# Contro i transitori della spazzata a g fisso in Matsubara (ciclo limite della regola su d): qui d NON si guida, esce
# dal conto; il passo in P si adatta perche' ogni P nuova stia ~meta' distanza piu' vicina; se a un'iterazione d scende
# sotto --min-distance (righe vicine a diventare sopracritiche) la run si ferma (out/<tag>/SOPRACRITICO) e la scaletta pure.
# Ricetta: ricetta_linea della P di ogni punto (Lambda 13 da 0.45 in su, Lambda 6 sotto, come la linea critica) +
# --sigma-spins-parallel; run.slurm la ricalcola a ogni P nuova (LADDER_EXTRA = manopole fisse della spazzata).
#
# Variabili:  G (default 0.08772 = g_c(0.40) di Matsubara poliKL)   SORGENTE (default P0p50_v30L: P di partenza dal nome)
#             LISTA (P fisse dopo la prima)   SUF (suffisso dei tag, default gf)   TARGET (tetto di iterazioni per P, default 30)   DRY (1 = a vuoto)
#             STOP_TOL (3e-3)  MIN_D (1e-5)  LADDER_DSTOP (3e-4)  LADDER_STEP0 (0.05)  LADDER_MAXGAP (10, %)
# Uso, da test/ su ophfe1:   bash launch_spazzata_g.sh            (a vuoto)
#                            DRY=0 bash launch_spazzata_g.sh      (lancia la prima P; le altre partono da sole)
# Seguire:  cat ../out/scaletta_gf.log ;  STATUS_GLOB="out/P0p*_gf/loop.log" bash status.sh
# Solo bash: sul login di ophfe1 non c'e' python.
set -euo pipefail
cd "$(dirname "$0")"
source ./ricetta.sh
G="${G:-0.08772}"
SORGENTE="${SORGENTE:-P0p90_hp10drgtO}"
LISTA="${LISTA:-0.80 0.70 0.60 0.50 0.45}"
SUF="${SUF:-gf}"
TARGET="${TARGET:-30}"
STOP_TOL="${STOP_TOL:-3e-3}"
MIN_D="${MIN_D:-1e-5}"
SHIFT=$(LC_ALL=C awk -v g="$G" 'BEGIN { printf "%.10f", -(g + log(2) / 2) / (4 * atan2(0, -1)) }')
P0=$(p_dal_nome "$SORGENTE")
TAG="P${P0/./p}_${SUF}"
EXTRA="--sigma-spins-parallel --pair-shift-fixed $SHIFT --stop-tol $STOP_TOL --min-distance $MIN_D"
R="$(ricetta_linea "$P0") $EXTRA"
case "$R" in *,*) echo "ERRORE: virgola nella ricetta (sbatch --export la taglierebbe)"; exit 1 ;; esac

if [ ! -e ../out/"$SORGENTE" ]; then
  if [ -d ../../out/"$SORGENTE" ]; then mkdir -p ../out && ln -s ../../out/"$SORGENTE" ../out/"$SORGENTE"
  else echo "manca la sorgente $SORGENTE (ne' in freq_reali/out ne' nel bundle)"; exit 1; fi
fi
up="" down="" it=""
for nc in $(ls -d ../out/"$SORGENTE"/iter*/next_cubes 2>/dev/null | sort -r); do
  u=$(ls "$nc"/A_komega_spinup_iter*.npz 2>/dev/null | head -1 || true)
  d=$(ls "$nc"/A_komega_spindown_iter*.npz 2>/dev/null | head -1 || true)
  if [ -n "$u" ] && [ -n "$d" ] && [ -s "$u" ] && [ -s "$d" ]; then up="$u"; down="$d"; it=$(basename "$(dirname "$nc")"); break; fi
done
[ -n "$up" ] || { echo "nessuna cuba completa in ../out/$SORGENTE"; exit 1; }
[ ! -d ../out/"$TAG" ] || { echo "../out/$TAG esiste gia': cambia SUF o cancellala"; exit 1; }

echo "g = $G  ->  shift fisso $SHIFT"
echo "prima P: $P0 ($TAG) da $SORGENTE $it; poi P fisse: $LISTA; poi passo adattivo verso la linea (suffisso $SUF), tetto $TARGET it per P"
echo "ricetta: $R"
if [ "${DRY:-1}" = 1 ]; then echo "(a vuoto: DRY=0 per lanciare)"; exit 0; fi
mkdir -p ../seeds_warm/"$TAG"
cp "$up" ../seeds_warm/"$TAG"/A_komega_spinup_reseed.npz
cp "$down" ../seeds_warm/"$TAG"/A_komega_spindown_reseed.npz
X="${SBATCH_EXTRA---partition=m1,m2,m3,m4,m5,m6,m7}"
export SBATCH_EXTRA="$X" LADDER_AUTO=1 LADDER_SUFFIX="$SUF" LADDER_EXTRA="$EXTRA" LADDER_PLIST="$LISTA"
# shellcheck disable=SC2086
sbatch --cpus-per-task="${CPUS:-56}" $X \
  --export=ALL,TAG="$TAG",TARGET="$TARGET",ARGS="$R --up seeds_warm/$TAG/A_komega_spinup_reseed.npz --down seeds_warm/$TAG/A_komega_spindown_reseed.npz" \
  --job-name="slim_$TAG" run.slurm
echo "lanciata $TAG"
