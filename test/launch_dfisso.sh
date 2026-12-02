#!/bin/bash
# Stati NORMALI in Matsubara a distanza fissata dalla criticita' (18 nov 2026): ciclo sct_poli col pin sul massimo e DELTA = d
# (d >> 1e-6): Gamma^-1 = Pi - max_Q Pi(Q, 0) - d con d FISSO per tutta la run, niente regola su d.  A convergenza e' esattamente
# la soluzione normale al coupling g(d) che il ciclo stampa ("g ciclo"); g(d) e' monotona (cala al crescere di d), quindi per
# avere un g voluto (es. 0.0877 = g_c(0.40)) si fanno pochi d per P e si interpola in ln d.  Seme: Lorentziane di larghezza
# SEME_ETA (niente storia di stati critici).  Griglia KL della linea critica poliKL.  Un job per (P, d), tutti insieme.
# Variabili:  PLIST (default "0.42 0.45 0.50 0.60")   DLIST (default "1e-5 1e-4 1e-3 1e-2")   SEME_ETA (0.05)   DRY (1 = a vuoto)
#             EXTRA_PD (coppie P:d in piu', default "0.70:2.03e-3" = controllo: lo sweep a g fisso del 13 nov era fermo li' a g 0.0877)
#             SEMI (18 nov): coppie P:d:STORIA per ripartire da uno stato gia' calcolato invece che dalle Lorentziane, es.
#                   SEMI="0.42:3e-6:M0.42poliD1em5 0.42:3e-5:M0.42poliD1em4" (STORIA = nome in mini_sct, senza .npz); con SEMI
#                   si lanciano SOLO quelle coppie.   ALPHA: miscela (default dello slurm 0.5; per i semi vicini basta piu' piccola)
# Storie M<P>poliD<d>, d scritto 1em4 ecc.  Uso, da test/ su ophfe1:  bash launch_dfisso.sh  poi  DRY=0 bash launch_dfisso.sh
# Seguire: grep -h "g ciclo" ../out/report_20261103/mini_sct/M0.*poliD*.log | tail ; bash quadro_poli.sh (QUADRO_SOLO='poliD')
# Solo bash.
set -euo pipefail
cd "$(dirname "$0")"
PLIST="${PLIST:-0.42 0.45 0.50 0.60}"
DLIST="${DLIST:-1e-5 1e-4 1e-3 1e-2}"
EXTRA_PD="${EXTRA_PD-0.70:2.03e-3}"
export KR=32 NKT=44 QMAX=60 NQH=20 WT_MAX=2000 NWT=70 POLI_PASSO_O=1 POLI_NQR_ALTE=24 SEME_ETA="${SEME_ETA:-0.05}"
mkdir -p logs
[ -n "${ALPHA:-}" ] && export ALPHA
coppie=""
if [ -n "${SEMI:-}" ]; then coppie="$SEMI"; else
  for P in $PLIST; do for d in $DLIST; do coppie="$coppie $P:$d:lorentz"; done; done
  for c in $EXTRA_PD; do coppie="$coppie $c:lorentz"; done
fi
for c in $coppie; do
  IFS=: read -r P d seme <<< "$c"
  if [ "$seme" = lorentz ]; then START=lorentz; else
    START="out/report_20261103/mini_sct/$seme.npz"
    [ -s "../$START" ] || { echo "  P $P d $d: manca lo stato $seme, salto"; continue; }
  fi
  et=$(echo "$d" | sed 's/e-/em/; s/\./p/')
  SUF="poliD$et"
  if [ -s ../out/report_20261103/mini_sct/M${P}${SUF}.npz ]; then echo "  P $P d $d: storia M${P}${SUF} gia' presente (riprende da li')"; fi
  if [ "${DRY:-1}" = 1 ]; then echo "  DRY: P $P  d $d  -> M${P}${SUF}  (seme $([ "$START" = lorentz ] && echo "Lorentziane $SEME_ETA" || echo "$seme"), alpha ${ALPHA:-0.5})"; continue; fi
  DELTA="$d" sbatch --partition=m1,m2,m3,m4,m5,m6,m7 --job-name=sct_poli --export=ALL,DELTA="$d" sct_poli.slurm "$P" "$START" "$SUF"
done
[ "${DRY:-1}" = 1 ] && echo "(a vuoto: DRY=0 per lanciare)"
echo "seguire con:  grep -h 'g ciclo' ../out/report_20261103/mini_sct/M0.*poliD*.log | tail"
