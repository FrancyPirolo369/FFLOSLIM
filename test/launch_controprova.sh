#!/bin/bash
# Controprova d fisso <-> g fisso (18 nov 2026).  Uno stato convergito a distanza fissata d (storia M<P>poliD<d>, ciclo col pin sul
# massimo e DELTA = d) stampa il g a cui corrisponde ("g ciclo" = g_di(max Pi + d - fr + s0)).  Se e' davvero la soluzione ad
# accoppiamento fissato, ripartendo da li' in modalita' G_FISSO con QUEL g il ciclo deve:
#   - ricalcolare da solo la distanza: d_lib = s(g) - max Pi = d   (riga "distanza ..." del log, primo passo)
#   - lasciare ferma Sigma: D ingresso -> uscita invariato, stessi Z, stessa cupola, come all'ultimo passo a d fisso
# NIT passi (default 2: il secondo mostra che il punto fisso regge anche col passo in d del controllore).  Niente catena.
# Storie nuove M<P>poliCP<d> (non toccano le poliD; quadro_dfisso non le vede).  Griglie = quelle di launch_dfisso.sh.
# Variabili: TERNE "P:STORIA:G ..." (G = g ciclo finale della storia, 5 cifre: a d 1e-4 la d ricostruita e' all'~0.4%)
#            NIT (2)   DRY (1 = a vuoto)   G_DPASSO (vedi sotto; 1e9 = g fisso puro)
# Prova g fisso puro (utente, 18 nov): TERNE="0.70:M0.70poliD2p03em3:0.0877 0.45:M0.45poliD2p2em5:0.0877 0.50:M0.50poliD1em4:0.0877"
#            NIT=20 G_DPASSO=1e9: semi convergiti vicino al bersaglio, si vede se il ciclo a g fisso (con Anderson) ci arriva e ci resta
# Uso, da test/ su ophfe1:  bash launch_controprova.sh   poi   DRY=0 bash launch_controprova.sh
# Esito:  grep -h "g ciclo" ../out/report_20261103/mini_sct/M0.*poliCP*.log | cut -c1-110 ; grep -ho "distanza [0-9.e+-]*" ...
set -euo pipefail
cd "$(dirname "$0")"
TERNE="${TERNE:-0.45:M0.45poliD1em4:-0.07758 0.60:M0.60poliD1em4:0.45108 0.42:M0.42poliD1em5:0.05156}"
export KR=32 NKT=44 QMAX=60 NQH=20 WT_MAX=2000 NWT=70 POLI_PASSO_O=1 POLI_NQR_ALTE=24
export NIT="${NIT:-2}" CATENA_MAX=0
# G_DPASSO: limitatore del controllore di sct_poli (d cambia al piu' di questo fattore per passo, default 3).  G_DPASSO=1e9 = g fisso
# PURO: a ogni passo d = s(g) - max Pi, resta solo il pavimento G_DMIN = 1e-7 (se ci arriva = sopracritico)
[ -n "${G_DPASSO:-}" ] && export G_DPASSO
mkdir -p logs
R=../out/report_20261103/mini_sct
for c in $TERNE; do
  IFS=: read -r P storia G <<< "$c"
  [ -s "$R/$storia.npz" ] || { echo "  manca $storia.npz, salto"; continue; }
  rest="${storia#M${P}poliD}"                          # M0.45poliD1em4 -> poliCP1em4
  [ "$rest" = "$storia" ] && rest="${storia#M${P}poli}"  # M0.80poliZp0p088 (Leonardo, g fisso) -> poliCPZp0p088
  SUF="poliCP$rest"
  if [ -s "$R/M${P}${SUF}.npz" ]; then echo "  M${P}${SUF} esiste gia': la cancello prima? (riprenderebbe da li')"; continue; fi
  ultimo=$(grep -o "distanza [0-9.e+-]* g stato [-+0-9.]*" "$R/$storia.log" 2>/dev/null | tail -1 || true)
  if [ "${DRY:-1}" = 1 ]; then echo "  DRY: P $P da $storia, G_FISSO $G, $NIT passi, G_DPASSO ${G_DPASSO:-3 (default)} -> M${P}${SUF}   (ultimo a d fisso: $ultimo)"; continue; fi
  G_FISSO="$G" sbatch --partition=m1,m2,m3,m4,m5,m6,m7 --job-name=sct_poli --export=ALL,G_FISSO="$G",NIT="$NIT",CATENA_MAX=0 \
    sct_poli.slurm "$P" "out/report_20261103/mini_sct/$storia.npz" "$SUF"
done
[ "${DRY:-1}" = 1 ] && echo "(a vuoto: DRY=0 per lanciare)"
echo "esito:  grep -h 'g ciclo' $R/M0.*poliCP*.log | cut -c1-110 ; grep -ho 'distanza [0-9.e+-]* g stato [-+0-9.]*' $R/M0.*poliCP*.log"
