#!/bin/bash
# Fase normale ad accoppiamento FISSATO (13 nov): si scende in P verso la linea critica e si guarda Z e la massa efficace chiudersi.
# Stesso ciclo sct_poli, griglia KL, con G_FISSO: Gamma^-1 = Pi - livello(g), niente pin; la distanza dalla criticita' la sceglie lo stato.
# Un job per P, tutti insieme, ognuno parte dallo stato critico poliKL del P piu' vicino, oppure da SORGENTE (nome di uno stato
# in mini_sct, per esempio uno gia' convergito allo stesso g: 16 nov, partire da uno stato critico lontano faceva crollare d).  Da test/:
#   G=1.156 PLIST="0.97 0.95 0.90 0.85 0.80 0.78 0.76" bash launch_zeta.sh          a vuoto: dice cosa lancerebbe
#   DRY=0 G=1.156 PLIST="0.97 0.95 0.90 0.85 0.80 0.78 0.76" bash launch_zeta.sh
# Su Leonardo: SLURM_SCRIPT=sct_poli_leonardo.slurm SBATCH_EXTRA= davanti al comando.
# Storie M<P>poliZ<g> (g scritto p1p156 / m1p373).  Seguire: QUADRO_SOLO='poliZ' bash quadro_poli.sh ; tabella: python3 integration_audit/zeta_linea.py
set -euo pipefail
cd "$(dirname "$0")"
: "${G:?serve G, per esempio G=1.156}"
PLIST="${PLIST:?serve PLIST, P dal lato normale verso la linea critica}"
R=../out/report_20261103/mini_sct
ET=$(python3 -c "g=float('$G'); print(('p' if g >= 0 else 'm') + f'{abs(g):.3f}'.replace('.', 'p'))")
export KR=32 NKT=44 QMAX=60 NQH=20 WT_MAX=2000 NWT=70 POLI_PASSO_O=1 POLI_NQR_ALTE=24 G_FISSO="$G" STOP_G=0
mkdir -p logs
for P in $PLIST; do
  if [ -n "${SORGENTE:-}" ]; then S="$R/$SORGENTE"; else
  S=$(python3 - "$P" "$R" <<'PY'
import glob, re, sys
P, R = float(sys.argv[1]), sys.argv[2]
c = [(abs(float(re.search(r"M(\d\.\d+)poliKL\.npz", f).group(1)) - P), f) for f in glob.glob(f"{R}/M0.*poliKL.npz")]
print(min(c)[1] if c else "")
PY
)
  fi
  [ -s "$S" ] || S=""
  [ -n "$S" ] || { echo "  P $P: nessuno stato poliKL da cui partire"; continue; }
  if [ "${DRY:-1}" = 1 ]; then echo "  DRY: P $P g $G da $(basename "$S") -> M${P}poliZ$ET"; continue; fi
  sbatch ${SBATCH_EXTRA---partition=m1,m2,m3,m4,m5,m6,m7} --job-name=sct_poli --export=ALL "${SLURM_SCRIPT:-sct_poli.slurm}" "$P" "out/report_20261103/mini_sct/$(basename "$S")" "poliZ$ET"
done
