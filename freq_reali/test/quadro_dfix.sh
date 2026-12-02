#!/bin/bash
# Quadro delle run in frequenze reali a distanza fissata (launch_d_fisso.sh, out/P0p*_<SUF>, 18 nov 2026).
# Per ogni run le ultime iterazioni: shift (= max ReGamma_raw^-1, dal loop.log), d (DISTANZA), coupling
#   g = -4 pi (shift + d) - ln2/2      (pin sul massimo, --delta d: livello = max + d, come il g ciclo di Matsubara)
#   g = -4 pi shift - ln2/2            (shift fisso, FROZEN nel log: lo shift e' gia' il livello)
# contact e il suo rapporto col passo prima, poi lo stato (CONVERGED / SOPRACRITICO / ultima riga del log).
# Bersaglio: g = G (default 0.0877).  Uso, da freq_reali/test/ su ophfe1:  bash quadro_dfix.sh   (SUF=dfix, N=5 iterazioni)
cd "$(dirname "$0")"
SUF="${SUF:-dfix}"; N="${N:-5}"; G="${G:-0.0877}"
for d in ../out/P0p*_"$SUF"; do
  [ -f "$d/loop.log" ] || { echo "== $(basename "$d"): niente loop.log ancora"; continue; }
  echo "== $(basename "$d")   (bersaglio g $G)"
  LC_ALL=C awk -v g0="$G" '
    /PAIR: contact=/ { it=$3; fz=($0 ~ /FROZEN=/); for (i=1;i<=NF;i++) { if ($i ~ /^shift=/) s=substr($i,7); if ($i ~ /^contact=/) c=substr($i,9); if ($i ~ /^\(x/) r=substr($i,3) } }
    /DISTANZA: d=/   { for (i=1;i<=NF;i++) if ($i ~ /^d=/) dd=substr($i,3);
                       g=-4*3.14159265358979*(s+(fz?0:dd))-0.5*log(2);
                       riga[++n]=sprintf("   it %3s  shift %+.6f  d %+.3e  g %+.5f (g-bersaglio %+.4f)  contact %.5f %s", it, s, dd, g, g-g0, c, r) }
    END { k=(n>'"$N"'?n-'"$N"'+1:1); for (j=k;j<=n;j++) print riga[j]; if (n==0) print "   (nessuna iterazione completa)" }' "$d/loop.log"
  if [ -f "$d/CONVERGED" ]; then echo "   CONVERGED"; elif [ -f "$d/SOPRACRITICO" ]; then echo "   SOPRACRITICO"; else echo "   ultima riga: $(tail -n 1 "$d/loop.log" | cut -c1-110)"; fi
done
