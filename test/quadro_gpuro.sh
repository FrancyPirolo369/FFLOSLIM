#!/bin/bash
# Quadro delle run a g FISSO PURO (launch_controprova.sh con G_DPASSO=1e9, storie M<P>poliCP*, 18 nov 2026).
# Gamma^-1 = Pi - s(g): niente pin, niente delta; la "distanza" d = s(g) - max Pi e' un'USCITA (quanto lo stato e' lontano dalla
# criticita').  Si e' assestato se d smette di muoversi (e D ingresso = D uscita); 1.000e-07 = pavimento = stato sopracritico.
# Per ogni storia: job e stato in coda, iterazioni, la sequenza delle d (ultime N), D e Z dell'ultimo passo, esito.
# Uso, da test/ su ophfe1:  bash quadro_gpuro.sh      (N=12 d mostrate; SOLO=regex sul nome, es. SOLO=0.45;
#   G=0.0877 di default: solo le storie con quel G_FISSO; TUTTE=1 anche le controprove a 2 passi col g della storia)
cd "$(dirname "$0")"
R=../out/report_20261103/mini_sct
N="${N:-12}"
G="${G:-0.0877}"
coda=$(squeue -u "$USER" -h -n sct_poli -o "%i %t" 2>/dev/null)
for f in "$R"/M0.*poliCP*.log; do
  [ -f "$f" ] || { echo "nessuna storia poliCP"; break; }
  nome=$(basename "$f" .log)
  [ -n "${SOLO:-}" ] && ! echo "$nome" | grep -q -- "$SOLO" && continue
  job=$(grep -o "== job [0-9]*" "$f" | tail -1 | awk '{print $3}')
  st=$(echo "$coda" | awk -v j="$job" '$1 == j {print $2}')
  case "$st" in R) st="in esecuzione";; PD) st="in attesa";; "") st="ferma (non in coda)";; esac
  g=$(grep -o "G_FISSO [-+0-9.]*" "$f" | tail -1 | awk '{print $2}')
  [ "${TUTTE:-0}" != 1 ] && [ "$g" != "$G" ] && continue
  echo "== $nome   g fisso ${g:-?}   job ${job:-?} $st"
  LC_ALL=C awk -v n="$N" '
    /\] cupola .* g ciclo/ {
      it++
      for (i=1;i<=NF;i++) {
        if ($i == "D") { din=$(i+1); dout=$(i+3); sub(/,/, "", dout) }
        if ($i == "distanza") dd[it]=$(i+1)
      }
      if (match($0, /Z\(w 1e-6,1e-4,1e-2\) up [0-9.]*/)) { z=substr($0, RSTART, RLENGTH); n1=split(z, a, " "); zu=a[n1] }
      if (match($0, / dn [0-9.]*\/[0-9.]*\/[0-9.]* m\*/)) { z=substr($0, RSTART, RLENGTH); split(z, b, " "); split(b[2], c, "/"); zd=c[1] }
    }
    /convergenza:/ { conv=1 }
    END {
      if (it == 0) { print "   (nessun passo completo)"; exit }
      k = (it > n ? it - n + 1 : 1); s = ""
      for (j=k; j<=it; j++) s = s sprintf("%.2e ", dd[j])
      pav = 0; for (j=1; j<=it; j++) if (dd[j]+0 <= 1.0001e-7) pav = 1
      printf "   %d passi | d: %s\n", it, s
      printf "   ultimo passo: D %s -> %s   Z_up %s  Z_dn %s (w 1e-6)\n", din, dout, zu, zd
      if (pav) print "   !! PAVIMENTO 1e-7 toccato: stato sopracritico in qualche passo"
      if (conv) print "   CONVERGENZA"
      else if (it >= 3) {
        r1 = dd[it]/dd[it-1]; r2 = dd[it-1]/dd[it-2]
        printf "   ultimi rapporti d(n)/d(n-1): %.3f %.3f  (-> 1 = si sta fermando)\n", r2, r1
      }
    }' "$f"
done
