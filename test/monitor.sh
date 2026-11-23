#!/bin/bash
# Quadro compatto di tutto cio' che gira (da test/):  bash monitor.sh  [-v per tutte le iterazioni di ogni run]
# Coda; run col pin sul massimo (L6tM) e del dente (D); cupola per iterazione nelle tabelle; ciclo minimo mini_sct.
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LC_ALL=C
[ -n "${VIRTUAL_ENV:-}" ] || { source /etc/profile.d/modules.sh 2>/dev/null; module load python/3.14.3 2>/dev/null; source ~/venvs/fflo-sc/bin/activate; }
KEEP=2; [ "${1:-}" = "-v" ] && KEEP=1000
ultime() { awk -v keep="$KEEP" '
  function svuota(i) { for (i = (n > keep ? n - keep + 1 : 1); i <= n; i++) print buf[i]; n = 0 }
  /^--- / { svuota(); print; next }
  /^ +it +contact/ { print substr($0, 1, 100); next }
  /^ +[0-9]+ +[0-9.]+ / { buf[++n] = substr($0, 1, 100); next }
  /ERRORI/ { svuota(); exit }
  END { svuota() }'; }
echo "=== CODA"; squeue -u "$USER" -o "%.8i %.18j %.2t %.10M %.10L %R"
echo; echo "=== PIN SUL MASSIMO (L6tM; L6tF = da seme con linee strette; L6tD = delta 1e-3; L6tK = righe fitte a kF): Q a 1.02-1.04 Q_FF, gap piccoli"
STATUS_GLOB="out/P0p*_L6t[MKFD]/loop.log" bash status.sh | ultime
echo; echo "=== DENTE (D): le coppie 0.775 e 0.80 devono avvicinarsi"
STATUS_GLOB="out/P0p7*_*D/loop.log out/P0p80_*D/loop.log" bash status.sh | ultime
echo; echo "=== CUPOLA nelle tabelle [1e-5 rispetto a Q_FF], ultime iterazioni tenute"
python3 - <<'PY'
import glob, os, re
import numpy as np
for d in sorted(glob.glob(os.environ.get("CUPOLA_GLOB", "../out/P0p[0-4]*_L6t[MKFDT]"))):
    P = float("0." + re.search(r"P0p(\d+)_", d).group(1))
    qff = (1 + P) ** 0.5 - (1 - P) ** 0.5
    o = []
    for f in sorted(glob.glob(d + "/iter*/pairbuild/pair/pair_gamma_table.npz")):
        z = np.load(f, allow_pickle=True)
        q, w = np.asarray(z["q"]), np.asarray(z["omega"])
        r = np.asarray(z["ReInvGamma"])[:, int(np.argmin(np.abs(w)))]
        s = np.argsort(q); q, r = q[s], r[s]
        x = q / qff
        k = (x > 1.0005) & (x < 1.3)
        i = np.flatnonzero(k)[int(np.argmax(r[k]))]
        o.append("it%d: %.1f @ %.3f" % (int(re.search(r"iter(\d+)", f).group(1)), 1e5 * (r[i] - np.interp(qff, q, r)), x[i]))
    print(os.path.basename(d), " | ".join(o))
PY
echo; echo "=== CORRETTEZZA DEL CICLO: 0 righe sopracritiche, difetto pochi % al pin e < 1% lontano, grezza/cuba verso 1"
python3 integration_audit/loop_check.py
echo; echo "=== CICLO MINIMO: ultima iterazione di ogni caso"
for f in ../out/report_20261103/mini_sct/P*.log; do
  [ -e "$f" ] || continue
  grep -a cupola "$f" | tail -1 | cut -c1-80
  grep -a "uscita D" "$f" | tail -1
done
echo; echo "=== CUPOLA CONTRO DELTA (mini_delta): verso la criticita' dall'alto in basso"
for f in ../out/report_20261103/mini_sct/D0*.log; do
  [ -e "$f" ] || continue
  echo "$(basename "$f" .log): $(grep -a cupola "$f" | tail -1 | sed -E 's/.*cupola/cupola/' | cut -c1-55)"
done
echo; echo "=== CUPOLA CON Sigma(k): locale contro k (mini_k)"
for f in ../out/report_20261103/mini_sct/k_*.log; do
  [ -e "$f" ] || continue
  echo "$(basename "$f" .log):"; grep -a -E "^  (locale numerico|con k)" "$f" | sed -E 's/.*(locale numerico|con k).*(max .*)/    \1  \2/'
done
echo; echo "=== CICLO INDIPENDENTE CON Sigma(k) (sct_radiale): ultime iterazioni"
for f in ../out/report_20261103/mini_sct/SK*.log; do
  [ -e "$f" ] || continue
  echo "$(basename "$f" .log):"; grep -a -E "cupola" "$f" | tail -3 | sed -E 's/^\[[^ ]+ /    /' | cut -c1-75
  grep -a "uscita D" "$f" | tail -1
done

echo
echo "=== g DAL CICLO INDIPENDENTE (sct_g.slurm), da confrontare con la pipeline"
grep -a -E "^== |^P " ../out/report_20261103/mini_sct/g_SK.txt 2>/dev/null | cut -c1-150
grep -a -h "^P " ../out/report_20261103/mini_sct/linea_SK.txt 2>/dev/null | sort -t' ' -k2 -n | cut -c1-150
