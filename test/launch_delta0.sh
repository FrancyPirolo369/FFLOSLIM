#!/bin/bash
# Run critiche (pin sul massimo) a delta piccolo / 0 in Matsubara con la griglia IR estesa (23 nov 2026), ricetta test/ricetta_poliIR.env
# (RICETTA_ID poliIR_nw1120_v1 = poliD_nw1120_v1 + OMG_MIN/WT_MIN 1e-10, SIG_EMIN 1e-13, G_IR=pot, QM_PIN_N 60, STOP_IR).
# Domande: (1) quanto si sposta g_c(P) fra delta 1e-6 e 0 (diagramma di fase); (2) ImSigma(kF, iw) resta critico (~w^(2/3)) sotto
# w ~ 1e-5, dove a delta 1e-6 diventa lineare (Z costante)?  Le due delta si confrontano ALLA STESSA RICETTA: a ogni P si lancia anche
# delta 1e-6 con la griglia nuova.
# RUNS: "P:DELTA" separati da spazi (P con almeno due decimali).  Storia M<P>poliIR<dtag>, dtag = d0 (delta 0) o 1em6, 1em7, ...
# Seme: M<P>poliKLn1120.npz se c'e' (critico NW 1120), altrimenti M<P>poliKL.npz (NW 280); SEME=... per sceglierne un altro (nome npz).
# Uso, da test/ su ophfe1:  bash launch_delta0.sh   (a vuoto)    poi    DRY=0 bash launch_delta0.sh
# Seguire:  grep -a "it[0-9]*\]" ../out/report_20261103/mini_sct/M0.40poliIRd0.log | tail -3 | cut -c1-400
set -euo pipefail
cd "$(dirname "$0")"
RUNS="${RUNS:-0.20:1e-6 0.20:1e-9 0.40:1e-6 0.40:1e-9 0.70:1e-6 0.70:1e-9 0.90:1e-6 0.90:1e-9}"
R=../out/report_20261103/mini_sct
mkdir -p logs
set -a; source ./ricetta_poliIR.env; set +a
for v in $RICETTA_UNSET RADICE RADICE_AVVIA VERIFICA_RADICE SCALA; do unset "$v"; done
# STOP_IR_PER (23 nov): soglia di STOP_IR per questo lancio (solo criterio d'arresto, non la fisica).  Negli stati liquido di Fermi
# (pin a Q ~ 0) Im D(kF, 1e-9) ha rumore relativo 2e-3..4e-2 fra un passo e l'altro: con 2e-3 la catena non si ferma mai (0.90)
[ -n "${STOP_IR_PER:-}" ] && STOP_IR="$STOP_IR_PER"
dtag() { case "$1" in 0|0.0|0e0) echo d0 ;; *e-*) local t="${1//./p}"; echo "${t/e-/em}" ;; *) echo "DELTA '$1': scrivila come 1e-9 (o 0)" >&2; exit 1 ;; esac; }   # 1e-9 -> 1em9, 2.5e-8 -> 2p5em8 (niente python sul login)
echo "ricetta $RICETTA_ID (NW $NW, OMG_MIN $OMG_MIN, WT_MIN $WT_MIN, G_IR $G_IR, QM_PIN_N $QM_PIN_N, STOP_IR $STOP_IR a w $STOP_IR_W)"
for c in $RUNS; do
  IFS=: read -r P D <<< "$c"
  [[ "$P" =~ ^0\.[0-9]{2,}$ ]] || { echo "P '$P': almeno due decimali"; exit 1; }
  SUF="poliIR$(dtag "$D")"
  T="M$P$SUF"
  if [ -n "${SEME:-}" ]; then S="$R/$SEME"; elif [ -s "$R/M${P}poliKLn1120.npz" ]; then S="$R/M${P}poliKLn1120.npz"; else S="$R/M${P}poliKL.npz"; fi
  [ -s "$S" ] || { echo "  $T: manca il seme $S, salto"; continue; }
  if [ -f "$R/$T.npz" ]; then nota="riprende da $T.npz"; else nota="da $(basename "$S")"; fi
  if [ "${DRY:-1}" = 1 ]; then echo "  DRY: $T  DELTA $D  $nota"; continue; fi
  jid=$(sbatch --parsable --partition=m1,m2,m3,m4,m5,m6,m7 --job-name=sct_d0 --export=ALL,DELTA="$D",ALPHA=0.5,CATENA=0 \
        sct_poli.slurm "$P" "out/report_20261103/mini_sct/$(basename "$S")" "$SUF")
  echo "  $T: job $jid (DELTA $D, $nota)"
done
[ "${DRY:-1}" = 1 ] && echo "(a vuoto: DRY=0 per lanciare)"
exit 0
