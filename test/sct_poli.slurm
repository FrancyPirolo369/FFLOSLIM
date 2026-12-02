#!/bin/bash
#SBATCH --job-name=sct_poli
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --qos=normal
#SBATCH --account=teorica
#SBATCH --constraint=matrix
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=56
#SBATCH --mem=80G
#SBATCH --mail-user=francesco.pirolo2@unibo.it
#SBATCH --mail-type=FAIL
# Ciclo SCT in Matsubara con le parti di superficie di Fermi in forma chiusa (test/integration_audit/sct_poli.py, 11 nov 2026).
# Uso (da test/, con launch_poli.sh):  sbatch ... --export=ALL sct_poli.slurm P STATO_DI_PARTENZA.npz SUF
# Storia M<P><SUF>: riparte da se stessa se esiste.  Si risottomette (CATENA_MAX giri) finche' converge.
# SCALA="P2 P3 ...": a convergenza lancia P2 partendo da questo stato, e cosi' via (sweep per continuazione).
# g del ciclo = g finale: la bolla e' in forma chiusa piu' un resto convergente a 1e-7 (niente passo "g fine" come in sct_mats).
cd "$SLURM_SUBMIT_DIR/.."
module load python/3.14.3
source ~/venvs/fflo-sc/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="test/integration_audit:${PYTHONPATH:-}"
export WMAX="${WMAX:-2e5}" WORKERS="$SLURM_CPUS_PER_TASK" NW="${NW:-280}" NOMG="${NOMG:-32}" NWT="${NWT:-56}" WT_MAX="${WT_MAX:-200}" OMG_MAX="${OMG_MAX:-600}"
export NQL=12 NQH="${NQH:-14}" QMAX="${QMAX:-30}" KR="${KR:-8}" NKT="${NKT:-32}" WIN_MIN=0 NWD="${NWD:-186}" DPI_W=500 DPI_WMIN=1e-9
export SIG_EMAX=1e7 NUQMAX=1e7 NU=115 NSE="${NSE:-260}" NSM="${NSM:-140}" SIG_QUAD=simpson SIG_LOG="${SIG_LOG:-1}"   # 11 nov: Sigma in ln Omega, punti x2
export ALPHA="${ALPHA:-0.5}" AA_M="${AA_M:-5}" STOP_TOL="${STOP_TOL:-0.0005}" STOP_G="${STOP_G:-0.0002}"
P="$1"; START="$2"; SUF="${3:-poli}"
R=out/report_20261103/mini_sct
T="M$P$SUF"
L="$R/$T.log"
CATENA="${CATENA:-0}"
[ -f "$R/$T.npz" ] && START="$R/$T.npz"
echo "== job $SLURM_JOB_ID giro $CATENA da $START (KR $KR NKT $NKT QMAX $QMAX NWT $NWT WT_MAX $WT_MAX OMG_MAX $OMG_MAX NOMG $NOMG GI_CUBICA ${GI_CUBICA:-0} DELTA ${DELTA:-1e-6} OCC_FEDELE ${OCC_FEDELE:-0} G_FISSO ${G_FISSO:--} NW $NW RICETTA ${RICETTA_ID:--})" >> "$L"
n0=$(wc -l < "$L")                                         # 19 nov: la convergenza si cerca SOLO in questa esecuzione
timeout 10200 python3 -u test/integration_audit/sct_poli.py "$P" max "${NIT:-400}" "$T" "$START" >> "$L" 2>&1
rc=$?
# VERIFICA_RADICE (19 nov): run di verifica della radice (1 iterazione a NW 4480 dallo stato candidato): comunque sia andata, il verdetto
# lo da' radice.slurm in modo VERIFICA (confronto completo ingresso/uscita); nessuna catena
if [ -n "${VERIFICA_RADICE:-}" ]; then
  cd "$SLURM_SUBMIT_DIR"
  if jid=$(sbatch --parsable --partition=m1,m2,m3,m4,m5,m6,m7 --job-name=radice --export=ALL,VERIFICA_RADICE= radice.slurm "$P" VERIFICA "$VERIFICA_RADICE" "$T"); then
    echo "== job $SLURM_JOB_ID: verifica finita (rc $rc) -> verdetto nel job $jid" >> "../$L"
  else
    echo "== job $SLURM_JOB_ID: ERRORE invio del verdetto di verifica" >> "../$L"; exit 1
  fi
  exit 0
fi
if tail -n +$((n0 + 1)) "$L" | grep -a -q "convergenza:"; then
  echo "== job $SLURM_JOB_ID: convergenza" >> "$L"
  # SCALA (16 nov): sweep in P ad accoppiamento fissato per continuazione.  Il prossimo P della lista parte da QUESTO stato convergito
  # (stesso g: riprende anche la distanza dalla criticita'), con la stessa SUF; la lista si accorcia di uno a ogni punto.
  SCALA="$(echo ${SCALA:-})"
  if [ -n "$SCALA" ]; then
    PN="${SCALA%% *}"; RESTO="$(echo ${SCALA#"$PN"})"
    cd "$SLURM_SUBMIT_DIR"
    echo "== job $SLURM_JOB_ID: scala -> P $PN da $R/$T.npz (restano: ${RESTO:-nessuno})" >> "../$L"
    SCALA="$RESTO" sbatch --partition=m1,m2,m3,m4,m5,m6,m7 --job-name=sct_poli --export=ALL,CATENA=0,SCALA="$RESTO" sct_poli.slurm "$PN" "$R/$T.npz" "$SUF"
  fi
  # RADICE (19 nov): sweep a coupling fisso con run a d fisso; alla convergenza il passo successivo lo decide radice.slurm
  # (integration_audit/radice_d.py: g delle storie convergenti a questa P con la ricetta ricetta_poliD.env, radice in ln d)
  if [ "${RADICE:-0}" = 1 ]; then
    cd "$SLURM_SUBMIT_DIR"
    if jid=$(sbatch --parsable --partition=m1,m2,m3,m4,m5,m6,m7 --job-name=radice --export=ALL radice.slurm "$P"); then
      echo "== job $SLURM_JOB_ID: radice -> prossimo passo a P $P (job $jid)" >> "../$L"
    else
      echo "== job $SLURM_JOB_ID: ERRORE invio di radice.slurm per P $P: catena ferma (lucchetto resta)" >> "../$L"; exit 1
    fi
  fi
  # RADICE_AVVIA (19 nov): run del critico di riferimento della radice; a convergenza parte un radice.slurm per ogni "P[:d0]" della
  # lista (con RADICE_AVVIA vuota, cosi' le catene non lo rilanciano)
  if [ -n "${RADICE_AVVIA:-}" ]; then
    cd "$SLURM_SUBMIT_DIR"
    echo "== job $SLURM_JOB_ID: critico pronto -> radice per: $RADICE_AVVIA" >> "../$L"
    errori=0
    for c in $RADICE_AVVIA; do
      IFS=: read -r P0 D00 <<< "$c"
      if jid=$(sbatch --parsable --partition=m1,m2,m3,m4,m5,m6,m7 --job-name=radice --export=ALL,RADICE_AVVIA= radice.slurm "$P0" ${D00:+"$D00"}); then
        echo "== job $SLURM_JOB_ID: radice P $P0 -> job $jid" >> "../$L"
      else
        echo "== job $SLURM_JOB_ID: ERRORE invio radice per P $P0 (lucchetto di P $P0 resta)" >> "../$L"; errori=1
      fi
    done
    rm -rf "../$R/radice_critico_M${P}_${RICETTA_ID}.lock"   # il critico e' pronto: il suo lucchetto (critico + ricetta) non serve piu'
    [ "$errori" = 0 ] || exit 1
  fi
  exit 0
fi
if [ "$rc" -ne 0 ] && [ "$rc" -ne 124 ]; then              # 124 = fine del tempo (si riparte), altro = errore: niente catena a vuoto
  echo "== job $SLURM_JOB_ID: errore (codice $rc), catena fermata" >> "$L"; exit 1
fi
if [ "$CATENA" -ge "${CATENA_MAX:-8}" ]; then
  echo "== job $SLURM_JOB_ID: $CATENA giri senza convergenza, catena fermata" >> "$L"; exit 0
fi
cd "$SLURM_SUBMIT_DIR"
if ! sbatch --partition=m1,m2,m3,m4,m5,m6,m7 --job-name=sct_poli --export=ALL,CATENA=$((CATENA + 1)) sct_poli.slurm "$P" "$START" "$SUF"; then
  echo "== job $SLURM_JOB_ID: ERRORE reinvio della catena (giro $((CATENA + 1)))" >> "../$L"; exit 1
fi
