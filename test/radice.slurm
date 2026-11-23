#!/bin/bash
#SBATCH --job-name=radice
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --qos=normal
#SBATCH --account=teorica
#SBATCH --constraint=matrix
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
# Radice g(d) = G a P fissata (19 nov 2026, v3).  Due modi:
#   radice.slurm P [d0]                         decide (integration_audit/radice_d.py):
#       LANCIA -> run a d fisso successiva (sct_poli.slurm con RADICE=1: alla sua convergenza richiama questo job)
#       FATTO  -> DA_VERIFICARE: una iterazione a NW 4480 dallo stato candidato, ALPHA=1, AA_M=0 (lo stato salvato e' F(x*)), in una
#                 storia NUOVA M<P>poliV<tag>r<job> (parte sempre dal candidato); alla fine sct_poli.slurm richiama questo job in modo
#                 VERIFICA.  Il lucchetto resta.
#       FERMO  -> fine catena, lucchetto tolto
#   radice.slurm P VERIFICA candidato verifica  verdetto (integration_audit/verifica_radice.py): VERIFICATO / NON_VERIFICATO, lucchetto
#                 tolto.
# Ambiente: ricetta UNICA test/ricetta_poliD.env (set -a) e variabili da togliere tolte.  Ogni sbatch e' controllato: se fallisce il
# job esce con errore e il lucchetto RESTA (catena da riprendere a mano, quadro_radice.sh lo segnala).
# Lucchetto: cartella out/report_20261103/mini_sct/radice_P<P>.lock (presa in modo atomico da launch_radice.sh), file info dentro.
cd "$SLURM_SUBMIT_DIR/.."
module load python/3.14.3
source ~/venvs/fflo-sc/bin/activate
set -a; source test/ricetta_poliD.env; set +a
for v in $RICETTA_UNSET RADICE_AVVIA RADICE VERIFICA_RADICE; do unset "$v"; done
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="test/integration_audit:${PYTHONPATH:-}" WORKERS="$SLURM_CPUS_PER_TASK"
P="$1"
R=out/report_20261103/mini_sct
SFX="${RADICE_ID:+_$RADICE_ID}"                         # serie (RADICE_ID vuoto = la prima)
PFX="poliD${RADICE_ID:+${RADICE_ID}_}"
LOCK="$R/radice_P$P$SFX.lock"
REG="$R/radice_P$P$SFX.log"
annota() { echo "$(date '+%F %H:%M') $*" >> "$REG"; [ -d "$LOCK" ] && echo "$(date '+%F %H:%M') job $SLURM_JOB_ID: $*" >> "$LOCK/info"; }
echo "== radice job $SLURM_JOB_ID P $P modo ${2:-decidi} $(date '+%F %T') ricetta $RICETTA_ID"
[ -d "$LOCK" ] || echo "ATTENZIONE: lucchetto $LOCK assente (catena lanciata a mano?)"

if [ "${2:-}" = VERIFICA ]; then
  riga=$(python3 -u test/integration_audit/verifica_radice.py --P "$P" --candidato "$3" --verifica "$4" | tail -n 1)
  echo "$riga"
  case "$riga" in
    VERIFICATO*|NON_VERIFICATO*) rm -rf "$LOCK"; exit 0 ;;
    *) annota "ERRORE verifica_radice.py senza verdetto (logs/radice_${SLURM_JOB_ID}.err), lucchetto lasciato"; exit 1 ;;
  esac
fi

D0="${2:-}"
riga=$(python3 -u test/integration_audit/radice_d.py --P "$P" ${D0:+--d0 "$D0"} | tail -n 1)
echo "$riga"
set -- $riga
cd "$SLURM_SUBMIT_DIR"
case "$1" in
  LANCIA)
    Pn="$2"; d="$3"; tag="$4"; seme="$5"; alpha="$6"
    case "$seme" in
      riprendi|lorentz) START=lorentz ;;           # riprendi: la storia M<P>poliD<tag> esiste, sct_poli.slurm riparte da quella
      *)                START="$R/$seme.npz" ;;
    esac
    if jid=$(sbatch --parsable --partition=m1,m2,m3,m4,m5,m6,m7 --job-name=sct_poli \
               --export=ALL,DELTA="$d",ALPHA="$alpha",RADICE=1,CATENA=0 sct_poli.slurm "$Pn" "$START" "$PFX$tag"); then
      cd ..; annota "inviato job $jid: M${Pn}$PFX$tag d $d"
    else
      cd ..; annota "ERRORE invio della run M${Pn}$PFX$tag: catena ferma, lucchetto lasciato"; exit 1
    fi ;;
  FATTO)
    Pn="$2"; d="$3"; storia="$5"
    SUFV="poliV${storia#M${Pn}poli}r$SLURM_JOB_ID"
    if jid=$(sbatch --parsable --partition=m1,m2,m3,m4,m5,m6,m7 --job-name=sct_poli \
               --export=ALL,NW=4480,DELTA="$d",ALPHA=1,AA_M=0,CATENA=0,NIT=1,CATENA_MAX=0,STOP_TOL=0,STOP_G=0,VERIFICA_RADICE="$storia" \
               sct_poli.slurm "$Pn" "$R/$storia.npz" "$SUFV"); then
      cd ..; annota "DA_VERIFICARE $Pn $storia: verifica M${Pn}$SUFV job $jid (NW 4480, ALPHA 1, AA_M 0, 1 iterazione)"
    else
      cd ..; annota "ERRORE invio della verifica di $storia: lucchetto lasciato"; exit 1
    fi ;;
  RAFFINA)
    # candidato NON_VERIFICATO e mai cambiato dopo: si continua LA SUA storia (sct_poli.slurm riparte dal suo stato) con criteri di
    # convergenza 5x piu' stretti; alla convergenza radice.slurm lo ritrova FATTO (stato nuovo) e lo rimanda in verifica
    Pn="$2"; d="$3"; tag="$4"
    if jid=$(sbatch --parsable --partition=m1,m2,m3,m4,m5,m6,m7 --job-name=sct_poli \
               --export=ALL,DELTA="$d",ALPHA=0.2,RADICE=1,CATENA=0,STOP_TOL=1e-4,STOP_G=5e-5 sct_poli.slurm "$Pn" lorentz "$PFX$tag"); then
      cd ..; annota "inviato job $jid: raffinamento di M${Pn}$PFX$tag (STOP_TOL 1e-4, STOP_G 5e-5)"
    else
      cd ..; annota "ERRORE invio del raffinamento di M${Pn}$PFX$tag: lucchetto lasciato"; exit 1
    fi ;;
  FERMO) cd ..; rm -rf "$LOCK" ;;
  *) cd ..; annota "ERRORE radice_d.py senza azione (logs/radice_${SLURM_JOB_ID}.err), lucchetto lasciato"; exit 1 ;;
esac
