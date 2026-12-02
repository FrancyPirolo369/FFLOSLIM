#!/bin/bash
#SBATCH --job-name=static_seam
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --qos=normal
#SBATCH --account=teorica
#SBATCH --constraint=matrix
#SBATCH --time=01:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
# Esatto statico (test/static_gamma.py) sull'ultimo stato di ogni run della zona 0.60-0.90, dove la linea fa
# lo zig-zag (cuciture FINAL2 -> hp a 0.70 e Lambda 4 -> 6 a 0.85-0.90, punto 0.80).  Un processo per run, in
# parallelo.  Stato = cube iter(N-1)/next_cubes con la tabella snap/iterN (N = ultimo con entrambi).
# Variabile: RUNS (spazi, niente virgole; RUN oppure RUN:IT), default sotto.  Uscita: out/static_gamma/seam/<run>_it<N>.{npz,log}
# Lancio (dalla radice di SLIM sul cluster):  cd test && sbatch run_static_seam.slurm
set -uo pipefail
cd "$SLURM_SUBMIT_DIR/.."
module load python/3.14.3
source ~/venvs/fflo-sc/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl-$SLURM_JOB_ID"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

RUNS="${RUNS:-P0p60_final2 P0p65_final2 P0p70_final2 P0p70_hp P0p75_hpfix P0p80_hp P0p80_hpfix P0p85_hpfix P0p90_hpfix P0p85_L6x P0p90_L6x P0p95_L6x P0p97_L6x P0p97_L6xz}"
OUT=out/static_gamma/seam
mkdir -p "$OUT"
for RR in $RUNS; do
  # RUN oppure RUN:IT (iterazione fissata: utile se la run sta ancora girando)
  R=${RR%%:*}; N=""; [ "$RR" != "$R" ] && N=${RR#*:}
  if [ -n "$N" ] && [ ! -d "$(printf 'out/%s/iter%03d/next_cubes' "$R" $((N-1)))" ]; then echo "== $RR: mancano le cube, salto"; continue; fi
  [ -n "$N" ] || for s in $(ls -1 out/$R/snap/iter*.npz 2>/dev/null | sort -r); do
    n=$((10#$(basename "$s" .npz | sed 's/iter//')))
    if [ -d "$(printf 'out/%s/iter%03d/next_cubes' "$R" $((n-1)))" ]; then N=$n; break; fi
  done
  if [ -z "$N" ]; then echo "== $R: nessuna coppia cube/snap, salto"; continue; fi
  C=$(printf 'out/%s/iter%03d/next_cubes' "$R" $((N-1))); T=$(printf 'out/%s/snap/iter%03d.npz' "$R" "$N")
  echo "== $R it$N  cube $C  $(date +%H:%M:%S)"
  python3 test/static_gamma.py run "$C" --table "$T" --save "$OUT/${R}_it${N}.npz" > "$OUT/${R}_it${N}.log" 2>&1 &
done
wait
echo "== FINITO $(date +%H:%M:%S)"
grep -H "^ESATTA" "$OUT"/*.log
