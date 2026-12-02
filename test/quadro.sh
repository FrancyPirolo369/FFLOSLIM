#!/bin/bash
# Quadro unico (da test/):  bash quadro.sh
# Coda con i P di ogni spazzata; punti Matsubara con criterio di convergenza; confronto con la pipeline; P ancora da far convergere.
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LC_ALL=C
[ -n "${VIRTUAL_ENV:-}" ] || { source /etc/profile.d/modules.sh 2>/dev/null; module load python/3.14.3 2>/dev/null; source ~/venvs/fflo-sc/bin/activate 2>/dev/null; }
python3 integration_audit/quadro.py
