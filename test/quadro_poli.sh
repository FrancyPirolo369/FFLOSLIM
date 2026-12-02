#!/bin/bash
# Quadro dei soli run del ciclo nuovo sct_poli (da test/):  bash quadro_poli.sh
# Coda dei job sct_poli e, per ogni storia M<P>poli / M<P>poliK: cupola, D, g, densita', W<0, stato; confronto con sct_radiale e pipeline.
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LC_ALL=C
[ -n "${VIRTUAL_ENV:-}" ] || { source /etc/profile.d/modules.sh 2>/dev/null; module load python/3.14.3 2>/dev/null; source ~/venvs/fflo-sc/bin/activate 2>/dev/null; }
python3 integration_audit/quadro_poli.py
