#!/bin/bash
# Quadro delle storie Matsubara a distanza fissata M<P>poliD<d> (da test/):  bash quadro_dfisso.sh
# Per P: d, iterazioni, g, quanto si muove g, D, Z, stato del job; poi il d* che da' g = G (default 0.0877).  G=0.1 bash ... per un altro g.
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LC_ALL=C
[ -n "${VIRTUAL_ENV:-}" ] || { source /etc/profile.d/modules.sh 2>/dev/null; module load python/3.14.3 2>/dev/null; source ~/venvs/fflo-sc/bin/activate 2>/dev/null; }
python3 integration_audit/quadro_dfisso.py
