#!/bin/bash
#SBATCH --job-name=coda
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --qos=normal
#SBATCH --account=teorica
#SBATCH --constraint=matrix
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=56
#SBATCH --mem=80G
# Diagnostica della coda di n(k) sugli stati sct_poli (11 nov 2026).  Da test/:
#   sbatch --partition=m1,m2,m3,m4,m5,m6,m7 coda.slurm tan M0.75poliKL M0.85poliKL ...   contatto dalle coppie + Luttinger (tan_c.py)
#   sbatch --partition=m1,m2,m3,m4,m5,m6,m7 coda.slurm sigma M0.75poliKL                  strada Sigma -> n(k): base, anelli, NQH 60
#   sbatch --partition=m1,m2,m3,m4,m5,m6,m7 coda.slurm gamma M0.10poliL ... M0.97poliKL   Gamma(Q, iOmega) del run buono (gamma_buono.py)
#   sbatch --partition=m1,m2,m3,m4,m5,m6,m7 coda.slurm vest M0.75poliKL ... M0.97poliKL   coppie con G vestite (tan_vestita.py)
#   sbatch --partition=m1,m2,m3,m4,m5,m6,m7 coda.slurm occ M0.97poliKL                     occupazione fedele fino a k 16 (occupazione.py)
# Griglia dei run poliKL (KR 32 ...); uscite in out/report_20261110/ (tan_c_*.txt, coda_<tag>.log)
cd "$SLURM_SUBMIT_DIR/.."
module load python/3.14.3
source ~/venvs/fflo-sc/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="test/integration_audit:${PYTHONPATH:-}"
export WORKERS="$SLURM_CPUS_PER_TASK"
export WMAX=2e5 NW=280 NWD=186 DPI_W=500 DPI_WMIN=1e-9 WIN_MIN=0 NQL=12 QMAX=60 KR=32 NKT=44 WT_MAX="${WT_MAX:-2000}" NWT="${NWT:-70}" OMG_MAX=600 NOMG=32
export SIG_EMAX=1e7 NUQMAX=1e7 NU=115 NSE=260 NSM=140 SIG_QUAD=simpson SIG_LOG=1 POLI_PASSO_O=1 POLI_NQR_ALTE=24
R=out/report_20261103/mini_sct
O=out/report_20261110
mkdir -p "$O"
modo="$1"; shift
case "$modo" in
  tan)
    python3 -u test/integration_audit/tan_c.py "$@" ;;
  sigma)
    T="$1"; P="${T:1:4}"; L="$O/coda_$T.log"
    echo "== job $SLURM_JOB_ID: $T base" > "$L"
    P=$P STATO=$R/$T.npz NQH=20 TAB=$O/tabs_$T.npz OUT=$O/cs_${T}_base.npz python3 -u test/integration_audit/coda_sigma.py >> "$L" 2>&1
    echo "== anelli (maglia Q fitta a |Q-k| = kF partner)" >> "$L"
    P=$P STATO=$R/$T.npz NQH=20 KS="6 10 16" FINE_Q=1 TAB=$O/tabs_$T.npz OUT=$O/cs_${T}_anelli.npz python3 -u test/integration_audit/coda_sigma.py >> "$L" 2>&1
    echo "== NQH 60 (righe della bolla a Q grande x3)" >> "$L"
    P=$P STATO=$R/$T.npz NQH=60 TAB=$O/tabs_${T}_nqh60.npz OUT=$O/cs_${T}_nqh60.npz python3 -u test/integration_audit/coda_sigma.py >> "$L" 2>&1 ;;
  vest)
    # coppie con G vestite (tan_vestita.py), uno stato per processo in parallelo + controllo statico sull'ultimo
    NP=$(( $# + 1 )); W=$(( SLURM_CPUS_PER_TASK / NP ))
    for T in "$@"; do
      WORKERS=$W VESTITA=1 python3 -u test/integration_audit/tan_vestita.py "$T" > "$O/vest_${T}_v.log" 2>&1 &
    done
    T="${@: -1}"
    WORKERS=$W VESTITA=0 TAB_SUF=_s python3 -u test/integration_audit/tan_vestita.py "$T" > "$O/vest_${T}_s.log" 2>&1 &
    wait ;;
  gamma)
    # Gamma(Q, iOmega) degli stati del run buono (gamma_buono.py), ognuno con la griglia del suo run
    for T in "$@"; do
      case "$T" in
        *poliKL) E="KR=32 NKT=44 QMAX=60 NQH=20 NWT=70 WT_MAX=2000 POLI_PASSO_O=1 POLI_NQR_ALTE=24" ;;
        *)       E="KR=8 NKT=32 QMAX=30 NQH=14 NWT=56 WT_MAX=200 POLI_PASSO_O=3 POLI_NQR_ALTE=8" ;;
      esac
      env $E python3 -u test/integration_audit/gamma_buono.py "$T" >> "$O/gamma_buono.log" 2>&1
    done ;;
  occ)
    # occupazione fedele fino a k 16 (occupazione.py) con Gamma su griglia fitta in Omega (12 nov): la parte di Gamma a energia
    # positiva deve cancellarsi nell'integrale in Omega, e con 33 nodi (fattore 2.1 fra nodi) l'interpolazione la rompe.
    # Tabella fitta in cache a parte (tab_<tag>_O<NOMG>.npz).  OCC_VARIANTI=1: controlli di convergenza sul primo stato.
    NO="${OCC_NOMG:-100}"; OM="${OCC_OMG_MAX:-600}"       # griglia pulita di Gamma: sopra Omega ~ 600 la bolla del ciclo e' rotta (12 nov)
    for T in "$@"; do
      OMG_MAX=$OM NOMG=$NO GI_CUBICA=1 OCC_TAB_SUF=_O$NO python3 -u test/integration_audit/occupazione.py "$T" > "$O/occ_${T}.log" 2>&1
    done
    if [ "${OCC_VARIANTI:-0}" = 1 ]; then
      T="$1"
      OMG_MAX=$OM NOMG=$NO GI_CUBICA=0 OCC_TAB_SUF=_O$NO OCC_SAL=_lin python3 -u test/integration_audit/occupazione.py "$T" > "$O/occ_${T}_lin.log" 2>&1
      OMG_MAX=$OM NOMG=$NO GI_CUBICA=1 OCC_TAB_SUF=_O$NO OCC_QC=6 OCC_SAL=_qc6 python3 -u test/integration_audit/occupazione.py "$T" > "$O/occ_${T}_qc6.log" 2>&1
      OMG_MAX=$OM NOMG=$NO GI_CUBICA=1 OCC_TAB_SUF=_O$NO OCC_NE=800 OCC_SAL=_ne800 python3 -u test/integration_audit/occupazione.py "$T" > "$O/occ_${T}_ne800.log" 2>&1
      OMG_MAX=$OM NOMG=100 GI_CUBICA=1 OCC_TAB_SUF=_O100 python3 -u test/integration_audit/occupazione.py "$T" > "$O/occ_${T}_O100.log" 2>&1
      OMG_MAX=600 NOMG=32 GI_CUBICA=1 OCC_TAB_SUF=_O32 python3 -u test/integration_audit/occupazione.py "$T" > "$O/occ_${T}_O32.log" 2>&1
    fi
    if [ "${OCC_VARIANTI:-0}" = 3 ]; then                 # solo il taglio in Q (QC 6, 12, 16, 20): deve non contare se Gamma e' giusta
      T="$1"
      for QC in 6 12 16 20; do
        OMG_MAX=$OM NOMG=$NO GI_CUBICA=1 OCC_TAB_SUF=_O$NO OCC_QC=$QC OCC_SAL=_qc$QC \
          python3 -u test/integration_audit/occupazione.py "$T" > "$O/occ_${T}_qc$QC.log" 2>&1
      done
    fi
    if [ "${OCC_VARIANTI:-0}" = 2 ]; then                 # interpolazione in Q della Gamma (pchip / cubica / lineare) x QC 6, 12, 16
      T="$1"
      for GQ in cubica lineare pchip; do for QC in 6 12 16; do
        [ "$GQ" = pchip ] && [ "$QC" = 12 ] && continue
        OMG_MAX=$OM NOMG=$NO GI_CUBICA=1 OCC_TAB_SUF=_O$NO OCC_GQ=$GQ OCC_QC=$QC OCC_SAL=_q${GQ:0:3}$QC \
          python3 -u test/integration_audit/occupazione.py "$T" > "$O/occ_${T}_q${GQ:0:3}$QC.log" 2>&1
      done; done
    fi ;;
  *) echo "modo sconosciuto: $modo (tan | sigma | vest | gamma | occ)"; exit 1 ;;
esac
