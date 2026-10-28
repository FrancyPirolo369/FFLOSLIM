#!/bin/bash
# Ricetta UNIVOCA della linea critica (2026-10-26): le stesse opzioni di run_test.py a ogni P, nessuna regola.
# L'unico posto dove stanno le opzioni: i lanciatori le prendono da qui (source test/ricetta.sh; ARGS="$(ricetta)").
# Il perche' di ogni opzione, il test che la giustifica e il suo stato sono in doc/ricetta.md: chi cambia una riga qui
# aggiorna anche li'.
#
# Rispetto alla ricetta del 22 ottobre (fissa + regola su P):
#   - Lambda 10, taper alle soglie vestite (+80), tabella fino a Omega = 420, Sigma fino a w = 400 con 289 nodi a OGNI P
#     (prima solo da P >= 0.85; con Lambda 6 il disco a 0.85 era troppo piatto di 3-6e-5 e g sottostimato di 0.005 contro
#     la Thouless esatta, con Lambda 10 + dressed end g entro 0.001 e massimo a Q = 0 come l'esatto: banco 22 ott);
#   - la sottrazione A0 resta (26 ott): senza, a P 0.97-0.98 il residuo della bolla fra Omega ~100 e la fine del taper
#     (ramo libero del minoritario per maggioritario, due picchi stretti) esce 30-40 volte piu' rugoso, il disco
#     sbaglia di 10-25e-5 contro l'esatto e la run esplode (0.98 it2: contact +76%); con la sottrazione 2-3e-5.
#     L'opzione --impi-no-sub resta nel codice, spenta: a 0.85 equivale, sopra 0.95 NON usarla;
#   - --sigma-eps-ir 1e-7: nodi in eps fitti verso 0 nella media del partner di Sigma (banco 26 ott contro la forza
#     bruta: ImSigma a |w| < 4e-3 sbagliata da decine a centinaia di % a 0.50/0.75/0.85/0.98 senza, 1-3% con).
#   - --omega-dressed-step 0.1 (27 ott): nodi Omega passo 0.1 attorno alla soglia del continuo vestito (|sigma0_dn| + 4,
#     si sposta con sigma0).  Senza, il gradino della bolla li' cade a caso fra nodi distanti 2.4-4: 0.97 it8 aveva il
#     disco storto di 3-28e-5 contro l'esatto, con il blocco entro 1.1e-5 (3.8 a qff); 0.95/0.98 a posto solo per caso.
#   - --sigma-tail-2d, --w-update-min -400, --sigma-nomega 296 (28 ott): nessun valore di Sigma copiato dalla cuba
#     precedente.  Oltre 396 la riga continua con la forma 2D del continuo vestito fittata sulla parte fresca (a 396
#     ImSigma vale ancora ~-1.1, la coda 1/ln^2 comincia a ~1e6) e la KK prende la coda fino a infinito; il lato
#     negativo e' calcolato fino a -400 (prima copiato sotto -216: fino a 2e-2 sul maggioritario), zero oltre.
#     0.98 it8: sigma0_dn -1.17, un passo g +0.0004; 296 nodi = stessa densita' di prima sulla finestra piu' larga.
# Da validare: Lambda 10 a P bassa (passo sul cluster contro la ricetta del 22 ottobre).
# Solo bash (sul login di ophfe1 non c'e' python).  Niente virgole (sbatch --export taglia ARGS alla prima virgola).

RICETTA="--alpha 0.4 --delta 1e-06 --thouless-q-mode disk-max --q-pin-cluster 0.006 \
--k-update-max 8 --high-k-sigma pair-contact --contact-tail --high-k-internal-sigma0 --high-k-dress translate \
--pintmax 12 --core-n 64 --sigma-nk 18 --sigma-k-kf-offsets 0.01:0.03:0.1:0.3:0.6 --sigma-omega-dense-w 0.06 \
--sigma-omega-ir 0.001 --sigma-cell-window --sigma-omega-union --sigma-ring-eps-core 0.002 --sigma-eps-ir 1e-07 \
--sigma-nomega 296 --w-update-min -400 --w-update-max 400 --sigma-tail-2d \
--cube-eta 1e-05 --w-base-ir 1e-06 --pole-all-roots --pair-pole-deposit \
--bubble-lambda 10 --omega-tail-max 420 --omega-dressed-step 0.1 \
--p-nodes 181 --p-feature-width 0.08 --p-feature-nodes 32 --p-feature-mode kf_only --impi-p-graded-min 1e-06 \
--lattice-dw 0.00025 --lattice-n-linear 160 --lattice-n-tail 400 --lattice-ir 1e-06 --impi-eps-union 0.12 \
--angular-feature-nodes 21 --phi-energy-step 0.125 --omega-per-row --partner-table --skip-guard-rows \
--control-analytic --qp-control-rmax 1 --qp-e-interp-k2 --qp-z-local --qp-branch-track --qp-gamma-floor 1e-05 \
--coherent-angle-mode phipanel --coherent-nk 192 --coherent-phi-panels 12 --coherent-phi-feature-n 12 \
--coherent-graded-min 1e-06 --coherent-k-graded-n 40 \
--taper-mode qcut_cosine --taper-stop 10 --taper-qfreeze 1 --taper-dressed-end 80 --ref-sigma0-shift 1 \
--uv-complement 1 --uv-guard-lambda 2 --ref-kk-fine-step 0.00025 --eta-floor exact_zero \
--density-eta-tail-subtract --density-tail-model --bubble-bound-stop 3 --prune-keep 2"

# P resta come argomento facoltativo solo per compatibilita' coi lanciatori (ricetta 0.85): non cambia niente
ricetta() {
  echo "$RICETTA"
}
