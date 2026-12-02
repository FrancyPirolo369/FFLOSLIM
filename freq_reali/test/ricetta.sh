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

# ===================== RICETTA FINALE (3 nov 2026) =====================
# = RICETTA qui sopra + due correzioni uguali a ogni P + un ramo in Lambda scelto da P.  Il perche' di ogni riga e le
# prove sono in doc/ricetta.md, sezione "Ricetta finale".  Si usa con: ricetta_finale P  (o test/launch_finale.sh).
#
# Uguali a ogni P:
#   --impi-sub-omega-min 30       sottrazione A0 della bolla solo a |Omega| >= 30.  Sotto, vicino a kF, la A0*A0 sulla
#                                 griglia esce ~12% troppo grande (A0 piu' stretta della A vera): gobba a Q piccolo a
#                                 0.85/0.90, celle tagliate a 0.98.  Sopra serve (rami nudi stretti a Omega 100-130 ad
#                                 alta P).  Disco entro pochi 1e-5 dall'esatto a 0.30/0.50/0.90/0.98.
#   --thouless-q-mode disk-max    massimo di ReGamma^-1(Q, 0) su 0 < Q <= Q_FF, mai oltre Q_FF (viene gia' dalla RICETTA,
#                                 qui solo per dirlo).  A P bassa il disco sale fino a Q_FF: pin a Q_FF.  Ad alta P il
#                                 disco e' un altopiano piatto entro ~1e-5 attorno a Q = 0: pin sul suo massimo.
#                                 NON qff-or-zero: pinna alla Q > 0 piu' piccola e lascia l'altopiano sopra il livello
#                                 critico (3 nov, 0.80: +10-18 delta su Q < 0.18, peso di coppia x3, densita' del
#                                 minoritario e contact in fuga, g fermo; con disk-max stabile).
FINALE="--impi-sub-omega-min 30 --thouless-q-mode disk-max"
# Ramo BASSO (P < P_SOGLIA, FFLO): Lambda 6, tabella senza coda oltre la fine nuda, Sigma fino a +-400 (della RICETTA).
#   Lambda 13 a 0.30 sbaglia il livello di ReGamma^-1 di +58e-5 e la forma di 20-67e-5 contro l'esatto (il residuo a
#   Omega 40-120 non lo regge il taper); Lambda 6 entro 2e-5.  La soglia vestita e' ~2: niente stati profondi da coprire.
RAMO_BASSO="--bubble-lambda 6 --p-nodes 181 --omega-tail-max 0"
# Ramo ALTO (P >= P_SOGLIA): Lambda 13, tabella fino a Omega = 520, Sigma fino a +-500 con 370 nodi.
#   La soglia vestita W_d = mu_up - mu_dn - sigma0_up - sigma0_dn cresce (8 a 0.50, 68 a 0.90, 100-135 a 0.97-0.98) e
#   il taper finisce a W_d + 80: la bolla deve essere completa fin li'.  Lambda 6 sottostima g di 0.005 a 0.85 e 0.046
#   a 0.97.
RAMO_ALTO="--bubble-lambda 13 --p-nodes 235 --omega-tail-max 520 --w-update-min -500 --w-update-max 500 --sigma-nomega 370"
# Soglia: a 0.50 Lambda 6 e Lambda 13 vanno bene entrambi, a 0.30 solo Lambda 6 -> il passaggio sta fra 0.30 e 0.50;
# 0.45 tiene 0.40 (e la spazzata 0.41-0.44) sul ramo provato a 0.30 e a 0.50.
P_SOGLIA=0.45

ricetta_finale() {   # ricetta_finale P  ->  tutte le opzioni di run_test per quella P, ognuna una volta sola
  local P="${1:?ricetta_finale: serve P}" agg r o
  if awk -v p="$P" -v s="$P_SOGLIA" 'BEGIN { exit !(p < s) }'; then agg="$FINALE $RAMO_BASSO"; else agg="$FINALE $RAMO_ALTO"; fi
  r=" $RICETTA"
  for o in $(echo "$agg" | grep -o -- '--[a-z0-9-]*'); do   # tolgo dalla RICETTA il valore che il ramo sostituisce
    r=$(echo "$r" | sed -E "s/ $o [^ ]+//")
  done
  echo "${r# } $agg"
}

# ===================== RICETTA DELLA LINEA (5 nov 2026) =====================
# = RICETTA FINALE, un solo cambio a ogni P: pin sul massimo di ReGamma^-1(Q, 0) su 0 < Q <= 2 Q_FF (global-max) al posto
# di 0 < Q <= Q_FF (disk-max).  E' la regola del ciclo indipendente in Matsubara: per costruzione nessuna riga e' sopra il
# livello critico, quindi Gamma resta analitica (sulle righe sopracritiche non lo e', 4 nov: L6tT 16-18 righe, L6tM 0).
# A P bassa il pin va dove sta il massimo, 1.01-1.05 Q_FF; ad alta P e' lo stesso altopiano di disk-max.
ricetta_linea() {    # ricetta_linea P  ->  tutte le opzioni di run_test per quella P
  ricetta_finale "${1:?ricetta_linea: serve P}" | sed 's/--thouless-q-mode disk-max/--thouless-q-mode global-max/'
}

# ===================== RICETTA LISCIA (16 nov 2026, solo in freq_reali) =====================
# = RICETTA DELLA LINEA + --static-row-smooth: la riga statica ReGamma^-1(Q, 0) e' resa liscia attorno al massimo e il pin
# va sul massimo continuo (fflo/riga_statica.py).  Col pin sulla riga piu' alta il ciclo fissa la criticita' su un errore
# numerico della riga statica (1-3e-6 con la ricetta finale, 1e-5..6e-5 con le ricette prima del 3 nov) e lavora a un
# delta efficace piu' grande di delta = 1e-6.  Prove locali in LEGGIMI.md.
# Facoltativo, NON nella ricetta: --phi-pk-gl 3 (Gauss-Legendre nell'integrale angolare della bolla; toglie un tremolio di
# ~0.5e-6 fra righe vicine ma la bolla costa 2.4 volte: con la riga liscia non serve).
ricetta_liscia() {   # ricetta_liscia P  ->  tutte le opzioni di run_test per quella P
  echo "$(ricetta_linea "${1:?ricetta_liscia: serve P}") --static-row-smooth"
}

ramo_finale() {      # ramo_finale P  ->  "basso" o "alto" (per i messaggi dei lanciatori)
  awk -v p="${1:?}" -v s="$P_SOGLIA" 'BEGIN { print (p < s ? "basso (Lambda 6)" : "alto (Lambda 13)") }'
}

p_dal_nome() {       # p_dal_nome P0p775_s75  ->  0.775
  local x="${1%%_*}"
  echo "0.${x#P0p}"
}
