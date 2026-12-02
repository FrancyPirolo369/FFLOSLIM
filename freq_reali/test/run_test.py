#!/usr/bin/env python3
"""TEST DRIVER 2026-09-24 -- copy of ../run_fflo.py with the knobs the cluster test
matrix needs (see test/submit.sh).  The core pipeline (fflo/, run_fflo.py) is not
touched; this file only adds:
  --omega-mode      pair omega features (default zero_and_thresholds, not zero)
  --bubble-lambda   Lambda of the pair bubble, also in the q_table_max budget
  --k-update-max    explicit Sigma update window (+ --allow-partial-q-support)
  --pair-shift-freeze   freeze the Thouless shift at this run's first iteration
  --time-budget     never start an iteration that would overrun the walltime
  an NK4dn log line per iteration (n(k) k^4 of the minority spin)

The FFLO self-consistency loop: one entry point, one place for every default.

Replaces submit_long.sh + run_long.sh + loop_wide.py.

WHY
---
In the old tree a run's configuration did not live in any single file.  It was
assembled from five layers -- Python defaults, loop_wide.py's LOOP_* defaults,
run_long.sh's exports and inline assignments, submit_long.sh's sbatch --export,
and whatever happened to be in the submitting shell (because of --export=ALL).
Six of the twelve loop knobs were assigned INLINE in run_long.sh, so exporting
them had no effect and failed silently.  On 2026-09-21 an identical re-run of
gammafix/iter019 produced an ImSigma differing by 18% at large k and the cause
could not be identified, because none of the governing variables was written down.

Here every knob is a field of CONFIG below, with its default and a one-line
rationale.  Nothing is read from the environment behind your back, and every run
writes the full resolved configuration to <out>/config.json before doing any work.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

# the repo root (this file lives in test/): cwd of the stages and base of seed-dir
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------------------
# EVERY KNOB, ONE PLACE.  (name, default, help)
# ---------------------------------------------------------------------------
CONFIG = [
    # --- what to run -------------------------------------------------------
    ("out",          "out/run",  "output directory; iterNNN/ are created under it"),
    ("iters",        20,         "how many iterations to run in this invocation"),
    ("target",       0,          "stop once this many iterations exist in total "
                                 "(0 = just do --iters more)"),
    ("up",           "",         "starting spin-up cube; empty = resume, else seed"),
    ("down",         "",         "starting spin-down cube"),
    ("seed-dir",     "seeds",    "where the warm seed cubes live"),
    ("resume",       True,       "continue from the last iteration that has BOTH "
                                 "next cubes; a half-written iteration is discarded"),
    ("workers",      8,          "process pool size for both stages"),

    # --- the self-consistency itself --------------------------------------
    ("alpha",        0.3,        "Picard mixing: Sigma_new = a*fresh + (1-a)*seed"),
    ("delta",        1e-3,       "subcritical delta: Re Gamma^-1(qff,0) is pinned "
                                 "to -delta"),
    ("pair-shift-fixed", None,   "freeze the Thouless shift at this value instead of "
                                 "recomputing it every iteration.  The shift "
                                 "constrains ONE point while the contact is an "
                                 "integral over (Q,Omega); re-pinning is the prime "
                                 "suspect for the runaway (contact 0.576 -> 1.081 in "
                                 "13 iterations, vs 0.2745 converged when frozen)"),
    ("pair-shift-freeze", False, "freeze the Thouless shift at the value measured by "
                                 "THIS run's first iteration (read back from "
                                 "iter<first>/density on resume).  Use this instead "
                                 "of --pair-shift-fixed: the -0.019825 used so far is "
                                 "the turbo-grid value, 34% off the converged one"),

    # --- the budget --------------------------------------------------------
    ("pintmax",      6.0,        "SIGMA_PN_PINTMAX: internal momentum cutoff in "
                                 "Sigma.  NOT an accuracy knob -- 89% of the pair "
                                 "weight sits at Q<=2, so the dominant internal "
                                 "momentum is p~k and this cancels the dominant "
                                 "channel for k > pintmax+1"),
    ("q-cap",        20.0,       "ceiling on q_table_max; the real limit is "
                                 "k_max_cube - bubble_lambda - 0.1"),
    ("bubble-lambda", 4.0,       "Lambda of the pair bubble (pairbuild --bubble-p-int-max). "
                                 "It cuts |k_up| < Lambda, NOT the relative momentum, "
                                 "while the vacuum reference is Galilean: for Q >~ 2 "
                                 "Lambda the whole vacuum ImPi (1/8) is missing and "
                                 "Gamma's bound state is pushed to threshold (measured "
                                 "2026-09-24).  Raising it shrinks q_table_max"),
    ("truncation-fix", "none",   "none|physical|label: add to ImPi the free weight "
                                 "outside the disk |k_up| < bubble_lambda before the KK "
                                 "(test/fix_truncation.py).  physical = energies "
                                 "k^2/m - (mu + sigma0), what the cube has at large k: "
                                 "the validated choice (2026-09-24 Lambda scan)"),
    ("taper-mode",   "qkin_cosine", "pair_gamma --residual-omega-taper-mode "
                                 "(cosine|hard|none|qkin_cosine|qkin_hard|qcut_cosine; qcut = "
                                 "residuo intero fino a dove la bolla con |p| <= Lambda e' completa, "
                                 "sfumato solo negli ultimi taper-stop, 2026-10-04).  Any "
                                 "value other than the pairbuild one runs pair_gamma "
                                 "separately, like --truncation-fix"),
    ("taper-stop",   20.0,       "pair_gamma --residual-omega-taper-stop"),
    ("im-sign-guard", "on",      "pair_gamma --im-inv-sign-guard on|off (clamps "
                                 "wrong-sign Im Gamma^-1; 7% of the cells at P=0.65)"),
    ("p-nodes",      0,          "pairbuild --p-nodes (0 = profile default, 31 for "
                                 "turbo on [0, Lambda]: scale it with Lambda or a larger "
                                 "Lambda also means a coarser p grid)"),
    ("coherent-nk",  0,          "pairbuild --coherent-nk (0 = profile default, 96 "
                                 "for turbo on [0, Lambda]; scale it with Lambda too)"),
    ("k-update-max", 0.0,        "override k_update_max (0 = q_table_max - pintmax).  "
                                 "The tail channel (pair at Q<~3, fermion at p~k) "
                                 "needs pintmax >= k_update_max + ~3; the formula does "
                                 "not enforce it"),

    # --- resolution --------------------------------------------------------
    ("core-n",       40,         "q nodes in [0, 2.2], packed around 0 and qff"),
    ("tail-n",       19,         "q nodes above 2.2 (auto-rescaled with the span)"),
    ("sigma-nk",     24,         "k points where Sigma is really evaluated"),
    ("sigma-nomega", 41,         "omega points where Sigma is really evaluated; "
                                 "cost is sigma_nk * sigma_nomega per spin"),
    ("n-theta",      32,         "angular nodes in the density stage"),
    ("omega-chunk",  1000,       "density --omega-chunk: Sigma omega nodes per call of the row engine.  "
                                 "The theta-averaged fermion table (1200 Q x 32 theta x ~1340 eps) does "
                                 "not depend on omega but is rebuilt at every call: density's own default "
                                 "16 rebuilds it 7x per k row with 97 nodes.  1000 = one call per row: "
                                 "Sigma x6.3 faster, ImSigma changes by <= 2e-5 relative (2026-10-02)"),
    ("profile",      "turbo",    "pairbuild quadrature preset: turbo|quick|gold"),
    ("impi-eps-union", 0.0,      "PROD_UNION: half-width of the eps-lattice core copied "
                                 "onto eps = Omega in the ImPi integral (pairbuild "
                                 "--eps-union-core); 0 = off.  0.12 removes the sawtooth "
                                 "at the eps nodes (validated locally 2026-09-29).  With control-analytic it is "
                                 "combined with impi-eps-window (2026-10-06): cures the wrong-sign ImPi "
                                 "windows at Omega<0 at high P (minority Fermi level at eps = Omega)"),
    ("impi-eps-window", True,    "pairbuild --eps-window-only: evaluate the grid residual only on the eps "
                                 "nodes of the T = 0 window [0, Omega] (the thermal kernel vanishes "
                                 "outside).  Bit-identical ImPi, ~2.5x less residual work (2026-10-02); "
                                 "skipped automatically with --impi-eps-union"),
    ("lattice-dw",   1.0e-3,     "pairbuild fine spacing of the Omega/eps lattices (the "
                                 "linear block keeps its width).  2.5e-4 resolves the "
                                 "minority QP at kF at high P (FWHM 2 Z eta ~ 2e-4) and "
                                 "removes the spurious Q rows near qff (2026-09-29)"),
    ("angular-feature-nodes", -1, "pairbuild --angular-feature-nodes: angular nodes in the "
                                 "window around the partner kF (turbo 7; -1 = profile default).  "
                                 "At high P the minority pole is ~1e-4 wide and 7 nodes alias it "
                                 "(spikes in the radial integrand, 2026-10-01): 21 halves the "
                                 "spurious bump beyond qff"),
    ("p-feature-width", -1.0,    "pairbuild --p-feature-width: half-width of the dense p windows of the "
                                 "grid residual (negative = profile default, turbo 0).  0.08 with 21 "
                                 "nodes and p-feature-mode kf_only (73 nodes) resolves the well of "
                                 "A*A - A0*A0 at p = kF_up: one-step g_c error from 0.02-0.08 to <= 0.006 "
                                 "for P = 0.10-0.75 (test/energy_bubble/pwindow_probe.py, 2026-10-02); "
                                 "residual cost per Q row x3.3"),
    ("p-feature-nodes", -1,      "pairbuild --p-feature-nodes: nodes per p window (negative = profile)"),
    ("p-feature-mode", "",       "pairbuild --p-feature-mode kf_only|kf_and_shells (empty = pairbuild "
                                 "default kf_and_shells)"),
    ("sigma-omega-dense-w", 0.0, "density --sigma-omega-dense-half-width: add the w_base nodes "
                                 "with |w| <= this to the Sigma omega nodes (0 = off).  At high P "
                                 "the minority polaron band is 0.02-0.07 wide and the 97 index-"
                                 "uniform nodes are ~7e-3 apart near 0 (3 nodes across the band "
                                 "at P = 0.90)"),
    ("sigma-omega-dense-stride", 2, "take every n-th w_base node in that dense block"),
    ("sigma-k-kf-offsets", "",   "density --sigma-k-kf-offsets: d values separated by ':' (NOT commas: "
                                 "sbatch --export splits ARGS at commas), extra Sigma k "
                                 "nodes at kF*(1 -+ d) for each spin ON TOP of sigma-nk (empty = "
                                 "off).  Default nodes near kF sit at ~0.5 and ~1.6-2.2 kF at high P"),
    ("lattice-n-linear", 0,      "pairbuild --lattice-n-linear: nodi del blocco lineare dei reticoli Omega/eps (passo "
                                 "lattice-dw).  0 = quelli del profilo, riscalati per tenere la stessa larghezza.  Ad alta "
                                 "P conviene fissarli (es. 160, quanti ne ha la produzione a dw 2.5e-4) e scalare lattice-dw con 1-P: la banda QP del minoritario "
                                 "E*_F_dn ~ 0.26 (1-P) resta risolta con lo stesso numero di nodi (2026-10-06)"),
    ("lattice-n-tail", 0,         "pairbuild lattice tail nodes; 0 keeps the profile "
                                 "default (turbo 20, quick 45, gold 70)"),
    ("eps-lattice-n-tail", 0,     "pairbuild epsilon-lattice tail nodes only; 0 follows "
                                 "lattice-n-tail. Useful for epsilon convergence tests without "
                                 "changing the sampled external Omega grid"),
    # 2026-10-19: subcritical delta piccolo (1e-6).  La scala infrarossa del modo critico delta / s scende a
    # 1e-6..1e-5: ogni anello della catena deve risolvere sotto di essa e l'allargamento delle G deve stare sotto
    # (eta / c)^2 < delta / s.  Tutto spento di default.
    ("cube-eta", 0.0,            "eta delle cube (allargamento delle G in bolla, Sigma e densita'): sostituito nelle cube "
                                 "di partenza e ricopiato nelle successive.  0 = quello della cuba (1e-3).  Per delta 1e-6: 1e-5"),
    ("w-base-ir", 0.0,           "nodi geometrici +-[w-base-ir, w-base-ir-top) inseriti una volta in w_base e nelle righe delle "
                                 "cube di partenza (test/cube_ir_regrid.py).  0 = spento"),
    ("w-base-ir-top", 1.0e-3,    "estremo superiore dei nodi IR di w_base (passo di w_base vicino a 0)"),
    ("w-base-ir-ppd", 6.0,       "nodi per decade dei nodi IR di w_base"),
    ("sigma-omega-ir", 0.0,      "density --sigma-omega-ir: Sigma su tutti i nodi di w_base con |w| < valore.  0 = spento"),
    ("lattice-ir", 0.0,          "pairbuild --lattice-ir: nodi geometrici +-[valore, lattice-dw) nei reticoli Omega/eps "
                                 "della bolla.  0 = spento"),
    ("lattice-ir-ppd", 6.0,      "nodi per decade di lattice-ir"),
    ("q-pin-cluster", 0.0,       "righe Q geometriche +-[q-pin-cluster-min, valore] attorno al pin dell'iterazione "
                                 "precedente: il massimo sulle righe = massimo continuo (niente fettina supercritica fra "
                                 "due righe, a (dQ/2)^2 >> delta).  0 = spento"),
    ("q-pin-cluster-min", 3.0e-5, "distanza minima dal pin delle righe del grappolo"),
    ("q-pin-cluster-n", 14,      "righe per lato del grappolo"),
    ("q-pin-cluster-center", 0.0, "centro del grappolo alla prima iterazione (0 = qff); poi il pin precedente"),
    ("static-row-smooth", False, "density --static-row-smooth (16 nov, freq_reali): riga statica ReGamma^-1(Q, 0) liscia attorno "
                                 "al massimo e pin sul massimo continuo (fflo/riga_statica.py).  Il pin sulla riga piu' alta cade "
                                 "su un errore numerico di 1e-5..6e-5 e lascia il resto a un delta efficace 10-50 volte delta"),
    ("phi-pk-gl",    0,          "IMPI_PHI_PK_GL (16 nov, freq_reali): punti di Gauss-Legendre per tratto fra i nodi del partner "
                                 "nell'integrale angolare della bolla (0 = trapezio, com'era).  Col trapezio ImPi(Q, Omega) ha "
                                 "un dente di sega in Q (test/prove/prova_angolo.py)"),
    ("sigma-spins-parallel", False, "density --sigma-spins-parallel (17 nov, freq_reali): Sigma_up e Sigma_down insieme, "
                                 "meta' dei worker ciascuna (28 righe per spin = 28 worker: l'altra meta' dei core stava ferma)"),
    ("stop-tol",     0.0,        "18 nov (freq_reali): ferma la run quando contact e distanza dalla criticita' cambiano meno di "
                                 "questa frazione per 3 iterazioni di fila (scrive out/CONVERGED).  0 = spento"),
    ("stop-d-abs",   2.0e-6,     "18 nov (freq_reali): pavimento assoluto sulle variazioni di d nel criterio di --stop-tol"),
    ("min-distance", 0.0,        "18 nov (freq_reali), solo a g fisso: ferma la run (codice 3, out/SOPRACRITICO) se la distanza "
                                 "dalla criticita' d = shift - max ReGamma^-1(Q, 0) scende sotto questo valore.  0 = spento"),
    ("q-probe",      "",         "PROVA (16 nov, freq_reali): lista di Q separate da ':' al posto della griglia Q "
                                 "(pairbuild aggiunge 0, qff e q_table_max).  Per i test locali su poche righe"),
    ("stop-after-pair", False,   "PROVA (16 nov, freq_reali): esce dopo pairbuild + pair_gamma della prima iterazione"),
    # 2026-10-19: finestre in omega per l'alta P.  Gli stati con sigma0 profondo hanno il ramo repulsivo del
    # minoritario a omega ~ -sigma0 + 2 (125-175 a 0.95-0.98), fuori dalla finestra di aggiornamento di Sigma (+144):
    # li' ImSigma resta 0 e il ramo e' una delta che la quadratura perde.
    ("w-update-min", 0.0,        "density --w-update-min (estremo inferiore delle omega in cui Sigma viene ricalcolata). "
                                 "0 = default di density (-216)"),
    ("w-update-max", 0.0,        "density --w-update-max.  0 = default di density (+144).  Non oltre omega-tail-max: Sigma(omega) "
                                 "integra Gamma su Omega in (0, omega)"),
    ("omega-tail-max", 0.0,      "pairbuild --omega-tail-max: estremo +-Omega della tabella di coppia.  0 = 240"),
    ("cube-k-max", 0.0,          "estende k_max delle cube di partenza (test/cube_extend.py; supporto pieno per k_update grande: "
                                 "k_max >= k_update + pintmax + Lambda; alzare anche q-cap).  0 = spento"),
    ("cube-w-max", 0.0,          "finestra omega delle cube estese; 0 = cube-k-max^2 (invariante omega_max ~ k_max^2)"),
    ("omega-feature-half-width", -1.0,
                                 "half-width of each pair omega feature window; negative "
                                 "keeps the legacy |mu_up-mu_dn|+0.05 choice"),
    ("omega-feature-nodes", 0,    "nodes in each pair omega feature window; 0 keeps the "
                                 "legacy profile choice (turbo 21, otherwise 81)"),
    ("omega-feature-q-min", -1.0, "lower Q used to generate omega features; negative = all"),
    ("omega-feature-q-max", -1.0, "upper Q used to generate omega features; negative = all"),
    ("omega-feature-q-max-points", 0,
                                 "maximum representative Q values used to generate omega "
                                 "features; 0 = all"),
    ("omega-mode",   "zero_and_thresholds",
                                 "pair omega features: zero|zero_and_thresholds|"
                                 "paper_thresholds.  zero (141 nodes) has no node near "
                                 "the two-body bound state and inflates the contact by "
                                 "+33% (0.581 vs 0.438 on the same seed).  NB the "
                                 "threshold feature nodes are off the 1e-3 lattice"),
    ("time-budget",  0.0,        "minutes: do not START an iteration unless the last "
                                 "one's duration still fits (0 = no limit).  Set it "
                                 "below the walltime so a job never dies mid-iteration"),
    ("q-gl-n",       16,         "SIGMA_PN_Q_GL_N, Gauss-Legendre nodes in q "
                                 "(engine default is 8)"),

    # --- physics modes -----------------------------------------------------
    ("sigma-anchor-qff", False,  "env SIGMA_ANCHOR_QFF=1 per density: ancore delle righe k di Sigma alla Q_FF teorica anche "
                                 "col pin altrove (global-max a P bassa); le righe non cambiano quando il pin si sposta"),
    ("eta-gamma", 0.002,         "pair_gamma --eta-gamma: allargamento del riferimento libero.  Il totale cambia poco "
                                 "(da 0.002 a 2e-5: +1.56e-5 a Q_FF, P 0.20, 4 nov 2026) perche' la KK del residuo compensa, "
                                 "ma con eta piccolo il nodo sulla soglia nuda fa un picco di una riga"),
    ("thouless-q-mode", "qff",   "where the Thouless condition is imposed: qff, "
                                 "disk-max (max of ReGamma^-1(Q,0) over the whole disk 0 < Q <= qff: no point "
                                 "of the disk can be supercritical; needed with a small delta, 2026-10-14), "
                                 "qff-or-zero (the higher of the two 2D candidates: qff and the "
                                 "smallest nonzero Q; the choice for high P, 2026-10-01) or "
                                 "global-max (max of ReGamma^-1(Q,0) over Q <= 2 qff, WITHDRAWN in "
                                 "2D: it chases numerical maxima).  Old note: qff "
                                 "is never the max: up to P=0.65 the max sits at "
                                 "1.03-1.1 qff, +4 delta above it at P=0.1 (dg -0.05) "
                                 "down to +0.2 at 0.65; from P~0.7 it moves to Q~0 "
                                 "(runaway at P>=0.8).  global-max is the criterion"),
    ("eta-floor",    "broad",    "eta floor mode"),
    ("high-k-sigma", "stale",    "what to do beyond k_update_max: stale|pair-contact"),
    ("high-k-dress", "none",     "density --high-k-dress (2026-10-21): none|translate.  translate = lato particella di "
                                 "ImSigma oltre k_update_max preso dall'ultima riga aggiornata e traslato lungo la "
                                 "dispersione, invece della riga larga eta che la bolla campiona a caso ad alta energia"),
    ("pair-pole-deposit", False, "density --pair-pole-deposit (2026-10-21): poli molli di A_pair piu' stretti del passo "
                                 "in Omega con il peso esatto Z = 1/|dRe/dOmega| depositato sui due nodi vicini"),
    ("sigma-tail-2d", False,     "density --sigma-tail-2d (2026-10-28): righe di Sigma ricalcolate continuate oltre "
                                 "w_update_max con la forma 2D del continuo vestito fittata sulla parte fresca (niente valori "
                                 "della cuba precedente), zero sotto w_update_min, KK con la coda analitica fino a infinito"),
    ("bubble-bound-stop", 0.0,   "rivelatore (2026-10-21): ogni iterazione scrive nel loop.log le celle con "
                                 "ImPi_num < -1/8 (1 + 5%) a Omega > 20 dentro la finestra del taper (righe del disco "
                                 "e oltre, fino alla guardia UV).  Se > 0, ferma la run quando la peggiore scende sotto "
                                 "-1/8 (1 + questo valore).  0 = solo diagnostica"),
    ("ring-mode",    "exact_window", "SIGMA_PN_RING_MODE; exact_window is the "
                                 "validated fix for aliasing near the Thouless pole"),
    ("angle-exact-cut", 1,       "SIGMA_PN_ANGLE_EXACT_CUT: exact p<=pmax cut in "
                                 "theta.  The legacy masked version is a step "
                                 "function on a uniform grid, error up to 9%"),
    ("prune-keep",   0,          "keep the big files (next cubes, pairbuild tables) only for "
                                 "the last N iterations; older ones are first summarised by "
                                 "test/extract_snapshot.py + test/extract_sigma.py into "
                                 "<out>/snap/.  0 = keep everything (~34 MB per iteration)"),
    ("density-fine-pole", True,  "density --density-fine-pole: n(k) and the density with the omega integral "
                                 "redone at the QP pole on a merged geometric grid (rows within 0.3 kF), with "
                                 "the cube's own A.  Removes the spike of n(k) at kF (trapezoid on the row: "
                                 "int A up to 1.15).  Diagnostic only, does not feed back (2026-10-02)"),
    ("impi-p-graded-min", 0.0,   "pairbuild/impi_table: finestre in p del residuo graduate geometricamente verso kF "
                                 "(env IMPI_P_GRADED_MIN; distanze da questo valore a p-feature-width, "
                                 "p-feature-nodes nodi per lato).  0 = finestre uniformi.  1e-4 toglie lo spike di "
                                 "ImGamma^-1 a Omega ~ 0 (2026-10-02)"),
    ("coherent-angle-mode", "kjac", "pairbuild --coherent-angle-mode: kjac (nodi a kF NON applicati) o phipanel "
                                 "(finestra a kF, graduata se coherent-graded-min > 0)"),
    ("coherent-graded-min", 0.0, "parte coerente analitica: grappoli in k e finestra angolare graduati verso kF "
                                 "(env COHERENT_K_GRADED_MIN e COHERENT_PHI_GRADED_MIN).  1e-4 con phipanel toglie "
                                 "il dente di ReGamma^-1 dopo qff (2026-10-02)"),
    ("coherent-k-graded-n", 0,   "nodi per lato dei grappoli in k graduati della parte coerente (0 = 120)"),
    ("coherent-phi-panels", 24,  "pannelli angolari regolari della parte coerente phipanel"),
    ("control-analytic", False,  "pairbuild --control-analytic: nel residuo a griglia A*A - A0*A0 la A0 e' calcolata "
                                 "esattamente dal modello QP invece che interpolata fra le righe della cube A0.  A k grande "
                                 "le righe sono rade e il picco QP si sposta piu' della sua larghezza: l'interpolazione "
                                 "lasciava un eccesso fino a 2.5x il valore libero vicino al bordo 2 Lambda^2.  Con "
                                 "l'opzione la bolla senza taper coincide col conto statico entro 0.5 delta (P=0.90, "
                                 "2026-10-05)"),
    ("qp-control-rmax", 0.0,     "env QP_CONTROL_RMAX (fflo/qp_cube.py): il controllo A0 della bolla si spegne, con una rampa "
                                 "fra r = RMAX/2 e r = RMAX, dove il QP estratto e' largo rispetto alla distanza dal livello di "
                                 "Fermi (r = G / max(|E|, 0.05)): al cambio di ramo del minoritario (k ~ 0.9-1.0 ad alta P) il "
                                 "modello non e' un polo e crea solo cancellazione.  Con --impi-eps-union 0.12, a P = 0.90 "
                                 "ImPi(Q=0, Omega<0) torna entro il 3-7% del calcolo diretto (era 40-65%).  0 = spento (2026-10-06)"),
    ("qp-e-interp-k2", False,    "env QP_E_INTERP_K2=1: nel modello QP (controllo A0 esatto e parte coerente analitica) "
                                 "l'energia fra due righe si interpola come E - k^2 lineare piu' k^2 esatto.  Con E "
                                 "lineare in k il picco fra righe rade si sposta di ~Dk^2/4: oltre k_update_max fino a "
                                 "40 larghezze (eta), e restano rasoiate isolate nella parte a griglia (2026-10-05)"),
    ("uv-guard-lambda", 0.0,     "pair_gamma --residual-qmax-lambda: righe con Q >= F Lambda (fuori dal supporto della "
                                 "bolla numerica) usano solo Gamma0.  2 chiude il circolo ultravioletto visto con qcut a "
                                 "P = 0.80 (2026-10-04).  0 = spento"),
    ("uv-complement", 0.0,       "pair_gamma --uv-complement: aggiunge alla bolla il complemento |p| > Lambda di particelle "
                                 "libere con mu -> mu + sigma0 (cube) e, con uv-guard-lambda, usa oltre la guardia il "
                                 "vuoto spostato invece di quello nudo.  Toglie il picco di ReGamma^-1 a Q = 2 Lambda "
                                 "(+31 delta a Lambda 4) e la deriva delle righe da Q ~ 0.7 Lambda (-5..-23 delta); g e "
                                 "gara invariati (esatto statico P = 0.90).  0 = spento (2026-10-06)"),
    ("taper-sigma0", 0.0,        "pair_gamma --taper-sigma0: taper qcut sulle energie vestite (mu -> mu + sigma0).  A "
                                 "Lambda 4 toglie gran parte della sottostima di g ad alta P (0.90 HP: 0.967 -> 1.044, "
                                 "esatto 1.030) ma sposta la gara di +0.3..0.6 delta verso Q ~ 0: da verificare a "
                                 "0.95/0.97 prima di usarlo.  0 = spento (2026-10-06)"),
    ("ref-sigma0-shift", 0.0,    "pair_gamma --ref-sigma0-shift: riferimento col vuoto spostato da sigma0 (cube).  Negli stati "
                                 "profondi ad alta P (|sigma0_dn| > ~2 Lambda^2 - 5) il taper qcut nudo butta il gradino "
                                 "+1/8 del residuo fra la soglia nuda e quella vestita: 0.97t it30 g_c 1.692 contro esatto "
                                 "statico 2.149; offline con 1: 2.145 e forma del disco entro 0.2 delta.  1 = vuoto, "
                                 "2 = T-matrice libera intera, 0 = spento (2026-10-19)"),
    ("taper-dressed-end", 0.0,   "pair_gamma --taper-dressed-end X: fine del taper qcut a soglia vestita + X (con le sigma0 delle "
                                 "cube), mai oltre la fine nuda 2 Lambda^2 - 5 - mu.  Ad alta P rende il risultato indipendente da "
                                 "Lambda (offline 0.97: Lambda 8/10/12 -> 1.706/1.708/1.704, esatto 1.7005; con la fine nuda "
                                 "Lambda 10 rovescia la gara e 12 esplode).  X ~ 60-80, serve Lambda^2 > X.  0 = spento (2026-10-21)"),
    ("pole-all-roots", False,    "density --pole-all-roots: righe omega della cuba a due poli anche a k < 3 (ramo repulsivo del "
                                 "minoritario ad alta P), regola di somma della A salvata.  Non cambia bolla e Sigma (Dyson "
                                 "ricostruito).  Spento di default (2026-10-20)"),
    ("omega-per-row", False,     "pairbuild --omega-per-row: ogni riga Q della bolla integrata sulla propria griglia in Omega "
                                 "(reticolo + finestre a 0 e alla sua soglia) e interpolata su quella comune.  Con 76 righe "
                                 "~4x meno fette per riga; identita' con static_gamma invariata entro 0.005 delta "
                                 "(2026-10-07)"),
    ("skip-guard-rows", False,   "pairbuild --skip-guard-rows: le righe Q >= uv-guard-lambda x Lambda non vengono integrate "
                                 "(con la guardia pair_gamma non usa la bolla numerica su quelle righe) (2026-10-07)"),
    ("taper-qfreeze", 0.0,       "pair_gamma --residual-taper-qfreeze: per Q < F qff il taper del residuo e' quello "
                                 "della riga F qff.  0 = taper mobile (produzione).  1 = gara qff / Q ~ 0 senza la "
                                 "pendenza spuria del taper (a P = 0.85 valeva +4.5 delta a favore di Q ~ 0), riga "
                                 "qff invariata (2026-10-03)"),
    ("ref-kk-fine-step", 0.0,    "pair_gamma --ref-kk-fine-step: KK della parte di riferimento analitica su griglia "
                                 "fine (questo passo) attorno ai suoi bordi di Pauli e soglia.  0 = spento.  2.5e-4 "
                                 "toglie le oscillazioni di ReGamma^-1 a Q piccolo (gara qff / Q ~ 0 ad alta P) "
                                 "(2026-10-03)"),
    ("coherent-phi-feature-n", 21, "nodi per lato della finestra angolare a kF della parte coerente phipanel"),
    ("zero-fit-qmin", 0.02,      "thouless-q-mode qff-or-zero-fit: finestra del fit dell'altopiano a Q ~ 0 [qff]"),
    ("zero-fit-qmax", 0.15,      "thouless-q-mode qff-or-zero-fit: finestra del fit dell'altopiano a Q ~ 0 [qff]"),
    ("omega-pauli-step", 0.0,    "impi_table: blocco uniforme di nodi Omega su |Omega| <= |mu_up - mu_dn| + 0.1 con questo "
                                 "passo (env OMEGA_PAULI_STEP), dove i bordi della finestra di Pauli delle righe Q < qff "
                                 "scorrono: riduce l'errore della KK a Q piccolo (gara qff / Q ~ 0, ramo pBCS).  0 = spento"),
    ("omega-dressed-step", 0.0,  "impi_table: blocco uniforme di nodi Omega con questo passo su [W_d - 10, W_d + 30], "
                                 "W_d = mu_up - mu_dn - sigma0_up - sigma0_dn dalle cube (env OMEGA_DRESSED_STEP): ad alta P "
                                 "il continuo vestito si accende con un gradino a ~|sigma0_dn| + 4 che si sposta con sigma0; "
                                 "se cade in un buco della griglia (0.97 it8: nessun nodo in 106-109) il disco Q < qff "
                                 "sbaglia fino a 3e-4.  0.1: disco entro 1e-5 dall'esatto (2026-10-27).  0 = spento"),
    ("sigma0-mode", "fermi",     "density --sigma0-mode-up/down: fermi (sigma0 = ReSigma(kF, 0): superficie di Fermi al "
                                 "kF libero, mu fisso) oppure density (spostamento costante scelto perche' n = "
                                 "(1 -+ P)/2, cioe' mu aggiustato a ogni iterazione).  density serve nel ramo pBCS ad "
                                 "alta P, dove a mu fisso n_dn va a -13% / +16% (2026-10-03)"),
    ("density-pole-subtract", False,
                                 "density --density-pole-subtract: correct n(k) and int A for the "
                                 "quadrature error of the narrow QP pole near kF (high P: density "
                                 "+0.5-0.6% -> 0, int A at kF 1.2 -> 1.00).  Reporting only (2026-10-02)"),
    ("contact-tail", False,      "replace the tail beyond k_update_max with C/k^4 "
                                 "instead of freezing the seed values"),
    ("high-k-internal-sigma0", False,
                                 "density --high-k-internal-sigma0: nel modello di Sigma oltre k_update_max il "
                                 "partner ha mu + sigma0 dell'altro spin, non mu nudo (2026-10-07)"),
    ("sigma-cell-window", False, "env SIGMA_PN_CELL_WINDOW=1 per density: nella media angolare di Sigma i poli stretti del fermione "
                                 "interno si integrano esattamente su celle intere di theta, con nodi concentrati sulla larghezza "
                                 "vera (prima: finestra piu' stretta di una cella, pavimento 1e-3 in p -> righe a k grande non "
                                 "convergenti in n_theta, gradino di k^4 n a k_update_max) (2026-10-08)"),
    ("sigma-omega-union", False, "env SIGMA_PN_OMEGA_UNION=1 per density: l'integrale in Omega di Sigma sull'unione dei nodi della "
                                 "tabella di coppia e della tabella del fermione (prima: trapezio sui soli nodi di coppia -> "
                                 "ImSigma_up ondulata del 9%) (2026-10-08)"),
    ("impi-no-sub", False,       "env IMPI_NO_SUB=1 per pairbuild: bolla senza la sottrazione A0 (griglia[A A] sugli stessi nodi, "
                                 "niente parte analitica).  Banco 22 ott a 0.85: forma del disco uguale o migliore contro "
                                 "l'esatto, ~2.3x piu' veloce (2026-10-26)"),
    ("impi-sub-omega-min", 0.0, "env IMPI_SUB_OMEGA_MIN per pairbuild: sottrazione A0 della bolla solo per |Omega| >= "
                                 "questo valore, A A da solo sotto (2026-11-02, banco 0.90: vicino a kF la sottrazione mette "
                                 "una gobba lineare in Q, serve solo nel continuo vestito).  0 = ovunque"),
    ("impi-picchi-omega-max", 0.0, "env IMPI_PICCHI_OMEGA_MAX per pairbuild (23 nov, freq_reali): a 0 < |Omega| <= valore "
                                 "la ImPi della griglia e' sostituita da fflo.impi_picchi (quadrature che seguono i picchi QP, "
                                 "nessuna sottrazione) sulle righe 0.8 Q_FF .. kF_up + kF_dn + 0.3.  La griglia sovrastima ~2x "
                                 "a |Omega| 1e-3 negli stati lontani dalla criticita' (0.70 dfixg), entro 1-2% da 0.3.  0 = spento"),
    ("bolla-snella", False,     "23 nov (freq_reali): env IMPI_PARTNER_TABLE_NGEO=300 + IMPI_PARTNER_NU_SNELLA=1 per pairbuild: la "
                                 "tabella del partner (80% del tempo della bolla) su ~1/3 dei nodi in nu (3000 -> 300 geometrici "
                                 "per lato, reticolo in eps riflesso solo per |nu| <= 0.12).  CPU della bolla /2.2, ReGamma^-1 "
                                 "entro 2.7e-6 fino a 5 Q_FF e 6.7e-6 a Q massimo (banco 0.70 cuba 17)"),
    ("sigma-eps-ir", 0.0,      "env SIGMA_PN_EPS_IR per density: nodi in eps geometrici da +-valore al passo del nucleo (10 per "
                                 "decade) nella media del partner di Sigma.  Contro la forza bruta (26 ott): ImSigma a |w| < 4e-3 "
                                 "sbagliata del 20-90% a 0.98 e fino al 57% a 0.85 senza, 1-6% con 1e-7.  0 = spento"),
    ("sigma-ring-eps-core", 0.0, "env SIGMA_PN_RING_EPS_CORE per density: passo del nucleo |eps|<=1 della griglia in energia delle "
                                 "tabelle dei poli (0 = spento; 2e-3 consigliato: sui rami piatti del minoritario la finestra "
                                 "esatta finiva fuori dal polo, livello di ImSigma_up +-3% con n_theta) (2026-10-08)"),
    ("phi-energy-step", 0.0,    "env COHERENT_PHI_ENERGY_STEP e IMPI_PHI_ENERGY_STEP: nodi angolari del partner spaziati in "
                                 "ENERGIA (dk = step (G + G_ref)/|dE/dk|) invece della finestra +-0.08/0.05 in k attorno a kF; "
                                 "col minoritario piatto (v 0.087) la finestra copriva +-0.007 in energia e oltre l'angolo "
                                 "era sottocampionato (gradino di ImPi a Omega~0.007).  0 = spento, 0.5 validato (2026-10-12)"),
    ("partner-table", False,    "env IMPI_PARTNER_TABLE=1: la media angolare del partner nel residuo si tabula una volta "
                                 "per riga Q su una griglia in nu = Omega - eps e si interpola (era ricalcolata per ogni "
                                 "Omega: 95%% del residuo).  Stessi risultati entro 1e-3 delta, residuo ~5-10x piu' veloce (2026-10-12)"),
    ("qp-z-local", False,       "env QP_Z_LOCAL=1 (solo bolla: il modello QP serve solo al controllo A0 e all'add-back): "
                                 "residuo Z dalla pendenza della cella di ReSigma che contiene il polo, la stessa interpolazione "
                                 "con cui il residuo ricostruisce A.  Col fit su |w-E|<=0.05 Z era 0.53 invece di 0.33 (maggioritario "
                                 "a kF, P=0.90) e A0 lasciava 15-60%% del picco nel residuo; con Z locale e --qp-gamma-floor 1e-7 "
                                 "resta 1-3%% (2026-10-12)"),
    ("qp-gamma-floor", 0.0,      "pairbuild --qp-gamma-floor: pavimento della larghezza QP, unico per il controllo A0 del "
                                 "residuo e per l'add-back analitico (0 = storico: eta della cube = 1e-3).  Il pavimento eta "
                                 "su Gamma = Z (|ImSigma| + eta) allarga il controllo dove Z << 1 (minoritario a kF a P=0.90: "
                                 "27x) e il picco stretto resta nel residuo su griglia; 1e-7 = larghezza vera (2026-10-09)"),
    ("qp-branch-track", False,   "env QP_BRANCH_TRACK=1 per pairbuild: il ramo QP del modello A0 si segue in k a partire da kF "
                                 "invece di prendere in ogni riga la radice piu' vicina a 0 (oltre k_update_max quella e' il "
                                 "satellite occupato del modello di contatto: finta superficie di Fermi, scatto di P0p80_L6x) "
                                 "(2026-10-07)"),
    ("density-eta-tail-subtract", False,
                                 "density --density-eta-tail-subtract: toglie dalla densita' riportata la coda lorentziana eta "
                                 "dei poli QP sulla parte a griglia.  Solo misura (2026-10-08)"),
    ("density-tail-model", False,
                                 "density --density-tail-model: coda della densita' oltre k_update_max dal modello "
                                 "stesso in forma chiusa invece di C/(2 k0^2).  Solo misura (2026-10-07)"),
]

DEFAULTS = {k.replace("-", "_"): v for k, v, _ in CONFIG}


def build_parser():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name, default, help_ in CONFIG:
        # argparse passa gli help attraverso il %-formatting: un % letterale
        # ("89% of the pair") diventa una conversione e fa saltare --help.
        kw = {"help": f"{help_}  [default: {default}]".replace("%", "%%")}
        if isinstance(default, bool):
            kw["action"] = "store_true" if not default else "store_false"
            if default:
                name_ = "no-" + name
                p.add_argument(f"--{name_}", dest=name.replace("-", "_"), **kw)
                continue
        elif default is None:
            kw["type"] = float
            kw["default"] = None
        else:
            kw["type"] = type(default)
            kw["default"] = default
        p.add_argument(f"--{name}", **kw)
    p.add_argument("--dump-config", action="store_true",
                   help="print the resolved configuration and exit without running")
    return p


# ---------------------------------------------------------------------------
# q grid
# ---------------------------------------------------------------------------
def smooth_multicenter_grid(a, b, n_points, centers, widths, peaks, base=1.0):
    """Nodes distributed as rho(q) = base + sum_i peak_i sech^2((q-c_i)/w_i),
    obtained by inverting the cumulative of rho: more nodes where rho is large."""
    x = np.linspace(a, b, 8192)
    rho = np.full_like(x, float(base))
    for c, w, pk in zip(centers, widths, peaks):
        rho += float(pk) / np.cosh((x - float(c)) / float(w)) ** 2
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (rho[1:] + rho[:-1]) * np.diff(x))])
    cum /= cum[-1]
    return np.interp(np.linspace(0.0, 1.0, int(n_points)), cum, x)


# ---------------------------------------------------------------------------
# resume
# ---------------------------------------------------------------------------
def last_complete_iteration(out):
    """Highest iterNNN that has BOTH next cubes.  A run killed halfway through an
    iteration leaves one cube behind; that iteration is discarded rather than
    resumed from, which is what makes restarting safe."""
    last, paths = 0, None
    for d in sorted(glob.glob(os.path.join(out, "iter*", "next_cubes"))):
        u = sorted(glob.glob(os.path.join(d, "*spinup*.npz")))
        n = sorted(glob.glob(os.path.join(d, "*spindown*.npz")))
        if not u or not n:
            continue
        i = int(os.path.basename(os.path.dirname(d)).replace("iter", ""))
        if i > last:
            last, paths = i, (u[0], n[0])
    return last, paths


NK4_POINTS = (2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0)


def nk4_profile(cube_path, points):
    """n(k) k^4 = k^4 int_{w<=0} A(k,w) dw at a few k; the cube's w may be per-row."""
    z = np.load(cube_path, allow_pickle=True)
    k, a, w = np.asarray(z["k"]), np.asarray(z["A"]), np.asarray(z["w"])
    if w.ndim == 1:
        m = w <= 0.0
        nk = np.trapezoid(a[:, m], w[m], axis=1)
    else:
        nk = np.array([np.trapezoid(a[j][w[j] <= 0.0], w[j][w[j] <= 0.0])
                       for j in range(k.size)])
    return [(p, float(np.interp(p, k, nk * k ** 4))) for p in points]


def grab(text, key):
    for line in text.splitlines():
        if line.startswith(key):
            return float(line.split()[-1])
    return float("nan")


# ---------------------------------------------------------------------------
def prune_old_iterations(out, current, keep, log):
    """Summarise every finished iteration into <out>/snap, then delete the big
    files of those older than the last `keep`.  Resume only needs the last
    complete iteration's next_cubes, which is never touched."""
    sys.path.insert(0, os.path.join(HERE, "test"))
    import extract_snapshot
    import extract_sigma
    extract_snapshot.extract(out)
    extract_sigma.extract(out)
    freed = 0
    for itd in sorted(glob.glob(os.path.join(out, "iter[0-9][0-9][0-9]"))):
        j = int(os.path.basename(itd)[4:])
        if j > current - keep:
            continue
        tag = os.path.basename(itd)[4:]
        snap = os.path.join(out, "snap")
        if not (os.path.exists(os.path.join(snap, f"iter{tag}.npz"))
                and os.path.exists(os.path.join(snap, f"sigma{tag}.npz"))):
            continue            # never delete what has not been summarised
        for pat in ("next_cubes/*.npz", "pairbuild/impi/*.npz", "pairbuild/pair/*.npz",
                    "pairbuild/control/*.npz", "pairbuild/impi/residual/*.npz",
                    "density/*cubes*/*.npz"):
            for f in glob.glob(os.path.join(itd, pat)):
                freed += os.path.getsize(f)
                os.remove(f)
    if freed:
        log(f"=== iter {current} PRUNE: freed {freed / 2**20:.0f} MB (kept last {keep}) ===")


def main(argv=None):
    args = build_parser().parse_args(argv)
    cfg = {k: getattr(args, k) for k in DEFAULTS}
    out = os.path.abspath(cfg["out"])

    start, resumed = 1, None
    if cfg["resume"]:
        last, resumed = last_complete_iteration(out)
        start = last + 1

    if resumed:
        up, down = resumed
        origin = f"resumed from iteration {start - 1}"
    elif cfg["up"] and cfg["down"]:
        up, down = os.path.abspath(cfg["up"]), os.path.abspath(cfg["down"])
        origin = "explicit --up/--down"
    else:
        sd = os.path.join(HERE, cfg["seed_dir"])
        u = sorted(glob.glob(os.path.join(sd, "*spinup*.npz")))
        n = sorted(glob.glob(os.path.join(sd, "*spindown*.npz")))
        if not u or not n:
            raise SystemExit(f"no seed cubes in {sd}; pass --up/--down")
        up, down, origin = u[0], n[0], f"warm seed from {cfg['seed_dir']}/"

    if cfg["pair_shift_freeze"] and cfg["pair_shift_fixed"] is not None:
        raise SystemExit("--pair-shift-fixed and --pair-shift-freeze are exclusive")
    n_iter = cfg["iters"]
    if cfg["target"]:
        n_iter = min(n_iter, max(0, cfg["target"] - (start - 1)))
        if n_iter == 0:
            print(f"already at {start - 1}/{cfg['target']} iterations: nothing to do")
            return 0

    if cfg["cube_k_max"] > 0.0:
        # 2026-10-19: cube piu' grandi per il supporto in k (test/cube_extend.py, idempotente), PRIMA di leggere la
        # fisica: q_table_max dipende da k_max della cuba
        sys.path.insert(0, os.path.join(HERE, "test"))
        import cube_extend
        _wmax = cfg["cube_w_max"] if cfg["cube_w_max"] > 0.0 else cfg["cube_k_max"] ** 2
        _dst = os.path.join(out, f"seed_kext_iter{start - 1:03d}")
        _new = [cube_extend.ensure(p, _dst, cfg["cube_k_max"], _wmax) for p in (up, down)]
        if _new != [up, down]:
            print(f"[seed-kext] cube estese in {_dst}: k_max {cfg['cube_k_max']:g}, omega +-{_wmax:g}", flush=True)
        up, down = _new

    # --- physics read off the cube, not configured ------------------------
    zu = np.load(up)
    zd = np.load(down)
    mu_up = float(np.asarray(zu["mu_up"]).reshape(-1)[0])
    mu_dn = float(np.asarray(zd["mu_dn" if "mu_dn" in zd.files else "mu_down"]
                            ).reshape(-1)[0])
    qff = float(np.sqrt(mu_up) - np.sqrt(mu_dn))
    cube_k_max = float(np.asarray(zu["k"]).reshape(-1)[-1])

    # the short blanket: the bubble needs |Q - k_up| on the cube for |k_up| < Lambda
    q_table_max = min(cfg["q_cap"], cube_k_max - cfg["bubble_lambda"] - 0.1)
    k_update_max = (cfg["k_update_max"] if cfg["k_update_max"] > 0
                    else q_table_max - cfg["pintmax"])
    if k_update_max > cfg["pintmax"] - 3.0:
        print(f"[warn] k_update_max={k_update_max:g} > pintmax-3={cfg['pintmax'] - 3:g}: "
              f"Sigma's tail channel is cut above k~pintmax+1.5 inside the update window")

    tail_n = max(cfg["tail_n"],
                 int(round(cfg["tail_n"] * (q_table_max - 2.2) / (11.5 - 2.2))))

    resolved = dict(
        cfg, _start_iter=start, _n_iter=n_iter, _origin=origin,
        _up=up, _down=down, _mu_up=mu_up, _mu_dn=mu_dn, _qff=qff,
        _cube_k_max=cube_k_max, _q_table_max=q_table_max,
        _k_update_max=k_update_max, _tail_n_rescaled=tail_n,
        _sigma_evals_per_spin=cfg["sigma_nk"] * cfg["sigma_nomega"],
    )

    print(json.dumps(resolved, indent=2, default=str))
    if args.dump_config:
        return 0

    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.json"), "w") as fh:
        json.dump(resolved, fh, indent=2, default=str)

    if cfg["cube_eta"] > 0.0 or cfg["w_base_ir"] > 0.0:
        # 2026-10-19: eta e nodi IR nelle cube di partenza (idempotente: le cube gia' a posto restano quelle)
        sys.path.insert(0, os.path.join(HERE, "test"))
        import cube_ir_regrid
        seed_ir = os.path.join(out, f"seed_ir_iter{start - 1:03d}")
        new = [cube_ir_regrid.ensure(p, seed_ir, eta=cfg["cube_eta"], w_ir=cfg["w_base_ir"],
                                     w_top=cfg["w_base_ir_top"], ppd=cfg["w_base_ir_ppd"]) for p in (up, down)]
        if new != [up, down]:
            print(f"[seed-ir] cube riscritte in {seed_ir}: eta {cfg['cube_eta']:g}, nodi IR da "
                  f"{cfg['w_base_ir']:g} a {cfg['w_base_ir_top']:g} ({cfg['w_base_ir_ppd']:g}/decade)", flush=True)
        up, down = new
    _tab_max = cfg["omega_tail_max"] if cfg["omega_tail_max"] > 0.0 else 240.0
    if max(cfg["w_update_max"], -cfg["w_update_min"]) > _tab_max:
        print(f"[warn] finestra di Sigma [{cfg['w_update_min']:g}, {cfg['w_update_max']:g}] oltre la tabella di coppia "
              f"(+-{_tab_max:g}): Sigma(omega) li' perde il contributo delle coppie con |Omega| > {_tab_max:g}", flush=True)
    q_pin_prev = None
    if cfg["q_pin_cluster"] > 0.0:
        if start > 1:
            ds = os.path.join(out, f"iter{start - 1:03d}", "density", "density_summary.txt")
            if os.path.exists(ds):
                q_pin_prev = grab(open(ds).read(), "pair_q_selected ")
        if q_pin_prev is None or not np.isfinite(q_pin_prev):
            q_pin_prev = cfg["q_pin_cluster_center"] if cfg["q_pin_cluster_center"] > 0.0 else qff

    env = dict(os.environ)
    env["SIGMA_PN_PINTMAX"] = f"{cfg['pintmax']:g}"
    env["SIGMA_PN_RING_MODE"] = cfg["ring_mode"]
    env["SIGMA_PN_ANGLE_EXACT_CUT"] = str(cfg["angle_exact_cut"])
    env["SIGMA_PN_Q_GL_N"] = str(cfg["q_gl_n"])
    if cfg["omega_pauli_step"] > 0:
        env["OMEGA_PAULI_STEP"] = f"{cfg['omega_pauli_step']:g}"
    if cfg["omega_dressed_step"] > 0:
        env["OMEGA_DRESSED_STEP"] = f"{cfg['omega_dressed_step']:g}"
    if cfg["impi_p_graded_min"] > 0:
        env["IMPI_P_GRADED_MIN"] = f"{cfg['impi_p_graded_min']:g}"
    if cfg["coherent_graded_min"] > 0:
        env["COHERENT_K_GRADED_MIN"] = f"{cfg['coherent_graded_min']:g}"
        env["COHERENT_PHI_GRADED_MIN"] = f"{cfg['coherent_graded_min']:g}"
    if cfg["qp_e_interp_k2"]:
        env["QP_E_INTERP_K2"] = "1"
    if cfg["qp_control_rmax"] > 0.0:
        env["QP_CONTROL_RMAX"] = f"{cfg['qp_control_rmax']:g}"
    if cfg["qp_z_local"]:
        env["QP_Z_LOCAL"] = "1"
    if cfg["phi_energy_step"] > 0.0:
        env["COHERENT_PHI_ENERGY_STEP"] = f"{cfg['phi_energy_step']:g}"
        env["IMPI_PHI_ENERGY_STEP"] = f"{cfg['phi_energy_step']:g}"
    if cfg["partner_table"]:
        env["IMPI_PARTNER_TABLE"] = "1"
    if cfg["qp_branch_track"]:
        env["QP_BRANCH_TRACK"] = "1"
    if cfg["sigma_anchor_qff"]:
        env["SIGMA_ANCHOR_QFF"] = "1"
    if cfg["sigma_cell_window"]:
        env["SIGMA_PN_CELL_WINDOW"] = "1"
    if cfg["sigma_omega_union"]:
        env["SIGMA_PN_OMEGA_UNION"] = "1"
    if cfg["sigma_ring_eps_core"] > 0.0:
        env["SIGMA_PN_RING_EPS_CORE"] = f"{cfg['sigma_ring_eps_core']:g}"
    if cfg["impi_no_sub"]:
        env["IMPI_NO_SUB"] = "1"
    if cfg["impi_sub_omega_min"] > 0.0:
        env["IMPI_SUB_OMEGA_MIN"] = f"{cfg['impi_sub_omega_min']:g}"
    if cfg["impi_picchi_omega_max"] > 0.0:
        env["IMPI_PICCHI_OMEGA_MAX"] = f"{cfg['impi_picchi_omega_max']:g}"
    if cfg["bolla_snella"]:
        env["IMPI_PARTNER_TABLE_NGEO"] = "300"
        env["IMPI_PARTNER_NU_SNELLA"] = "1"
    if cfg["sigma_eps_ir"] > 0.0:
        env["SIGMA_PN_EPS_IR"] = f"{cfg['sigma_eps_ir']:g}"
    if cfg["coherent_k_graded_n"] > 0:
        env["COHERENT_K_GRADED_N"] = str(cfg["coherent_k_graded_n"])
    if cfg["phi_pk_gl"] > 0:
        env["IMPI_PHI_PK_GL"] = str(cfg["phi_pk_gl"])
    env["COHERENT_PHI_PANELS"] = str(cfg["coherent_phi_panels"])
    env["COHERENT_PHI_FEATURE_N"] = str(cfg["coherent_phi_feature_n"])
    if cfg["pair_shift_fixed"] is not None:
        env["PAIR_SHIFT_FIXED"] = f"{cfg['pair_shift_fixed']:.15g}"
    # the loop is process-parallel; leave BLAS single-threaded or the pool and the
    # threads fight over the same cores
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
        env.setdefault(v, "1")

    log_path = os.path.join(out, "loop.log")
    logf = open(log_path, "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    log(f"=== {origin}; iterations {start}..{start + n_iter - 1} ===")
    log(f"=== mu_up={mu_up:.6f} mu_dn={mu_dn:.6f} qff={qff:.10f} "
        f"cube_k_max={cube_k_max:.4f} -> q_table_max={q_table_max:.4f} "
        f"k_update_max={k_update_max:.4f} ===")

    frozen_path = os.path.join(out, "frozen_shift.txt")

    def frozen_shift():
        try:
            return float(open(frozen_path).read().split()[0])
        except (OSError, ValueError, IndexError):
            return None

    contacts = []
    distances = []
    # 18 nov: alla ripresa (catena di job) le ultime iterazioni contano per la convergenza: le rileggo da loop.log
    _ll = os.path.join(out, "loop.log")
    if os.path.exists(_ll):
        import re as _re
        _txt = open(_ll).read()
        contacts = [float(x) for x in _re.findall(r"PAIR: contact=([-+0-9.eE]+)", _txt)]
        distances = [float(x) for x in _re.findall(r"DISTANZA: d=([-+0-9.eE]+)", _txt)]
        if len(distances) != len(contacts):
            distances = []
    converged_now = False
    if os.path.exists(os.path.join(out, "CONVERGED")) and cfg["stop_tol"] > 0.0:
        print(f"{out}/CONVERGED esiste: niente da fare")
        return 0
    last_minutes = 0.0
    t_job = time.time()
    for i in range(start, start + n_iter):
        if cfg["time_budget"] > 0:
            used = (time.time() - t_job) / 60.0
            if used + 1.15 * last_minutes > cfg["time_budget"]:
                log(f"=== time budget: {used:.1f} min used, last iteration took "
                    f"{last_minutes:.1f}; stopping before iter {i} ===")
                break
        if cfg["pair_shift_freeze"]:
            fs = frozen_shift()
            if fs is not None:
                env["PAIR_SHIFT_FIXED"] = f"{fs:.15g}"
            else:
                env.pop("PAIR_SHIFT_FIXED", None)
        t0 = time.time()
        itd = os.path.join(out, f"iter{i:03d}")
        os.makedirs(itd, exist_ok=True)

        q_core = smooth_multicenter_grid(0.0, 2.2, cfg["core_n"],
                                         [0.0, qff], [0.15, 0.06], [12.0, 15.0])
        q_tail = smooth_multicenter_grid(2.2, q_table_max, tail_n,
                                         [3.0], [0.6], [6.0])
        q_grid = np.unique(np.concatenate([q_core, q_tail]))
        if q_pin_prev is not None:
            d_cl = np.geomspace(cfg["q_pin_cluster_min"], cfg["q_pin_cluster"], int(cfg["q_pin_cluster_n"]))
            cl = np.concatenate([[q_pin_prev], q_pin_prev - d_cl, q_pin_prev + d_cl])
            q_grid = np.unique(np.concatenate([q_grid, cl[(cl > 0.0) & (cl < q_table_max)]]))

        if cfg["q_probe"]:
            q_grid = np.unique([float(v) for v in str(cfg["q_probe"]).split(":") if v.strip()])
        pb = os.path.join(itd, "pairbuild")
        feature_half_width = (
            cfg["omega_feature_half_width"]
            if cfg["omega_feature_half_width"] >= 0.0
            else abs(mu_up - mu_dn) + 0.05
        )
        feature_nodes = (
            cfg["omega_feature_nodes"]
            if cfg["omega_feature_nodes"] > 0
            else (21 if cfg["profile"] == "turbo" else 81)
        )
        log(f"=== iter {i} START PAIRBUILD: profile={cfg['profile']} "
            f"Lambda={cfg['bubble_lambda']:g} p_nodes={cfg['p_nodes'] or 'profile'} "
            f"omega_feature={cfg['omega_mode']} width={feature_half_width:g} "
            f"nodes={feature_nodes} max_q_points={cfg['omega_feature_q_max_points']}"
            + (f" PROD_UNION eps_union={cfg['impi_eps_union']:g}" if cfg["impi_eps_union"] > 0 else "")
            + (f" lattice_dw={cfg['lattice_dw']:g}" if abs(cfg["lattice_dw"] - 1.0e-3) > 1e-12 else "")
            + (f" ang_feat={cfg['angular_feature_nodes']}" if cfg["angular_feature_nodes"] >= 0 else "")
            + (f" p_feat={cfg['p_feature_width']:g}/{cfg['p_feature_nodes']}/{cfg['p_feature_mode'] or 'kf_and_shells'}"
               if cfg["p_feature_width"] >= 0 else "")
            + (f" sigma_dense_w={cfg['sigma_omega_dense_w']:g}/{cfg['sigma_omega_dense_stride']}"
               if cfg["sigma_omega_dense_w"] > 0 else "")
            + (f" sigma_k_kf={cfg['sigma_k_kf_offsets']}" if cfg["sigma_k_kf_offsets"] else "")
            + (f" IMPI_PICCHI={cfg['impi_picchi_omega_max']:g}" if cfg["impi_picchi_omega_max"] > 0.0 else "")
            + (" BOLLA_SNELLA" if cfg["bolla_snella"] else "")
            + " ===")
        cmd = [sys.executable, "-m", "fflo.pairbuild",
               "--up", up, "--down", down, "--out-dir", pb,
               "--workers", str(cfg["workers"]), "--profile", cfg["profile"],
               "--q-points", ",".join(f"{v:.15g}" for v in q_grid),
               "--q-table-max", f"{q_table_max:.15g}",
               "--omega-feature-mode", cfg["omega_mode"],
               "--omega-feature-half-width", f"{feature_half_width:.15g}",
               "--omega-feature-nodes", str(feature_nodes)]
        if cfg["lattice_n_tail"] > 0:
            cmd += ["--lattice-n-tail", str(cfg["lattice_n_tail"])]
        if cfg["lattice_ir"] > 0.0:
            cmd += ["--lattice-ir", f"{cfg['lattice_ir']:.15g}", "--lattice-ir-ppd", f"{cfg['lattice_ir_ppd']:.15g}"]
        if cfg["omega_tail_max"] > 0.0:
            cmd += ["--omega-tail-max", f"{cfg['omega_tail_max']:.15g}"]
        if cfg["eps_lattice_n_tail"] > 0:
            cmd += ["--eps-lattice-n-tail", str(cfg["eps_lattice_n_tail"])]
        if cfg["lattice_n_linear"] > 0:
            cmd += ["--lattice-n-linear", str(cfg["lattice_n_linear"])]
        if cfg["angular_feature_nodes"] >= 0:
            cmd += ["--angular-feature-nodes", str(cfg["angular_feature_nodes"])]
        if cfg["p_feature_width"] >= 0:
            cmd += ["--p-feature-width", f"{cfg['p_feature_width']:.15g}"]
        if cfg["p_feature_nodes"] >= 0:
            cmd += ["--p-feature-nodes", str(cfg["p_feature_nodes"])]
        if cfg["p_feature_mode"]:
            cmd += ["--p-feature-mode", cfg["p_feature_mode"]]
        if cfg["impi_eps_union"] > 0:
            cmd += ["--eps-union-core", f"{cfg['impi_eps_union']:.15g}"]
            # 2026-10-06: con il controllo analitico l'unione si combina con la finestra T = 0 (stesso
            # ImPi termico, meno lavoro); senza, resta come in PROD_UNION (unione su tutti i nodi)
            if cfg["impi_eps_window"] and cfg["control_analytic"]:
                cmd += ["--eps-window-only"]
        elif cfg["impi_eps_window"]:
            cmd += ["--eps-window-only"]
        if abs(cfg["lattice_dw"] - 1.0e-3) > 1e-12:
            cmd += ["--lattice-dw", f"{cfg['lattice_dw']:.15g}"]
        if cfg["omega_feature_q_min"] >= 0.0:
            cmd += ["--omega-feature-q-min", f"{cfg['omega_feature_q_min']:.15g}"]
        if cfg["omega_feature_q_max"] >= 0.0:
            cmd += ["--omega-feature-q-max", f"{cfg['omega_feature_q_max']:.15g}"]
        if cfg["omega_feature_q_max_points"] > 0:
            cmd += ["--omega-feature-q-max-points",
                    str(cfg["omega_feature_q_max_points"])]
        if cfg["bubble_lambda"] != 4.0:
            # only when needed: a pairbuild without this option keeps working at 4
            cmd += ["--bubble-p-int-max", f"{cfg['bubble_lambda']:.15g}"]
        if cfg["p_nodes"] > 0:
            cmd += ["--p-nodes", str(cfg["p_nodes"])]
        if cfg["coherent_nk"] > 0:
            cmd += ["--coherent-nk", str(cfg["coherent_nk"])]
        if cfg["coherent_angle_mode"] != "kjac":
            cmd += ["--coherent-angle-mode", cfg["coherent_angle_mode"]]
        if cfg["ref_kk_fine_step"] > 0.0:
            cmd += ["--ref-kk-fine-step", f"{cfg['ref_kk_fine_step']:.15g}"]
        if cfg["taper_qfreeze"] > 0.0:
            cmd += ["--residual-taper-qfreeze", f"{cfg['taper_qfreeze']:.15g}"]
        if cfg["uv_guard_lambda"] > 0.0:
            cmd += ["--residual-qmax-lambda", f"{cfg['uv_guard_lambda']:.15g}"]
        if cfg["uv_complement"] > 0.0:
            cmd += ["--uv-complement", f"{cfg['uv_complement']:.15g}"]
        if cfg["omega_per_row"]:
            cmd += ["--omega-per-row"]
        if cfg["skip_guard_rows"]:
            cmd += ["--skip-guard-rows"]
        if cfg["taper_sigma0"] > 0.0:
            cmd += ["--taper-sigma0", f"{cfg['taper_sigma0']:.15g}"]
        if cfg["ref_sigma0_shift"] > 0.0:
            cmd += ["--ref-sigma0-shift", f"{cfg['ref_sigma0_shift']:.15g}"]
        if cfg["taper_dressed_end"] > 0.0:
            cmd += ["--taper-dressed-end", f"{cfg['taper_dressed_end']:.15g}"]
        if cfg["control_analytic"]:
            cmd += ["--control-analytic"]
        if cfg["qp_gamma_floor"] > 0.0:
            cmd += ["--qp-gamma-floor", f"{cfg['qp_gamma_floor']:.15g}"]
        fix = cfg["truncation_fix"]
        split = (fix != "none" or cfg["taper_mode"] != "qkin_cosine"
                 or cfg["taper_stop"] != 20.0 or cfg["im_sign_guard"] != "on")
        if split:
            # pairbuild stops at impi/impi_table.npz; the fix and pair_gamma follow
            cmd.append("--skip-pair")
        with open(os.path.join(itd, "pairbuild.log"), "w") as fh:
            rc = subprocess.run(cmd, env=env, cwd=HERE, stdout=fh,
                                stderr=subprocess.STDOUT).returncode
        if rc:
            log(f"=== iter {i}: PAIRBUILD FAILED rc={rc} ===")
            return 1
        if split:
            impi = os.path.join(pb, "impi", "impi_table.npz")
            steps = []
            if fix != "none":
                fixed = os.path.join(pb, "impi", "impi_table_truncfix.npz")
                steps.append([sys.executable, os.path.join(HERE, "test", "fix_truncation.py"),
                              "--mu-mode", fix, impi, fixed])
            else:
                fixed = impi
            steps.append(
                # the pair_gamma call inside fflo/pairbuild.py, with the test knobs
                [sys.executable, "-m", "fflo.pair_gamma",
                 "--no-plots", "--impi-table-path", fixed,
                 "--kk-pad", "0", "--kk-oversample", "1", "--kk-tail", "zero",
                 "--kk-tail-alpha", "nan", "--kk-max-n", "0",
                 "--eta-gamma", f"{cfg['eta_gamma']:.15g}", "--im-inv-sign-guard", cfg["im_sign_guard"],
                 "--reference-mode", "proxy_residual",
                 "--qp-residual-mode", "cross_inc", "--qpqp-source", "auto",
                 "--qpqp-xi-cutoff", "0.015", "--qpqp-n-p", "5000",
                 "--qpqp-n-phi", "24", "--residual-omega-taper-start", "0",
                 "--residual-omega-taper-stop", f"{cfg['taper_stop']:g}",
                 "--residual-omega-taper-mode", cfg["taper_mode"],
                 "--out-dir", os.path.join(pb, "pair")]
                + (["--ref-kk-fine-step", f"{cfg['ref_kk_fine_step']:.15g}"]
                   if cfg["ref_kk_fine_step"] > 0.0 else [])
                + (["--residual-taper-qfreeze", f"{cfg['taper_qfreeze']:.15g}"]
                   if cfg["taper_qfreeze"] > 0.0 else [])
                + (["--residual-qmax-lambda", f"{cfg['uv_guard_lambda']:.15g}"]
                   if cfg["uv_guard_lambda"] > 0.0 else [])
                + (["--uv-complement", f"{cfg['uv_complement']:.15g}"]
                   if cfg["uv_complement"] > 0.0 else [])
                + (["--taper-sigma0", f"{cfg['taper_sigma0']:.15g}"]
                   if cfg["taper_sigma0"] > 0.0 else [])
                + (["--ref-sigma0-shift", f"{cfg['ref_sigma0_shift']:.15g}"]
                   if cfg["ref_sigma0_shift"] > 0.0 else [])
                + (["--taper-dressed-end", f"{cfg['taper_dressed_end']:.15g}"]
                   if cfg["taper_dressed_end"] > 0.0 else []))
            with open(os.path.join(itd, "truncfix_pair.log"), "w") as fh:
                for step in steps:
                    rc = subprocess.run(step, env=env, cwd=HERE, stdout=fh,
                                        stderr=subprocess.STDOUT).returncode
                    if rc:
                        log(f"=== iter {i}: TRUNCATION FIX / PAIR_GAMMA FAILED rc={rc} ===")
                        return 1
            if fix != "none":
                with open(os.path.join(itd, "truncfix_pair.log")) as fh:
                    note = [l.strip() for l in fh if l.startswith("Lambda=")]
                log(f"=== iter {i} TRUNCFIX: {note[0] if note else '?'} ===")
            log(f"=== iter {i} PAIR_GAMMA: taper {cfg['taper_mode']} stop "
                f"{cfg['taper_stop']:g}, im-sign-guard {cfg['im_sign_guard']} ===")

        pair_table = os.path.join(pb, "pair", "pair_gamma_table.npz")
        t = np.load(pair_table)
        q_t = np.asarray(t["q"]).reshape(-1)
        w_t = np.asarray(t["omega"]).reshape(-1)
        iw = int(np.argmin(np.abs(w_t)))
        log(f"=== iter {i} ReInvGamma(w~0): Q=0 -> "
            f"{float(t['ReInvGamma'][int(np.argmin(np.abs(q_t))), iw]):.6f} | "
            f"Q=qff -> "
            f"{float(t['ReInvGamma'][int(np.argmin(np.abs(q_t - qff))), iw]):.6f} | "
            f"nQ={q_t.size} ===")
        if cfg["stop_after_pair"]:
            log(f"=== iter {i}: stop-after-pair, esco ===")
            return 0
        # 2026-10-21: limite fisico della bolla 2D, |ImPi| <= 1/8 (continuo libero); oltre = spazzatura numerica
        # (righe sottili ad alta energia campionate a caso: le esplosioni hp10 0.95 it5 e osL12)
        if "ImPiNum" in t.files:
            im_num = np.asarray(t["ImPiNum"], dtype=float)
            wgt = (np.asarray(t["residual_omega_taper_weight"], dtype=float)
                   if "residual_omega_taper_weight" in t.files else np.ones_like(im_num))
            q_guard = (float(t["residual_qmax_lambda"]) * float(t["p_int_max"])
                       if "residual_qmax_lambda" in t.files and float(t["residual_qmax_lambda"]) > 0.0 else np.inf)
            rows_ok = (q_t > 1.0e-9) & (q_t < q_guard)
            bad = (w_t[None, :] > 20.0) & (wgt > 0.05) & (im_num < -0.125 * 1.05) & rows_ok[:, None]
            if bad.any():
                worst = float(np.min(np.where(bad, im_num, 0.0)))
                ib, jb = np.unravel_index(int(np.argmin(np.where(bad, im_num, 0.0))), im_num.shape)
                log(f"=== iter {i} BUBBLE-BOUND: {int(bad.sum())} celle con ImPi < -1/8 (1+5%) su "
                    f"{int(bad.any(axis=1).sum())} righe; peggiore {worst:+.3f} a Q={q_t[ib]:.3f} "
                    f"Omega={w_t[jb]:.1f} ===")
                if cfg["bubble_bound_stop"] > 0.0 and worst < -0.125 * (1.0 + cfg["bubble_bound_stop"]):
                    log(f"=== iter {i}: BUBBLE-BOUND oltre la soglia ({cfg['bubble_bound_stop']:g}): run fermata "
                        "prima della Sigma ===")
                    return 1
            else:
                log(f"=== iter {i} BUBBLE-BOUND: ok (nessuna cella oltre -1/8) ===")

        dd, nc = os.path.join(itd, "density"), os.path.join(itd, "next_cubes")
        cmd = [sys.executable, "-m", "fflo.density",
               "--pair-table", pair_table, "--seed-up", up, "--seed-down", down,
               "--subcritical-delta", f"{cfg['delta']:.15g}",
               "--sigma-nk", str(cfg["sigma_nk"]),
               "--n-theta", str(cfg["n_theta"]),
               "--omega-chunk", str(cfg["omega_chunk"]),
               "--sigma-nomega", str(cfg["sigma_nomega"]),
               "--eta-floor-mode", cfg["eta_floor"],
               "--thouless-q-mode", cfg["thouless_q_mode"],
               "--zero-fit-qmin", f"{cfg['zero_fit_qmin']:g}", "--zero-fit-qmax", f"{cfg['zero_fit_qmax']:g}",
               "--high-k-sigma-mode", cfg["high_k_sigma"],
               "--sigma-k-feature-fraction", "0", "--pole-refind-n-local", "61",
               "--k-update-max", f"{k_update_max:.15g}"]
        if k_update_max > q_table_max - cfg["pintmax"] + 1e-12:
            # density would otherwise clip the override back to q_table_max - pintmax
            cmd.append("--allow-partial-q-support")
        if cfg["pole_all_roots"]:
            cmd.append("--pole-all-roots")
        if cfg["high_k_dress"] != "none":
            cmd += ["--high-k-dress", cfg["high_k_dress"]]
        if cfg["pair_pole_deposit"]:
            cmd.append("--pair-pole-deposit")
        if cfg["static_row_smooth"]:
            cmd.append("--static-row-smooth")
        if cfg["sigma_spins_parallel"]:
            cmd.append("--sigma-spins-parallel")
        if cfg["sigma_tail_2d"]:
            cmd.append("--sigma-tail-2d")
        if cfg["contact_tail"]:
            cmd.append("--density-contact-tail")
        if cfg["high_k_internal_sigma0"]:
            cmd.append("--high-k-internal-sigma0")
        if cfg["density_tail_model"]:
            cmd.append("--density-tail-model")
        if cfg["density_eta_tail_subtract"]:
            cmd.append("--density-eta-tail-subtract")
        if cfg["sigma0_mode"] != "fermi":
            cmd += ["--sigma0-mode-up", cfg["sigma0_mode"], "--sigma0-mode-down", cfg["sigma0_mode"]]
        if cfg["density_fine_pole"]:
            cmd.append("--density-fine-pole")
        elif cfg["density_pole_subtract"]:
            cmd.append("--density-pole-subtract")
        if cfg["sigma_k_kf_offsets"]:
            cmd += ["--sigma-k-kf-offsets", cfg["sigma_k_kf_offsets"]]
        if cfg["sigma_omega_dense_w"] > 0:
            cmd += ["--sigma-omega-dense-half-width", f"{cfg['sigma_omega_dense_w']:.15g}",
                    "--sigma-omega-dense-stride", str(cfg["sigma_omega_dense_stride"])]
        if cfg["sigma_omega_ir"] > 0.0:
            cmd += ["--sigma-omega-ir", f"{cfg['sigma_omega_ir']:.15g}"]
        if cfg["w_update_min"] < 0.0:
            cmd += ["--w-update-min", f"{cfg['w_update_min']:.15g}"]
        if cfg["w_update_max"] > 0.0:
            cmd += ["--w-update-max", f"{cfg['w_update_max']:.15g}"]
        cmd += ["--mix", f"{cfg['alpha']:g}", "1.0", "--out-dir", dd,
                "--emit-cube-dir", nc, "--emit-cube-alpha", f"{cfg['alpha']:g}",
                "--iteration-index", str(i), "--workers", str(cfg["workers"])]
        with open(os.path.join(itd, "density.log"), "w") as fh:
            rc = subprocess.run(cmd, env=env, cwd=HERE, stdout=fh,
                                stderr=subprocess.STDOUT).returncode
        if rc:
            log(f"=== iter {i}: DENSITY FAILED rc={rc} ===")
            return 1

        txt = open(os.path.join(dd, "density_summary.txt")).read()
        # the stability diagnostic is the PAIR channel, not the gap: in a run that
        # converges pair_contact contracts 1-2% per iteration; if it grows, the
        # Sigma -> Pi -> Gamma -> Sigma feedback is diverging
        pc = grab(txt, "pair_contact ")
        ratio = pc / contacts[-1] if contacts else float("nan")
        contacts.append(pc)
        raw_shift = grab(txt, "pair_raw_thouless_shift ")
        q_sel = grab(txt, "pair_q_selected ")
        if q_pin_prev is not None and np.isfinite(q_sel):
            q_pin_prev = q_sel
        log(f"=== iter {i} PAIR: contact={pc:.6f} (x{ratio:.4f} vs previous) "
            f"shift={raw_shift:+.6f} Q={q_sel:.4f}"
            f"{' FROZEN=' + env['PAIR_SHIFT_FIXED'] if 'PAIR_SHIFT_FIXED' in env else ''} ===")
        dist, pmax, pmq = grab(txt, "pair_distance "), grab(txt, "pair_max_reinv "), grab(txt, "pair_max_q ")
        distances.append(dist)
        if np.isfinite(dist):
            log(f"=== iter {i} DISTANZA: d={dist:+.6e} max ReG^-1={pmax:+.6e} a Q/qff={pmq / qff:.4f} ===")
        if "PAIR_SHIFT_FIXED" in env and cfg["min_distance"] > 0.0 and np.isfinite(dist) and dist < cfg["min_distance"]:
            log(f"=== iter {i}: SOPRACRITICO / troppo vicino: d={dist:+.3e} < {cfg['min_distance']:g}, run fermata ===")
            with open(os.path.join(out, "SOPRACRITICO"), "w") as fh:
                fh.write(f"iter {i} d {dist:+.6e}\n")
            return 3
        if cfg["pair_shift_freeze"] and frozen_shift() is None and np.isfinite(raw_shift):
            with open(frozen_path, "w") as fh:
                fh.write(f"{raw_shift:.15g}  # raw Thouless shift of iter {i}, frozen from here on\n")
            log(f"=== shift frozen at {raw_shift:+.15g} from iter {i} ===")
        for line in txt.splitlines():
            if line.startswith(f"alpha_{cfg['alpha']:g} "):
                p = line.split()
                log(f"=== iter {i} GAP: up={p[3]} down={p[6]} ===")
        last_minutes = (time.time() - t0) / 60.0
        log(f"=== iter {i} TIME: {last_minutes:.1f} min ===")
        if cfg["stop_tol"] > 0.0 and len(contacts) >= 4 and len(distances) >= 4:
            c4, d4 = np.array(contacts[-4:]), np.array(distances[-4:])
            rc = np.abs(np.diff(c4)) / np.maximum(np.abs(c4[1:]), 1e-300)
            # d: tolleranza relativa piu' un pavimento assoluto (rumore della riga statica, 1-3e-6): vicino alla linea
            # (d ~ 1e-4) la sola tolleranza relativa non si raggiungerebbe mai
            rd = np.maximum(np.abs(np.diff(d4)) - cfg["stop_d_abs"], 0.0) / np.maximum(np.abs(d4[1:]), 1e-300)
            if np.all(rc < cfg["stop_tol"]) and np.all(rd < cfg["stop_tol"]):
                log(f"=== iter {i} CONVERGENZA: contact e d cambiati meno di {cfg['stop_tol']:g} per 3 iterazioni "
                    f"(max {rc.max():.1e}, {rd.max():.1e}) ===")
                with open(os.path.join(out, "CONVERGED"), "w") as fh:
                    fh.write(f"iter {i} contact {contacts[-1]:.8f} d {distances[-1]:+.8e}\n")
                converged_now = True

        nu = sorted(glob.glob(os.path.join(nc, "*spinup*.npz")))
        nd = sorted(glob.glob(os.path.join(nc, "*spindown*.npz")))
        if not nu or not nd:
            log(f"=== iter {i}: next cubes missing ===")
            return 1
        # the tail, where the pumping shows: n(k) k^4 of the minority spin
        try:
            log(f"=== iter {i} NK4dn: " + " ".join(
                f"k{kk:g}={v:.3f}" for kk, v in nk4_profile(nd[0], NK4_POINTS)) + " ===")
        except Exception as exc:  # diagnostics must never kill the loop
            log(f"=== iter {i} NK4dn: unavailable ({exc}) ===")
        up, down = nu[0], nd[0]
        if cfg["prune_keep"] > 0:
            try:
                prune_old_iterations(out, i, int(cfg["prune_keep"]), log)
            except Exception as exc:  # disk hygiene must never kill the loop
                log(f"=== iter {i} PRUNE: skipped ({exc}) ===")
        else:
            # 2026-10-07: con prune-keep 0 non si pota niente, ma le snap servono comunque (status, grafici)
            try:
                sys.path.insert(0, os.path.join(HERE, "test"))
                import extract_snapshot
                import extract_sigma
                extract_snapshot.extract(out)
                extract_sigma.extract(out)
            except Exception as exc:  # diagnostics must never kill the loop
                log(f"=== iter {i} SNAP: skipped ({exc}) ===")
        if converged_now:
            break

    log("=== LOOP DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
