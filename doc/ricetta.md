# Ricetta univoca della linea critica (26 ottobre 2026)

Le opzioni stanno in `test/ricetta.sh` (`ricetta`): le stesse a ogni P. Qui, per ognuna: cosa fa, perché c'è, su cosa
poggia, stato.

Stato: **fissa** = giustificata e uguale per ogni P · **APERTA** = da decidere con un test prima di fidarsene ·
**misura** = non cambia i conti.
"Nota del …" = risultato ereditato dalle note di lavoro, non rifatto oggi.

## Niente regole su P (26 ott)

Fino al 22 ott Λ e dintorni dipendevano da P (Λ 6 sotto 0.85, Λ 10 sopra). Ora Λ 10, taper alle soglie vestite
(dressed end 80), tabella fino a Ω = 420 e Σ fino a ω = 400 con 289 nodi valgono a ogni P. Prove:
- **banco Λ 22 ott** (cuba 0.85 cv it12, bolla senza sottrazione, `out/report_20261022/bench_sub/compare_lam10.py`),
  contro la Thouless esatta con Λ → ∞ (converge come Λ^-1.88, livello −0.14951): Λ 6 sottostima g di 0.0050 e dà un disco
  troppo piatto di 3–6e-5 (gobba a 0.25 qff, pin spostato); Λ 10 + dressed end sottostima g di 0.0008, forma ±3e-5, massimo a
  Q = 0 come l'esatto; Λ 10 con la fine nuda rompe la forma (−12e-5 a 0.9 qff);
- a Λ 6 la fine del taper (67) cade su una discesa: spostarla vale fino a ±0.02 in g a 0.85 (`taper_end_scan.py`);
- Λ viene tagliato da solo a k_max della cuba − Q massimo della tabella: run_test lo gestisce (Q fino a 15.03).

**APERTO:** Λ 10 a P bassa non è ancora validato (passo sul cluster contro la ricetta del 22 ottobre).

## A. Definizione del problema

| opzione | cosa fa | perché / prova | stato |
|---|---|---|---|
| `--delta 1e-6` | ReΓ⁻¹ al pin = −δ | σ0 saturo: −35.00 / −35.04 a 1e-6 / 1e-7 (0.80, nota 21 ott) | fissa |
| `--thouless-q-mode disk-max` | Thouless sul massimo del disco Q ≤ qff | in 2D Q_FF esatto, niente Q oltre qff (scelta dell'utente) | fissa |
| `--q-pin-cluster 0.006`, `--core-n 64` | righe Q fitte attorno al pin e nel disco | il massimo non deve cadere fra due righe | fissa, non misurata da sola |
| `--alpha 0.4` | mescolamento | cambia la strada, non il punto fisso | fissa |
| `--k-update-max 8`, `--high-k-sigma pair-contact`, `--contact-tail`, `--high-k-internal-sigma0` | oltre k = 8 Σ in forma chiusa col contact | costo; partner con μ + σ0 (nota 7 ott) | fissa |
| `--high-k-dress translate` | righe k > 8 vestite (lato ω > 0 traslato) | toglie l'aliasing ad alta energia e le esplosioni (banco sintetico, 21 ott) | fissa |

## B. Bolla Π(Q, Ω)

| opzione | cosa fa | perché / prova | stato |
|---|---|---|---|
| sottrazione `matched` (default di pairbuild) | griglia[A·A − A0·A0] + esatto[A0·A0] | **22 ott: vicino alle superfici di Fermi A0 non cancella** (U ≈ 1 sul maggioritario a ±5% da kF↑, 1.7 sul minoritario a kF↓ col pavimento 1e-5); a Ω bassi toglie solo l'1–10% dell'integrando. **Banco 22 ott** (cuba 0.85 cv it12, stessi nodi, `out/report_20261022/bench_sub/`): forma del disco contro esatto +4.3/+4.1/+3.5/+4.6/+7.7e-5 con, +3.2/+3.6/+3.0/+3.8/+6.3e-5 senza (Q = 0.25…1 qff); livello uguale; senza costa ~2.3× meno | **TENUTA** (26 ott). Senza (`--impi-no-sub`) a 0.97–0.98 il residuo fra Ω ≈ 100 e la fine del taper (~175) esce 30–40× più rugoso (prodotto di due picchi stretti: ramo libero del minoritario a ~93 + k² e maggioritario), il disco sbaglia di 10–25e-5 contro l'esatto della stessa cuba e la run esplode (0.98 it2: contact +76%); con la sottrazione 2–3e-5 (`out/report_20261026/`, `test/integration_audit/check_univoca.py`). A 0.85 le due strade si equivalgono |
| `--control-analytic`, `--qp-control-rmax 1`, `--qp-e-interp-k2`, `--qp-z-local`, `--qp-branch-track`, `--qp-gamma-floor 1e-5` | estrazione delle quasiparticelle | senza sottrazione servono ancora a piazzare i nodi angolari in energia del partner (posizione e larghezza del ramo); tenute uguali al banco del 22 ott | fisse (non toccate) |
| `--coherent-*` (phipanel, nk 192, panels 12, feature-n 12, graded 1e-6, k-graded-n 40) | quadratura della parte analitica A0·A0 (di nuovo attiva: la sottrazione resta) | dente dopo qff, forma (note 2 e 21 ott) | fisse |
| `--phi-energy-step 0.125` | nodi angolari del partner distribuiti in energia | forma del disco da 9e-5 a 0.4e-5 (0.80, 21 ott) | fissa; da ricontrollare senza sottrazione |
| `--angular-feature-nodes 21` | nodi angolari attorno a kF del partner | con 7 il polo minoritario dava spike (nota 1 ott) | fissa |
| `--p-nodes 181`, `--p-feature-* 0.08/32/kf_only`, `--impi-p-graded-min 1e-6` | griglia in p, fitta e graduata a kF↑ | spike di ImΓ⁻¹ a Ω ≈ 0 e gobbe a Ω < 0 (note 29 set, 2 ott) | fissa |
| `--lattice-dw 2.5e-4`, `--lattice-n-linear 160`, `--lattice-n-tail 400`, `--lattice-ir 1e-6` | reticoli in Ω ed ε | risolvere il polo minoritario a δ piccolo (nota 29 set) | fissa |
| `--impi-eps-union 0.12` | nucleo del reticolo ε spostato su ε = Ω | strisce in ImΓ⁻¹, rugosità /50–100 (nota 29 set) | fissa |
| `--bubble-lambda 10` | taglio \|p\| < Λ | vedi sopra; 0.97: Λ 6 sottostima g di 0.046 (nota 19 ott) | fissa; APERTO a P bassa |
| `--omega-tail-max 420` | estremo Ω della tabella | continuo degli stati profondi; serve a Σ fino a 400 | fissa |
| `--omega-dressed-step 0.1` | nodi Ω passo 0.1 su [W_d − 10, W_d + 30], W_d = μ↑ − μ↓ − σ0↑ − σ0↓ delle cube | **27 ott**: il continuo vestito si accende con un gradino in ImΠ (0 → −0.12 in 1–3) a ~\|σ0↓\| + 4, che si sposta con σ0 a ogni iterazione; il reticolo geometrico lì ha buchi di 1.5–4. 0.97 it8: nessun nodo in 106–109, disco sbagliato fino a 28e-5 contro l'esatto delle stesse cube (σ0 grezzo saltava −103 → −88 in un passo); 0.98 fino a 13.6e-5 a 0.5–1 qff; 0.85 2–8e-5 a seconda dell'iterazione. Con il blocco entrambe entro ~1e-5 a ogni Q ≤ qff (`out/report_20261027/code_dressed/`, `step_explain.png`, `step_origin.png`). Modello a risposta nota: passo 0.1/0.2/0.3 → ≤ 1.1/2.2/4e-5. Costo +~25% nodi per riga | fissa |
| `--omega-per-row`, `--partner-table`, `--skip-guard-rows` | velocità | stessi numeri entro 1e-3 δ (note 7 e 12 ott) | fissa |

## C. Da Π a Γ

| opzione | cosa fa | perché / prova | stato |
|---|---|---|---|
| `--taper-mode qcut_cosine`, `--taper-stop 10` | residuo intero fin dove la bolla con \|p\| ≤ Λ è completa, poi coseno | 22 ott: esclude il passaggio di consegne bolla numerica → complemento UV (gradino, −0.14), che dipende da Q (±25e-5 su ReΓ⁻¹) | fissa |
| `--taper-qfreeze 1` | per Q < qff il taper della riga qff | il taper mobile spostava la gara di +4.5 δ a 0.85 (nota 3 ott) | fissa |
| `--taper-dressed-end 80` | taper alle soglie vestite (mai oltre la fine nuda: a Λ 6 non fa niente) | vedi sopra | fissa |
| `--ref-sigma0-shift 1` | vuoto di riferimento spostato da σ0 | 0.97: g 1.69 → 2.15 offline contro esatto (nota 19 ott) | fissa |
| `--uv-complement 1`, `--uv-guard-lambda 2` | complemento \|p\| > Λ con μ + σ0; oltre 2Λ solo Γ0 | picco di ReΓ⁻¹ a Q = 2Λ (nota 6 ott) | fissa |
| `--ref-kk-fine-step 2.5e-4` | KK fine del riferimento | oscillazioni a Q piccolo (nota 3 ott); **22 ott: a 0.98 righe Q = 0 e Q = 0.003 differiscono di ~1e-5 per questo pezzo** | fissa, da guardare |
| `--eta-floor exact_zero` | niente pavimento artificiale su ImΓ⁻¹ | il vecchio pavimento aveva il segno sbagliato (nota 16 lug) | fissa |

## D. Σ e cube nuove

| opzione | cosa fa | perché / prova | stato |
|---|---|---|---|
| `--sigma-nk 18`, `--sigma-k-kf-offsets 0.01:0.03:0.1:0.3:0.6` | 28 righe k di Σ fresca, le altre interpolate | DOS a kF (nota 1 ott); **22 ott: rumore fra righe ±0.1–0.6 sul minoritario (banda 0.03) e tasca alla tangenza k = kF↑ − Q\* quando Q\* ≠ 0** | **APERTA** |
| `--sigma-nomega 289`, `--sigma-omega-dense-w 0.06`, `--sigma-omega-ir 1e-3`, `--w-update-max 400` | nodi e finestra in ω di Σ | nodi ω = manopola dominante (nota 30 set). Fuori dalla finestra ImΣ è ZERO: con la finestra a 144 ImΣ↓(kF, 140) = −1.15 e poi 0, la KK perde ~−1.8 su ReΣ(k, 0) (uguale per k ≤ 1.2, la assorbe σ0) e sposta il ramo libero di ~0.1–0.4 (22 ott, `sigma_kk_tail.py`) | fissa |
| `--sigma-tail-2d`, `--w-update-min -400`, `--sigma-nomega 296` | fuori dalla finestra ricalcolata niente valori della cuba precedente: oltre 396 forma 2D −C π²/(ln²((ω − T)/E) + π²) fittata riga per riga sulla parte fresca, KK con la coda analitica fino a 1e12; lato negativo calcolato fino a −400, zero sotto | **28 ott**: oltre 396 le righe tenevano la ImΣ del seme (piatta, −0.42 a kF↓ contro −1.08 fresca) e zero oltre 630; a 396 ImΣ non è asintotica (sopra soglia A_pair = 8π/(ln² + π²) entro 0.1%, coda 1/ln² solo da ω ~ 1e6). Forza bruta 0.98 it8: forma entro 0.02 fra 150 e 390. Effetto: σ0↓ −1.17, ΔReΣ(k, 0) −1.11…−1.17 uniforme; un passo sulla Thouless esatta g +0.0004, disco < 0.1e-5 (`test/integration_audit/tail_fix_cube.py`, `out/report_20261028/tailfix/`). Tenuta per principio (nessun valore stantio nel ciclo); l'effetto su molte iterazioni va visto in corsa | fissa |
| `--sigma-eps-ir 1e-7` | nodi in ε geometrici da 1e-7 al passo del nucleo (10 per decade) nella media del partner di Σ | **banco 26 ott** contro la forza bruta (`test/integration_audit/sigma_eps_ir/`, 0.50/0.75/0.85/0.98, 2 spin, 2 righe, \|ω\| ≤ 4e-3): senza, \|ImΣ\| sbagliata da decine a centinaia di % (0.75 Σ↑ a kF↑ fino a 3.7×); con, 1–3% | fissa |
| `--sigma-cell-window`, `--sigma-omega-union`, `--sigma-ring-eps-core 0.002` | quadrature di Σ | ImΣ↑ ondulata 9%, ±3% (nota 8 ott) | fissa |
| `--pintmax 12` | taglio del momento interno di Σ | | fissa |
| `--cube-eta 1e-5`, `--w-base-ir 1e-6` | η delle G e nodi IR in ω | coerenti con δ = 1e-6 | fissa |
| `--pole-all-roots` | righe a due poli (ramo repulsivo) | regola di somma della A; non cambia bolla e Σ | fissa |
| `--pair-pole-deposit` | poli molli di A_pair col peso esatto | uguale alla sonda validata; ≤ 0.02 su g (21 ott) | fissa |
| `--density-eta-tail-subtract`, `--density-tail-model` | come si riporta la densità | **la coda usa il contact: ha amplificato l'esplosione della m93z** | misura, da guardare |

## E. Sicurezza e spazio

`--bubble-bound-stop 3` ferma una bolla rotta (ImΠ oltre 4 volte il limite 1/8); `--prune-keep 2` tiene i file grossi
solo delle ultime 2 iterazioni. Non cambiano i conti.

## Cosa non c'è più rispetto alle ricette vecchie

- ricetta del 22 ott (fissa + regola): Λ 6 sotto P 0.85, sottrazione matched, Σ senza nodi in ε fitti, finestra di Σ a
  144 sotto 0.85;
- d1e6x (0.10–0.40): `global-max` al posto di `disk-max`, niente `ref-sigma0-shift`, niente `pole-all-roots`;
- d6m (0.50–0.75): passo angolare 0.5, pavimento 1e-7, senza vestizione né deposito dei poli;
- hp10 (0.90–0.95): δ = 1e-5.

## Prossimi passi

1. Sul cluster: un passo a 0.50 dalle stesse cube, ricetta del 22 ottobre contro ricetta univoca (valida Λ 10 a P
   bassa). Alte P (0.85–0.98): prima iterazione 26 ott su Leonardo, con la bolla senza sottrazione 0.97/0.98 esplose
   (disco sbagliato 10–25e-5): si rilanciano con la sottrazione.
2. Rifare 0.90 e 0.95 (hp10: δ 1e-5, finestra di Σ a 144) con la ricetta univoca.
3. Righe di Σ (28, PCHIP in k) e tasca alla tangenza: ancora APERTA.
