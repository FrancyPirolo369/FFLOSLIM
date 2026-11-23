# Ricetta della linea critica

## Ricetta della linea (5 novembre 2026)

È la ricetta finale qui sotto con un solo cambio, uguale a ogni P: `--thouless-q-mode global-max`, massimo di
ReΓ⁻¹(Q, 0) su 0 < Q ≤ 2 Q_FF, al posto di `disk-max`. La riga Q = 0 esatta resta esclusa. Si lancia con
`test/launch_linea.sh`, funzione `ricetta_linea` in `test/ricetta.sh`.

- **Perché:** per costruzione nessuna riga sta sopra il livello critico. Sulle righe con Γ⁻¹(Q, 0) > 0 Γ non è analitica
  nel semipiano superiore (4 nov): la famiglia L6tT ne aveva 16-18, L6tM con questo pin 0. È anche la regola del ciclo
  indipendente in Matsubara (`test/integration_audit/sct_radiale.py`), quindi i due algoritmi sono confrontabili.
- **Cosa implica:** a P bassa il pin non è a Q_FF ma a 1.01-1.05 Q_FF. Con il pin a Q_FF il ciclo indipendente non trova
  una soluzione valida (P = 0.20: cupola 132e-5, W < 0 tagliata sul 20% dei nodi). Ad alta P il pin cade sullo stesso
  altopiano a Q ≈ 0 di `disk-max`.
- **Da verificare:** ad alta P il ciclo in Matsubara corre via a P ≥ 0.85 con questa regola; la pipeline non è ancora
  stata provata lì con questo pin. Nota vecchia (22 set, stato non FFLO a 0.65): `global-max` portò `n_down` a −80% in un
  passo, quindi vanno guardati gap_down e contact nelle prime iterazioni.

## Ricetta finale (3 novembre 2026)

`test/ricetta.sh`: `ricetta_finale P` = la ricetta univoca qui sotto + due correzioni uguali a ogni P + un ramo in Λ
scelto da P (soglia `P_SOGLIA = 0.45`); ogni opzione compare una volta sola. Lancio: `test/launch_finale.sh` (legge P dal
nome della run sorgente, `P0p775_x` → 0.775). Verifica di un punto: `test/integration_audit/certifica.py`.

| | ramo **basso**, P < 0.45 (FFLO) | ramo **alto**, P ≥ 0.45 |
|---|---|---|
| Λ della bolla, nodi p | 6, 181 | 13, 235 |
| tabella in Ω | fino alla fine nuda (`--omega-tail-max 0`) | fino a 520 |
| finestra e nodi ω di Σ | ±400, 296 | ±500, 370 |
| sottrazione A0 | solo \|Ω\| ≥ 30 | solo \|Ω\| ≥ 30 |
| pin di Thouless | massimo su 0 < Q ≤ Q_FF (`disk-max`): qui è Q_FF | idem: qui è il massimo dell'altopiano a Q ≈ 0 |

Perché:
- **`--impi-sub-omega-min 30`** (a ogni P). Vicino a kF la A0·A0 sulla griglia esce ~12% troppo grande (A0 più stretta
  della A vera): gobba del disco a Q piccolo a 0.85/0.90, ~5% di celle con il segno sbagliato tagliate a 0.98. Sopra
  Ω = 30 la sottrazione serve: ad alta P i rami nudi a Ω ≈ 100–130 sono stretti e senza sottrazione il residuo esce
  30–40× più rugoso (0.98 esplodeva). Prova: disco della tabella it1 contro la Thouless esatta in Matsubara sulle stesse
  cube a 0.30/0.90/0.98 (`test/integration_audit/verify_threshold.py`) e a 0.50, entro pochi 1e-5.
- **`--thouless-q-mode disk-max`** (a ogni P). In 2D il Q critico è Q = 0 (pBCS) o Q = Q_FF (FFLO), e `disk-max` non va mai
  oltre Q_FF. Ad alta P il disco attorno a Q = 0 è un altopiano piatto entro ~1e-5: il pin sta sul suo massimo, cioè Q ≈ 0
  entro il rumore, e nessun punto del disco è sopracritico. **Non `qff-or-zero`**: pinna alla Q > 0 più piccola (le righe
  attorno al pin la portano verso 0 a ogni iterazione) e lascia l'altopiano sopra il livello critico. Provato il 3 nov a
  0.80: ReΓ⁻¹ +10–18 δ su Q < 0.18, peso di coppia a Ω < 0 ×3 esattamente su quel disco, densità del minoritario da +0.1% a
  +7.5% e contact +10% in 6 iterazioni con g fermo (a 0.75 lo stesso, più lento); con `disk-max` (v30L) tutto stabile.
- **Λ 6 sotto 0.45.** Λ 13 a 0.30 sbaglia il livello di ReΓ⁻¹ di +58e-5 e la forma di 20–67e-5 contro l'esatto, anche
  su cube vestite dentro la run (il residuo a Ω 40–120 il taper non lo regge); Λ 6 entro 2e-5. La soglia vestita è ~2.
- **Λ 13 da 0.45.** La soglia vestita W_d = μ↑ − μ↓ − σ0↑ − σ0↓ cresce (8 a 0.50, 68 a 0.90, 100–135 a 0.97–0.98) e il
  taper finisce a W_d + 80: la bolla deve essere completa fin lì. Λ 6 sottostima g di 0.005 a 0.85 e di 0.046 a 0.97.
- **Soglia 0.45.** A 0.50 vanno bene sia Λ 6 sia Λ 13, a 0.30 solo Λ 6: il passaggio sta fra 0.30 e 0.50; 0.45 tiene
  0.40 (e la spazzata a g = 0, 0.41–0.44) sul ramo provato a entrambi gli estremi.

Controlli del 3 nov sulla risoluzione (stesse cube, una famiglia di griglie raddoppiata alla volta,
`test/integration_audit/res_grid_compare.py`): angolo e parte coerente convergenti (< 0.1%), reticolo ε/Ω convergente
sopra |Ω| = 1e-3; la griglia in **p** è l'unica che si muove: 1–2% su ImΠ a |Ω| < 0.1 (0.30), fino al 44% a |Ω| < 1e-3
a 0.80 dove però ImΠ ~ 1e-7; su g ≤ 0.0006. **APERTO:** la tabella sta sotto l'esatto di 0.0065 / 0.0039 / 0.0009 in g a
0.10 / 0.20 / 0.30; a P bassa il massimo di ReΓ⁻¹ nelle cube è oltre Q_FF, a 1.02–1.04 Q_FF (sopra Q_FF di 0.013 / 0.007 /
0.0025 / 0.0005 in g a 0.10 / 0.20 / 0.30 / 0.40): col pin a Q_FF l'anello oltre è sopracritico. Viene dallo smorzamento a kF
dei due spin (spento sotto |ω| = 0.03 il massimo torna a Q_FF), a sua volta alimentato per il 93% dalle coppie fra Q_FF e
1.1 Q_FF (0.40, ω = 1e-3). Prove del 4 novembre (`out/report_20261103/ring_cap/`, figura `cupola_modello.png`): fermioni
liberi più il solo smorzamento misurato danno la cupola senza parametri a 0.10 e 0.20, troppo bassa a 0.30 e 0.40
(`test/integration_audit/modello_cupola.py`), quindi griglie, taper e sottrazione non c'entrano; abbassare l'anello non
toglie né cupola né smorzamento. L'eccesso di densità a 0.40 viene invece dall'anello: un passo grezzo up/dn dà
+2.03/+3.90% col pin a Q_FF, +0.28/+0.16% con l'anello abbassato, −0.07/+0.48% col pin in cima alla cupola. **Da decidere:**
il pin a P bassa (questa ricetta resta col massimo mai oltre Q_FF) e se la grandezza dello smorzamento sia giusta.

Sotto, la ricetta univoca del 26 ottobre da cui la finale parte: dove la finale cambia un'opzione vale la tabella sopra.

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
