# Ricetta unica della linea critica (22 ottobre 2026)

Le opzioni stanno in `test/ricetta.sh` (`ricetta P`). Qui, per ognuna: cosa fa, perché c'è, su cosa poggia, stato.

Stato: **fissa** = giustificata e uguale per ogni P · **regola** = dipende da P attraverso la profondità del
minoritario · **APERTA** = da decidere con un test prima di fidarsene · **misura** = non cambia i conti.
"Nota del …" = risultato ereditato dalle note di lavoro, non rifatto oggi.

## Regola (Λ e dintorni)

La soglia del ramo minoritario, |μ↑ + σ0↓|, deve stare ben sotto l'inizio del taper, altrimenti il taper taglia il
gradino +1/8 del residuo. Con Λ 6 il taper comincia a ~57. Margine misurato il 22 ott: 35 / 21 / **10** a P = 0.75 /
0.80 / 0.85. Quindi da P ≥ 0.85: Λ 10, taper alle soglie vestite (dressed end 80), tabella fino a Ω = 420, Σ fino a
ω = 400 con 289 nodi. Sotto: Λ 6, Σ con 193 nodi.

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
| sottrazione `matched` (default di pairbuild) | griglia[A·A − A0·A0] + esatto[A0·A0] | **22 ott: vicino alle superfici di Fermi A0 non cancella** (U ≈ 1 sul maggioritario a ±5% da kF↑, 1.7 sul minoritario a kF↓ col pavimento 1e-5); a Ω bassi toglie solo l'1–10% dell'integrando. **Banco 22 ott** (cuba 0.85 cv it12, stessi nodi, `out/report_20261022/bench_sub/`): forma del disco contro esatto +4.3/+4.1/+3.5/+4.6/+7.7e-5 con, +3.2/+3.6/+3.0/+3.8/+6.3e-5 senza (Q = 0.25…1 qff); livello uguale; senza costa ~2.3× meno | **DA TOGLIERE** (serve un'opzione che tenga i nodi angolari in energia senza A0) |
| `--control-analytic`, `--qp-control-rmax 1`, `--qp-e-interp-k2`, `--qp-z-local`, `--qp-branch-track` | come si costruisce A0 | servono solo alla sottrazione | **APERTE** (cadono con la sottrazione) |
| `--qp-gamma-floor 1e-5` | larghezza minima di A0 | validato solo a 0.80 (forma 0.4e-5); a 0.85 peggiorava la griglia (−4e-5) | **APERTA** (cade con la sottrazione) |
| `--coherent-*` (phipanel, nk 192, panels 12, feature-n 12, graded 1e-6, k-graded-n 40) | quadratura della parte analitica A0·A0 | dente dopo qff, forma (note 2 e 21 ott) | **APERTE** (cadono con la sottrazione) |
| `--phi-energy-step 0.125` | nodi angolari del partner distribuiti in energia | forma del disco da 9e-5 a 0.4e-5 (0.80, 21 ott) | fissa; da ricontrollare senza sottrazione |
| `--angular-feature-nodes 21` | nodi angolari attorno a kF del partner | con 7 il polo minoritario dava spike (nota 1 ott) | fissa |
| `--p-nodes 181`, `--p-feature-* 0.08/32/kf_only`, `--impi-p-graded-min 1e-6` | griglia in p, fitta e graduata a kF↑ | spike di ImΓ⁻¹ a Ω ≈ 0 e gobbe a Ω < 0 (note 29 set, 2 ott) | fissa |
| `--lattice-dw 2.5e-4`, `--lattice-n-linear 160`, `--lattice-n-tail 400`, `--lattice-ir 1e-6` | reticoli in Ω ed ε | risolvere il polo minoritario a δ piccolo (nota 29 set) | fissa |
| `--impi-eps-union 0.12` | nucleo del reticolo ε spostato su ε = Ω | strisce in ImΓ⁻¹, rugosità /50–100 (nota 29 set) | fissa |
| `--bubble-lambda` | taglio \|p\| < Λ | vedi regola; 0.97: Λ 6 sottostima g di 0.046 | regola |
| `--omega-tail-max` | estremo Ω della tabella | continuo degli stati profondi | regola |
| `--omega-per-row`, `--partner-table`, `--skip-guard-rows` | velocità | stessi numeri entro 1e-3 δ (note 7 e 12 ott) | fissa |

## C. Da Π a Γ

| opzione | cosa fa | perché / prova | stato |
|---|---|---|---|
| `--taper-mode qcut_cosine`, `--taper-stop 10` | residuo intero fin dove la bolla con \|p\| ≤ Λ è completa, poi coseno | 22 ott: esclude il passaggio di consegne bolla numerica → complemento UV (gradino, −0.14), che dipende da Q (±25e-5 su ReΓ⁻¹) | fissa |
| `--taper-qfreeze 1` | per Q < qff il taper della riga qff | il taper mobile spostava la gara di +4.5 δ a 0.85 (nota 3 ott) | fissa |
| `--taper-dressed-end` | taper alle soglie vestite | vedi regola | regola |
| `--ref-sigma0-shift 1` | vuoto di riferimento spostato da σ0 | 0.97: g 1.69 → 2.15 offline contro esatto (nota 19 ott) | fissa |
| `--uv-complement 1`, `--uv-guard-lambda 2` | complemento \|p\| > Λ con μ + σ0; oltre 2Λ solo Γ0 | picco di ReΓ⁻¹ a Q = 2Λ (nota 6 ott) | fissa |
| `--ref-kk-fine-step 2.5e-4` | KK fine del riferimento | oscillazioni a Q piccolo (nota 3 ott); **22 ott: a 0.98 righe Q = 0 e Q = 0.003 differiscono di ~1e-5 per questo pezzo** | fissa, da guardare |
| `--eta-floor exact_zero` | niente pavimento artificiale su ImΓ⁻¹ | il vecchio pavimento aveva il segno sbagliato (nota 16 lug) | fissa |

## D. Σ e cube nuove

| opzione | cosa fa | perché / prova | stato |
|---|---|---|---|
| `--sigma-nk 18`, `--sigma-k-kf-offsets 0.01:0.03:0.1:0.3:0.6` | 28 righe k di Σ fresca, le altre interpolate | DOS a kF (nota 1 ott); **22 ott: rumore fra righe ±0.1–0.6 sul minoritario (banda 0.03) e tasca alla tangenza k = kF↑ − Q\* quando Q\* ≠ 0** | **APERTA** |
| `--sigma-nomega` (193 / 289), `--sigma-omega-dense-w 0.06`, `--sigma-omega-ir 1e-3`, `--w-update-max` | nodi e finestra in ω di Σ | nodi ω = manopola dominante (nota 30 set); ω > 30 pesa ≤ 1.5 su σ0 (22 ott) | regola |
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

- d1e6x (0.10–0.40): `global-max` al posto di `disk-max`, niente `ref-sigma0-shift`, niente `pole-all-roots`;
- d6m (0.50–0.75): passo angolare 0.5, pavimento 1e-7, senza vestizione né deposito dei poli;
- hp10 (0.90–0.95): δ = 1e-5.

## Prossimi passi (banco locale rapido, nessuna run lunga)

1. Sottrazione: `direct` contro `matched` contro la Thouless esatta, sulla stessa cuba, poche righe Q del disco.
2. Se `direct` regge: togliere la sottrazione e le opzioni APERTE che dipendono da lei.
3. Ridurre i punti dove non contano, una griglia alla volta, controllando la forma del disco contro l'esatto.
