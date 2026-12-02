# Richiesta di review: la "cupola" degli stati critici Matsubara (SCT) è fisica o numerica?

24 nov 2026. L'utente non è convinto, e vuole una verifica indipendente prima di decidere.

## Il problema in breve

Il ciclo SCT in Matsubara (`test/integration_audit/sct_poli.py`) usa come pin il massimo di Π(Q, 0). Sulla linea critica (pin sul massimo, Γ⁻¹ = Π − max Π − δ) il massimo non sta a Q_FF = k_F↑ − k_F↓ ma oltre, a Q* ≈ 1.03–1.05 Q_FF. È la "cupola", di altezza h = Π(Q*, 0) − Π(Q_FF, 0) > 0.

In 2D, per fermioni liberi, il massimo sta esattamente a Q_FF: è la tangenza delle superfici di Fermi. L'articolo MSCT dell'utente (Pirolo, Pisani, Pieri) usa nella bolla G con il solo shift e trova:
- massimo a Q_FF;
- Im Σ ~ ω^(2/3);
- Z ~ (p − p_c)^(1/2).

Gli stati SCT invece danno lo scaling dei "punti caldi", con l'anello a Q* > Q_FF dove i cerchi di Fermi si tagliano:
- Im Σ(k_F, iω) con esponente locale 0.35–0.5 su 1e-5…1e-2;
- poi esponente 1 (liquido di Fermi) sotto circa 10δ.

Abbassare δ da 1e-6 a 1e-9 ha "peggiorato" le cose:
- **0.40:** l'esponente up a 1e-4…1e-2 scende da circa 0.42 a 0.36–0.40, e g_c passa da 0.0956 a 0.1745.
- **0.20:** è comparsa una finestra a circa 2/3 fra 1e-8 e 1e-6.

La figura è [out/integration_audit/delta0/sigma_kf_esponente.png](../../out/integration_audit/delta0/sigma_kf_esponente.png).

## Le affermazioni da verificare

| | affermazione | evidenza attuale |
|---|---|---|
| A1 | La cupola **non è un errore di quadratura** della bolla di `sct_poli`: un integratore indipendente, sugli stessi stati, dà la stessa cupola. | Tabella 1 |
| A2 | La cupola è **prodotta dallo smorzamento non da liquido di Fermi** delle G dello stato, fra ω ≈ 1e-5 e 0.1. Sostituendolo con uno lineare in ω, il massimo torna a Q_FF. | Tabella 2 |
| A3 | δ agisce solo sotto circa 10δ, quindi **non può togliere la cupola**: la SCT a δ → 0 va allo scaling dei punti caldi (1/2), non a 2/3. | conseguenza di A2 e della figura |
| A4 | La differenza con la MSCT è di **approssimazione**, non numerica: G vestita nella bolla, senza correzioni di vertice, contro G con il solo shift. | interpretazione: è il punto più debole |

## Tabella 1: cupola, integratore indipendente contro `sct_poli`

| stato | h indipendente | Q*/Q_FF | h `sct_poli` (`cupola`, `xtop` nello stato) |
|---|---|---|---|
| M0.40poliIR1em9 (δ = 1e-9) | 1.503e-5; 1.506e-5 a griglie raddoppiate | 1.035 | 1.556e-5 a 1.034 |
| M0.40poliIR1em6 (δ = 1e-6) | 2.704e-5 | 1.035 | 2.753e-5 a 1.035 |
| M0.20poliIR1em9 (δ = 1e-9) | 77.66e-5 | 1.045 | 77.61e-5 a 1.045 |

Il profilo completo alla 0.40 (δ = 1e-9), in 1e-5 × [Π(Q,0) − Π(Q_FF,0)], Λ = 8:

| Q/Q_FF | 0.98 | 0.99 | 1.00 | 1.01 | 1.02 | 1.035 | 1.05 | 1.07 | 1.10 |
|---|---|---|---|---|---|---|---|---|---|
| indipendente | −2.79 | −1.40 | 0 | +0.87 | +1.32 | **+1.50** | +1.21 | +0.14 | −2.83 |
| `sct_poli` | −2.82 | −1.43 | 0 | +0.88 | +1.35 | **+1.55** | +1.27 | +0.20 | −2.74 |

## Tabella 2: prova causale (`--fl-sotto ω_c`)

Sotto ω_c la D(k, iω) dello stato viene sostituita da D(k, 0) + [D(k, iω_c) − D(k, 0)]·ω/ω_c, cioè lineare in ω. Questo vale per tutte le k e per le due specie.

| stato | ω_c | h | Q*/Q_FF |
|---|---|---|---|
| 0.40, δ = 1e-9 | nessuna sostituzione | 1.50e-5 | 1.035 |
| | 1e-7 | 1.50e-5 | 1.035 |
| | 1e-5 | 1.44e-5 | 1.035 |
| | 1e-3 | 0.20e-5 | 1.01 |
| 0.40, δ = 1e-6 | 1e-3 | 0.78e-5 (da 2.70e-5) | 1.03 |
| 0.20, δ = 1e-9 | 1e-3 | 39.7e-5 (da 77.7e-5) | 1.04 |
| | 0.1 | 0 | **1.000**, cioè Q_FF |

## Metodo dell'integratore indipendente

Script: [cupola_indipendente.py](cupola_indipendente.py). Usa solo pezzi di [test/static_gamma.py](../static_gamma.py), il calcolo statico esatto validato sulle cube in frequenze reali, e la spline degli stati di [confronto_pipeline.py](confronto_pipeline.py) (`StatoM`).

- **Stato.** D(k, iω) = Σ(k, iω) − Σ(k_F, 0) da `wt`, `ku`/`kd`, `du`/`dd`, `d0u`/`d0d` dell'npz.
  - `StatoM` usa `RectBivariateSpline` cubica in (k, ln ω).
  - Sotto `wt[0]` (1e-10 nella ricetta poliIR) va linearmente in ω verso D0; sopra `wt[-1]` (2000) resta costante.
  - k è limitato all'intervallo della griglia dello stato.
- **G.** G(k, iω) = 1/(iω − (k² − k_F²) − D(k, iω)), come in `sct_poli.densita` e `StatoM.nk`.
- **Nucleo.** K(k1, k2) = (1/π) ∫₀^∞ Re[G↑(k1, iω) G↓(k2, iω)*] dω, su `omega_grid` da 1e-12 a 1e5 con 40 nodi per decade (80 nella prova di convergenza), più la coda 1/(π ω_max).
- **Angolo** in forma chiusa con K lineare in u = k2² (`static_gamma.angular`). **p** a pannelli GL con le rotture a k_F↑ e |Q ∓ k_F↓|, con la mappa cubica che assorbe le singolarità 1/√ ai bordi (`p_panels`).
- **Griglia fine in k**: `fine_grid` con finestre geometriche da 1e-7 a 0.08 attorno a k_F↑ e k_F↓ (60 nodi per finestra; 120 nella prova di convergenza).
- **Uscita.** S_Λ(Q) = (1/(2π)²) ∫₀^Λ p dp ∫ dφ K, con Λ = 6 e 8. Contano solo le differenze S(Q) − S(Q_FF), che variano meno dell'1% fra Λ = 6 e 8.

**Convenzione di segno, da ricontrollare.** In `static_gamma`, Re Γ⁻¹(Q, 0) = 1/g + S(Q). Nella prima stampa avevo messo Π = −S e il profilo usciva esattamente l'opposto di quello di `sct_poli`. Con Π_sct = S + cost i due coincidono, ed è la convenzione usata nelle tabelle. Va verificata in modo indipendente: è la condizione perché A1 valga.

## Per riprodurre (dalla radice di X_FFLO_SLIM)

```bash
export PATH=/home/francy/Desktop/FFLO_pristinee/.venv/bin:$PATH      # la shell non ha piu' il venv attivo
export OPENBLAS_NUM_THREADS=6 OMP_NUM_THREADS=6 KR=32 NKT=44 QMAX=60 NQH=20 WT_MAX=2000 NWT=70   # letti all'import
M=out/report_20261103/mini_sct
python3 test/integration_audit/cupola_indipendente.py $M/M0.40poliIR1em9.npz 0.40
python3 test/integration_audit/cupola_indipendente.py $M/M0.40poliIR1em9.npz 0.40 --per-decade 80 --nwin 120
python3 test/integration_audit/cupola_indipendente.py $M/M0.40poliIR1em9.npz 0.40 --fl-sotto 1e-3
python3 test/integration_audit/cupola_indipendente.py $M/M0.20poliIR1em9.npz 0.20 --fl-sotto 1e-1 \
        --qfr 0.98:0.99:1:1.01:1.02:1.03:1.04:1.045:1.05:1.06:1.08:1.1
```

Ogni esecuzione dura circa 6 s. I calcoli pesanti vanno fatti sotto `systemd-run --user --scope -p MemoryMax=6G`.

## Cosa chiediamo di controllare (punti deboli noti)

1. **A1, segno e livello.** Verificare la convenzione Π_sct = S + cost. Oltre alle differenze, conviene confrontare anche il **livello assoluto**: dal livello indipendente si ricava g = −4π(Γ⁻¹ + δ) − ln2/2 al pin, da mettere accanto al `g ciclo` del log (0.17445 per M0.40poliIR1em9).
2. **A1, la G è davvero quella del ciclo?** Il potenziale chimico (ξ = k² − k_F²), D(k_F, 0) = 0 e il trattamento sotto `wt[0]` e oltre `wt[-1]` devono essere quelli di `sct_poli` (`Stato`, `riporta`, `poli`). Se nella bolla il ciclo usa una forma diversa, per esempio la parte a due poli in forma chiusa, l'"indipendente" potrebbe ereditare la stessa approssimazione.
3. **A2, la sostituzione è una prova pulita?** La forma lineare tocca **sia Re D sia Im D**: cambia lo smorzamento ma anche la parte reale in frequenza, cioè Z. Proposte:
   - linearizzare solo Im D, lasciando Re D com'è;
   - viceversa, linearizzare solo Re D;
   - usare un modello Im D = −c ω^a con a variabile.

   Inoltre la D sostituita non è necessariamente una self-energy analitica: la prova serve per la causalità, non come stato fisico.
4. **A2, risoluzione in Q.** "Massimo esattamente a Q_FF" alla 0.20 con ω_c = 0.1 è detto solo sulle Q campionate (passo 0.01 Q_FF). Va raffinato vicino a Q_FF, con passo 1e-4…1e-3.
5. **Modello analitico** (nota del 4 nov, [modello_potenze.py](modello_potenze.py)). Con G = 1/(i(ω + c ω^a) − ξ), vicino a Q_FF si attende Π_sing ~ F(a) dQ^(1/a − 1/2), con F(1) = 0 e F(a < 1) > 0. Quindi con a = 1 il massimo resta a Q_FF, mentre con a < 1 Π sale subito a destra. Ricontrollare l'argomento e il codice: se è giusto, A2 è attesa per qualunque bolla con G vestita da smorzamento sottolineare.
6. **A4: la domanda vera, di teoria.** In SCT la bolla di coppia è G vestita × G vestita, senza correzioni di vertice. Le correzioni di vertice (identità di Ward per la parte a bassa energia) possono compensare lo "spalmamento" della singolarità di tangenza? Se sì, la cupola sarebbe un artefatto dell'approssimazione SCT, non della numerica, e il confronto giusto con l'articolo sarebbe la MSCT.
   - Prova possibile: una variante MSCT nel codice Matsubara (bolla con G solo spostata, Σ come ora) a δ = 1e-9 alla 0.40. Deve ridare il massimo a Q_FF e Im Σ ~ ω^(2/3). Altrimenti il codice ha un problema anche lì.
7. **g_c(δ).** 0.0956 → 0.1745 fra δ = 1e-6 e 1e-9 alla 0.40, contro +0.005 alla 0.20. È coerente con un peso delle fluttuazioni dell'anello che va come 1/√(c δ), con c la curvatura di Γ⁻¹ all'anello, piccola alla 0.40? Serve la scala 1e-7, 1e-8, 1e-10 per vedere se g_c si ferma (non ancora lanciata).

## Dove sono i dati

- **Stati e log:** `out/report_20261103/mini_sct/M0.40poliIR1em6.npz`, `M0.40poliIR1em9.npz`, `M0.20poliIR1em6.npz`, `M0.20poliIR1em9.npz` e i corrispondenti `.log`. La ricetta è `test/ricetta_poliIR.env` (poliIR_nw1120_v1: griglia infrarossa a 1e-10, maglia fitta attorno al pin).
- **Analisi dell'altra chat:** `out/integration_audit/delta0/anello_M0.40_1em9.log`. Riporta che la parte dinamica di Γ⁻¹ al pin è lineare (esponente 0.93–0.99), e che a Q_FF è sottolineare ma superata dalla cupola fino a Ω ≈ 5e-4.
- **Script di quella analisi:** [delta0_anello.py](delta0_anello.py), [delta0_prova.py](delta0_prova.py) e `figura_sigma_kf.py` (in `out/integration_audit/delta0/`).
- **Note:** la storia completa è nella nota di memoria `project_delta_zero_matsubara_20261123`.
