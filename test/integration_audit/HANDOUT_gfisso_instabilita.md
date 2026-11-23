# Consulenza: il ciclo SCT in Matsubara ad accoppiamento fissato non converge vicino a P_c

18 nov 2026. È una richiesta di parere indipendente e non presuppone di conoscere la conversazione che l'ha prodotta.

Sul cluster ci sono run in corso, quindi:

- non modificare `sct_poli.py`, gli `.slurm` o i lanciatori senza chiedere;
- i test locali vanno sotto `systemd-run --user --scope -p MemoryMax=...` con pochi worker.

## 1. Il problema in una riga

Il ciclo autoconsistente a g e P fissati, stato normale, T = 0, diverge vicino alla polarizzazione critica: va sopracritico in poche iterazioni anche partendo da stati che a quel g sono già soluzione. Lo stesso ciclo, riparametrizzato a distanza d dalla criticità fissata, converge, e lo stato che trova soddisfa l'equazione a g fisso.

- **L'utente sospetta** un errore nelle equazioni o nel codice della modalità a g fisso.
- **L'altra ipotesi (A)** è un punto fisso instabile per l'iterazione diretta, con le equazioni corrette.

Serve un giudizio indipendente, e possibilmente un test che decida fra le due.

## 2. Equazioni e modalità nel codice

Il codice è `test/integration_audit/sct_poli.py` (ciclo SCT, Matsubara, T = 0, simmetria radiale, gas di Fermi 2D polarizzato).

**Unità e notazione.**

- ε_k = k², μ_σ = k_Fσ², k_F↑,↓ = √(1 ± P). In Matsubara P resta fissata da k_F (Luttinger imposto).
- G_σ(k, iω)⁻¹ = iω − (k² − k_Fσ²) − D_σ(k, iω), con D = Σ − Σ(k_F, 0).
- Stato salvato: `du`, `dd` di forma (NWT, Nk) su `wt`, `ku`/`kd`, e `d0u`/`d0d` (parte statica).

**Bolla e propagatore di coppia.**

- Π(Q, iΩ) = ∫ G↑ G↓.
- Γ⁻¹(Q, iΩ) = Π(Q, iΩ) − livello, poi Σ = ∫ Γ G.
- L'accoppiamento entra solo nel livello, una costante: s(g) = −(g + ln2/2)/(4π) più i termini di riferimento fr e s0 calcolati nello stesso passo (righe 677–681).
- `sct_radiale.g_di(x) = −4π x − ln2/2` (`sct_radiale.py:400`).

**Le tre modalità, tutte in `passo()` (`sct_poli.py:643` e seguenti).**

- **Linea critica (pin):** `ginv = ginv − ref − m.DELTA` (riga 708), con ref = max_Q Π(Q, 0) (righe 663–664) e δ = DELTA = 1e-6. Il coupling è un'uscita: `g_stato = g_di(ref + DELTA − fr + s0)` (riga 682).
- **d fisso (storie `M<P>poliD<d>`):** è la stessa riga, ma con DELTA = d ≫ 1e-6. A ogni passo il livello è max Π_n + d; a convergenza è una costante s*, quindi Γ⁻¹ = Π* − s(g*) con g* = g_di(max Π* + d − fr + s0). È l'equazione a g fisso per g = g*.
- **g fisso (`G_FISSO`):**
  - `d_lib = s(g) − fr... − p0[imax]` (riga 694), cioè d = s(g) − max Π;
  - controllore (righe 695–702): passo massimo in ln d pari a ln(`G_DPASSO`), default 3, e `clip` fra `G_DMIN` = 1e-7 e `G_DMAX` = 0.3;
  - `ginv = ginv − p0[imax] − distanza` (riga 705).
  - Con `G_DPASSO` = 1e9 si ha Γ⁻¹ = Π − s(g) esatto, a meno del pavimento: se d_lib < 1e-7 il passo si fa a d = 1e-7. Il pavimento quindi segnala "la vera equazione vorrebbe d < 0", cioè sopracritico.
  - g_stato (riga 704) usa la stessa formula del pin; le due vie sono una l'inversa dell'altra, con gli stessi fr e s0.

**Dettagli numerici che potrebbero contare.**

- `ginv[:, 0] += 1e-14j` (riga 675).
- Sotto la prima riga in Ω (OMG[1] = 1e-7) Γ⁻¹ è interpolato in ln Ω verso la riga statica, e sotto 1e-9 è congelato a quel valore (`_gi_vec`, riga 527 e seguenti). Al massimo il valore congelato vale −distanza.
- Miscelazione nel `main` (righe 817–831): `ALPHA` = 0.5, Anderson `AA_M` = 5 (default dello slurm). Dopo Anderson, Im D viene tagliata a ≤ 0.

## 3. Dati, sezione per sezione

Log e npz sono in `out/report_20261103/mini_sct/` su ophfe1. In locale ci sono copie parziali dei poliD; le storie di Leonardo sono in `out/leonardo_poliZ/`.

### 3a. g(d) da run a d fisso convergenti

Seme lorentziano o stato vicino. Z è preso a ω = 1e-6, dal log, calcolato sull'uscita.

| P | d | g a convergenza | Z_up | Z_dn |
|---|---|---|---|---|
| 0.42 | 1e-2 | −1.10694 | 0.612 | 0.523 |
| 0.42 | 1e-3 | −0.56503 | 0.251 | 0.174 |
| 0.42 | 1e-4 | −0.19684 | 0.067 | 0.038 |
| 0.42 | 1e-5 | +0.05156 | 0.016 | 0.0086 |
| 0.42 | 7e-6 | +0.07863 | 0.013 | 0.0069 |
| 0.42 | 3e-6 | ≈ +0.135 (quasi ferma) | 0.008 | 0.0041 |
| 0.45 | 1e-3 | −0.46234 | 0.244 | 0.160 |
| 0.45 | 1e-4 | −0.07758 | 0.065 | 0.034 |
| 0.45 | 2.2e-5 | +0.10396 | 0.025 | 0.012 |
| 0.45 | 1e-5 | +0.17666 | 0.015 | 0.0073 |
| 0.50 | 1e-3 | −0.30301 | 0.236 | 0.138 |
| 0.50 | 1e-4 | +0.10265 | 0.064 | 0.028 |
| 0.60 | 1e-3 | −0.00714 | 0.233 | 0.103 |
| 0.60 | 1e-4 | +0.45108 | 0.066 | 0.020 |
| 0.70 | 2.03e-3 | +0.08754 | 0.323 | 0.125 |

- **g(d) è monotona,** con g che cresce al calare di d, ed è continua.
- **Controllo a 0.70:** il punto a d fisso (2.03e-3, seme lorentziano) coincide con la run a g fisso = 0.0877 fatta su un altro cluster con un controllore, partita da uno stato critico: Z 0.3228/0.1248, d 2.028e-3. Il punto fisso è unico.

### 3b. Controprove: seme = stato a d fisso convergente, G_FISSO = il suo g

| P, seme | G_FISSO | d al passo 1 | D al passo 1 | d al passo 2 | D al passo 2 |
|---|---|---|---|---|---|
| 0.45, d 1e-4 (`G_DPASSO` 3) | −0.07758 | 9.822e-5 (−1.8%) | 0.1277 → 0.1283 | 1.118e-4 (+14%) | 0.1280 → 0.1238 |
| 0.60, d 1e-4 (`G_DPASSO` 3) | +0.45108 | 1.08e-4 | – | 4.31e-5 | 0.2233 → 0.2663 |
| 0.42, d 1e-5 (`G_DPASSO` 3) | +0.05156 | 6.36e-7 | – | 1.91e-6 (limitato a ×3) | 0.2899 → 0.3245 |

A d = 1e-5, un errore di 1e-4 in g (g è stampato a 5 cifre, e nelle ultime iterazioni a d fisso si muove ancora di circa 6e-5 a passo) vale 1e-4/(4π) ≈ 8e-6 in d. Quindi a 0.42 il primo passo non ha risoluzione.

### 3c. g fisso puro (`G_DPASSO` 1e9), G_FISSO = 0.0877

| P, seme | g del seme | d per passo | D |
|---|---|---|---|
| 0.70, d 2.03e-3 | 0.08754 | 2.02e-3, 2.05e-3 | stabile (0.0510 → 0.0507) |
| 0.45, d 2.2e-5 | 0.104 | 1.32e-3 (previsto 2.2e-5 + 0.0163/(4π) = 1.32e-3), poi 1e-7 (pavimento) | 0.2370 → 0.0485, poi 0.1428 → 0.2407 |
| 0.50, d 1e-4 | 0.1027 | 1.29e-3 (previsto 1.29e-3), poi 1e-7 | 0.1543 → 0.0519, poi 0.1031 → 0.2093 |
| 0.42, d 3e-6 | ≈ 0.135 | 3.61e-3 | 0.348 → 0.024 |
| 0.60, d 6e-4 | ≈ 0.11, in transitorio | 2.32e-3 | – |

Dopo il passo 2, Z_dn di 0.45 e 0.50 è caduto a 0.001 e 0.0005.

### 3d. Altre osservazioni coerenti

- **Run a g fisso fatte prima,** con un controllore bang-bang ×3 e lo stesso codice (storie di Leonardo): convergenti solo a P 0.70, 0.80, 0.90 (d* 2.0, 4.4, 7.5 ·10⁻³). Da 0.41 a 0.60, dopo 45 iterazioni, erano incollate al pavimento.
- **Pipeline indipendente in frequenze reali,** con shift fisso: da P 0.42 a 0.60 sono andate tutte sopracritiche.

### 3e. Confronto con la MSCT

Nella MSCT (`XFFLO_DECISIVE_AB/FFLO_exec/proxy.py`) Γ è la bolla nuda ai μ, e Σ entra solo come spostamento. A g fisso critico a 0.40, d(P) segue il gas libero: 4.0e-3 a 0.42 e 9.9e-3 a 0.45. In SCT invece d* ≈ 6e-6 a 0.42 e ≈ 2.6e-5 a 0.45. Il rapporto MSCT/SCT è circa 670 a 0.42 e 380 a 0.45.

## 4. Ipotesi A: punto fisso esistente ma instabile per l'iterazione diretta

Sia Σ(d) lo stato convergente a d fisso. La condizione a g fisso è d = h(d), con h(d) = s(g) − max Π[Σ(d)]. Dalla tabella 3a:

- max Π(d) = (c − g(d))/(4π) − d, quindi h'(d) = 1 + g'(d)/(4π) ≈ g'(d)/(4π) ≈ −(|dg/d ln d|/4π)/d;
- a 0.45, d = 1e-4: dg/d ln d ≈ −0.12, quindi h' ≈ −95;
- a 0.45 vicino a d* (2e-5): dg/d ln d ≈ −0.09, quindi h' ≈ −300;
- a 0.42 vicino a d* (6e-6): dg/d ln d ≈ −0.07, quindi h' ≈ −900;
- a 0.70: h' è di ordine −5.

L'iterazione diretta d_{n+1} = h(d_n) diverge se |h'| > 1. La modalità a d fisso itera la funzione inversa, che ha pendenza 1/h', e contrae.

**Due conferme quantitative:**

- Il primo passo a g fisso coincide con la previsione a 3 cifre (1.32e-3, 1.29e-3, 2.017e-3).
- Il fattore 1 − h' coincide in ordine di grandezza col rapporto MSCT/SCT del §3e (900 contro 670, 280–300 contro 380). Sarebbe la stessa retroazione: vicino a d piccolo le coppie vestono i fermioni, Z ∝ d^0.6, max Π scende, e d viene spinta indietro.

**Stima più fine con Anderson.** Nella controprova a 0.45 lo scarto passa da −1.8% a +14%, cioè un fattore di circa −7 per passo con α = 0.5. Per un singolo modo, con miscelazione lineare il fattore è λ_eff = 1 + α(λ − 1). Questo darebbe λ ≈ −15 per passo di Picard. Il valore è più piccolo di h' perché in un passo Σ non si rilassa del tutto.

## 5. Domande

1. **Coerenza del codice fra le modalità.** In modalità `G_FISSO`:
   - c'è qualche punto in cui DELTA, `ref` o il pin entrano ancora;
   - fr e s0 sono calcolati sullo stesso Π usato per `p0[imax]`;
   - il congelamento di Γ⁻¹ sotto Ω = 1e-9 al valore statico, oppure il taglio di Im D ≤ 0 dopo Anderson, possono creare una dipendenza spuria da `distanza`;
   - la ripresa di `d_gfisso` dalla storia.
2. **L'ipotesi A è coerente coi dati del §3,** oppure c'è un'altra lettura? Per esempio:
   - due rami di soluzioni o isteresi;
   - un artefatto di Anderson, con la memoria che contiene stati del pavimento;
   - una discontinuità di g(d) dovuta al pin che cambia Q, visto che il massimo passa da Q_FF a 1.02–1.03 Q_FF.
3. **Un test decisivo fra A e "errore nelle equazioni".** La proposta è:
   - seme M0.45poliD1em4 (d fisso convergente);
   - G_FISSO = −0.07758, `G_DPASSO` = 1e9;
   - **miscelazione lineare piccola, senza Anderson:** `AA_M=0`, `ALPHA=0.05`, `NIT=30`.

   Se A è vera, con λ ≈ −15 il fattore per passo è |1 + 0.05·(−16)| ≈ 0.2, quindi la d deve restare a 1e-4 e Σ ferma. Con `ALPHA=0.3` deve invece divergere (fattore circa −3.8). Se diverge anche con α piccolo, A da sola non basta. Il test è sensato? Ce n'è uno migliore?
4. **Uno schema a g fisso che converga in modo robusto** anche a P vicino a P_c, utile per gli sweep a coupling fissato: per esempio Newton o secante su d annidati, oppure α adattivo nel modo instabile.

## 6. File

**Codice:**

- `test/integration_audit/sct_poli.py`: `passo()` dalla riga 643 (pin e G_FISSO alle righe 660–708); `main` dalla riga 767 (miscelazione e Anderson alle righe 793 e 817–831); `_gi_vec` alla riga 527.
- `test/integration_audit/sct_radiale.py`: `g_di` (riga 400), `riporta`, `griglia_k`.
- `test/integration_audit/mini_sct.py`: `DELTA` (riga 28), `OMG` (riga 33), `maglia_q`.
- `test/integration_audit/anderson.py`.

**Lancio:**

- `test/sct_poli.slurm` (variabili d'ambiente di default: `ALPHA`, `AA_M`, `STOP_TOL`, `STOP_G`).
- `test/launch_dfisso.sh` (d fisso; `SEMI` per ripartire da stati) e `test/launch_controprova.sh` (g fisso da stati a d fisso; `TERNE`, `NIT`, `G_DPASSO`).
- Griglia di tutte le storie: `KR=32 NKT=44 QMAX=60 NQH=20 WT_MAX=2000 NWT=70 POLI_PASSO_O=1 POLI_NQR_ALTE=24`.

**Quadri:** `test/quadro_dfisso.sh` (d fisso) e `test/quadro_gpuro.sh` (g fisso).

**Formato della riga di log:** `[M<P><SUF> it<n>] cupola ... a <Q/QFF> Q_FF, D <in> -> <out>, g ciclo <g> | ... | Z(w 1e-6,1e-4,1e-2) up a/b/c m* .. dn a/b/c m* .. | distanza <d> g stato <g>`. D è una misura dello smorzamento a k_F (`sct_radiale.d_of`).
