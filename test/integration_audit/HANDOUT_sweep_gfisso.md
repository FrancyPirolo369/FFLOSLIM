# Sweep in P a coupling fisso: Matsubara e frequenze reali (18–20 nov 2026)

Gas di Fermi 2D polarizzato, t-matrix pienamente autoconsistente (SCT). Domanda: a coupling fisso g = g_c(P = 0.40), come sono
fatti gli stati normali per P da 0.40 a 0.90, e le due pipeline (Matsubara `sct_poli` e frequenze reali) dicono la stessa cosa?

## 1. Metodo

**Distanza fissa invece di coupling fisso.** Il propagatore di coppia si scrive Γ⁻¹(Q, 0) = Π(Q, 0) − max_Q Π − d: d > 0 è
la distanza dalla criticità e il coupling è un risultato, g = g_di(max Π* + d − fr + s0). Il ciclo a g fisso (Picard) è
instabile vicino a P_c; quello a d fisso converge.

**Radice in d (Matsubara).** Per ogni P una catena automatica (`radice.slurm` → `radice_d.py`) lancia run a d fisso, legge g(d)
e cerca la radice di g(d) = G in ln d (quadratica o secante dentro una forchetta), tolleranza 5e-4 in g. Il punto trovato
viene **verificato**: una iterazione a NW 4480 senza miscela (ALPHA 1, AA_M 0) dallo stato salvato.
- `VERIFICATO`: residuo < 1% nella finestra |k − k_F| ≤ 1, ω ≤ 10 (Σ, Σ statica, Z) **e** su tutta la griglia, e
  |g(4480) − G(4480)| < 1e-3.
- `VERIFICATO_FS`: finestra e coupling come sopra; sulla griglia intera il residuo supera l'1% solo ai bordi (ω ~ 1e3–2e3 o
  k − k_F = +32).

**Ricetta Matsubara** `poliD_nw1120_v1` (`test/ricetta_poliD.env`): NW 1120, WMAX 2e5, KR 32, NKT 44, QMAX 60, NWT 70,
WT_MAX 2000. Bersaglio G = g del critico M0.40poliKLn1120 alla stessa ricetta = **0.095221**.

**Perché NW 1120.** Il livello assoluto del coupling non è convergente nella quadratura della bolla: sullo stesso stato g vale
−0.0776 / −0.0812 / −0.0814 a NW 280 / 1120 / 4480, e g_c(0.40) passa da 0.0877 (NW 280) a 0.0952. L'errore è costante in Q,
quindi la distanza d (sottrazione del massimo) è robusta; il g assoluto richiede NW ≥ 1120. Tutti i risultati Matsubara
precedenti a NW 280 hanno g spostato di circa 0.0075.

**Frequenze reali** (`freq_reali/test/launch_d_fisso.sh`, run `P0p*_dfixg`): pin sul massimo con `--delta d*` preso da
Matsubara, ricetta_linea della P (Λ 13) + `--sigma-spins-parallel`. Seme: lo stato critico alla stessa P (v30L), la 0.40 critica
(L6tM) per 0.45. Il coupling si legge come g = −4π(shift + d) − ln2/2.

## 2. Risultati Matsubara: famiglia a g = 0.0952 (14 punti, tutti verificati)

| P | d* | Z_up | Z_dn | N_up(0) | N_dn(0) | Q*/Q_FF | verifica |
|---|---|---|---|---|---|---|---|
| 0.40 critico | 1e-6 (δ) | 0.0045 | 0.0026 | 0.210 | 0.125 | 1.036 | riferimento |
| 0.42 | 5.98e-6 | 0.012 | 0.0062 | 0.224 | 0.130 | 1.034 | V |
| 0.45 | 2.49e-5 | 0.027 | 0.013 | 0.250 | 0.141 | 1.025 | V |
| 0.475 | 5.58e-5 | 0.045 | 0.021 | 0.271 | 0.150 | 1.020 | V |
| 0.50 | 1.07e-4 | 0.067 | 0.029 | 0.293 | 0.159 | 1.015 | V |
| 0.525 | 1.85e-4 | 0.094 | 0.040 | 0.313 | 0.171 | 1.010 | V |
| 0.55 | 2.96e-4 | 0.124 | 0.051 | 0.333 | 0.183 | 1.006 | V |
| 0.60 | 6.42e-4 | 0.189 | 0.076 | 0.368 | 0.202 | 1.002 | FS |
| 0.65 | 1.19e-3 | 0.256 | 0.100 | 0.396 | 0.218 | 1.000 | FS |
| 0.70 | 1.98e-3 | 0.320 | 0.122 | 0.420 | 0.230 | 1.000 | FS |
| 0.75 | 3.00e-3 | 0.382 | 0.143 | 0.439 | 0.242 | 1.000 | FS |
| 0.80 | 4.27e-3 | 0.442 | 0.161 | 0.455 | 0.251 | 1.000 | FS |
| 0.85 | 5.80e-3 | 0.504 | 0.178 | 0.468 | 0.259 | 1.000 | FS |
| 0.90 | 7.67e-3 | 0.575 | 0.193 | 0.480 | 0.265 | 1.000 | FS |

Z a ω = 1e-6 su k_F; N(0) = (1/2)/(1 + λ₀) esatto (libera = 0.5). |g − G| a NW 4480 ≤ 8e-4 per tutti i punti.

- Tutte le grandezze variano in modo liscio con P, senza denti fra punti vicini.
- **SCT molto più attaccata alla criticità della MSCT**: alla stessa g fissa (il g_c(0.40) di ciascuna teoria) la MSCT dà
  d = 4.0e-3 a 0.42 e 7.6e-2 a 0.90, cioè da 600 a 10 volte più lontano.
- Q* si stacca da Q_FF solo vicino al critico (1.036) e torna esattamente a Q_FF da P 0.65.

![sintesi](../../out/dfisso/funzioni/sintesi_gfisso_A.png)

## 3. Esponenti critici (stima, fra 0.42 e 0.60)

| | MSCT (articolo) | SCT, misurato |
|---|---|---|
| d* contro p − p_c | ∝ (p − p_c)¹ | non è una potenza pulita: pendenza locale da 1.6 (0.42–0.45) a ~2.7 |
| Z contro p − p_c | (p − p_c)^{1/2} | (p − p_c)^{1.1–1.2} |
| Z contro d* | d*^{1/2} | d*^{0.54} (dn), d*^{0.60} (up) |
| scala ω* di fine del liquido di Fermi | ∝ d*^{3/2} | ∝ d*^{0.96} |
| Im Σ(k_F, iω) al critico | ω^{2/3} | ω^{0.55} (dn), ω^{0.47} (up), fra 1e-4 e 1e-2 |

Se vale Ornstein-Zernike (ξ ∝ d*^{−1/2}): z_f ≈ 2, z_f − d_α ≈ 1 come in MSCT, ν efficace ≈ 1 (fra 0.8 e 1.4) invece di 1/2.
Lettura: la relazione Z ∝ d*^{1/2} è la stessa della MSCT; cambia la crescita della massa con p − p_c. Ipotesi non verificata:
in SCT la risposta della massa al campo scala come Z, dr/dh ∝ Z ∝ r^{1/2}, quindi r ∝ (h − h_c)².

Limiti: p_c è fra 0.39 e 0.40 (il critico sta a δ = 1e-6, non a 0) e il punto più vicino è 0.42; Ornstein-Zernike è assunto,
non misurato (il minimo di Γ⁻¹ passa da Q* = 1.036 Q_FF a una cuspide a Q_FF); z_b non è misurabile dagli stati salvati
(solo Π(Q, 0)).

## 4. Frequenze reali contro Matsubara alla stessa d (stato al 20 nov, secondo pull)

| P | iterazione | g ora → stima d'arrivo | N_dn(0) rf / M | N_up(0) rf / M |
|---|---|---|---|---|
| 0.45 | 21, in corsa | 0.101 (ha passato G salendo) → ≈ 0.12 | 0.139 / 0.141 | 0.256 / 0.249 |
| **0.50** | **convergente** | **0.103 → ≈ 0.100** | **0.162 / 0.159** | **0.303 / 0.293** |
| 0.60 | 15, in corsa | 0.146 → ≈ 0.105 | 0.197 / 0.202 | 0.376 / 0.368 |
| 0.70 | 18, in corsa | 0.044 (ha passato G scendendo) → ≈ 0.00 | 0.247 / 0.230 | 0.426 / 0.420 |
| 0.75 | 17, in corsa | 0.099 → ≈ 0.07 | 0.237 / 0.242 | 0.440 / 0.439 |
| 0.90 | 13, in corsa (non avanzata) | 0.152 → ≈ 0.03 | 0.249 / 0.265 | 0.478 / 0.480 |

Stima d'arrivo = estrapolazione geometrica degli ultimi tre passi in g (rapporto fra passi successivi 0.75–0.85, 0.56 alla 0.50).

N(0) in frequenze reali è calcolato due volte, dalla DOS allargata (Γ = 0.002) e dalla pendenza di Re Σ(k, 0) a k_F con la
stessa finestra di Matsubara: i due valori coincidono.

- **Fino a P 0.60 le due pipeline danno lo stesso stato.** Alla 0.50 (convergente) g torna entro 0.005, le medie di Poisson
  della DOS coincidono entro l'1–2% su tutto l'intervallo di ω, Re Σ(k, 0) si sovrappone da 0 a 2 k_F (λ₀ 2.12 / 2.14
  minoritario, 0.66 / 0.71 maggioritario). È il primo confronto fuori criticità con la ricetta buona in entrambe le pipeline.
- **g e funzioni si sono separati.** Fra un pull e l'altro g si è mosso di 0.003–0.012 per iterazione, mentre N(0) è rimasto
  fermo entro 0.002 in tutte le run. Visto che d è fissato, a derivare è il livello assoluto di Π (max_Q Π), non la fisica
  a bassa energia.
- **La stima d'arrivo di g dipende da P in modo sistematico:** sopra G a P basse (0.45 +0.02, 0.50 +0.005, 0.60 +0.01),
  sotto G a P alte (0.70 −0.09, 0.75 −0.03, 0.90 −0.07). Se resta così a convergenza è uno scarto nel livello assoluto del
  coupling (parte UV), non fisica diversa.
- **0.70, minoritario:** N_dn(0) 0.247 contro 0.230 (+7%) non si è mosso nelle ultime iterazioni. È l'unico scarto nelle
  funzioni che per ora non accenna a chiudersi.
- Lo scarto del maggioritario visto il 19 nov (+0.02 a P alte) era transitorio ed è sparito.

![sweep in frequenze reali](../../out/dfisso/funzioni/sweep_dos_rf_solo.png)

Forma della DOS in frequenze reali: nel maggioritario uno pseudogap stretto a E_F (larghezza ~0.05) che si riempie salendo in
P; nel minoritario la parte occupata della banda compressa in pochi centesimi di E_F (bordo a ν ≈ −0.1 a 0.45, contro −0.55
della banda libera), con una buca a E_F fra 0.45 e 0.60.

## 5. Problemi aperti

1. Frequenze reali a P ≥ 0.70: aspettare la convergenza; confrontare g, N(ω), Re Σ(k, 0).
2. Matsubara, punti `VERIFICATO_FS` (P ≥ 0.60): residuo sulla griglia intera fino all'8% ai bordi (ω ~ 1e3, k − k_F = +32).
3. Altri parametri di quadratura (NWD, NSE, griglie in k e ω) non sono stati provati in convergenza: solo NW.
4. Occupazione del minoritario in Matsubara: n/n_lib sale a 1.12 a P 0.90.
5. Frequenze reali a 0.45: d* = 2.5e-5 sta dentro il rumore del disco statico (1–5e-5). A 0.55 manca il seme.
6. Esponenti: servono punti a 0.41 e 0.43 e una misura diretta di ξ e di Γ(Q_FF, Ω).
7. Secondo coupling: non lanciato.

## Figure e script

Figure in `out/dfisso/funzioni/`:
- `sintesi_gfisso_A.png`: d*, Z e N(0) contro P, con la MSCT.
- `sintesi_gfisso_B.png`: Γ⁻¹, smorzamento, n(k) per alcune P.
- `qstar_gfisso.png`: Q* contro P.
- `gfisso_0p0952.png`: tutte le funzioni dei 14 stati.
- `pg_gfisso_0p0952.png`: DOS Matsubara (medie di Poisson, N(0)).
- `confronto_dos_dfixg_basse.png`, `confronto_dos_dfixg_alte.png`: frequenze reali contro Matsubara per P.
- `sigma_statica_rf.png`: Re Σ(k, 0) delle due pipeline.
- `sweep_dos_rf_solo.png`, `sweep_dos_rf.png`: tutte le P sullo stesso grafico.

Script in `test/integration_audit/`: `radice_d.py`, `verifica_radice.py` (catena e verifica);
`sintesi_gfisso.py`, `qstar_gfisso.py`, `funzioni_poliD.py --famiglia`, `dos_famiglia.py` (figure Matsubara);
`confronto_dos_rf.py`, `sigma_statica_rf.py`, `sweep_dos_rf.py` (confronto con le frequenze reali).
Registri della radice: `out/report_20261103/mini_sct/radice_P<P>.{log,txt,esito}`.
