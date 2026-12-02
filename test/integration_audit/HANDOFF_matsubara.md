# Handoff: ciclo SCT in Matsubara (`sct_radiale.py`), 10 nov 2026 sera

## In tre righe
Ciclo SCT (GG T-matrix) autoconsistente a T = 0 in frequenze di Matsubara, 2D, simmetria radiale, indipendente dalla pipeline in frequenze reali.
Serve come banco di prova per la linea critica FFLO/pBCS g_c(P). Gira sul cluster (ophfe1) con la ricetta **w3**.
**Problema aperto principale:** con integrali convergenti gli stati violano Luttinger sul minoritario (n_dn/n_lib ~0.86 a .70, peggio salendo in P), quindi i g_c Matsubara oggi **non sono certificati**.

## Prima di toccare qualcosa
- **Niente e' committato.** `sct_radiale.py`, `mini_sct.py`, `anderson.py`, `quadro.py`, `modello_cupola.py`, tutte le `schede/`, `test/sct_mats.slurm`, `launch_mats.sh`, `quadro.sh` sono untracked (`git status`). Si committa solo se lo chiede l'utente.
- Il cluster lo lancia l'utente: si preparano i comandi, non si eseguono.
- Test locali brevi (<= 5 min) e sempre sotto `systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0`, con `WORKERS=11` e `OMP_NUM_THREADS=1`.
- mu fisso, niente densita' imposta a un bersaglio. kF = sqrt(mu_s) imposto (Luttinger, come in pipeline).
- La pipeline in frequenze reali non si modifica.
- Codex lavora nello stesso repo: controllare `git diff`/`ps` prima di lanciare.
- Lingua di lavoro con l'utente: italiano.

## Equazioni (unita': eps_k = k^2, E_F medio = 1, mu_s = 1 +- P)
```
G_s(k, iw)^-1 = iw - (k^2 - mu_s) - D_s(k, iw),     D_s(k, iw) = Sigma_s(k, iw) - Sigma_s(kF_s, 0),   D(k, -iw) = conj D(k, iw)
Pi(Q, iO)     = int dw/2pi int d2k/(2pi)^2 G_up(k, iw) G_dn(Q-k, iO-iw)
              = Pi_loc (D_s(kF, iw), integrale radiale analitico, mini_sct.pi_riga)  +  dPi (G con D(k) - G con D(kF), numerica, stessi nodi)
Gamma^-1(Q, iO) = Pi(Q, iO) - Pi(Q_pin, 0) - delta            pin = massimo di Re Pi(Q, 0) per Q in [WIN_MIN, 2] Q_FF; delta = 1e-6
Sigma_s(k, iw)  = int dO/2pi int Q dQ/2pi Gamma(Q, iO) A_p(Q, k, O - w),   A_p = (1/pi) int_0^pi dth G_p(|Q - k|, i(O - w))
W = -Im D (deve essere >= 0),   R = Re D
```
- In Q: Gamma^-1 lineare a tratti su una maglia fitta (`mini_sct.maglia_q`), integrale di 1/Gamma^-1 sulla cella in forma chiusa (`cell` in `_sk`).
- A_p: forma chiusa con D locale + differenza numerica dovuta a k (`angolo`).
- Fra le righe in Omega, sopra G_OC = 1, si interpola Gamma^-1 + ln(a0 - iO)/8pi (log del vuoto tolto e rimesso esatto).
- Pi_loc **non** sottrae la bolla libera: la costante UV la toglie il pin. La bolla libera entra solo in g.
- g = -4 pi shift - ln2/2, con shift = Pi(Q_pin) + delta - Pi_libera(Q_FF) + s0; s0 = `chi_libero(P)` per P <= .8, altrimenti fr - ln(2 WMAX)/8pi.

Mappa grafica del ciclo: https://claude.ai/artifact/GquJUWeY4yqyTbCMzjcojh

## File
| file | cosa fa |
|---|---|
| `test/integration_audit/sct_radiale.py` | il ciclo: `passo` (Pi, dPi, Gamma, Sigma), `_dpi`, `_sk`, `angolo`, `main` (iterazioni, miscela, arresto), `modo_g` (g su griglie fini) |
| `test/integration_audit/mini_sct.py` | griglie (OMG, WT, `righe_q`, `maglia_q`), bolla locale `pi_riga`, `d_of` (misura D), costanti (DELTA, WMAX, NW, NTH) |
| `test/integration_audit/anderson.py` | miscela di Anderson (`Anderson(m, alfa).passo(x, fx)`), residui pesati 1/(\|fx\|+eps), riavvio |
| `test/sct_mats.slurm` | un job per P: riprende da `M<P><SUF>.npz`, 2.5 h di ciclo, poi g fine, si risottomette fino a convergenza |
| `test/launch_mats.sh` | lancia le P (env passate con `--export=ALL`) |
| `test/quadro.sh`, `test/integration_audit/quadro.py` | tabella di tutte le storie M<P><SUF> sul cluster |
| `test/integration_audit/schede/` | diagnostica (elenco in fondo) |
| `out/report_20261103/mini_sct/` | stati `M<P><SUF>.npz` e log `M<P><SUF>.log`, `linea_M<SUF>.txt` (g fine) |

## Un'iterazione (`passo`) e dove va il tempo
1. Righe q (`righe_q`, ~105 a P alta) x colonne OMG (33): Pi_loc con `pi_riga` (~30 s).
2. dPi sulle stesse (Q, O) con `_dpi`: nodi in w (`_nodi_w`, pannelli esterni geometrici + pannello 0..O), angoli (NTHK + grappolo attorno al cerchio maggioritario), nodi radiali (base + grappoli attorno ai poli, `_cluster`). **E' il costo dominante:** ~400 s a .70, ~1400 s a .97 su 56 core.
3. Interpolazione in Q sulla maglia, pin, Gamma^-1.
4. Sigma per ogni k delle due specie (`_sk`, ~100 s): pannelli in O con NSE e NSM nodi, Simpson.
5. D = Sigma - Sigma(kF, 0); W < 0 tagliata a 0 (`taglio` = frazione di nodi); miscela lineare (ALPHA) o Anderson (AA_M), poi di nuovo W >= 0.
6. Arresto: |D_out - D_in| < STOP_TOL D **a kF** e |dg| < STOP_G. Attenzione: non guarda gli altri k ne' le densita'.

Ricetta w3 in pratica: ~9 min/it a P medie, ~25 min/it a .97.

## Parametri (env) e valori della ricetta w3 sul cluster
| env | significato | w3 |
|---|---|---|
| WMAX | finestra in w della bolla locale | 2e5 (con 2000 nasceva un termine spurio +i c w in Sigma) |
| NW, NTH | nodi in w e angoli di `pi_riga` | 280, 300 |
| NOMG, OMG_MAX | colonne in Omega di Gamma | 32, 600 |
| NWT, WT_MAX, NKT, KR | griglia dello stato: w e k (NKT per lato di kF, fino a kF + KR) | 56, 200, 32, 8 |
| NQL, NQH, QMAX | righe in Q | 12, 14, 30 |
| WIN_MIN | finestra del pin | 0 (ad alta P il massimo e' a Q ~ 0) |
| NWD, DPI_W, DPI_WMIN | nodi in w di dPi e loro intervallo | 186, 500, 1e-9 |
| NKC, NKC_DN, DPI_KCMIN | nodi radiali di dPi attorno ai poli (maggioritario, minoritario), primo passo | 90, 30, 1e-8 (non alzarlo) |
| NTHK | angoli di dPi | 40 |
| SIG_EMAX, NSE, NSM, SIG_QUAD | nodi in O di Sigma | 1e7, 130, 70, simpson |
| NUQMAX, NU | griglia in nu di A | 1e7, 115 |
| ALPHA, AA_M | miscela | 0.5, 5 |
| STOP_TOL, STOP_G | arresto | 5e-4, 2e-4 |
| DELTA | distanza dalla criticita' | 1e-6 |
Fine (solo per `g`): NTH 1200, NW 1000, NWD 300, NTHK 160.

## Stato su file
`M<P><SUF>.npz`: `wt` (NWT), `ku`, `kd` (2 NKT + 1, kF al centro, indice NKT), `du`, `dd` (NWT x Nk, complessi, D = R - iW), `d0u`, `d0d` (D a w = 0), `xs`, `p0` (Re Pi(Q,0) sulla maglia), `cupola`, `xtop` (Q_pin/Q_FF), `k` (iterazione). `riporta()` lo porta su griglie diverse. `schede/cubo_a_sk.py` porta i cubi della pipeline in questo formato.

## Lancio e controllo
Dal cluster, in `test/`:
```bash
# nuova storia: prima copiare il seme come M<P><SUF>.npz, altrimenti parte da M<P>.npz (vecchio, WMAX 2000)
cp ../out/report_20261103/mini_sct/M0.70w.npz ../out/report_20261103/mini_sct/M0.70w3.npz
SUF=w3 NWT=56 NKT=32 NW=280 NWD=186 DPI_W=500 DPI_WMIN=1e-9 NKC=90 NKC_DN=30 NTHK=40 AA_M=5 PLIST="0.70" DRY=0 bash launch_mats.sh
bash quadro.sh                                   # stato di tutte le storie
```
In locale: rsync degli stati (`--min-size=1`, altrimenti copie vuote del cluster sovrascrivono quelle buone), poi `SUF=w3 python3 test/integration_audit/schede/traiettorie.py`.
```bash
B=francesco.pirolo2@ophfe1:/home/PERSONALE/francesco.pirolo2/cluster_bundle_20260922
rsync -av --min-size=1 --include='M0.*w.npz' --include='M0.*w3.npz' --include='M0.*w3.log' --exclude='*' $B/out/report_20261103/mini_sct/ out/report_20261103/mini_sct/
```

## Risultati al 10 nov sera
g "ciclo" = sulle griglie del ciclo, serve per la deriva; "fine" = `modo_g` su griglie fini, quello da usare. Densita': `schede/densita_linea.py` (stimatore corretto sui cubi della pipeline; stati w3 locali delle 14:20, a meta' corsa). Figura: `out/report_20261103/mini_sct/confronto/14_linea_densita.png`.

| P | storia | stato | g fine (ciclo) | pipeline | n_up/lib | n_dn/lib | W<0 up |
|---|---|---|---|---|---|---|---|
| .10 | w | ferma | -2.419 | -2.448 | ? | ? | .03 |
| .20 | w | ferma | -1.361 | -1.412 | .99 | .99 | .02 |
| .30 | w | ferma | -0.478 | -0.585 (pin Q_FF) | ? | ? | .01 |
| .40 | w | ferma | +0.212 | +0.113 | ? | ? | .01 |
| .50 | w | ferma | +0.499 | +0.442 | ? | ? | .01 |
| .55 | w | non conv. | +0.619 | - | ? | ? | .00 |
| .60 | w | ferma | +0.749 | +0.685 | ? | ? | .00 |
| .65 | w3 | gira | +0.874 | +0.840 | .97 | .89 | .02 |
| .70 | w3 | ferma | +1.025 | +1.002 | .96 | .86 | .03 |
| .75 | w3 | gira | (1.192) | +1.148 | .96 | .83 | .05 |
| .80 | w3 | gira | +1.363 | +1.370 | .96 | .79 | .06 |
| .85 | w3 | gira | +1.562 | +1.528 | .95 | .68 | .06 |
| .90 | w3 | ferma | +1.803 | +1.694 | .95 | non misurabile | .06 |
| .95 | w3 | gira | +2.095 | +1.936 | .96 | non misurabile | .06 |
| .97 | w3 | gira | +2.203 | +1.990 | - | non misurabile | .27 |
Pipeline in frequenze reali: n_s/n_lib entro 1-3% a ogni P. Mancano in entrambe .05 .15 .25 .35 .45.

## Cosa e' stabilito (con lo script che lo mostra)
- **Quadratura di dPi** (`schede/nodi_mezzo.py`, env QS, OS): NWD 70 dava una gobba di Gamma^-1 in Omega sul disco (W_up < 0, Gamma^-1 che passava per zero); NKC converge come 1/NKC^2; NKC_DN 30 e NTHK 40 costano < 1e-6; Simpson radiale (DPI_KQUAD) non affidabile; DPI_KCMIN 1e-6 sposta la riga Q_FF di 23e-6. A .97 a Q grandi (1.3-19 Q_FF) Gamma^-1 e' monotona in Omega e la quadratura fitta cambia ~4e-6.
- **Densita' w contro w3** (`schede/dens_anatomia.py`, `nodi_mezzo.py`): a .70 la differenza di n_dn (-14%) sta tutta nella coda k > 2 kF (dentro il mare n(k) ~0.06 e non cambia); Sigma_dn e' ~6% piu' debole a w >~ 0.3 a ogni k; a monte, sullo stesso stato, Gamma^-1 vicino al pin a O = 5e-3 vale -7.2e-6 (w) e -11.9e-6 (w3), disco 10-45% piu' profondo. Manopole: NWD e NKC (un po' NW). Una quadratura piu' fitta (NWD 300, NKC 150, NW fino a 1000) da' lo stesso valore al pin e va oltre nella stessa direzione sul disco: **la linea w rispettava Luttinger per compensazione di errori**; w3 e' vicina agli integrali convergenti.
- **W_up < 0 a .97** (`schede/segno_wup.py`, `interp_omega.py`, `conv_sigma.py`, `tab_fitta.py`, `sk_maglia.py`): viene dalla fascia Q in [ku+kd, 3 Q_FF], a w >= 2.8, solo con dPi. Esclusi: quadratura in O di Sigma (convergente a 520:280 e W_up resta -0.004/-0.007), righe in Q in piu', celle in Q attorno a \|k -+ kF\| (SK_QREF), quadratura di dPi a Q grandi, forma "differenza" di Sigma (SIG_DIFF, peggiore).
- **Quadratura in O di Sigma ad alta w:** con NSE:NSM 130:70 l'errore su W_up a .97 e' ~0.03 a w ~ 90 (520:280 converge entro 5e-4). Sigma costa poco: alzarla e' economico.

## Problemi aperti, in ordine
1. **Luttinger violato con integrali convergenti** (n_dn/lib ~0.86 a .70). Sospetti, dal piu' economico:
   - interpolazione **lineare in k** di D dentro `_dpi` (`itp`, NKT = 32 per lato), mai controllata: prova da 1 minuto, Gamma^-1 vicino al pin con Pchip in k invece di lineare (stessa riga di `nodi_mezzo.py`);
   - il **taglio W < 0**: rompe l'analiticita' di D (R tenuta, W tagliata). Alternativa proposta: proiezione causale (fit NNLS con peso spettrale >= 0, D = c + sum a_j/(iw - x_j)), poi il W < 0 residuo misura solo l'errore numerico;
   - Sigma a k grandi (a .97 n_up(k) negativa oltre kF, C_up != C_dn);
   - la griglia dello stato NWT x NKT (il 5 nov limitava la stima di n_dn sullo stato pipeline .75 di ~8%).
   Lo stimatore di densita' (`schede/lutt2.py`) va reso affidabile anche da solo (coda di Tan coerente, C_up = C_dn).
2. **W_up < 0 a .97 (27% dei nodi):** resta da provare l'interpolazione in Omega fra le colonne. `tab_fitta.py` con OADD ha gia' calcolato colonne esatte (righe 1.28-4 Q_FF) in `out/report_20261103/mini_sct/da_pipeline/tabO_0.97w3.npz`, ma il riempimento delle altre righe ha un errore alla colonna a cavallo di Omega = 1 (O = 1.25): sotto la prima colonna >= G_OC va interpolata Gamma^-1 grezza, non h. Correggere il riempimento e rifare solo la parte Sigma (~30 s).
3. **NSE/NSM ad alta w** nel ciclo, almeno ad alta P.
4. Criterio di arresto: aggiungere densita' (Luttinger), causalita' (peso tagliato / peso totale), C_up = C_dn; oggi guarda solo D a kF e g.
5. P mancanti (.05 .15 .25 .35 .45), .55 non convergente, P basse non rifatte con w3 (`schede/seme_p.py` fa il seme da una P vicina). Prima di lanciarle va chiuso il punto 1.

## Opzioni sperimentali nel codice (tutte spente di default)
| env / chiave | cosa | esito |
|---|---|---|
| `G_OINT=pchip` | interpolazione cubica monotona in log O fra le colonne | sposta W_up a .97 di ~0.004; non adottata |
| `SIG_DIFF=1` | Sigma(iw) - Sigma(0) come un solo integrale | peggiore: non usare |
| `SIG_EMIN` | primo nodo dei pannelli di Sigma | default 1e-10 |
| `SK_QREF`, `SK_QREF_MIN` | celle in Q in piu' attorno a \|k -+ kF_p\| | nessun effetto |
| `DPI_KQUAD=simpson` | Simpson radiale in dPi | deriva: non usare |
| `RUMORE`, `RUMORE_SEME` | rumore fisso sul disco | solo prove |
| `_G["maschera_q"]`, `_G["wt_sigma"]` | maschera sulle celle in Q, w ridotte per Sigma | solo per le schede |

## Schede utili (`test/integration_audit/schede/`, si lanciano dalla radice di SLIM con le env del ciclo)
- `nodi_mezzo.py P STATO`: Pi_loc, dPi e totale su righe QS e colonne OS; confronto di quadrature in < 30 s.
- `segno_wup.py P STATO OUT`: W_up(kF) scomposta per fasce di Q, con e senza dPi; salva la tabella di Pi (`OUT_tab.npz`, ~45 min a .97: si riusa).
- `sk_maglia.py`, `interp_omega.py`, `conv_sigma.py`, `tab_fitta.py`: Sigma dalla tabella salvata, con varianti (celle in Q, interpolazione in O, nodi in O, righe/colonne esatte in piu').
- `densita_linea.py`, `dens_anatomia.py P A B`, `linea_densita_plot.py`: densita' delle due pipeline, anatomia della differenza fra due stati, figura.
- `passo_grezzo.py`, `test/passo_mats.slurm`, `test/launch_passo.sh`, `dens_passo.py`: un passo sul cluster da uno stato e densita' in uscita (pronto, non lanciato).
- `traiettorie.py`, `fase_matsubara.py`, `diff_g.py`, `confronto_1e6.py`: figure di convergenza, diagramma di fase, confronti con la pipeline.
- `cubo_a_sk.py`, `seme_p.py`, `lutt2.py`: conversione dei cubi, semi per P nuove, stimatore di densita'.
