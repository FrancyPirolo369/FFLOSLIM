# Catena della ricetta univoca e diagnostiche indipendenti (28 ott 2026)

Promemoria per controllare da soli una run: cosa gira, dove finiscono i file, come verificarli senza fidarsi della
pipeline.  La ricetta (opzioni e prove) e' in `doc/ricetta.md`; qui solo il "come".

## 1. La catena, dalla shell alla fisica

```
test/ricetta.sh            RICETTA = tutte le opzioni di run_test.py (unica copia, niente virgole: sbatch le taglia)
  -> test/launch_univoca.sh   SOURCES, TAGSUF, TARGET, CLUSTER=ophfe1|leonardo, DRY, CONTINUE, ALPHA
     -> test/submit_highP_rs.sh   seme = ultima iterazione completa di ../out/<SOURCE> (iterNNN/next_cubes) copiata in
                                   ../seeds_warm/<TAG>; TAG = <SOURCE senza P>_<TAGSUF>; sbatch
        -> test/run.slurm (ophfe1, 56 cpu) | test/run_leonardo.slurm (112 cpu)
              python3 test/run_test.py --out out/<TAG> --target T --time-budget ... $ARGS
              a fine budget: se iterazioni < TARGET si rilancia da solo (AUTOCHAIN)
```
Ogni iterazione di `run_test.py` (cube G_up, G_dn dell'iterazione prima -> cube nuove):
1. **`fflo.pairbuild` -> `fflo.impi_table`**: bolla ImPi(Q, Omega) dalle cube, |p| <= Lambda = 10, griglia Omega
   (reticolo + blocco passo 0.1 attorno alla soglia vestita W_d = mu_up - mu_dn - sigma0_up - sigma0_dn), sottrazione
   A0 (griglia[A*A - A0*A0] + analitico[A0*A0]).
2. **`fflo.pair_gamma`**: Gamma^-1 = riferimento libero (spostato da sigma0) + residuo (numerica - riferimento) con
   taper fino a soglia vestita + 80 + complemento UV oltre Lambda, KK -> ReGamma^-1(Q, Omega).
3. **`fflo.density`**: Thouless al massimo del disco Q <= qff (pin, shift s), g = -4 pi s - ln2/2; Gamma spostata
   (s + delta 1e-6) -> A_pair, poli molli depositati; Sigma (k <= 8 calcolata su w in [-400, 396], oltre forma 2D;
   k > 8 modello contatto + traslazione); KK di Sigma con coda analitica; sigma0 = ReSigma(kF, 0); Dyson; mescolamento
   alpha = 0.4 -> `next_cubes`.

## 2. Cosa c'e' in `out/<TAG>/`

| file | cosa |
|---|---|
| `loop.log` | una riga per passo e iterazione (sotto) |
| `config.json` | ricetta risolta (tutte le opzioni) |
| `iterNNN/pairbuild/impi/impi_table.npz` | bolla: `ImPi`, `ImPiNum`, residuo, nodi `omega` |
| `iterNNN/pairbuild/pair/pair_gamma_table.npz` | Gamma: `ReInvGamma`, `ImInvGamma`, `ImPiNum`, `ImPiReference`, `ImDeltaPiResidual`, peso del taper, `sigma0_*_used` |
| `iterNNN/density/proxy_pair_pinned.npz` | **A_pair usata da Sigma** (spostata al pin, poli depositati), `pair_q_selected` |
| `iterNNN/density/imsigma_{down,up}_checkpoint.npz` | ImSigma grezza del motore (28 righe k, nodi omega) |
| `iterNNN/density/density_results.npz` | densita', contact, sigma0 grezzo (`alpha_1_*`) e mescolato (`alpha_0.4_*`) |
| `iterNNN/next_cubes/A_komega_spin*_iterNNN.npz` | cube nuove: `k`, `w` per riga, `A`, `ReS`, `ImS`, `sigma0`, `w_base` |
| `iterNNN/{pairbuild,density}.log` | log dei passi (`OMEGA_DRESSED_STEP`, `sigma-tail-2d`, `pair-pole-deposit`) |

Con `--prune-keep 2` sul cluster restano solo le ultime 2 iterazioni complete.

## 3. Leggere `loop.log` / `test/status.sh`

`STATUS_GLOB="out/P0p*_*gt/loop.log" bash test/status.sh` (sul cluster, da `test/`): per iterazione contact, shift,
**g**, Q del pin, **Q0-qff** (gara dei canali, in 1e-3), **s0dn** (sigma0 del minoritario), gap, n(k)k^4.
Righe di `loop.log`: `PAIR` (contact, shift, Q), `ReInvGamma(w~0)` (Q = 0 e qff), `BUBBLE-BOUND` (celle con
ImPi < -1/8: devono essere poche e a Q grande), `GAP`, `NK4dn`, `TIME`.

**Convergenza**: |dg| < 0.002 e |dsigma0| < 0.3 per due iterazioni, contact entro 1%, sigma0 grezzo ~ sigma0 in ingresso.

## 4. Diagnostiche indipendenti (dalla radice di SLIM, sempre sotto tetto di memoria)

Prefisso: `systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0`.  Script in `test/integration_audit/`
se non indicato.

| domanda | comando | buono se |
|---|---|---|
| la run converge, il disco e' giusto? | `python3 test/integration_audit/morning_check.py RUN ...` | disco entro ~1e-5 dall'esatto, g e sigma0 fermi |
| Thouless esatta (Matsubara, niente griglie in Omega) | `python3 test/static_gamma.py run out/cluster/RUN/iterNNN/next_cubes --qfracs 0:0.1:0.25:0.5:0.75:1 --lams 12:16:20:24 --save X.npz` (~1-3 min) | g della tabella IT+1 entro 0.001-0.005 |
| Sigma del motore contro forza bruta (kF_dn, w 1-390) | `engine_deficit_proxy.py RUN IT 10` (~2 min) | entro ~1% (buca di soglia e w ~ 300: griglia di Sigma) |
| righe di Sigma a k qualsiasi, anche w < 0 | `sigma_rows_brute.py RUN IT down K1:K2 W1:W2 10` (~3 min a riga) | confronto con le righe della cuba |
| bolla vicino a Omega = 0 contro Matsubara | `matsubara_dyn_check.py RUN IT 3` poi `python3 out/report_20261028/matsubara_dyn_summary.py RUN:IT` | scarto 1-3%, <= 1e-5 per nu <= 0.1 |
| quanto pesa il rumore vicino a 0 su sigma0 | `noise_proxy.py RUN IT 1e-5 2 1.6 10` (~2 min) | rumore casuale -> Delta sigma0 ~ 0.1 |
| disco con/ senza nodi alla soglia (poche righe Q) | `out/integration_audit/delta_local/pb_rows.py` + `out/report_20261027/code_dressed/run_pg.sh` + `compare_rows.py` (~10 min a variante) | disco entro 1e-5 dall'esatto |
| modifiche offline della cuba + Thouless esatta | `tail_fix_cube.py`, `highk_model_variants.py`, `replace_rows_cube.py`, `dip_proxy_cube.py` (cuba copiata, poi `static_gamma.py`) | Delta g piccolo = non conta per g |
| figure su tutto il piano | `out/report_20261028/plot_gamma_full.py RUN IT`, `plot_imgamma_vs_nsct.py RUN IT`, `plot_sigma_full.py RUN IT`; `dissect_highP.py IT RUN ...`; `plot_run_trend.py RUN` | — |
| un'iterazione in dettaglio | `check_univoca.py RUN:IT:SEMEDIR` | — |

## 5. Relazioni utili (28 ott, 0.85-0.98)

- **g dal minoritario**: E_B = 2 e^{2g} = 0.91-0.92 |mu_up + sigma0_dn| (sigma0 delle cube in ingresso).
- **Soglia del continuo vestito**: gradino di ImPi a ~|sigma0_dn| + 4 (minoritario sul ramo principale + maggioritario
  sopra il mare); larga 1-3, alta 0.12.  In 2D ReGamma_s^-1 ha due zeri: molecola a Omega = 0 (polo) e soglia + E_B
  (Im = 1/8: niente particella).
- **A_pair sopra soglia** = 8 pi/(ln^2((Omega - Omega_th)/E_B) + pi^2) (massimo 8/pi a soglia + E_B).
- **ImSigma a w grande** = copia di A_pair vista dal mare: -C pi^2/(ln^2((w - T)/E) + pi^2); non asintotica a 400.
- **sigma0_dn**: ~60% da 0 < w < mu_up (molecola sul disco + buca del mare), ~1/3 da mu_up..10, ~9% oltre.
- **SCT contro NSCT**: sotto la soglia vestita ImGamma^-1 ~ 5e-3 (0.98) contro 1/8: finestra larga ~|sigma0_dn|.

## 6. Trappole note

- **Forza bruta**: nodi fitti al fondo della banda del maggioritario (e ~ -mu_up) e al livello di Fermi; con passo
  ~1 lo sbaglio arriva al 15-19% (28 ott: falso "motore 4-8% sotto").
- `fflo.pair_gamma.kk_pv_linear_at` vale solo per punti **dentro** l'intervallo dei nodi: per una coda oltre il bordo
  mettere nodi a zero sotto il bordo.
- `pgrep -f "x.py"` trova anche la shell che lo contiene: usare `pgrep -f "x.p[y]"`; mai `pkill -f`.
- ARGS senza virgole (sbatch --export).  ophfe1: quota (spazio **e** numero di file) blocca anche rsync.
  Leonardo: prima `eval $(ssh-agent)` e `step ssh login ... --provisioner cineca-hpc`.
- In locale: prove di minuti con molti worker e `MemoryMax`; i conti lunghi sul cluster.
- `out/report_*` e alcuni script di `test/integration_audit/` non sono nel repo (vedi `git status`).
