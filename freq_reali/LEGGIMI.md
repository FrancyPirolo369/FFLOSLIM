# freq_reali: il ciclo in frequenze reali, copia di lavoro (16 nov 2026)

Copia del ciclo autoconsistente in frequenze reali (pipeline `test/run_test.py` + pacchetto `fflo/`) su cui si lavora per
migliorarlo. **L'originale in `X_FFLO_SLIM/` non si tocca**: e' il riferimento delle run gia' fatte. Ogni modifica va
solo qui dentro.

Obiettivo: le due pipeline (Matsubara `sct_poli` e questa) devono coincidere sulla linea critica almeno fino a P = 0.97.

## Da dove viene

- Codice dell'albero di lavoro di `X_FFLO_SLIM` al 16 nov 2026: commit `e3a2ef5` (ramo `ricetta-univoca`) PIU' le
  modifiche non committate a `fflo/density.py`, `test/run_test.py`, `test/ricetta.sh` (sha1 del diff `2a9a61dca68e`):
  la ricetta finale del 3 nov, `--eta-gamma`, `SIGMA_ANCHOR_QFF`, riga Q = 0 esclusa dalla finestra di `global-max`.
  E' la versione con cui sono girate le run "F" (ricetta finale).
- `seeds` e `pair` sono collegamenti a `../seeds` e `../pair` (dati, solo letti). `seeds_warm/` e `out/` sono vuote e
  proprie di questa cartella.

## Cosa c'e'

| file | ruolo |
|---|---|
| `fflo/` | il motore: bolla (`pairbuild`, `pair_gamma`, `impi_*`), Sigma (`sigma_engine`, `sigma_from_pair`), densita' e cube (`density`), KK |
| `test/run_test.py` | il ciclo: una lista di manopole (`CONFIG`), scrive `out/TAG/config.json`, riprende da solo |
| `test/ricetta.sh` | la ricetta: `ricetta` (univoca, 26 ott) e `ricetta_finale P` (3 nov, ramo in Lambda per P) |
| `test/launch_finale.sh` -> `test/submit_highP_rs.sh` -> `test/run.slurm` | lancio sul cluster da run sorgenti (`SOURCES=...`) |
| `test/status.sh`, `test/status_runs.py` | quadro delle run |
| `test/static_gamma.py` | ReGamma^-1(Q, 0) STATICO esatto dalle cube (asse immaginario, niente KK/taper/A0): il banco del disco |
| `test/extract_*.py`, `cube_*.py`, `fix_truncation.py`, `reseed_*.py`, `dress_seed.py`, `make_free_seed.py` | aiutanti del ciclo |
| `fflo/riga_statica.py` | NUOVO (16 nov): riga statica ReGamma^-1(Q, 0) resa liscia attorno al massimo, pin sul massimo continuo |
| `test/launch_liscia.sh` | NUOVO: lancio con `ricetta_liscia P` (ricetta della linea + `--static-row-smooth`) |
| `test/prove/` | NUOVO: le prove locali del 16 nov (angolo, Sigma a forza bruta, figura) |
| `doc/ricetta.md` | il perche' di ogni opzione della ricetta |
| `PIPELINE_MAP.md` | mappa di un ciclo, dal comando alle cube nuove |

La diagnostica di confronto con Matsubara resta nell'originale (`test/integration_audit/confronto_pipeline.py`).

## Come si lancia

Tutto relativo a questa cartella: `run_test.py` usa come radice la cartella sopra `test/`, quindi importa il `fflo/` di
QUI e scrive in `freq_reali/out/`.

Sul cluster (ophfe1), dentro il bundle:

```bash
# dal portatile, da X_FFLO_SLIM
rsync -av freq_reali $B/          # B = .../cluster_bundle_20260922 ; seeds e pair puntano a ../seeds e ../pair del bundle
# su ophfe1, per ripartire da una run vecchia del bundle:
cd $B/freq_reali && ln -s ../../out/P0p97_m67ysgtLO out/     # la sorgente deve stare in freq_reali/out
cd test && SOURCES="P0p97_m67ysgtLO" TAGSUF=R bash launch_finale.sh            # a vuoto
cd test && SOURCES="P0p97_m67ysgtLO" TAGSUF=R DRY=0 bash launch_finale.sh      # lancia
```

Usare un suffisso nuovo (`TAGSUF`) per non confondersi con le run dell'originale.

## Cosa e' cambiato qui rispetto all'originale (16 nov 2026)

Tutto spento di default: senza le opzioni nuove il ciclo e' identico all'originale.

| dove | cosa |
|---|---|
| `fflo/riga_statica.py` (nuovo) | `liscia` / `applica`: curva liscia sulla riga statica attorno al massimo, spostamento costante in Omega per riga, pin sul massimo continuo |
| `fflo/density.py` | opzione `--static-row-smooth` (chiama `riga_statica.applica` prima del pin; vale con `global-max` e `disk-max`) |
| `fflo/adn_phi.py` | variabile `IMPI_PHI_PK_GL=n`: Gauss-Legendre a n punti per tratto fra i nodi del partner nell'integrale angolare della bolla (0 = trapezio, com'era) |
| `test/run_test.py` | manopole `--static-row-smooth`, `--phi-pk-gl n`, e per le prove `--q-probe Q1:Q2:..` (poche righe Q) e `--stop-after-pair` |
| `test/ricetta.sh` | `ricetta_liscia P` = `ricetta_linea P` + `--static-row-smooth` |
| `test/launch_liscia.sh` | come `launch_finale.sh` ma con `ricetta_liscia` (suffisso di default `S`, `EXTRA` per manopole in piu') |

## Iterazioni piu' veloci (17 nov), stessi numeri

Tempo di un'iterazione sulle run vere (56 core): 37 min a 0.30 (L6tT it5), 40 a 0.75 (v30L it8).  Ripartizione: bolla su
griglia 12.5 / 14.7 min, parte analitica A0 x A0 della bolla 13.7 / 14.7, Gamma dalla bolla 2.4, Sigma_up + Sigma_down
4.0 + 4.4 / 3.4 + 4.5.
- `fflo/pairbuild.py`: con `--impi-sub-omega-min 30` la parte analitica si calcola solo sui nodi |Omega| >= 30 (~500 su
  ~3900); prima si calcolava ovunque e poi si azzerava sotto 30.  Identica bit per bit, 8 volte piu' veloce
  (`test/prove/prova_analitica_soglia.py`; nel ciclo: `test/prove/prova_sigma_parallela.sh`).  Sempre attiva.  ~-12 min/it.
- `--sigma-spins-parallel` (density, run_test): Sigma_up e Sigma_down insieme, meta' dei worker ciascuna.  Con 28 righe
  per spin ogni riga ha gia' il suo worker, quindi sul cluster il tempo di Sigma diventa il massimo dei due spin invece
  della somma.  Identica bit per bit (`test/prove/prova_sigma_parallela.sh`).  ~-4 min/it.
- `test/launch_linea.sh` (copia dell'originale): ricetta della linea + `--sigma-spins-parallel`, tag `_linv`, 0.97 aggiunta,
  collega da solo in `freq_reali/out` le sorgenti del bundle.

Da fare, se servono: Anderson al posto della miscela lineare (meno iterazioni: cambia la logica del ciclo); meno righe Q
nel grappolo del pin (cambia di poco i numeri); Gamma dalla bolla in parallelo sulle righe Q (-2 min, stessi numeri).

## Diagnosi del 16 nov (prove locali, figura `out/prove/diagnosi_20261116.png`)

**1. Il confronto con Matsubara a P bassa era fatto contro run vecchie.** Le run `P0p10/20/30_d1e6x` sono della ricetta di
meta' ottobre: senza `--sigma-eps-ir`, senza `--impi-sub-omega-min`, `--phi-energy-step 0.5`. Sugli stessi ingressi
(coppia e cube della `P0p30_d1e6x` it8) il motore di Sigma da' a k_F uno smorzamento troppo piccolo rispetto alla forza
bruta: 4.2 volte a w = 1e-5, 3.4 a 1e-4, 1.9 a 1e-3, 1.05 a 1e-2. Portato sull'asse immaginario fa 1.94 (1e-4), 1.32
(1e-3), 1.04 (1e-2): con il fattore di ampiezza exp(2 Delta g) = 1.08 e il +5-15% della riga statica (punto 2) rende
conto del rapporto Matsubara/pipeline misurato li' (2.64, 1.53, 1.16). Con la ricetta finale (`P0p30_L6tT` it5, che ha
`--sigma-eps-ir`) motore e forza bruta coincidono entro l'1-2% da 1e-5 a 1e-2: il motore di Sigma oggi e' giusto.
MA lo stato L6tT resta 1.7-2.6 volte meno smorzato di Matsubara a w = 1e-4 (confronto rifatto con le L6tT,
`../out/freq_reali/confronto_20261116_finale`): L6tT fissa il pin a Q_FF (`qff-or-zero`) mentre il massimo della riga
statica sta a 1.04 Q_FF, 34e-6 piu' in alto.  Il confronto giusto e' con le run della linea (`L6tM`, pin sul massimo),
che in locale non ci sono.
Prova: `test/prove/prova_sigma_riga.py RUN IT down prod W..` contro `iterNNN/density/imsigma_down_checkpoint.npz`.

**2. Il pin cade su un errore numerico della riga statica.** ReGamma^-1(Q, 0) esce dalla KK di ImPi riga per riga e
fra righe Q vicine ha un rumore piu' grande di delta = 1e-6. Il pin prende la riga piu' alta, il resto dell'anello o
dell'altopiano resta piu' lontano dalla criticita'. Distanza in piu' (massimo liscio - riga del pin):

| ricetta | run | distanza in piu' |
|---|---|---|
| prima del 3 nov (senza `--impi-sub-omega-min`) | .65/.70/.75 v30L, .85 cvugtO, .90 hp10drgtO | 15-37e-6, altopiano che balla di +-10-20e-6 |
| come sopra | .97 m67ysgtLO it15 | 10e-6 (righe a Q < 0.01 Q_FF spostate in su, la riga Q = 0 di 33e-6) |
| finale | .75/.80 v30LC, .90 hp10drgtOvs, .98 a99Lvs | 0-4e-6, altopiano che balla di +-1-2e-6 |
| vecchia (meta' ott) | .10/.30 d1e6x | 6-25e-6, gradini di 2e-5 |

Sorgenti del rumore: a P bassa nelle run vecchie un dente di sega di ImPi(Q, Omega 0.02-0.15) in Q (integrale angolare
col trapezio e `--phi-energy-step 0.5`; con 0.125 della ricetta finale le righe attorno alla cupola sono lisce entro
0.5e-6, prova `out/probe030_a`); ad alta P le righe a Q < 0.01 Q_FF (arco angolare 2Q piu' stretto delle righe sottili
di buca: sorgente a Omega fra -30 e -0.3) e la gobba della sottrazione A0 senza `--impi-sub-omega-min`.
Effetto su Sigma in un passo solo (forza bruta, stessi ingressi, riga grezza contro riga liscia, ImSigma_dn a k_F):
a 0.30 (d1e6x it8) x1.8-1.9 a w = 1e-5, x1.4-1.5 a 1e-4, x1.16 a 1e-3, x1.05-1.07 a 1e-2; a 0.97 (m67ysgtLO it15)
x1.08-1.11 a 1e-4..1e-3, x1.06-1.08 a 1e-2, x1.04 a 0.1, x1.02 a 1.  Il segno e' quello che serve (la pipeline e' meno
smorzata di Matsubara: a 0.97 di un fattore 1.24-1.30), ma quanto valga a convergenza si vede solo sul cluster.

**3. Integrale angolare della bolla.** Col trapezio fra i nodi del partner l'integrale salta quando un nodo entra o
esce dall'arco [|p - Q|, p + Q] (`test/prove/prova_angolo.py`: salti fino a 2.5e-3 relativi, 4e-5 con Gauss-Legendre a
3 punti). Nella bolla intera con la ricetta finale l'effetto e' piccolo: ImPi cambia di 3-7e-4 in modo liscio e la riga
statica passa da un tremolio di ~0.5e-6 a < 0.1e-6 (`out/probe030_a` contro `out/probe030_b`), al prezzo di una bolla
2.4 volte piu' cara. Lasciato come opzione (`--phi-pk-gl 3`), fuori dalla ricetta.

**Non spiegato:** a 0.80 e 0.85 la pipeline ha g PIU' alto di Matsubara (-0.047, -0.045); le run alte (.95, .97) non
erano ferme (g sale ancora di 0.008-0.01 a iterazione) e sono di ricette non finali. Nessuna di queste cose si puo'
decidere con prove locali di un passo.

## Cosa lanciare sul cluster (lo lancia l'utente)

La prova vera e' il ciclo a convergenza con `ricetta_liscia`, ripartendo dagli stati che ci sono gia'. Le run sorgenti
devono stare in `freq_reali/out/` (collegamento alla run del bundle):

```bash
# dal portatile, da X_FFLO_SLIM
rsync -av --exclude out --exclude seeds_warm --exclude __pycache__ freq_reali $B/     # B = .../cluster_bundle_20260922
# su ophfe1
cd $B/freq_reali && mkdir -p out seeds_warm && for r in P0p30_L6tM P0p90_hp10drgtO P0p97_m67ysgtLO; do ln -sfn ../../out/$r out/$r; done
cd test && SOURCES="P0p30_L6tM P0p90_hp10drgtO P0p97_m67ysgtLO" bash launch_liscia.sh          # a vuoto
cd test && SOURCES="P0p30_L6tM P0p90_hp10drgtO P0p97_m67ysgtLO" DRY=0 bash launch_liscia.sh    # lancia (tag ...S)
```

Cosa guardare: nel `density.log` la riga `[density] static-row-smooth: ...` (modo anello/altopiano, quanto il massimo
liscio sta sotto la riga grezza, rms del fit; `grezzo` = righe troppo poche o troppo rumorose, tabella non toccata);
poi g, Q*, la densita' del minoritario e lo smorzamento a k_F contro Matsubara (`confronto_pipeline.py` dell'originale,
con `CP_PIPE` puntato alle run nuove).

Per rifare il confronto a P bassa con stati della ricetta finale servono in locale le run `L6tM` (pin sul massimo):
`rsync -av $B/out/P0p{10,20,30,40}_L6tM out/cluster/` dal portatile (ultime due iterazioni: density, next_cubes, loop.log).

Regola: test locali brevi e chirurgici (systemd-run con MemoryMax, ~10 worker), i passi completi sul cluster.
