# Coupling assoluto: controllo successivo al parere sull'instabilita'

18 novembre 2026. L'obiezione dell'utente e' fondata: il confronto fra i rami
g fisso e d fisso controlla la loro coerenza interna, non la rinormalizzazione
assoluta. Un errore additivo C nella bolla si cancella in Pi(Q,O)-max Pi(Q,0),
ma sposta il coupling assegnato allo stato di -4*pi*C, se il riferimento non
lo compensa. C puo' anche dipendere dallo stato e dalla discretizzazione.

## Convenzione analitica

Nel progetto g=ln(EB/2)/2, quindi EB=2*exp(2g). Con epsilon_k=k^2 (m=1/2),
la convenzione di Gamma del codice corrisponde nel vuoto a

    Gamma_vac^-1(Q,z) = -ln[(Q^2/2-mu_up-mu_dn-z)/EB]/(8*pi).

Il termine aggiunto passando da EB=1 a EB generico e' ln(EB)/(8*pi), ossia
(g+ln(2)/2)/(4*pi). Il segno e i fattori di `g_di` sono coerenti con questa
espressione. Si vedano `doc/sottrazione_addback.tex`, sezioni Vuoto e Criterio
di Thouless, e `XFFLO_DECISIVE_AB/FFLO_exec/proxy.py` (configurazione e Gamma).
Riferimento fisico indipendente: [Enss, PRA 88, 033630, matrice T nel vuoto in 2D](https://www.thphys.uni-heidelberg.de/~enss/pub/transverse.pdf).

Questo controllo della formula NON certifica la precisione delle sottrazioni
numeriche su propagatori vestiti.

## Test sullo stesso stato vestito: risultato

Seme `M0.45poliD1em4.npz`, identico all'audit precedente; P=.45, d=1e-4.
Nessun ciclo, nessun mixing, nessun cambiamento di Sigma. WMAX=2e5 fisso.
Si aumenta soltanto NW, numero di nodi della parte locale della bolla e del
riferimento libero fr. Il resto rimane alla stessa ricetta (NWD=186).

| NW | max Pi | fr | g attribuito allo stato a d=1e-4 |
|---:|---:|---:|---:|
| 280 | 0.493377119836746 | 0.603816835045332 | -0.077602311096718 |
| 1120 | 0.492125392076548 | 0.602280764665864 | -0.081175465831924 |
| 4480 | 0.492047663472976 | 0.602185379606717 | -0.081397343396410 |

s0=0.088935660892703633 in tutte le valutazioni.

La variazione complessiva di g e' -0.0037950323, equivalente a un aumento
di max Pi-fr+s0 di circa 3.0200e-4. E' circa TRE volte d=1e-4.
Il salto 280->1120 e' circa 16.1 volte quello 1120->4480, compatibile con
l'errore di ordine due dei trapezi su griglia geometrica quando il numero
di nodi viene quadruplicato. Questo non prova ancora la convergenza completa:
NWD, finestra del resto, altre quadrature e code non sono state raffinate.

Mantenendo g_target=-0.07758 sul medesimo stato, la d_lib passa da
9.8224539e-5 (NW=280) a -1.8611808e-4 (1120), poi -2.0377454e-4 (4480).
La classificazione del lato della criticita' e' quindi sensibile alla
quadratura alla precisione attualmente usata. Non si tratta dell'effetto
di una nuova soluzione o di Anderson: lo stato in ingresso e' invariato.

L'errore di livello osservato non e' stato dimostrato costante in Q e Omega:
non si puo' affermare che il pin lo cancelli interamente. Questo test stabilisce
la sensibilita' del livello assoluto, non tutta la sua struttura.

## Controllo indipendente del controtermine libero/vuoto

`audit_coupling_uv.py` confronta fr-s0 con la bolla di vuoto a Q=0,
mu_up=mu_dn=-EB/2, EB=1. L'integrale radiale viene calcolato indipendentemente
da hbes:

    Pi_vac,W = int[-W,W] dw atan(w/(EB/2)) / (8*pi^2*w).

Le due sottrazioni convergono l'una verso l'altra raffinando NW. A P=.45,
WMAX=2e5, NW=280, Gamma_code^-1 - Gamma_vacsub^-1 = -2.6817e-4;
a NW=1120 = -1.6335e-5. Non va interpretato direttamente come errore fisico
di Gamma_code: anche il controtermine di vuoto integrato con pochi nodi ha
errore, mentre il codice corregge il riferimento imponendo il valore libero.
Il risultato vestito della tabella precedente e' il controllo piu' rilevante.

Il limite libero a Q_FF ha EB_c=Q_FF^2/2. A P=.45 chi_libero differisce da
-ln(Q_FF^2/2)/(8*pi) di circa 1.43e-7: piccolo rispetto all'effetto di NW,
ma da controllare ulteriormente se si richiede precisione su d di pochi e-6.

## Implicazione per la diagnosi

La formula analitica di rinormalizzazione risulta coerente; la valutazione
numerica del coupling assoluto sullo stato vestito NON e' ancora controllata
alla scala d. La verifica dei due rami a precisione macchina rimane vera,
ma non esclude affatto il problema sollevato dall'utente.

Questo non dimostra che la sensibilita' UV sia la causa delle divergenze a
griglia INVARIATA: anche una mappa discretizzata inesatta puo' avere un punto
fisso instabile. Le due questioni devono essere verificate separatamente.

Prima di interpretare gli sweep fisici a g fisso, occorre convergere
Pi_G-Pi_libera (e la sua dipendenza da Q e Omega) sullo stesso stato, poi
convergere il resto, i cutoff e il ciclo. Una quadratura della differenza
con sottrazione analitica delle code puo' migliorare l'accuratezza, ma non e'
stata implementata o validata in questa verifica.

Riproduzione, dalla radice di SLIM; ripetere con NW=280,1120,4480:

```bash
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 \
  timeout 300 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  WORKERS=2 NW=4480 ../.venv/bin/python -u \
  test/integration_audit/audit_gfisso_identity.py --static
```

Tutti i test eseguiti con memoria limitata e al massimo due worker.
Nessuna modifica a codice di produzione, lanciatori o stati salvati.
