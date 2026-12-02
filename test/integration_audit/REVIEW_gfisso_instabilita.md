# Parere indipendente e verifica locale — 18 novembre 2026

**Aggiornamento successivo:** il controllo indipendente del coupling assoluto
ha trovato una sensibilita' a NW superiore alla distanza d sul medesimo seme.
Vedere [REVIEW_coupling_assoluto.md](REVIEW_coupling_assoluto.md). L'identita'
fra i rami verificata qui non certifica la rinormalizzazione numerica assoluta.

L'ipotesi di instabilita' dell'iterazione e' compatibile con i dati ed e' la
spiegazione di lavoro piu' convincente. La conversione g <-> d nel codice e'
coerente: ho riprodotto numericamente il primo passo della controprova a P=0.45.
Non e' ancora dimostrato che lo stato salvato sia un punto fisso sufficientemente
accurato, ne' e' stato misurato un autovalore instabile della mappa completa.
Non ci sono elementi sufficienti per certificare tutte le equazioni fisiche o
la loro convergenza rispetto alle quadrature.

Ho aggiunto soltanto questo documento e `audit_gfisso_identity.py`. Nessuna
modifica a sct_poli.py, slurm, lanciatori o stati; nessun lancio sul cluster.

## 1. Risultato numerico sul seme effettivo

Seme: `out/report_20261103/mini_sct/M0.45poliD1em4.npz`, d=1e-4.
Il diagnostico ricalcola la colonna statica con le quadrature della ricetta
attuale: parte chiusa sulle q di produzione, resto sulle q_r e medesima spline.

```text
max differenza griglia wt: 5.684341886080802e-14
max differenza griglie ku, kd: 0
max variazione du, dd dovuta a riporta: 0
d_gfisso e g_fisso salvati: nan, nan
max Pi nella finestra: 0.49337711983674554
fr:                    0.60381683504533179
s0:                    0.088935660892703633
g del seme a d=1e-4:   -0.077602311096717502
d con g=-0.07758:       9.8224539335778349e-05
```

Quest'ultima distanza riproduce la controprova del handout (9.822e-5).
La differenza di coupling e' 2.23110967e-5: piu' dell'errore massimo di
arrotondamento a cinque decimali (5e-6). Il log dell'ultima iterazione descrive
la bolla dello stato d'ingresso, mentre il file salva lo stato dopo il mixing.
Per questo il coupling stampato non e' necessariamente il coupling dello npz.
Non attribuisco l'intero scarto al solo mixing: la precisione del log e le
differenze numeriche locale/cluster restano incluse nel confronto.

Ho poi eseguito il vero `passo()` fino alla costruzione di Gamma, intercettandolo
prima di Sigma. Con g calibrato sullo stesso ingresso:

| Controllo | Errore massimo assoluto |
|---|---:|
| Gamma inversa: d fisso contro g fisso | 1.110e-16 |
| Interpolazione lineare in ln Omega | 2.220e-16 |
| Interpolazione cubica in ln Omega | 2.220e-16 |
| Cambiare DELTA a 0.123 e pin a qff nel ramo g fisso | 0 |

La colonna statica e' fisica; le colonne dinamiche usate per questo confronto
sono sintetiche. Il test verifica il ramo di normalizzazione e gli interpolatori,
NON l'accuratezza della bolla dinamica o il residuo completo di Sigma. L'identita'
algebrica vale per qualunque tabella comune ai due rami. A parita' di Gamma e
stato d'ingresso, il codice successivo di Sigma e' lo stesso.

Riproduzione dalla radice di X_FFLO_SLIM:

```bash
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 \
  timeout 300 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 WORKERS=2 \
  ../.venv/bin/python -u test/integration_audit/audit_gfisso_identity.py --static
```

Senza `--static` anche la bolla statica e' sintetica: controllo rapido del ramo,
non una ricalibrazione del coupling fisico. Il programma non salva stati.
La ricetta e' nel dizionario RECIPE; variabili d'ambiente esplicite la sovrascrivono.
Versioni locali usate: NumPy 2.4.4, SciPy 1.17.1.

SHA256 del seme verificato:
`b91bff86a0ced4fe4155e0f1ba135af4ebbe99d4a8b97519addd59c65a192c77`.
SHA256 di sct_poli.py verificato:
`f2a5ff90d54fb3cfb343e0a26b0f4698df7d7731c111100da9dc9219dbe15fd7`.

## 2. Risposte sull'implementazione

- **DELTA, ref, pin:** nel ramo G_FISSO il g_stato provvisorio che li contiene
  viene sovrascritto. Quando il controllore non limita, il massimo si cancella
  esattamente: Gamma^-1 = Pi - [-(g+ln(2)/2)/(4pi)+fr-s0]. Non resta un pin
  aggiuntivo. Con limiti attivi il livello effettivo dipende dal massimo e dalla
  storia, quindi non si sta applicando la mappa pura a g richiesto.
- **fr e s0:** sono riferimenti liberi, non parti della bolla vestita. Dipendono
  da P e dalla ricetta, non da Sigma, e sono gli stessi nei due rami. Per P<=0.8
  s0 e' chi_libero(P); sopra si usa l'altra espressione gia' documentata.
- **Congelamento IR:** la stessa routine e' usata nei due rami. Non distingue
  due Gamma uguali, ma puo' introdurre un errore comune rilevante quando d e'
  piccolo. Verificare OMG_MIN, nodi intermedi e SIG_EMIN mantenendo lo stesso
  stato, prima di confrontare soluzioni ricalcolate su griglie diverse.
- **Taglio causale:** c'e' gia' dentro passo, prima del mixing, per default
  POLI_TAGLIO=1 (righe 733–747); dopo Anderson c'e' un secondo taglio, non
  controllato da POLI_TAGLIO. POLI_TAGLIO=0 da solo quindi non disabilita tutti
  i tagli con Anderson attivo. Se il taglio modifica il residuo, il punto fisso
  della mappa proiettata non certifica quello delle equazioni non proiettate.
  Nel log locale del seme P=.45 il peso relativo tagliato e' piccolo (max circa
  6.8e-6 up e 2.7e-9 down), ma questo non ne quantifica l'effetto sulla bolla.
- **Storia:** d_gfisso si riprende soltanto se finito e con g_fisso entro 1e-9
  dal target. Nei semi poliD verificati e' NaN; non influenza il primo passo.
  La condizione non confronta P o la griglia: nella continuazione in P la
  distanza precedente e' un warm start del controllore, non la nuova d_lib.
  Anderson viene invece ricreato vuoto a ogni processo: nessuna memoria
  Anderson del vecchio run entra dal file. Nel medesimo run puo' accumulare
  stati ottenuti al pavimento.
- **Pavimento:** d=G_DMIN non dimostra d_lib<0. Il test riproduce il pavimento
  anche con d_lib=5e-8>0. Occorre registrare d_lib non tagliata; per certificare
  il lato normale occorre anche verificare il massimo globale, poiche' quello
  usato dal codice e' limitato a WIN_MIN*Q_FF < Q < 2*Q_FF.
- **Convergenza:** STOP_TOL usa una sola misura scalare D, non il residuo di
  tutte le componenti. Nel ramo g puro g_stato=g_target per costruzione:
  STOP_G non misura la convergenza di Sigma. Con controllore attivo G_TOL=2e-4
  ammette un errore di livello 1.59e-5, grande rispetto alle d di interesse.

## 3. Cosa dimostra, e cosa non dimostra, g(d)

Sia x il vettore completo dello stato e F(x,d) il passo a distanza fissata,
senza Anderson. Sia M(x)=max Pi[x], nella stessa finestra e sulla stessa griglia.
Assumiamo localmente derivabilita', proiezione inattiva o insieme attivo fisso,
e una famiglia x*(d)=F(x*(d),d). Definiamo

```text
A = partial_x F       b = partial_d F       c = partial_x M
J_g = A - b c
dx*/dd = (I-A)^(-1) b
h'(d) = -c (I-A)^(-1) b = 1 + g'(d)/(4pi)
```

La formula per h' del handout e' corretta, con riferimenti costanti a P e
ricetta fissati. Ma h' riguarda un ciclo esterno che rilassa COMPLETAMENTE
Sigma a ogni d. Il ciclo implementato ha Jacobiano J_g; h' non ne e' in
generale un autovalore. Neppure la convergenza osservata con Anderson a d
fisso dimostra che A sia contrattivo per Picard.

In particolare, la modalita' a d fisso NON itera automaticamente l'inversa
di h e non ha fattore di contrazione 1/h'. L'esempio a P=.70, dove il ciclo
funziona pur con una stima |h'|>1, e' compatibile con questa distinzione.
Il rapporto fra due scarti iniziali di d non identifica un autovalore: entrano
il residuo del seme, il target non coincidente, i diversi modi e il mixing.

Il confronto con MSCT e' suggestivo ma non una conferma quantitativa:
MSCT e SCT hanno stati e risposte differenti, e il rapporto delle loro d non
e' per identita' 1-h'. Due inizializzazioni che raggiungono lo stesso stato
mostrano un bacino comune; non dimostrano unicita' globale. Anche una tabella
monotona di punti non dimostra continuita' tra tutti i punti o assenza di altri
rami. Servono continuazione in entrambi i versi e confronto dei residui.

Il passaggio del massimo da Q_FF a 1.02 Q_FF puo' rendere non differenziabile
M, ma il massimo di funzioni continue resta continuo. Uno scambio del punto
massimizzante da solo non implica un salto del valore o di g. Nel ramo g
puro, inoltre, M si cancella dal livello. Va distinto da un eventuale cambio
di ramo della soluzione o da errori della discretizzazione.

## 4. Test che separano davvero i problemi

1. **Equivalenza sul medesimo ingresso.** Ricalcolare g* a piena precisione
   dal seme attuale, usando proprio la bolla del passo. Impostare g=g*,
   G_DPASSO=1e9, storia del controllore vuota e limiti inattivi. Confrontare
   Gamma e poi, per una verifica integrale, du/dd/d0 in uscita dai due rami,
   prima del mixing. Il controllo di Gamma e' gia' passato; il confronto
   completo di Sigma non e' stato eseguito localmente.
2. **Esistenza numerica del punto fisso.** Misurare R=F(x*,d*)-x* su TUTTO
   lo stato, con scale fissate per le componenti reali/immaginarie e per d0,
   controllando separatamente le basse frequenze a kF, Z e M. Fare anche un
   passo diagnostico senza taglio per distinguere il residuo proiettato da
   quello delle equazioni grezze. Un residuo piccolo a d fisso, insieme
   all'identita' del punto 1, certifica il medesimo punto fisso discreto a g*.
3. **Stabilita'.** A g* FISSO per tutte le perturbazioni, stimare
   J_g v = [F_g(x*+epsilon v)-F_g(x*-epsilon v)]/(2 epsilon).
   Ripetere a piu' epsilon per separare errore di quadratura e non linearita',
   assicurandosi che ogni valutazione resti sopra il pavimento e con
   controllore inattivo. Usare Arnoldi/Jacobian-vector per gli autovalori
   dominanti, oppure seguire perturbazioni piccole e residui per piu' passi.
   Ricentrare g separatamente a ogni perturbazione misurerebbe un'altra mappa.
   Un singolo grande rapporto di norme non prova instabilita' asintotica:
   una mappa non normale puo' avere crescita transitoria.

Il test ALPHA=.05 contro .3 e' utile come esperimento esplorativo. Per un
autovalore REALE lambda=-15 la previsione del handout e' corretta: i fattori
sono .2 e -3.8, e la stabilita' richiede 0<alpha<.125. Ma lambda=-15 non e'
stato misurato. In generale occorre |1+alpha(lambda_j-1)|<1 per tutti i modi.
Per lambda complesso: Re(lambda)<1 e
alpha < 2*(1-Re(lambda))/|1-lambda|^2. Se Re(lambda)>=1, una miscela positiva
non e' strettamente contrattiva su quel modo.

Quindi un fallimento con alpha=.05 NON confuta l'ipotesi A; puo' essere ancora
troppo grande, il seme puo' non essere sufficientemente convergente, o il
transitorio puo' uscire dal bacino. Trenta passi non sono una soglia decisiva.
Per queste prove usare AA_M=0, STOP_TOL=0 e STOP_G=0, registrando residui
completi e d_lib. L'assenza di Anderson elimina il suo ruolo nel test, ma non
elimina automaticamente il taglio interno a passo.

Per riprodurre d entro una frazione eta sullo STESSO stato, il target deve
soddisfare |delta g| < 4pi*eta*d: per eta=1%, 1.26e-5 a d=1e-4 e 7.54e-7
a d=6e-6. La precisione numerica di M deve essere coerente con queste scale.
Questa e' una tolleranza per ricostruire il livello sullo stesso stato, diversa
dalla tolleranza esterna sulla radice lungo una famiglia completamente rilassata.

## 5. Schema raccomandato per gli sweep a g fissato

Usare il ciclo a d fisso come risolutore interno, e cercare esternamente

```text
y = ln d
phi(y) = g[x*(exp(y)), exp(y)] - g_target = 0.
```

Un Brent con intervallo a segni opposti, o una secante salvaguardata con
bisezione, mantiene d positiva e sfrutta la famiglia gia' osservata. Brent
richiede continuita' e segni opposti agli estremi; la sua garanzia non si
trasferisce a una funzione resa rumorosa da cicli interni non convergenti.
Riferimento: [documentazione ufficiale SciPy, brentq](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.brentq.html).

Per P=.45 e g_target=.0877, i dati del handout danno un intervallo iniziale
d in [2.2e-5, 1e-4], con g agli estremi circa .10396 e -.07758. E' un
intervallo da riconfermare sullo stato ricalcolato, non una soluzione gia'
certificata. Per ogni valutazione di phi:

- ripartire dallo stato convergente piu' vicino e azzerare la memoria Anderson
  quando cambia d; conservare la griglia e le quadrature;
- richiedere un residuo interno completo piccolo e una bolla sufficientemente
  stabile; se l'incertezza di phi copre lo zero, raffinare il ciclo interno
  prima di aggiornare il bracket;
- ricalcolare g sullo stato finale realmente salvato, non sull'ultimo log;
- alla radice verificare un passo a g richiesto senza controllore attivo,
  riportando residuo, d_lib e peso del taglio.

Si ottiene cosi' una soluzione a g fissato se esiste sul ramo seguito, anche
quando Picard a g fissato e' instabile. L'equivalenza riguarda anzitutto la
mappa discreta/proiettata effettivamente risolta. L'assenza di bracket non
dimostra da sola l'assenza fisica di soluzioni. Un Newton con ricerca di passo
sul sistema congiunto (x,d) e' una seconda opzione, piu' impegnativa; per i
dati presenti partirei dalla radice scalare in ln d.
