#!/bin/bash
# Avvio dello sweep a COUPLING FISSO in Matsubara con la radice in d (19 nov 2026, v3).
#  1. il critico di riferimento: P 0.40, pin sul massimo, delta 1e-6, ricetta test/ricetta_poliD.env (NW 1120), storia
#     M0.40poliKLn1120 partita da M0.40poliKL; il suo g e' il bersaglio G di tutta la radice;
#  2. alla convergenza del critico parte da sola (RADICE_AVVIA) una catena per ogni P di PUNTI: radice.slurm -> run a d fisso ->
#     convergenza -> radice.slurm -> ...  finche' |g - G| < 1e-3 (FATTO -> DA_VERIFICARE: una iterazione a NW 4480 senza miscela, poi
#     VERIFICATO / NON_VERIFICATO col residuo completo) o FERMO.
# Se il critico e' gia' convergente con questa ricetta, le catene partono subito.
# Lucchetti (cartelle, presi con mkdir = atomico, TUTTI o nessuno): mini_sct/radice_P<P>.lock per ogni P, e radice_critico.lock se va
# lanciato il critico (lo toglie sct_poli.slurm quando il critico converge e le catene sono partite).  Se uno e' gia' preso non si lancia
# nulla: catena attiva (aspettare) o morta (bash quadro_radice.sh, poi rm -r della cartella).
# PUNTI: "P" oppure "P:d0" (d0 solo se a quella P non c'e' nessuna storia DI QUESTA SERIE: le storie delle altre serie servono solo
# come indizi, quindi senza d0 la catena parte estrapolando da quelle).
# Serie a coupling diverso (19 nov): PC = P del critico di riferimento (il coupling della serie e' g_c(PC), default 0.40) e RADICE_ID =
# nome della serie (obbligatorio se PC != 0.40): storie M<P>poliD<ID>_<d>, registri e lucchetti radice_P<P>_<ID>, critico
# M<PC>poliKLn1120 (partito da M<PC>poliKL).  Esempio:  PC=0.50 RADICE_ID=g50 PUNTI="0.52 0.55 0.60 ..." DRY=0 bash launch_radice.sh
# Uso, da test/ su ophfe1:  bash launch_radice.sh     poi     DRY=0 bash launch_radice.sh       Seguire: bash quadro_radice.sh
set -euo pipefail
cd "$(dirname "$0")"
PUNTI="${PUNTI:-0.42 0.45 0.50 0.55:2.4e-4 0.60 0.65:1e-3 0.70 0.75:3e-3 0.80 0.85:5.7e-3 0.90}"
PC="${PC:-0.40}"
RADICE_ID="${RADICE_ID:-}"
if [ "$PC" != 0.40 ] && [ -z "$RADICE_ID" ]; then echo "PC $PC diverso da 0.40: serve RADICE_ID (nome della serie)"; exit 1; fi
SFX="${RADICE_ID:+_$RADICE_ID}"
CRITICO="M${PC}poliKLn1120"
# tolleranza della radice sul coupling ALLA RICETTA (NW 1120): 5e-4, cosi' la verifica a NW 4480 (soglia 1e-3 sul bersaglio comune)
# ha margine: fra 1120 e 4480 il coupling degli stati si sposta di ~1e-4 rispetto a quello del critico (19 nov)
export RADICE_ID CRITICO TOL_RADICE="${TOL_RADICE:-5e-4}"
R=../out/report_20261103/mini_sct
mkdir -p logs
set -a; source ./ricetta_poliD.env; set +a
LKC="$R/radice_critico_M${PC}_${RICETTA_ID}.lock"       # lucchetto del CRITICO (stesso per tutte le serie con questo PC e questa ricetta)
for v in $RICETTA_UNSET RADICE RADICE_AVVIA VERIFICA_RADICE; do unset "$v"; done
# G_SERIE (26 nov): coupling della serie dato come numero (es. G_SERIE=-1.5), alla NW della ricetta: niente critico di riferimento
# (radice_d.py e verifica_radice.py lo leggono dall'ambiente, che le catene si passano con --export=ALL).  Serve RADICE_ID.
G_SERIE="${G_SERIE:-}"
if [ -n "$G_SERIE" ]; then
  [ -n "$RADICE_ID" ] || { echo "G_SERIE $G_SERIE: serve RADICE_ID (nome della serie)"; exit 1; }
  export G_SERIE
  pronto=1
  echo "ricetta $RICETTA_ID (NW $NW); bersaglio G = $G_SERIE fissato (nessun critico)"
  echo "serie '$RADICE_ID' (storie M<P>poliD${RADICE_ID}_<d>)"
else
  unset G_SERIE
  [ -f "$R/M${PC}poliKL.npz" ] || [ -f "$R/$CRITICO.npz" ] || { echo "manca lo stato critico di partenza $R/M${PC}poliKL.npz"; exit 1; }
  pronto=0
  if [ -f "$R/$CRITICO.log" ]; then
    ult=$(awk '/^== job [0-9]+ giro /{buf=""} {buf=buf $0 "\n"} END{printf "%s", buf}' "$R/$CRITICO.log")
    if echo "$ult" | head -n 1 | grep -q "RICETTA $RICETTA_ID" && echo "$ult" | grep -q "convergenza:"; then pronto=1; fi
  fi
  echo "ricetta $RICETTA_ID (NW $NW); critico $CRITICO: $([ $pronto = 1 ] && echo pronto || echo 'da far convergere (prima di tutto)')"
  echo "serie '${RADICE_ID:--}' (storie M<P>poliD${RADICE_ID:+${RADICE_ID}_}<d>), critico $CRITICO"
fi
echo "punti: $PUNTI   (tolleranza sul coupling alla ricetta: $TOL_RADICE)"
for c in $PUNTI; do P="${c%%:*}"; [[ "$P" =~ ^0\.[0-9]{2,}$ ]] || { echo "P '$P': scrivila con almeno due decimali (0.50, 0.475): e' anche il nome delle storie"; exit 1; }; done
occupati=""
for c in $PUNTI; do P="${c%%:*}"; if [ -e "$R/radice_P$P$SFX.lock" ]; then occupati="$occupati P$P"; fi; done
if [ $pronto = 0 ] && [ -e "$LKC" ]; then occupati="$occupati critico(M${PC}, forse lanciato da un'altra serie: aspetta che converga)"; fi
if [ -n "$occupati" ]; then echo "lucchetti gia' presi:$occupati -> non lancio niente (bash quadro_radice.sh)"; exit 1; fi
if [ "${DRY:-1}" = 1 ]; then echo "(a vuoto: DRY=0 per lanciare)"; exit 0; fi

# --- lucchetti: tutti o nessuno ---
presi=()
rilascia() { for x in ${presi[@]+"${presi[@]}"}; do rm -rf "$x"; done; }
prendi() { if mkdir "$1" 2>/dev/null; then presi+=("$1"); echo "$(date '+%F %H:%M') preso da launch_radice.sh (PUNTI: $PUNTI)" > "$1/info"; else echo "lucchetto $1 preso nel frattempo: annullo"; rilascia; exit 1; fi; }
[ $pronto = 0 ] && prendi "$LKC"
for c in $PUNTI; do prendi "$R/radice_P${c%%:*}$SFX.lock"; done

if [ $pronto = 1 ]; then
  for c in $PUNTI; do
    IFS=: read -r P d0 <<< "$c"
    if jid=$(sbatch --parsable --partition=m1,m2,m3,m4,m5,m6,m7 --job-name=radice --export=ALL radice.slurm "$P" ${d0:+"$d0"}); then
      echo "  P $P: radice job $jid"; echo "$(date '+%F %H:%M') radice job $jid" >> "$R/radice_P$P$SFX.lock/info"
    else
      echo "  P $P: ERRORE sbatch, tolgo il suo lucchetto"; rm -rf "$R/radice_P$P$SFX.lock"
    fi
  done
else
  export RADICE_AVVIA="$PUNTI"
  if jid=$(sbatch --parsable --partition=m1,m2,m3,m4,m5,m6,m7 --job-name=sct_poli --export=ALL,DELTA=1e-6,ALPHA=0.5,CATENA=0 \
             sct_poli.slurm "$PC" "out/report_20261103/mini_sct/M${PC}poliKL.npz" poliKLn1120); then
    echo "critico: job $jid (alla convergenza partono le catene)"; echo "$(date '+%F %H:%M') critico job $jid" >> "$LKC/info"
  else
    echo "ERRORE sbatch del critico: tolgo tutti i lucchetti"; rilascia; exit 1
  fi
fi
echo "seguire con:  bash quadro_radice.sh"
