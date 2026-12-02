#!/bin/bash
# Quadro dello sweep a coupling fisso (radice in d, 19 nov 2026, v3).
# Critico di riferimento (M0.40poliKLn1120, e il suo lucchetto), poi per ogni P: lucchetto (cartella) e job attivi a quella P, tabella
# delle storie con g alla ricetta (radice_d.py; PRIMARIA = ultima esecuzione convergente con questa ricetta), ultime voci del registro
# (LANCIA / FATTO / DA_VERIFICARE / VERIFICATO / NON_VERIFICATO / FERMO / ERRORE), run in corso, dettagli dell'esito se c'e'.
# Uso, da test/ su ophfe1:  bash quadro_radice.sh      (SOLO=0.45 per una P della prima serie, SOLO=0.55_g50 per un'altra serie)
cd "$(dirname "$0")"
R=../out/report_20261103/mini_sct
coda=$(squeue -u "$USER" -h -o "%i %t %j %o" 2>/dev/null)
echo "=== coda: $(echo "$coda" | grep -c ' sct_poli ') sct_poli, $(echo "$coda" | grep -c ' radice ') radice"
ultima_es() { awk '/^== job [0-9]+ giro /{buf=""} {buf=buf $0 "\n"} END{printf "%s", buf}' "$1"; }
for C in "$R"/M*poliKLn1120.log; do                     # i critici di riferimento delle serie (uno per PC)
  [ -f "$C" ] || { echo "=== nessun critico di riferimento ancora"; break; }
  u=$(ultima_es "$C")
  echo "=== critico $(basename "$C" .log): $(echo "$u" | grep -c 'g ciclo') it nell'ultima esecuzione, ultimi g $(echo "$u" | grep -o 'g ciclo [-+0-9.]*' | tail -n 3 | awk '{printf "%s ", $3}')$(echo "$u" | grep -q 'convergenza:' && echo ' CONVERGENZA')"
done
echo "=== lucchetti dei critici: $(ls -d "$R"/radice_critico*.lock 2>/dev/null | xargs -r -n1 basename | tr '\n' ' ')"
Ps=$( (ls -d "$R"/radice_P*.lock "$R"/radice_P*.txt "$R"/radice_P*.log 2>/dev/null) | sed 's/.*radice_P//; s/\.\(lock\|txt\|log\)$//' | sort -u)
for P in $Ps; do
  [ -n "${SOLO:-}" ] && [ "$P" != "$SOLO" ] && continue
  attivi=$(echo "$coda" | grep -c "\.slurm ${P%%_*} ")      # P puo' avere il suffisso della serie (0.55_g50)
  echo; echo "=== P $P   lucchetto: $([ -d "$R/radice_P$P.lock" ] && echo si || echo no)   job attivi a questa P: $attivi"
  [ -d "$R/radice_P$P.lock" ] && [ "$attivi" = 0 ] && echo "   !! lucchetto senza job attivi: catena in attesa di un radice in coda, o morta (tail $R/radice_P$P.lock/info; logs/; poi rm -r $R/radice_P$P.lock)"
  [ -f "$R/radice_P$P.txt" ] && grep -v "^#" "$R/radice_P$P.txt" | cut -c1-160
  if [ -f "$R/radice_P$P.log" ]; then
    echo "   registro:"; tail -n 4 "$R/radice_P$P.log" | cut -c1-180 | sed 's/^/     /'
    ultima=$(grep " LANCIA \| inviato job \| DA_VERIFICARE \| VERIFICATO \| VERIFICATO_FS \| NON_VERIFICATO \| FERMO " "$R/radice_P$P.log" | tail -n 1)
    case "$ultima" in
      *"inviato job"*) st=$(echo "$ultima" | grep -o "M${P%%_*}poliD[^ :]*" | head -n 1); lg="$R/$st.log"
                       if [ -f "$lg" ]; then u=$(ultima_es "$lg")
                         echo "   in corso $st: $(echo "$u" | grep -c 'g ciclo') it, g log $(echo "$u" | grep -o 'g ciclo [-+0-9.]*' | tail -n 3 | awk '{printf "%s ", $3}')$(echo "$u" | grep -q 'convergenza:' && echo ' CONVERGENZA')"
                       else echo "   in coda $st"; fi ;;
      *DA_VERIFICARE*) echo "   verifica a NW 4480 in corso" ;;
      *VERIFICATO*)    [ -f "$R/radice_P$P.esito" ] && sed 's/^/   esito: /' "$R/radice_P$P.esito" | cut -c1-200 ;;
    esac
  fi
done
