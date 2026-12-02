#!/usr/bin/env python3
"""Passo successivo della spazzata in P a g fisso (18 nov 2026, freq_reali).
Legge le run out/P*_<SUFFISSO> gia' fatte, prende per ognuna l'ultima distanza dalla criticita' d = shift - max ReGamma^-1
(riga "DISTANZA: d=" di loop.log) e decide la P successiva scendendo verso la linea critica senza attraversarla:
  - prima le P della lista LADDER_PLIST (lontano dalla linea, P fisse), purche' non oltre l'80% della distanza da P_c;
  - un solo punto e lista finita: P - PASSO0;
  - due o piu': retta d(P) sugli ultimi due punti -> P_c stimata; la P nuova dimezza la distanza da P_c (d circa meta'),
    con il passo fra PASSO_MIN e PASSO_MAX e mai oltre l'80% della distanza da P_c;
  - fine quando l'ultimo d < D_STOP (default 3e-4, cioe' Delta g ~ 4e-3) (abbastanza vicini: P_c si estrapola) o la P nuova scende sotto P_MIN.
Stampa "NEXT <P>" oppure "FINE <motivo>", piu' una riga di riepilogo con P_c stimata.
Uso (dalla radice di freq_reali): python3 test/scaletta_g.py SUFFISSO [--d-stop 1e-4] [--passo0 0.05] ..."""
import argparse
import glob
import os
import re

ap = argparse.ArgumentParser()
ap.add_argument("suffisso")
ap.add_argument("--out", default="out")
ap.add_argument("--d-stop", type=float, default=float(os.environ.get("LADDER_DSTOP", "3e-4")))
ap.add_argument("--passo0", type=float, default=float(os.environ.get("LADDER_STEP0", "0.05")))
ap.add_argument("--passo-min", type=float, default=float(os.environ.get("LADDER_STEPMIN", "0.002")))
ap.add_argument("--passo-max", type=float, default=float(os.environ.get("LADDER_STEPMAX", "0.05")))
ap.add_argument("--frazione", type=float, default=float(os.environ.get("LADDER_FRAC", "0.5")))
ap.add_argument("--p-min", type=float, default=float(os.environ.get("LADDER_PMIN", "0.05")))
ap.add_argument("--lista", default=os.environ.get("LADDER_PLIST", ""),
                help="P fisse da fare scendendo (es. '0.80 0.70 0.60 0.50 0.45'); finite queste, passo adattivo verso P_c")
a = ap.parse_args()

punti = []
for d in glob.glob(os.path.join(a.out, f"P0p*_{a.suffisso}")):
    m = re.match(r"P0p(\d+)_", os.path.basename(d))
    ll = os.path.join(d, "loop.log")
    if not m or not os.path.exists(ll):
        continue
    ds = re.findall(r"DISTANZA: d=([-+0-9.eE]+)", open(ll).read())
    if ds:
        punti.append((float("0." + m.group(1)), float(ds[-1]), os.path.exists(os.path.join(d, "CONVERGED"))))
punti.sort(reverse=True)
print("punti (P, d, convergenza): " + ", ".join(f"({p:.3f}, {d:+.3e}, {'si' if c else 'no'})" for p, d, c in punti))
if not punti:
    print("FINE nessun punto con DISTANZA nel loop.log")
    raise SystemExit
P2, d2, _ = punti[-1]
if d2 < a.d_stop:
    print(f"FINE d = {d2:+.3e} sotto D_STOP {a.d_stop:g} a P = {P2:.3f}")
    raise SystemExit
if len(punti) == 1:
    nuovo, pc = P2 - a.passo0, float("nan")
else:
    P1, d1, _ = punti[-2]
    s = (d1 - d2) / (P1 - P2)
    if s <= 0:
        nuovo, pc = P2 - a.passo_min, float("nan")
        print(f"attenzione: d non scende con P ({d1:+.3e} -> {d2:+.3e}), passo minimo")
    else:
        pc = P2 - d2 / s
        # mai oltre la P_c stimata: al massimo l'80% della distanza, anche quando meta' distanza e' sotto PASSO_MIN
        passo = min(max(a.frazione * (P2 - pc), a.passo_min), 0.8 * (P2 - pc), a.passo_max)
        nuovo = P2 - passo
lista = sorted((float(x) for x in a.lista.split()), reverse=True)
cand = [x for x in lista if x < P2 - 1e-6]
if cand:
    x = cand[0]
    # la P fissa della lista si prende se non si avvicina alla P_c stimata piu' dell'80% della distanza
    if pc != pc or x > P2 - 0.8 * (P2 - pc):
        nuovo = x
    else:
        print(f"P {x:.4f} della lista troppo vicina alla P_c stimata: passo adattivo")
print(f"P_c stimata {pc:.4f}" if pc == pc else "P_c stimata: servono due punti")
nuovo = round(nuovo, 4)
if nuovo < a.p_min:
    print(f"FINE P nuova {nuovo:.3f} sotto P_MIN {a.p_min:g}")
else:
    print(f"NEXT {nuovo:.4f}".rstrip("0"))
