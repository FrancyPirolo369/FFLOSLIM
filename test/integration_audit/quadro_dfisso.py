#!/usr/bin/env python3
"""Quadro delle storie Matsubara a distanza fissata (M<P>poliD<d>, 18 nov 2026): per ogni P una riga per d con iterazioni, g
dell'ultimo passo, quanto si muove ancora g (ultimi 3 passi), D, Z a k_F, stato; poi il d* che da' il g voluto (interpolazione
lineare di g in ln d fra i due d che lo racchiudono; "provvisorio" se una delle due storie non e' ferma).
Uso (da test/, col venv):  python3 integration_audit/quadro_dfisso.py      variabili: G (default 0.0877), QUADRO_SOLO (regex sul nome)"""
import glob
import os
import re
import subprocess

R = "../out/report_20261103/mini_sct"
G = float(os.environ.get("G", "0.0877"))
SOLO = os.environ.get("QUADRO_SOLO", "")
F = r"([-+]?[\d.]+(?:e[-+]?\d+)?)"
RIGA = re.compile(r"\[M([\d.]+)poliD([\dp]+)em(\d+) it(\d+)\] cupola " + F + r"e-5 a " + F + r" Q_FF, D " + F + r" -> " + F + r", g ciclo " + F)
ZETA = re.compile(r"Z\(w 1e-6,1e-4,1e-2\) up " + F + "/" + F + "/" + F + r" m\* " + F + " dn " + F + "/" + F + "/" + F)

try:
    q = subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "-h", "-n", "sct_poli", "-o", "%i %t"], capture_output=True, text=True).stdout.split("\n")
    stati = dict(x.split() for x in q if x.strip())
except Exception:
    stati = {}
print(f"=== CODA sct_poli: {sum(v == 'R' for v in stati.values())} in esecuzione, {sum(v == 'PD' for v in stati.values())} in attesa")

storie = {}
for f in sorted(glob.glob(f"{R}/M0.*poliD*.log")):
    nome = os.path.basename(f)[:-4]
    if SOLO and not re.search(SOLO, nome):
        continue
    t = open(f, errors="ignore").read()
    righe = list(RIGA.finditer(t))
    jobs = re.findall(r"== job (\d+)", t)
    job = jobs[-1] if jobs else "-"
    m = re.match(r"M([\d.]+)poliD([\dp]+)em(\d+)", nome)
    P, d = float(m.group(1)), float(m.group(2).replace("p", ".") + "e-" + m.group(3))
    x = dict(nome=nome, d=d, it=len(righe), job=job, conv="convergenza:" in t, stato=stati.get(job, ""))
    if righe:
        gs = [float(r.group(9)) for r in righe]
        last = righe[-1]
        x.update(g=gs[-1], dg=(max(gs[-3:]) - min(gs[-3:])) if len(gs) >= 3 else float("nan"), D=float(last.group(8)))
        riga_tutta = t[last.start():t.find("\n", last.start())]
        z = ZETA.search(riga_tutta)
        if z:
            x.update(zup=float(z.group(1)), zdn=float(z.group(5)))
    storie.setdefault(P, []).append(x)

for P in sorted(storie):
    print(f"\n=== P {P:.2f}")
    print("      d        it    g ultimo   |dg| 3it    D       Z_up(1e-6)  Z_dn(1e-6)   stato")
    xs = sorted(storie[P], key=lambda x: x["d"])
    for x in xs:
        st = "CONVERGENZA" if x["conv"] else ({"R": "in esecuzione", "PD": "in attesa"}.get(x["stato"], "ferma (non in coda)") if x["it"] else "in attesa")
        if "g" in x:
            print(f"   {x['d']:8.1e}  {x['it']:4d}  {x['g']:+9.5f}   {x['dg']:8.1e}  {x['D']:.4f}  {x.get('zup', float('nan')):10.4f}  {x.get('zdn', float('nan')):10.4f}   {st}  (job {x['job']})")
        else:
            print(f"   {x['d']:8.1e}     0        -          -         -           -           -     {st}  (job {x['job']})")
    ok = [x for x in xs if "g" in x]
    # g cala al crescere di d: cerco la coppia di d vicini che racchiude G
    fatto = False
    for a, b in zip(ok[:-1], ok[1:]):
        if (a["g"] - G) * (b["g"] - G) <= 0 and a["g"] != b["g"]:
            t = (G - a["g"]) / (b["g"] - a["g"])
            ds = a["d"] * (b["d"] / a["d"]) ** t                      # lineare in ln d
            prov = "" if (a["conv"] and b["conv"]) else "  (provvisorio: non tutte ferme)"
            print(f"   -> g = {G:g} a d* ~ {ds:.2e}, fra d {a['d']:.0e} (g {a['g']:+.4f}) e d {b['d']:.0e} (g {b['g']:+.4f}){prov}")
            fatto = True
    if not fatto and ok:
        lato = "sotto il d piu' piccolo" if ok[0]["g"] < G else "sopra il d piu' grande" if ok[-1]["g"] > G else "?"
        print(f"   -> g = {G:g} non ancora racchiuso: d* {lato} (g da {ok[0]['g']:+.4f} a d {ok[0]['d']:.0e} a {ok[-1]['g']:+.4f} a d {ok[-1]['d']:.0e})")
