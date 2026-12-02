#!/usr/bin/env python3
"""Quadro di tutto cio' che gira e benchmark Matsubara contro pipeline.  Va lanciato da test/ (bash quadro.sh).
FERMA = |D uscita - D ingresso| < 0.3% D  e  cupola cambiata meno di 1e-5 nelle ultime 3 iterazioni."""
import glob, os, re, subprocess, time
import numpy as np

R = os.environ.get("QUADRO_R", "../out/report_20261103/mini_sct")
OUT = os.environ.get("QUADRO_OUT", "../out")
BASSE = ["0.05", "0.10", "0.15", "0.20", "0.25", "0.30", "0.35", "0.40", "0.45", "0.50", "0.55", "0.60"]
ALTE = ["0.65", "0.70", "0.75", "0.80", "0.85", "0.90", "0.95", "0.97"]


def cmd(a, env=None):
    try:
        return subprocess.run(a, capture_output=True, text=True, env=env, timeout=120).stdout
    except Exception:
        return ""


def leggi(tag):
    f = f"{R}/{tag}.log"
    if not os.path.exists(f):
        return None
    t = open(f, errors="ignore").read()
    c = re.findall(r"\] cupola ([-\d.]+)e-5 a ([\d.]+) Q_FF, D ([\d.]+)", t)
    u = re.findall(r"uscita D ([\d.]+)", t)
    z = re.findall(r"W<0 tagliata: frazione nodi up ([\d.]+) dn ([\d.]+)", t)
    fin = re.findall(r"Traceback|Error", t)
    if not c:
        return dict(n=0, err=bool(fin), agg=(time.time() - os.path.getmtime(f)) / 60)
    cup = [float(x[0]) for x in c]
    return dict(n=len(c), cup=cup, x=[float(x[1]) for x in c], d=[float(x[2]) for x in c], u=[float(x) for x in u], z=z, err=bool(fin), agg=(time.time() - os.path.getmtime(f)) / 60)


LOCALE = {}


def g_sk():
    g = {}
    for fn in ("g_SK.txt", "linea_SK.txt"):
        if not os.path.exists(f"{R}/{fn}"):
            continue
        tag = None
        for l in open(f"{R}/{fn}", errors="ignore"):
            if l.startswith("== "):
                tag = l[3:].strip()
            m = re.match(r"P ([\d.]+): .*pin max Q/Q_FF ([\d.]+) shift \S+ g ([-+][\d.]+)", l)
            if not m:
                continue
            P = f"{float(m.group(1)):.2f}"
            if fn == "linea_SK.txt" or re.fullmatch(r"SK[\d.]+_max", tag or ""):
                g[P] = float(m.group(3))
            elif re.fullmatch(r"P[\d.]+_max", tag or ""):
                LOCALE[P] = float(m.group(3))
    return g


def pipeline(famiglia):
    t = cmd(["bash", "status.sh"], env=dict(os.environ, STATUS_GLOB=f"out/P0p*_{famiglia}/loop.log"))
    o, run = {}, None
    for l in t.splitlines():
        m = re.match(r"--- (P0p(\d+)_\S+) ---", l)
        if m:
            run = (m.group(1), f"{float('0.' + m.group(2)):.2f}")
            continue
        m = re.match(r"\s+(\d+)\s+[\d.]+\s+[-+\d.]+\s+([-+\d.]+)\s+([\d.]+)", l)
        if m and run:
            gs = o.get(run[1], {}).get("gs", []) + [float(m.group(2))]
            o[run[1]] = dict(run=run[0], it=int(m.group(1)), g=float(m.group(2)), Q=float(m.group(3)), gs=gs)
    for P, v in o.items():
        fs = sorted(glob.glob(f"{OUT}/{v['run']}/iter*/pairbuild/pair/pair_gamma_table.npz"))
        p = float(P)
        qff = (1 + p) ** 0.5 - (1 - p) ** 0.5
        v["x"] = v["Q"] / qff
        if fs:
            z = np.load(fs[-1], allow_pickle=True)
            q, w = np.asarray(z["q"]), np.asarray(z["omega"])
            r = np.asarray(z["ReInvGamma"])[:, int(np.argmin(np.abs(w)))]
            s = np.argsort(q)
            q, r = q[s], r[s]
            x = q / qff
            k = (x > 1.0005) & (x < 1.3)
            i = np.flatnonzero(k)[int(np.argmax(r[k]))]
            v["cup"], v["xc"] = 1e5 * (r[i] - np.interp(qff, q, r)), x[i]
    return o


print("=== CODA")
coda = cmd(["squeue", "-u", os.environ.get("USER", ""), "-h", "-o", "%i|%j|%t|%M|%L|%o"])
attivi = {}
mats_coda = set()
ignoti = False
for l in coda.splitlines():
    p = l.split("|")
    if len(p) < 6:
        continue
    ar = re.findall(r"\b0\.\d\d\b", p[5]) if "sct_linea" in p[5] else []
    for P in ar:
        attivi[P] = p[2]
    ignoti = ignoti or (p[1] == "sct_linea" and not ar)
    am = [" ".join(x.split()) for x in re.findall(r"sct_mats\.slurm\s+(\S+(?:\s+\S+)?)", p[5])]
    mats_coda.update(am)
    print(f"  {p[0]:>8} {p[1]:<20} {p[2]:<3} {p[3]:>10} resta {p[4]:>10}  {' '.join(ar + am)}")

def linea_m(suf=""):
    gm = {}
    if os.path.exists(f"{R}/linea_M{suf}.txt"):
        for l in open(f"{R}/linea_M{suf}.txt", errors="ignore"):
            m = re.match(r"P ([\d.]+): .*pin max Q/Q_FF ([\d.]+) shift \S+ g ([-+][\d.]+)", l)
            if m:
                gm[f"{float(m.group(1)):.2f}"] = float(m.group(3))
    return gm


# Riferimenti per leggere la linea: pipeline a pin sul massimo (valori al 5 nov) e NSCT, ramo g > 0 (test/data/nsct_critical_line.txt)
G_PIPE = {"0.10": -2.448, "0.20": -1.412, "0.40": 0.113, "0.50": 0.442, "0.65": 0.840, "0.70": 1.002, "0.75": 1.148, "0.80": 1.370, "0.85": 1.528, "0.90": 1.694, "0.95": 1.936, "0.97": 1.990}
_fn = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "nsct_critical_line.txt")
_ns = np.loadtxt(_fn) if os.path.exists(_fn) else np.full((1, 4), np.nan)
_ns = _ns[_ns[:, 2] > 0]
_ns = _ns[np.argsort(_ns[:, 3])]


def g_nsct(P):
    return float(np.interp(float(P), _ns[:, 3], _ns[:, 2], left=np.nan)) if _ns.size else float("nan")


print("\n=== LINEA MATSUBARA CON Sigma CORRETTA (M<P>, launch_mats.sh).  g ciclo = griglie del ciclo, per la deriva; g fine = quello da usare.  INTERROTTA = non in coda, nessun esito")
_SUF = ("", "p", "d4", "d5", "d45", "d45b", "d43", "f2", "f4", "w", "w2", "w3", "d4w", "n1", "n2")
_gm = {s_: linea_m(s_) for s_ in _SUF}
_prima = True
for P, _s in [(p_, s_) for p_ in BASSE + ALTE for s_ in _SUF]:
    v = leggi(f"M{P}{_s}")
    if v is None or not v["n"]:
        continue
    if _prima:
        print("   P     it  cupola  Q*/Q_FF  D ingr   D usc   |dD|/D   g ciclo  dg/it     g fine  g pipe  g NSCT  W<0 up/dn   stato        agg.")
        _prima = False
    t = open(f"{R}/M{P}{_s}.log", errors="ignore").read()
    gc = [float(x) for x in re.findall(r"g ciclo ([-+][\d.]+)", t)]
    pend = (gc[-1] - gc[-4]) / 3 if len(gc) >= 4 else float("nan")
    du = v["u"][-1] if v["u"] else float("nan")
    z = v["z"][-1] if v["z"] else ("nan", "nan")
    st = "FERMA" if re.search(r"convergenza:|: convergenza$", t[-600:], re.M) else "CORRE VIA" if "catena fermata" in t[-300:] and "oltre" in t[-300:] else "NON CONV" if "catena fermata" in t[-300:] else "ERRORE" if v["err"] else "gira" if f"{P} {_s}".strip() in mats_coda else "INTERROTTA"
    print(f"  {P}{_s:2s}{v['n']:4d} {v['cup'][-1]:7.1f} {v['x'][-1]:8.4f} {v['d'][-1]:7.3f} {du:7.3f} {abs(du - v['d'][-1]) / v['d'][-1]:8.4f} {gc[-1] if gc else float('nan'):+9.4f} {pend:+7.4f} {_gm[_s].get(P, float('nan')):+9.4f} {G_PIPE.get(P, float('nan')):+7.3f} {g_nsct(P):+7.3f}  {z[0]}/{z[1]}  {st:10s} {v['agg']:6.0f} min fa")

print("\n=== MATSUBARA, pin sul massimo: Sigma(k, iw).  FERMA = D ingresso = uscita entro 0.3% e cupola cambiata < 1e-5 in 3 iterazioni")
print("   P     it  cupola  Q*/Q_FF  Q* 3it fa   D ingr   D usc   |dD|/D  dcup(3it)     g    stato        agg.")
g = g_sk()
stato = {}
for P in BASSE + ALTE:
    v = leggi(f"SK{P}_max")
    if v is None or v["n"] == 0:
        s = "ERRORE" if v and v["err"] else ("in coda/gira" if P in attivi else "non lanciata")
        stato[P] = "assente"
        print(f"  {P}   {'':58} {g.get(P, float('nan')):+8.4f}  {s}")
        continue
    din, dou = v["d"][-1], v["u"][-1] if v["u"] else float("nan")
    rel = abs(dou - din) / din
    dc = abs(v["cup"][-1] - v["cup"][max(0, v["n"] - 4)]) if v["n"] >= 4 else float("inf")
    fer = rel < 0.003 and dc < 1.0
    stato[P] = "ferma" if fer else "corso"
    s = "FERMA" if fer else ("gira" if P in attivi and attivi[P] == "R" else ("in coda" if P in attivi else "NON ferma"))
    if v["x"][-1] < 0.6:
        s = "Q ~ 0" if v["x"][-1] < 0.1 else "BORDO finestra"
        if not fer:
            stato[P] = "corso"
    if din > 3:                                  # D enorme: il ciclo corre via, non e' uno stato fisico anche se D ingresso = uscita
        s = "CORRE VIA"
        stato[P] = "scartato"
    print(f"  {P}  {v['n']:4d} {v['cup'][-1]:7.1f}  {v['x'][-1]:7.4f}  {v['x'][max(0, v['n'] - 4)]:7.4f}   {din:7.4f} {dou:7.4f}  {rel:6.3f}  {dc:7.1f}  {g.get(P, float('nan')):+8.4f}  {s:<12} {v['agg']:5.0f} min fa")

print("\n=== PARTENZE DIVERSE e PIN A Q_FF (P=0.20): ultime iterazioni")
for tag in ("SK0.20_f01", "SK0.20_f1", "SK0.20_qff"):
    v = leggi(tag)
    if not v or not v["n"]:
        print(f"  {tag}: niente")
        continue
    print(f"  {tag}: {v['n']} it, {v['agg']:.0f} min fa | cupola " + " ".join(f"{c:.1f}" for c in v["cup"][-8:]) + " | Q* " + " ".join(f"{x:.4f}" for x in v["x"][-8:]))
    print(f"      D " + " ".join(f"{d:.4f}" for d in v["d"][-8:]) + (" | W<0 tagliata up " + " ".join(a for a, b in v["z"][-8:]) if v["z"] else ""))
if os.path.exists(f"{R}/g_qff.txt"):
    print("   " + open(f"{R}/g_qff.txt").read().strip().splitlines()[-1][:120])

print("\n=== BENCHMARK Matsubara contro pipeline (pin sul massimo)")
print("   P    g SK      g L6tM  (it)    dg     | cupola SK  L6tM | Q*/Q_FF SK   L6tM  | g a Sigma locale")
pm = pipeline("L6tM")
for P in BASSE:
    v = leggi(f"SK{P}_max")
    w = pm.get(P)
    if (v is None or not v["n"]) and not w:
        continue
    gs, gm = g.get(P, float("nan")), w["g"] if w else float("nan")
    print(f"  {P} {gs:+8.4f}  {gm:+8.4f} ({w['it'] if w else 0:3d}) {gs - gm:+7.4f}  | {v['cup'][-1] if v and v['n'] else float('nan'):8.1f} {w.get('cup', float('nan')) if w else float('nan'):6.1f} | {v['x'][-1] if v and v['n'] else float('nan'):8.4f} {w.get('xc', float('nan')) if w else float('nan'):8.4f}  | {LOCALE.get(P, float('nan')):+8.4f}")

print("\n=== LINEA A CONVERGENZA: pipeline tag lin (pin sul massimo, launch_linea.sh).  dg/it = pendenza sulle ultime 4 iterazioni; Mats = ciclo Matsubara")
pl = pipeline("lin")
if pl:
    print("   P     it       g     dg/it   Q*/Q_FF  cupola |  g Mats   Mats-lin")
for P in sorted(pl):
    w = pl[P]
    gs = w["gs"][-4:]
    pend = (gs[-1] - gs[0]) / (len(gs) - 1) if len(gs) > 1 else float("nan")
    gm = g.get(P, float("nan"))
    print(f"  {P} {w['it']:4d} {w['g']:+8.4f} {pend:+8.4f} {w.get('x', float('nan')):8.4f} {w.get('cup', float('nan')):7.1f} | {gm:+8.4f} {gm - w['g']:+8.4f}")

print("\n=== ALTRE PIPELINE A PIN SUL MASSIMO DA SEME STRETTO (L6tF)")
for P, w in pipeline("L6tF").items():
    print(f"  {P} {w['run']} it{w['it']} g {w['g']:+.4f} cupola {w.get('cup', float('nan')):.1f} a {w.get('xc', float('nan')):.4f}")

print("\n=== DA FAR CONVERGERE")
if ignoti:
    print("  ATTENZIONE: squeue non mostra i P delle spazzate: guarda la colonna agg. e non rilanciare un P aggiornato da pochi minuti")
da = [P for P in BASSE if stato.get(P) != "ferma" and P not in attivi]
dh = [P for P in ALTE if stato.get(P) not in ("ferma", "scartato") and P not in attivi]
print("  gia' ferme: " + (" ".join(P for P in BASSE + ALTE if stato.get(P) == "ferma") or "nessuna"))
print("  scartate, il ciclo corre via: " + (" ".join(P for P in BASSE + ALTE if stato.get(P) == "scartato") or "nessuna"))
print("  in coda o in corso: " + (" ".join(sorted(attivi)) or "nessuna"))
if da:
    print(f"  fino a 0.60:  sbatch --partition=m1,m2,m3,m4,m5,m6,m7 --export=ALL,STOP_TOL=0.001,NIT=60 sct_linea.slurm {' '.join(da)}")
if dh:
    print(f"  alta P: bash launch_alta.sh continua   (P non ferme: {' '.join(dh)})")
