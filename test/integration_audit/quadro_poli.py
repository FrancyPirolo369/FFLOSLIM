#!/usr/bin/env python3
"""Quadro dei soli run del ciclo nuovo sct_poli (M<P>poli*, launch_poli.sh).  Va lanciato da test/ (bash quadro_poli.sh).
Per ogni storia: iterazioni, cupola e Q*, D ingresso -> uscita, g del ciclo e sua pendenza, densita' n/lib entro kF + KR,
frazione W<0 tagliata, tempi; confronto con la storia vecchia (sct_radiale, M<P>w3 o M<P>w) e con la pipeline in frequenze reali.
FERMA = il ciclo ha scritto 'convergenza:' (|D uscita - D ingresso| < STOP_TOL D e |passo di g| < STOP_G)."""
import glob, os, re, subprocess, time

R = os.environ.get("QUADRO_R", "../out/report_20261103/mini_sct")
SOLO = os.environ.get("QUADRO_SOLO", "")              # regex sul nome della storia / del log occ: mostra solo quelle (es. "pT|0.30|_q")
F = r"([-+]?(?:\d+\.?\d*(?:e[-+]?\d+)?|nan|inf))"
RIGA = re.compile(r"\[(\S+) it(\d+)\] cupola " + F + r"e-5 a " + F + r" Q_FF, D " + F + r" -> " + F + r", g ciclo " + F
                  + r"(?: passo " + F + r")? \| tempi Pi " + F + r" Sigma " + F + r" s \| lambda0 " + F + " " + F
                  + r" \| n/lib \(k <= kF\+KR\) up " + F + r" dn " + F + r" \| W<0 up " + F + r" dn " + F
                  + r"(?: \| Tan k_c " + F + r": n/lib up " + F + r" dn " + F + r" C up " + F + r" dn " + F
                  + r" R\(0.75,1,1.25 k_c\) up " + F + "/" + F + "/" + F + r" dn " + F + "/" + F + "/" + F + ")?"
                  + r"(?: \| fedele k_x " + F + " K_MAX " + F + r": n/lib up " + F + r" dn " + F + r" R\(4,8,12," + F + r"\) up "
                  + F + "/" + F + "/" + F + "/" + F + r" dn " + F + "/" + F + "/" + F + "/" + F + r" \(" + F + r" s\))?")
# pipeline in frequenze reali, pin sul massimo (valori al 5 nov, come quadro.py)
G_PIPE = {"0.10": -2.448, "0.20": -1.412, "0.40": 0.113, "0.50": 0.442, "0.65": 0.840, "0.70": 1.002, "0.75": 1.148, "0.80": 1.370,
          "0.85": 1.528, "0.90": 1.694, "0.95": 1.936, "0.97": 1.990}


def cmd(a):
    try:
        return subprocess.run(a, capture_output=True, text=True, timeout=60).stdout
    except Exception:
        return ""


def g_vecchio(P):
    """storia vecchia (sct_radiale): ultimo 'g ciclo' di M<P>w3 (o M<P>w) e 'g fine' da linea_Mw3.txt (o linea_Mw.txt)"""
    gc, gf, suf = float("nan"), float("nan"), ""
    for s in ("w3", "w"):
        f = f"{R}/M{P}{s}.log"
        if os.path.exists(f):
            v = re.findall(r"g ciclo ([-+][\d.]+)", open(f, errors="ignore").read())
            if v:
                gc, suf = float(v[-1]), s
                break
    for s in ([suf] if suf else []) + ["w3", "w"]:
        f = f"{R}/linea_M{s}.txt"
        if not os.path.exists(f):
            continue
        for l in open(f, errors="ignore"):
            m = re.match(r"P ([\d.]+): .*pin max Q/Q_FF [\d.]+ shift \S+ g ([-+][\d.]+)", l)
            if m and abs(float(m.group(1)) - float(P)) < 1e-6:
                gf = float(m.group(2))
        if gf == gf:
            break
    return gc, gf, suf


def dens(r):
    """n/lib: occupazione fedele fino a 16 se la riga la porta (F + piattezza di R fra k 8 e 16 per specie), altrimenti con la coda di
    Tan (T + piattezza di R per specie), altrimenti entro kF + KR (*)"""
    piatto = lambda a: max(a) / min(a) if min(a) > 0 else float("nan")
    if len(r) > 29 and r[29] != "":
        ru, rd = [float(v) for v in r[33:36]], [float(v) for v in r[37:40]]
        return f"  {float(r[29]):7.4f} {float(r[30]):7.4f}F R {piatto(ru):4.2f} {piatto(rd):4.2f}"
    if r[16] == "":
        return f"  {float(r[12]):7.4f} {float(r[13]):7.4f}*           "
    ru, rd = [float(v) for v in r[21:24]], [float(v) for v in r[24:27]]
    return f"  {float(r[17]):7.4f} {float(r[18]):7.4f}T R {piatto(ru):4.2f} {piatto(rd):4.2f}"


print("=== CODA (sct_poli = ciclo, coda = diagnostica: occ / vest / tan / sigma / gamma)")
coda = cmd(["squeue", "-u", os.environ.get("USER", ""), "-h", "-o", "%i|%j|%t|%M|%L|%o"])
in_coda, occ_coda = {}, {}
for l in coda.splitlines():
    p = l.split("|")
    if len(p) >= 6 and "coda.slurm" in p[5]:
        a = p[5].split()
        j = next((i for i, x in enumerate(a) if x.endswith("coda.slurm")), None)
        modo, stati = (a[j + 1], a[j + 2:]) if j is not None and len(a) > j + 1 else ("?", [])
        for s in stati:
            occ_coda[s] = "gira" if p[2] == "R" else "in coda"
        in_coda[f"coda {p[0]}"] = "x"
        print(f"  {p[0]:>8} {p[2]:<3} {p[3]:>10} resta {p[4]:>10}   coda {modo} {' '.join(stati)}")
        continue
    if len(p) < 6 or "sct_poli" not in p[1] + p[5]:
        continue
    a = p[5].split()
    j = next((i for i, x in enumerate(a) if x.endswith("sct_poli.slurm")), None)
    P = a[j + 1] if j is not None and len(a) > j + 1 else "?"
    suf = a[j + 3] if j is not None and len(a) > j + 3 else "poli"
    in_coda[f"M{P}{suf}"] = "gira" if p[2] == "R" else "in coda"
    print(f"  {p[0]:>8} {p[2]:<3} {p[3]:>10} resta {p[4]:>10}   M{P}{suf}")
if not in_coda:
    print("  nessun job sct_poli o coda in coda")

# storie del ciclo sct_poli: M<P>poli* e le prove a un passo M<P>pT* (non i log vecchi di sct_radiale, M<P>w, M<P>f2, ...)
logs = sorted(glob.glob(f"{R}/M0.[0-9][0-9]poli*.log") + glob.glob(f"{R}/M0.[0-9][0-9]pT*.log"),
              key=lambda f: (re.sub(r"M0\.\d\d", "", os.path.basename(f)), f))
print("\n=== CICLO sct_poli (pin sul massimo).  it = iterazioni totali (tutti i giri della catena); dg/it = media degli ultimi 3 passi;"
      "\n    g vecchio = sct_radiale stessa griglia (ultimo g ciclo / g fine); n/lib = densita' (1 = Luttinger): con la coda di Tan"
      "\n    C/(k^2 + a0/2)^2 attaccata a k_c (T, R piatto = R max/min fra 0.75 e 1.25 k_c vicino a 1), altrimenti entro kF + KR (*);"
      "\n    F = occupazione fedele fino a k 16 (buche autoconsistenti, occupazione.py), R piatto = R max/min fra k 8 e 16")
print("   storia        it giro  cupola Q*/Q_FF   D ingr ->  D usc  |dD|/D   g ciclo    dg/it  | g vecchio  g fine  g pipe |"
      "  n/lib up    dn   R piatto  | W<0 up   dn | s/it  stato       agg.")
suf_prec = None
for f in logs:
    tag = os.path.basename(f)[:-4]
    if SOLO and not re.search(SOLO, tag):
        continue
    P, suf = tag[1:5], tag[5:]
    if suf.endswith(("_prova", "_t1", "_smoke")) or "smoke" in suf:
        continue                                   # prove locali
    t = open(f, errors="ignore").read()
    righe = RIGA.findall(t)
    giri = re.findall(r"== job (\d+) giro (\d+)", t)
    agg = (time.time() - os.path.getmtime(f)) / 60
    coda_ = re.split(r"== job \d+ giro \d+", t)[-1]
    if "convergenza:" in t[-800:]:
        st = "FERMA"
    elif "errore (codice" in t[-400:]:
        st = "ERRORE"
    elif "catena fermata" in t[-400:]:
        st = "NON CONV"
    elif tag in in_coda:
        st = in_coda[tag]
    elif "Traceback" in coda_:
        st = "ERRORE"
    else:
        st = "INTERROTTA"
    if not righe and st == "INTERROTTA":
        continue                                   # job cancellato prima della prima iterazione
    if suf != suf_prec and suf_prec is not None:
        print()
    suf_prec = suf
    gc_v, gf_v, s_v = g_vecchio(P)
    if not righe:
        print(f"  {tag:13s}   0 {giri[-1][1] if giri else '-':>4}   nessuna iterazione finita   {st:10s} {agg:5.0f} min fa")
        continue
    x = lambda i, c: float(righe[i][c])
    ul = len(righe) - 1
    din, dou, g = x(ul, 4), x(ul, 5), x(ul, 6)
    gs = [float(r[6]) for r in righe]
    pend = (gs[-1] - gs[-4]) / 3 if len(gs) >= 4 else (gs[-1] - gs[0]) / max(1, len(gs) - 1) if len(gs) > 1 else float("nan")
    sit = x(ul, 8) + x(ul, 9)
    print(f"  {tag:13s}{len(righe):4d} {giri[-1][1] if giri else '-':>4} {x(ul, 2):7.1f} {x(ul, 3):7.4f}  {din:7.4f} -> {dou:7.4f} "
          f"{abs(dou - din) / din if din else float('nan'):7.4f}  {g:+9.5f} {pend:+8.5f}  | {gc_v:+8.4f} {gf_v:+8.4f} {G_PIPE.get(P, float('nan')):+7.3f} |"
          + dens(righe[ul]) + f" | {x(ul, 14):5.3f} {x(ul, 15):5.3f} | {sit:4.0f}  {st:10s} {agg:5.0f} min fa")

if not logs:
    print("  nessuna storia M<P>poli* in", R)

# --- occupazione fedele (coda.slurm occ -> occupazione.py): un log per stato e per variante di controllo
RO = os.environ.get("QUADRO_OCC", "../out/report_20261110")
occ = sorted(glob.glob(f"{RO}/occ_M0.[0-9][0-9]*.log"))
print("\n=== OCCUPAZIONE FEDELE (coda.slurm occ -> occupazione.py: buche autoconsistenti, 12 nov).  n(k) di Dyson fino al raccordo"
      "\n    (kF + dk, dove n scende sotto 0.03), oltre dalle buche pulite al punto fisso (buche -> chi_< -> Gamma - Gamma_> -> Sigma_<"
      "\n    -> buche), coda di Tan oltre K_MAX = 24."
      "\n    1a dn = n/lib dn alla prima passata (buche dello stato dentro chi_<: il vecchio conto); dg = spostamento di g dal pin;"
      "\n    griglia = Gamma in Omega (O<max>/<nodi>); R = n(k)(k^2 + a0/2)^2 deve essere piatto e uguale nelle due specie:"
      "\n    R piatto = max/min fra k 8 e 16; up/dn = R_up/R_dn a k 16")
print("   storia / variante         griglia               n/lib up    dn     P_eff   1a dn  pass.    dg    | R fedele up k 4  8  12  16 (oltre)"
      "        | R fedele dn k 4  8  12  16          | R piatto up dn  up/dn | stato     agg.")
for f in occ:
    nome = os.path.basename(f)[4:-4]
    if SOLO and not re.search(SOLO, nome):
        continue
    tag = nome.split("_")[0]
    tx = open(f, errors="ignore").read()
    agg = (time.time() - os.path.getmtime(f)) / 60
    imp = dict(re.findall(r"(\w+)=(\S+)", (re.findall(r"\[(OMG_MAX=[^\]]*)\]", tx) or [""])[-1]))
    gr = f"O{imp.get('OMG_MAX', '?')}/{imp.get('NOMG', '?')} {'cub' if imp.get('GI_CUBICA') == '1' else 'lin'}" if imp else "-"
    if imp.get("OCC_QC", "-") != "-":
        gr += f" QC{imp['OCC_QC']}"
    if imp.get("OCC_NE", "-") != "-":
        gr += f" NE{imp['OCC_NE']}"
    if imp.get("OCC_GQ", "-") != "-":
        gr += f" Q:{imp['OCC_GQ'][:3]}"
    if "Traceback" in tx or "Error" in tx:
        st = "ERRORE"
    elif "tabella " in tx:
        st = "fatto"
    elif tag in occ_coda:
        st = occ_coda[tag]
    else:
        st = "interrotto"
    nl = {s: re.findall(r"n/lib " + s + r" = ([\d.]+)", tx) for s in ("up", "dn")}
    pe = re.findall(r"P_eff = ([\d.]+)", tx)
    prima = re.findall(r"n/lib dn = .*prima passata ([\d.]+)", tx)
    buche = re.findall(r"buche: (\d+) passate, pin \S+ \(g (\S+)\)", tx)
    if not nl["up"]:                                   # log vecchi (12 nov: senza punto fisso delle buche, k_x = 2)
        nl = {s: re.findall(r"n/lib " + s + r" .*?k_x .*? 2: ([\d.]+)", tx) for s in ("up", "dn")}
        pe = re.findall(r"P_eff \(k_x 2\) = ([\d.]+)", tx)
    kk = re.findall(r"\n    k:\s+([\d. ]+)\|", tx)
    rf = {s: re.findall(r"R fedele  " + s + r":\s+([-\d. ]+)\|\s+([-\d. ]+)", tx) for s in ("up", "dn")}
    if not (nl["up"] and nl["dn"] and kk and rf["up"] and rf["dn"]):
        bolla = re.findall(r"bolla (\d+x\d+) in (\d+) s", tx)
        msg = f"bolla {bolla[-1][0]} fatta in {bolla[-1][1]} s" if bolla else ("tabella in calcolo" if st != "ERRORE" else tx.strip().splitlines()[-1][:60])
        print(f"  {nome:24s} {gr:20s}  {msg:84s} {st:9s} {agg:5.0f} min fa")
        continue
    k = [float(x) for x in kk[-1].split()]
    sel = [k.index(x) for x in (4.0, 8.0, 12.0, 16.0) if x in k]
    RR = {s: [float(x) for x in rf[s][-1][0].split()] for s in ("up", "dn")}
    Rc = {s: [float(x) for x in rf[s][-1][1].split()] for s in ("up", "dn")}
    piatto = lambda v: max(v) / min(v) if min(v) > 0 else float("nan")
    p8 = {s: piatto([RR[s][i] for i in sel[1:]]) for s in ("up", "dn")}
    extra = (f"{float(prima[-1]):7.4f} {int(buche[-1][0]):4d}  {float(buche[-1][1]):+8.1e}" if prima and buche else f"{'-':>7s} {'-':>4s}  {'-':>8s}")
    print(f"  {nome:24s} {gr:20s} {float(nl['up'][-1]):8.4f} {float(nl['dn'][-1]):7.4f} {float(pe[-1]) if pe else float('nan'):8.4f} {extra} | "
          + " ".join(f"{RR['up'][i]:5.2f}" for i in sel) + "  (" + " ".join(f"{x:4.2f}" for x in Rc["up"]) + ")  | "
          + " ".join(f"{RR['dn'][i]:5.2f}" for i in sel) + "           | "
          + f"{p8['up']:5.2f} {p8['dn']:5.2f}  {RR['up'][sel[-1]] / RR['dn'][sel[-1]]:5.3f} | {st:9s} {agg:5.0f} min fa")
if not occ:
    print("  nessun log occ_M<P>*.log in", RO)
print("\nUltime 3 iterazioni di una storia:  grep -a '\\] cupola' " + R + "/M0.20poli.log | tail -3")
