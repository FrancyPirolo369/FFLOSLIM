#!/usr/bin/env python3
"""Radice in ln d di g(d) - G a polarizzazione fissata: sweep a COUPLING FISSO fatto con run a d fisso (19 nov 2026, v2 dopo la
revisione di Codex: ambiente isolato, convergenza dell'ULTIMA esecuzione, d esatta dall'intestazione, ricetta unica a NW 1120).
Perche': a g fisso il ciclo non converge vicino a P_c (livello assoluto di Pi non convergente in NW, e iterazione instabile); a d
fisso la costante di quadratura si cancella (audit_nw_profilo.py) e le run convergono.

Ricetta: test/ricetta_poliD.env (RICETTA_ID, NW 1120 e TUTTE le variabili del codice).  La stessa ricetta per il ciclo e per g.
Storie PRIMARIE: M<P>poliD*, la cui ULTIMA esecuzione (dopo l'ultima riga "== job N giro") ha RICETTA = RICETTA_ID ed e' arrivata a
"convergenza:"; d = DELTA scritto in quella intestazione (il valore applicato, non il nome arrotondato).  Solo queste possono dare FATTO.
Storie INDIZIO: le altre convergenti (poliD di ricette vecchie, poliZ a g fisso di Leonardo con d = d_gfisso): servono solo a stimare
dove cercare e come semi.  Mai poliKL (salvo il critico di riferimento) ne' poliCP.
Bersaglio G: g del critico di riferimento (CRITICO, default M0.40poliKLn1120: pin sul massimo, delta 1e-6, ricetta corrente,
convergente), calcolato con la stessa formula; senza critico pronto: FERMO.
g di uno stato: g = g_di(max_Q Pi(Q,0) + d - fr + s0) con la bolla statica dello stato salvato (audit_gfisso_identity.static_table),
alla NW della ricetta.
Decisione: FATTO se una primaria ha |g - G| < TOL; forchetta fra primarie se c'e' (quadratica in ln d sui 3 punti piu' vicini se
cade dentro, altrimenti secante; mai a meno del 5% dagli estremi; bisezione se la forchetta non si dimezza in due passi); altrimenti
la stessa cosa con primarie + indizi; senza forchetta estrapolazione con la pendenza locale (passo al piu' x3 in d); senza nessun
punto convergente: riprende la storia aperta piu' avanzata, o parte da Lorentziane a --d0.
Stampa UNA riga:  FATTO P d g storia  |  LANCIA P d tag seme alpha  |  RAFFINA P d tag storia  |  FERMO P motivo
RAFFINA (v3): il candidato e' stato giudicato NON_VERIFICATO e da allora non e' cambiato: si continua la sua storia con criteri di
convergenza piu' stretti (radice.slurm), poi di nuovo FATTO -> verifica; al piu' 2 volte per candidato.
Registri: mini_sct/radice_P<P>.txt (tabella) e radice_P<P>.log (azioni).
Uso (radice di SLIM, nodo di calcolo col venv):  python3 test/integration_audit/radice_d.py --P 0.45 [--d0 2.4e-4] [--solo-tabella]"""
import argparse
import glob
import math
import os
import re
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--P", required=True, help="come stringa: e' anche il nome (M<P>..., radice_P<P>); due o piu' decimali, es. 0.50, 0.475")
ap.add_argument("--d0", type=float, default=None, help="d iniziale se a questa P non c'e' nessuna storia")
ap.add_argument("--tol", type=float, default=float(os.environ.get("TOL_RADICE", "1e-3")))
ap.add_argument("--max-passi", type=int, default=int(os.environ.get("RADICE_MAX", "8")))
ap.add_argument("--critico", default=os.environ.get("CRITICO", "M0.40poliKLn1120"))
ap.add_argument("--ricetta", default="test/ricetta_poliD.env")
ap.add_argument("--solo-tabella", action="store_true")
ap.add_argument("--R", default="out/report_20261103/mini_sct")
a = ap.parse_args()

# ---- ricetta: stessa del ciclo (il valore nel file vince su qualunque ambiente ereditato) ----
ric = {}
for riga in open(a.ricetta):
    riga = riga.split("#", 1)[0].strip()
    if "=" in riga:
        k, v = riga.split("=", 1)
        ric[k.strip()] = v.strip().strip('"')
for k in ric.get("RICETTA_UNSET", "").split():
    os.environ.pop(k, None)
os.environ.update({k: v for k, v in ric.items() if k != "RICETTA_UNSET"})
os.environ.setdefault("WORKERS", "8")
RID = ric["RICETTA_ID"]
sys.path.insert(0, "test/integration_audit")
import numpy as np                                                          # noqa: E402
import audit_gfisso_identity as au                                          # noqa: E402

sp = au.sp
PS = a.P                                                        # P come scritta: nomi, registri, righe d'azione
P = float(PS)                                                   # P numerica: solo per la fisica
R = a.R
# serie (RADICE_ID): ogni serie a coupling fisso ha storie, registri e lucchetti suoi; le storie delle ALTRE serie (stessa ricetta)
# entrano solo come indizi (g esatto, ma mai FATTO ne' riprese).  RADICE_ID vuoto = la prima serie (nomi M<P>poliD<tag>).
RID_SERIE = os.environ.get("RADICE_ID", "")
SFX = f"_{RID_SERIE}" if RID_SERIE else ""
PFX = f"poliD{RID_SERIE}_" if RID_SERIE else "poliD"
reg_tab = f"{R}/radice_P{PS}{SFX}.txt"
reg_log = f"{R}/radice_P{PS}{SFX}.log"
TESTA = re.compile(r"^== job (\d+) giro .*$", re.M)


def scrivi_log(riga):
    with open(reg_log, "a") as fh:
        fh.write(time.strftime("%Y-%m-%d %H:%M ") + riga + "\n")


def propria(nome):
    """storia di QUESTA serie: M<P><PFX><cifra>..."""
    t = f"M{PS}{PFX}"
    return nome.startswith(t) and nome[len(t):len(t) + 1].isdigit()


def tag_da_nome(nome):
    return nome[len(f"M{PS}{PFX}"):]


def tag_di(d, cifre=3):
    m, e = f"{d:.{cifre - 1}e}".split("e")
    m = m.rstrip("0").rstrip(".")
    return m.replace(".", "p") + f"em{-int(e)}"


def ultima_esecuzione(log):
    """(intestazione, testo dell'ultima esecuzione) del log; ("", tutto) se non ci sono intestazioni"""
    if not os.path.exists(log):
        return "", ""
    t = open(log, errors="ignore").read()
    m = list(TESTA.finditer(t))
    if not m:
        return "", t
    return m[-1].group(0), t[m[-1].start():]


def campo(testa, nome):
    m = re.search(rf"\b{nome} ([^ )]+)", testa)
    return m.group(1) if m else None


_FR_INF = {}


def s0_libero(Pf):
    """riferimento libero s0(P) del coupling.  P <= 0.8: chi_libero (forma chiusa).  P > 0.8 (19 nov): fr_inf - ln(2 WMAX)/(8 pi), con
    fr_inf = la stessa bolla libera di fr a quadratura CONVERGENTE (NW 160000, entro 1e-7): a P 0.40 coincide con chi_libero entro
    4e-7.  Il ciclo (sct_poli.passo) usa per P > 0.8 fr - ln(2 WMAX)/(8 pi) con fr ALLA SUA NW: fr si semplifica e l'errore di
    quadratura di max Pi resta intero nel coupling (-1.1e-3 a NW 1120, 0.85/0.90; REVIEW Codex del 19 nov).  Qui invece
    g = g_di(max Pi + d - fr_NW + s0): fr_NW cancella l'errore di quadratura come per P <= 0.8."""
    if Pf <= 0.8:
        return sp.sr.chi_libero(Pf)
    if Pf not in _FR_INF:
        qff = math.sqrt(1 + Pf) - math.sqrt(1 - Pf)
        vecchio = sp.m.NW
        sp.m.NW = 160000
        try:
            _FR_INF[Pf] = sum(np.trapezoid(sp.hbes(-(1 + Pf + 1j * w), -(1 - Pf - 1j * w), qff), w)
                              for (w,) in sp.m.nodi_w(0.0)).real / (4 * np.pi ** 2)
        finally:
            sp.m.NW = vecchio
    return _FR_INF[Pf] - np.log(2 * sp.m.WMAX) / (8 * np.pi)


def g_statico(f, d, Pf=None):
    """g dello stato salvato a distanza d, bolla statica alla NW della ricetta"""
    Pf = P if Pf is None else Pf
    ku, kd = math.sqrt(1 + Pf), math.sqrt(1 - Pf)
    with np.load(f) as z:
        tu = sp.sr.riporta(z["wt"], z["ku"], z["du"], z["d0u"], ku)
        td = sp.sr.riporta(z["wt"], z["kd"], z["dd"], z["d0d"], kd)
    q = np.unique(sp.m.righe_q(1 + Pf, 1 - Pf))
    qm = sp.m.maglia_q(1 + Pf, 1 - Pf, q)
    su, sd = sp.Stato(tu, ku), sp.Stato(td, kd)
    ps = au.static_table(q, su, sd)
    p0 = sp.PchipInterpolator(q, np.real(ps))(qm)
    qff = ku - kd
    win = (qm > float(os.environ["WIN_MIN"]) * qff) & (qm < 2 * qff)
    picco = float(np.max(p0[win]))
    fr = sum(np.trapezoid(sp.hbes(-(1 + Pf + 1j * w), -(1 - Pf - 1j * w), qff), w) for (w,) in sp.m.nodi_w(0.0)).real / (4 * np.pi ** 2)
    s0 = s0_libero(Pf)
    return float(sp.sr.g_di(picco + d - fr + s0)), float(qm[win][np.argmax(p0[win])] / qff)


def esci(riga):
    scrivi_log(riga)
    print(riga)
    sys.exit(0)


# ---- bersaglio: il critico di riferimento alla ricetta corrente, oppure G_SERIE (26 nov: coupling dato come numero, es. -1.5,
# per una serie il cui g_c cade fra due critici esistenti; vale alla NW della ricetta; serve RADICE_ID) ----
G_SERIE = os.environ.get("G_SERIE", "").strip()
if G_SERIE:
    if not RID_SERIE:
        esci(f"FERMO {PS} G_SERIE {G_SERIE} senza RADICE_ID: la serie a coupling dato ha bisogno di un nome")
    G, dc, ORIGINE_G = float(G_SERIE), math.nan, f"G_SERIE (fissato a mano, NW della ricetta)"
else:
    fc = f"{R}/{a.critico}.npz"
    tc, uc = ultima_esecuzione(f"{R}/{a.critico}.log")
    if not (os.path.exists(fc) and campo(tc, "RICETTA") == RID and "convergenza:" in uc):
        esci(f"FERMO {PS} critico {a.critico} non pronto (assente, ricetta diversa o non convergente)")
    Pc = float(re.match(r"M([\d.]+)", a.critico).group(1))
    dc = float(campo(tc, "DELTA"))
    G, _ = g_statico(fc, dc, Pc)
    ORIGINE_G = f"g di {a.critico} (d {dc:g})"

# ---- storie a questa P ----
storie = []
for f in sorted(glob.glob(f"{R}/M{PS}poli*.npz")):
    nome = os.path.basename(f)[:-4]
    if "poliKL" in nome or "poliCP" in nome or "poliV" in nome:
        continue
    testa, ultimo = ultima_esecuzione(f[:-4] + ".log")
    conv = "convergenza:" in ultimo
    ricetta = campo(testa, "RICETTA")
    gf = campo(testa, "G_FISSO")
    if "poliD" in nome:
        dd = campo(testa, "DELTA")
        if dd is None:
            continue
        d = float(dd)
    else:                                                                    # g fisso (Leonardo): d = ultima distanza salvata
        with np.load(f) as z:
            if "d_gfisso" not in z.files or not np.isfinite(z["d_gfisso"]):
                continue
            d = float(z["d_gfisso"])
    primaria = propria(nome) and ricetta == RID and conv and gf in (None, "-")
    glog = re.findall(r"g ciclo ([-+][\d.]+)", ultimo)
    storie.append(dict(nome=nome, f=f, d=d, conv=conv, primaria=primaria, ricetta=ricetta or "-", it=len(glog),
                       glog=float(glog[-1]) if glog else math.nan))
conv = [s for s in storie if s["conv"]]
for s in conv:
    s["g"], s["qstar"] = g_statico(s["f"], s["d"])
conv.sort(key=lambda s: s["d"])
righe = [f"# P {PS}  serie '{RID_SERIE or '-'}' (storie M{PS}{PFX}<d>)  bersaglio G {G:.6f} = {ORIGINE_G}  "
         f"ricetta {RID} (NW {os.environ['NW']})  tol {a.tol:g}",
         "#      d            g          g-G       tipo      it  Q*/Q_FF  storia"]
for s in conv:
    righe.append(f"  {s['d']:.6e}  {s['g']:+.6f}  {s['g'] - G:+.6f}  {'PRIMARIA' if s['primaria'] else 'indizio '}  {s['it']:3d}  "
                 f"{s['qstar']:.4f}   {s['nome']} (ricetta {s['ricetta']})")
for s in storie:
    if not s["conv"]:
        righe.append(f"  {s['d']:.6e}  (non convergente all'ultima esecuzione, {s['it']} it, ricetta {s['ricetta']})   {s['nome']}")
open(reg_tab, "w").write("\n".join(righe) + "\n")
print("\n".join(righe), file=sys.stderr)
if a.solo_tabella:
    sys.exit(0)

prim = [s for s in conv if s["primaria"]]
for s1, s2 in zip(prim[:-1], prim[1:]):                                     # g deve calare al crescere di d
    if s2["g"] > s1["g"] + 2 * a.tol:
        esci(f"FERMO {PS} g(d) non monotona: d {s1['d']:.3e} g {s1['g']:+.5f}, d {s2['d']:.3e} g {s2['g']:+.5f}")
fatti = [s for s in prim if abs(s["g"] - G) < a.tol]
if fatti:
    s = min(fatti, key=lambda s: abs(s["g"] - G))
    reg = open(reg_log).read().split("\n") if os.path.exists(reg_log) else []
    nv = [r for r in reg if f" NON_VERIFICATO {PS} {s['nome']}:" in r]
    if nv and time.mktime(time.strptime(nv[-1][:16], "%Y-%m-%d %H:%M")) >= os.path.getmtime(s["f"]) - 120:
        nr = sum(1 for r in reg if f" RAFFINA {PS} " in r and r.rstrip().endswith(s["nome"]))
        if nr >= 2:
            esci(f"FERMO {PS} {s['nome']} NON_VERIFICATO anche dopo {nr} raffinamenti")
        esci(f"RAFFINA {PS} {s['d']:.6e} {tag_da_nome(s['nome'])} {s['nome']}")
    esci(f"FATTO {PS} {s['d']:.6e} {s['g']:+.6f} {s['nome']}")
passi = sum(1 for r in (open(reg_log).read().split("\n") if os.path.exists(reg_log) else []) if " LANCIA " in r)
if passi >= a.max_passi:
    esci(f"FERMO {PS} raggiunti {passi} passi senza arrivare entro {a.tol:g}")


def forchetta(dati):
    f_ = np.array([s["g"] - G for s in dati])
    sopra, sotto = np.flatnonzero(f_ > 0), np.flatnonzero(f_ < 0)
    if sopra.size and sotto.size and sopra.max() < sotto.min():
        return sopra.max(), sotto.min()
    return None


# livelli di fiducia: storie di questa serie > altre serie con la stessa ricetta > storie vecchie (NW 280: g spostato di ~0.01)
stessa = [s for s in conv if s["ricetta"] == RID]
# prima mossa di una serie a questa P con un d0 dato: si parte da li' (stima dell'utente), seme = stato convergente piu' vicino in ln d
# con la stessa ricetta (altrimenti qualunque, altrimenti Lorentziane): evita di risalire da un'altra serie a passi x3
if a.d0 is not None and not any(propria(s["nome"]) for s in storie):
    cand = sorted(stessa or conv, key=lambda s: abs(math.log(s["d"] / a.d0)))
    esci(f"LANCIA {PS} {a.d0:.6e} {tag_di(a.d0)} {cand[0]['nome'] if cand else 'lorentz'} {0.2 if cand else 0.5}")
livelli = [prim, stessa, conv]
dati = next((L for L in livelli if len(L) >= 2 and forchetta(L)), None) or next((L for L in livelli if L), [])
if not dati:                                                                # niente di convergente: riprendere o partire
    aperte = [s for s in storie if not s["conv"] and propria(s["nome"])]
    if aperte:
        s = max(aperte, key=lambda s: s["it"])
        esci(f"LANCIA {PS} {s['d']:.6e} {tag_da_nome(s['nome'])} riprendi 0.3")
    if a.d0 is None:
        esci(f"FERMO {PS} nessuna storia e nessun --d0")
    esci(f"LANCIA {PS} {a.d0:.6e} {tag_di(a.d0)} lorentz 0.5")

y = np.array([math.log(s["d"]) for s in dati])
f_ = np.array([s["g"] - G for s in dati])
fk = forchetta(dati)
if fk:
    ia, ib = fk
    ya, yb, fa, fb = y[ia], y[ib], f_[ia], f_[ib]
    yn, metodo = ya - fa * (yb - ya) / (fb - fa), "secante"
    if len(dati) >= 3:
        vic = np.argsort(np.abs(y - yn))[:3]
        if np.unique(np.round(y[vic], 6)).size == 3:
            c = np.polyfit(y[vic], f_[vic], 2)
            rad = [r.real for r in np.roots(c) if abs(r.imag) < 1e-12 and ya < r.real < yb]
            if rad:
                yn, metodo = min(rad, key=lambda r: abs(r - yn)), "quadratica"
    w = yb - ya
    larghezze = [float(x) for x in re.findall(r"forchetta_lnd=([\d.eE+-]+)", open(reg_log).read())] if os.path.exists(reg_log) else []
    yn = min(max(yn, ya + 0.05 * w), yb - 0.05 * w)
    if len(larghezze) >= 2 and w > 0.5 * larghezze[-2]:
        yn, metodo = 0.5 * (ya + yb), "bisezione (forchetta lenta)"
    motivo = (f"{metodo} in [{math.exp(ya):.4e} {dati[ia]['nome']} (g-G {fa:+.4f}), {math.exp(yb):.4e} {dati[ib]['nome']} "
              f"(g-G {fb:+.4f})] forchetta_lnd={w:.6f}")
else:
    i0 = int(np.argmin(np.abs(f_)))                                         # dati = un solo livello di fiducia
    lontani = [j for j in range(len(y)) if abs(y[j] - y[i0]) > 0.05]
    j = min(lontani, key=lambda j: abs(y[j] - y[i0])) if lontani else None
    pend = (f_[j] - f_[i0]) / (y[j] - y[i0]) if j is not None else None
    if pend is None:                                                        # pendenza dagli altri livelli, se ci sono punti lontani
        altri = [s for s in conv if abs(math.log(s["d"]) - y[i0]) > 0.05]
        if altri:
            s2 = min(altri, key=lambda s: abs(math.log(s["d"]) - y[i0]))
            pend = (s2["g"] - G - f_[i0]) / (math.log(s2["d"]) - y[i0])
        else:
            pend = -0.15
    if not pend < 0:
        pend = -0.15
    dy = max(min(-f_[i0] / pend, math.log(3)), -math.log(3))
    yn = y[i0] + dy
    motivo = f"estrapolazione da d {math.exp(y[i0]):.4e} {dati[i0]['nome']} (g-G {f_[i0]:+.4f}) con pendenza {pend:+.3f}/e-fold"
dn = math.exp(yn)
esist = {tag_da_nome(s["nome"]): s for s in storie if propria(s["nome"])}
for cifre in (3, 4, 5, 6):
    tag = tag_di(dn, cifre)
    if not (tag in esist and esist[tag]["primaria"]):
        break
else:
    esci(f"FERMO {PS} la d proposta {dn:.6e} coincide con la primaria {esist[tag]['nome']} anche a 6 cifre")
if tag in esist:
    seme, alpha = "riprendi", 0.3
else:
    vicini = sorted(conv, key=lambda s: (abs(math.log(s["d"]) - yn), not s["primaria"]))
    seme, alpha = vicini[0]["nome"], 0.2
scrivi_log(f"motivo: {motivo}")
esci(f"LANCIA {PS} {dn:.6e} {tag} {seme} {alpha}")
