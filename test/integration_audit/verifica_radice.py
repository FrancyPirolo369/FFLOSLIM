#!/usr/bin/env python3
"""Verdetto sul punto trovato dalla radice (19 nov 2026): residuo COMPLETO dello stato alla quadratura raffinata.
La run di verifica (radice.slurm, ramo FATTO) fa UNA iterazione a NW 4480 dallo stato candidato x*, con ALPHA=1 e AA_M=0: lo stato
che salva e' l'uscita F(x*) (nessuna miscela).  Qui si confronta F(x*) con x* su tutto lo stato, non solo sulla misura scalare D:
  - D(k, iw) delle due specie nella finestra |k - kF| <= KWIN, w <= WWIN: max |Delta| / max(|D|, PAV * max|D|) (relativo punto per
    punto con pavimento) e norma 2 relativa;
  - parte statica d0(k) nella stessa finestra in k: max |Delta| / max |d0|;
  - Z(w) a kF per w = 1e-6, 1e-4, 1e-2: variazione relativa;
  - g: quello a NW 4480 della verifica (riga "g ciclo" della sua unica iterazione, calcolato sull'ingresso = x*) contro quello alla
    ricetta (riga FATTO del registro): |Delta g|.
Soglie (variabili d'ambiente): TOL_D (1e-2), TOL_D0 (1e-2), TOL_Z (1e-2), TOL_G (1e-3), PAV (1e-3), KWIN (1.0), WWIN (10).
Stampa UNA riga:  VERIFICATO P ... (finestra, griglia intera e coupling)  |  VERIFICATO_FS P ... (finestra e coupling si', griglia
intera no: tipicamente k e w alti)  |  NON_VERIFICATO P motivi ...;  dettagli in mini_sct/radice_P<P>.esito; riga nel registro.
Uso (radice di SLIM):  python3 test/integration_audit/verifica_radice.py --P 0.45 --candidato M0.45poliD2p6em5 --verifica M0.45poliV...
"""
import argparse
import math
import os
import re
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--P", required=True)
ap.add_argument("--candidato", required=True)
ap.add_argument("--verifica", required=True)
ap.add_argument("--R", default="out/report_20261103/mini_sct")
ap.add_argument("--ricetta", default="test/ricetta_poliD.env")
a = ap.parse_args()
TOL_D, TOL_D0, TOL_Z, TOL_G, TOL_PIENA = (float(os.environ.get(k, v)) for k, v in
                                          (("TOL_D", "1e-2"), ("TOL_D0", "1e-2"), ("TOL_Z", "1e-2"), ("TOL_G", "1e-3"), ("TOL_PIENA", "1e-2")))
NW_REF = os.environ.get("NW_REF", "4480")
CRITICO = os.environ.get("CRITICO", "M0.40poliKLn1120")
PAV, KWIN, WWIN = float(os.environ.get("PAV", "1e-3")), float(os.environ.get("KWIN", "1.0")), float(os.environ.get("WWIN", "10"))
ric = {}
for riga in open(a.ricetta):
    riga = riga.split("#", 1)[0].strip()
    if "=" in riga:
        k, v = riga.split("=", 1)
        ric[k.strip()] = v.strip().strip('"')
for k in ric.get("RICETTA_UNSET", "").split():
    os.environ.pop(k, None)
os.environ.update({k: v for k, v in ric.items() if k != "RICETTA_UNSET"})
NW_RIC = os.environ["NW"]
os.environ["NW"] = NW_REF                       # il codice importato qui serve per g statico ALLA QUADRATURA DI RIFERIMENTO e per Z
os.environ.setdefault("WORKERS", "8")
sys.path.insert(0, "test/integration_audit")
import numpy as np                                                          # noqa: E402
import audit_gfisso_identity as au                                          # noqa: E402
sp = au.sp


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


def g_statico(f, d, Pf):
    """g dello stato salvato a distanza d, bolla statica a NW_REF (stessa formula di radice_d.g_statico)"""
    ku_, kd_ = math.sqrt(1 + Pf), math.sqrt(1 - Pf)
    with np.load(f) as z:
        tu = sp.sr.riporta(z["wt"], z["ku"], z["du"], z["d0u"], ku_)
        td = sp.sr.riporta(z["wt"], z["kd"], z["dd"], z["d0d"], kd_)
    q = np.unique(sp.m.righe_q(1 + Pf, 1 - Pf))
    qm = sp.m.maglia_q(1 + Pf, 1 - Pf, q)
    ps = au.static_table(q, sp.Stato(tu, ku_), sp.Stato(td, kd_))
    p0 = sp.PchipInterpolator(q, np.real(ps))(qm)
    qff = ku_ - kd_
    win = (qm > float(os.environ["WIN_MIN"]) * qff) & (qm < 2 * qff)
    fr = sum(np.trapezoid(sp.hbes(-(1 + Pf + 1j * w), -(1 - Pf - 1j * w), qff), w) for (w,) in sp.m.nodi_w(0.0)).real / (4 * np.pi ** 2)
    s0 = s0_libero(Pf)
    return float(sp.sr.g_di(float(np.max(p0[win])) + d - fr + s0))

PS, R = a.P, a.R
P = float(PS)
SFX = f"_{os.environ['RADICE_ID']}" if os.environ.get("RADICE_ID") else ""
reg_log = f"{R}/radice_P{PS}{SFX}.log"


def fine(riga, dettagli):
    open(f"{R}/radice_P{PS}{SFX}.esito", "w").write("\n".join(dettagli + [riga]) + "\n")
    with open(reg_log, "a") as fh:
        fh.write(time.strftime("%Y-%m-%d %H:%M ") + riga + "\n")
    print(riga)
    sys.exit(0)


fc, fv = f"{R}/{a.candidato}.npz", f"{R}/{a.verifica}.npz"
lv = f"{R}/{a.verifica}.log"
if not (os.path.exists(fc) and os.path.exists(fv) and os.path.exists(lv)):
    fine(f"NON_VERIFICATO {PS} verifica fallita: manca {'il candidato' if not os.path.exists(fc) else 'lo stato o il log di verifica'}", [])
tv = open(lv, errors="ignore").read()
gv = re.findall(r"g ciclo ([-+][\d.]+)", tv)
nwv = re.findall(r"\bNW (\d+)", tv)
if len(gv) != 1 or not nwv or nwv[-1] != "4480":
    fine(f"NON_VERIFICATO {PS} verifica anomala: {len(gv)} iterazioni (attesa 1), NW {nwv[-1] if nwv else '?'} (atteso 4480)", [])
g4480 = float(gv[0])
fatti = [r for r in open(reg_log).read().split("\n") if f" FATTO {PS} " in r and a.candidato in r] if os.path.exists(reg_log) else []
g_ric = float(fatti[-1].split()[5]) if fatti else math.nan
zc, zv = np.load(fc), np.load(fv)
ku, kd = math.sqrt(1 + P), math.sqrt(1 - P)
det = [f"P {PS}  candidato {a.candidato}  verifica {a.verifica} (NW 4480, ALPHA 1, AA_M 0, 1 iterazione)",
       f"soglie: finestra |k-kF| <= {KWIN:g}, w <= {WWIN:g}: D {TOL_D:g} d0 {TOL_D0:g} Z {TOL_Z:g};  griglia intera: D {TOL_PIENA:g};  "
       f"g rispetto al bersaglio comune a NW {NW_REF}: {TOL_G:g}  (pavimento relativo {PAV:g})"]
motivi, code = [], []
for s, kf in (("u", ku), ("d", kd)):
    if zc["k" + s].shape != zv["k" + s].shape or not np.allclose(zc["k" + s], zv["k" + s]) or not np.allclose(zc["wt"], zv["wt"]):
        fine(f"NON_VERIFICATO {PS} griglie diverse fra candidato e verifica", det)
    k, w = zc["k" + s], zc["wt"]
    selk, selw = np.abs(k - kf) <= KWIN, w <= WWIN
    Dc, Dv = zc["d" + s][np.ix_(selw, selk)], zv["d" + s][np.ix_(selw, selk)]
    scala = np.maximum(np.abs(Dc), PAV * np.abs(Dc).max())
    rmax = float(np.max(np.abs(Dv - Dc) / scala))
    r2 = float(np.linalg.norm(Dv - Dc) / np.linalg.norm(Dc))
    d0c, d0v = zc["d0" + s][selk].real, zv["d0" + s][selk].real
    rd0 = float(np.max(np.abs(d0v - d0c)) / max(np.max(np.abs(d0c)), 1e-300))
    tc = dict(k=k, d=zc["d" + s], d0=zc["d0" + s])
    tv_ = dict(k=k, d=zv["d" + s], d0=zv["d0" + s])
    ww = np.array([1e-6, 1e-4, 1e-2])
    Zc = 1.0 / (1.0 - sp.Stato(tc, kf).Dl(ww).imag / ww)
    Zv = 1.0 / (1.0 - sp.Stato(tv_, kf).Dl(ww).imag / ww)
    rz = np.abs(Zv - Zc) / np.abs(Zc)
    nome = "up" if s == "u" else "dn"
    # griglia intera (tutti i k, tutte le w): stessa misura relativa, e dove sta il massimo
    Fc, Fv = zc["d" + s], zv["d" + s]
    rp = np.abs(Fv - Fc) / np.maximum(np.abs(Fc), PAV * np.abs(Fc).max())
    ip = np.unravel_index(int(np.argmax(rp)), rp.shape)
    rpiena = float(rp[ip])
    det.append(f"{nome}: finestra: D max rel {rmax:.3e}  D norma2 rel {r2:.3e}  d0 max rel {rd0:.3e}  Z(1e-6,1e-4,1e-2) "
               + " ".join(f"{x:.4g}->{y:.4g} ({r:.1e})" for x, y, r in zip(Zc, Zv, rz)))
    det.append(f"{nome}: griglia intera: D max rel {rpiena:.3e} a w {w[ip[0]]:.3g}, k-kF {k[ip[1]] - kf:+.3g};  "
               f"D norma2 rel {float(np.linalg.norm(Fv - Fc) / np.linalg.norm(Fc)):.3e}")
    if rpiena > TOL_PIENA:
        code.append(f"D_{nome} griglia intera {rpiena:.2e} (w {w[ip[0]]:.3g}, k-kF {k[ip[1]] - kf:+.3g})")
    if rmax > TOL_D:
        motivi.append(f"D_{nome} {rmax:.2e}")
    if rd0 > TOL_D0:
        motivi.append(f"d0_{nome} {rd0:.2e}")
    if rz.max() > TOL_Z:
        motivi.append(f"Z_{nome} {rz.max():.2e}")
# coupling: (a) bersaglio comune ALLA QUADRATURA DI RIFERIMENTO: g dello stato e g del critico, entrambi statici a NW_REF;
# (b) stabilita' in quadratura (informativa): g dello stato a NW_REF contro quello alla ricetta
# G_SERIE (26 nov): coupling dato come numero (serie senza critico di riferimento).  E' definito alla NW della ricetta: a NW_REF il
# confronto e' con lo stesso numero, quindi include lo spostamento in quadratura dello stato (~1-3e-4, riportato qui sotto), << TOL_G
G_SERIE = os.environ.get("G_SERIE", "").strip()
if G_SERIE:
    G_ref, nome_rif = float(G_SERIE), "G_SERIE"
else:
    fcr = f"{R}/{CRITICO}.npz"
    tcr = open(f"{R}/{CRITICO}.log", errors="ignore").read() if os.path.exists(f"{R}/{CRITICO}.log") else ""
    dcr = re.findall(r"\bDELTA ([^ )]+)", tcr)
    if not (os.path.exists(fcr) and dcr):
        fine(f"NON_VERIFICATO {PS} {a.candidato}: manca il critico {CRITICO} per il bersaglio a NW {NW_REF}", det)
    Pc = float(re.match(r"M([\d.]+)", CRITICO).group(1))
    G_ref, nome_rif = g_statico(fcr, float(dcr[-1]), Pc), f"critico {CRITICO}"
d_c = float(re.findall(r" FATTO \S+ ([\d.e+-]+) ", fatti[-1])[0]) if fatti else math.nan
g_ref = g_statico(fc, d_c, P) if math.isfinite(d_c) else math.nan
det.append(f"g a NW {NW_RIC} (ricetta, FATTO) {g_ric:+.6f};  a NW {NW_REF}: stato {g_ref:+.6f} (log della verifica {g4480:+.5f}), "
           f"{nome_rif} {G_ref:+.6f};  stato - bersaglio a NW {NW_REF}: {g_ref - G_ref:+.2e};  "
           f"stabilita' in quadratura dello stato: {g_ref - g_ric:+.2e}")
if not math.isfinite(g_ref - G_ref) or abs(g_ref - G_ref) > TOL_G:
    motivi.append(f"g - G a NW {NW_REF} {g_ref - G_ref:+.2e}")
if motivi:
    fine(f"NON_VERIFICATO {PS} {a.candidato}: " + ", ".join(motivi + code), det)
if code:
    fine(f"VERIFICATO_FS {PS} {a.candidato}: verificato nella finestra attorno a kF e sul coupling (g - G a NW {NW_REF} "
         f"{g_ref - G_ref:+.2e}), NON sulla griglia intera: " + ", ".join(code), det)
fine(f"VERIFICATO {PS} {a.candidato}: residuo a NW {NW_REF} entro le soglie su tutta la griglia, g - G a NW {NW_REF} {g_ref - G_ref:+.2e}", det)
