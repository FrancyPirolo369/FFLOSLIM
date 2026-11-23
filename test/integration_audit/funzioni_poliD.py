#!/usr/bin/env python3
"""Tutte le funzioni degli stati normali a distanza fissata (storie Matsubara M<P>poliD<d>, 18 nov 2026) contro lo stato critico.
Una figura per P, colonne minoritario | maggioritario:
  riga 0  -Re Gamma^-1(Q, 0) contro Q/Q_FF (scala log): Gamma^-1 = Pi(Q, 0) - max_Q Pi - d, dalla Pi dell'ultimo passo (p0 salvata);
          il minimo della curva e' d (la distanza dalla criticita'), la curvatura attorno a Q_FF dice quanto e' larga la zona molle
  riga 1  -Im Sigma(kF, iw) / w = 1/Z(w) - 1: piatta = liquido di Fermi, che sale verso w -> 0 = smorzamento critico (~ w^(-1/3))
  riga 2  -Im Sigma(k, iw) a w = 1e-4 contro k - kF: dove (in k) la coppia smorza
  riga 3  Re Sigma(k, 0) - Sigma(kF, 0) contro k: rinormalizzazione statica della dispersione (lambda0 = pendenza in k^2 a kF)
  riga 4  n(k) (sct_poli.densita: n(k) = (1/pi) int dw Re[G - G_a]), con il gradino libero a kF; in legenda n/n_libero e Z(1e-6)
Sigma qui e' D = Sigma - Sigma(kF, 0) dello stato (Luttinger imposto: kF = sqrt(mu)); lo stato salvato e' quello MISCELATO dopo
l'ultimo passo (a storie lunghe e' la soluzione).  Riferimento critico: M<P>poliKL se c'e', altrimenti il poliKL al P piu' vicino.
Scelta delle storie: ferme (riga "convergenza:" nel log) o con |dg| sugli ultimi 3 passi < BUONE_DG (default 5e-3) e almeno
BUONE_IT passi (default 5); TUTTE=1 le prende tutte.
Uso (radice di SLIM): python3 test/integration_audit/funzioni_poliD.py OUTDIR [P ...]      (senza P: tutti quelli trovati)
     famiglia a g fisso (un file per P, colore per P, k in unita' di kF):
     python3 test/integration_audit/funzioni_poliD.py OUTDIR --famiglia NOME M0.40poliKL.npz M0.42poliD7em6.npz ... M0.90poliZp0p088.npz
Uscita: OUTDIR/funzioni_P<P>.{png,pdf} e OUTDIR/funzioni_poliD.txt (tabella)"""
import glob
import os
import re
import sys

for k_, v_ in dict(KR="32", NKT="44", QMAX="60", NQH="20", WT_MAX="2000", NWT="70").items():   # griglia KL degli stati
    os.environ.setdefault(k_, v_)
sys.path.insert(0, "test/integration_audit")
import numpy as np                                                  # noqa: E402
import matplotlib as mpl                                            # noqa: E402
mpl.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402

def fP(P):
    """P con due decimali, tre se servono (0.475, 0.525)"""
    return f"{P:.2f}" if abs(round(P, 2) - P) < 1e-9 else f"{P:.3f}"

import sct_radiale as sr                                            # noqa: E402
import sct_poli as sp                                               # noqa: E402

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "stixsans", "font.size": 10, "axes.labelsize": 10.5, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.fontsize": 7.8, "axes.linewidth": 0.9, "axes.facecolor": "white", "figure.facecolor": "white", "axes.grid": False,
    "lines.linewidth": 1.5, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
})
R = "out/report_20261103/mini_sct"
OUT = sys.argv[1]
if len(sys.argv) > 3 and sys.argv[2] == "--famiglia":
    FAM, PSEL_FILE, PSEL = sys.argv[3], sys.argv[4:], []
else:
    FAM, PSEL_FILE, PSEL = None, [], [float(x) for x in sys.argv[2:]]
DG_OK = float(os.environ.get("BUONE_DG", "5e-3"))
IT_OK = int(os.environ.get("BUONE_IT", "5"))
TUTTE = os.environ.get("TUTTE", "0") == "1"
PULISCI = os.environ.get("PULISCI", "1") == "1"                     # toglie il resto del seme di Lorentziane (vedi resto_seme)
ETA = float(os.environ.get("SEME_ETA", "0.05"))
F = r"([-+]?[\d.]+(?:e[-+]?\d+)?)"
RIGA = re.compile(r"\[M[\d.]+\w+ it(\d+)\] cupola " + F + r"e-5 a " + F + r" Q_FF, D " + F + r" -> " + F + r", g ciclo " + F)
W1 = 1e-4                                                            # w della riga 2


def leggi_log(f):
    """iterazioni, g per passo, convergenza, DELTA dell'ultimo giro (riga '== job')"""
    if not os.path.exists(f):
        return dict(it=0, g=[], conv=False, delta=None)
    t = open(f, errors="ignore").read()
    gs = [float(r.group(6)) for r in RIGA.finditer(t)]
    dl = re.findall(r"DELTA ([\d.e+-]+)", t)
    return dict(it=len(gs), g=gs, conv="convergenza:" in t, delta=float(dl[-1]) if dl else None)


def resto_seme(wt, d):
    """Smorzamento costante in (k, w) rimasto dal seme di Lorentziane: intercetta in w -> 0 di -Im D, k per k (mediana e spread).
    Le uscite del passo vanno a zero per w -> 0 (Im Sigma(iw) dispari e continua a T = 0, d > 0): un'intercetta uguale a tutti i k
    e' il seme (lo stato salvato e' una combinazione affine seme + uscite, anche con Anderson); una fisica dipenderebbe da k."""
    y = -d.imag
    a = y[0] - (y[1] - y[0]) * wt[0] / (wt[1] - wt[0])
    return float(np.median(a)), float(a.max() - a.min())


def carica(f, P):
    z = np.load(f)
    ku, kd = np.sqrt(1 + P), np.sqrt(1 - P)
    nome = os.path.basename(f)[:-4]
    m_ = re.match(r"M[\d.]+poliD([\dp]+)em(\d+)", nome)
    du, dd, d0u, d0d = z["du"], z["dd"], z["d0u"], z["d0d"]
    resto = {}
    for nm, dk in (("up", du), ("dn", dd)):
        resto[nm] = resto_seme(z["wt"], dk)
    if m_ and PULISCI:
        # stato = c (-i eta) + (1 - c) <uscite>, c = a / eta: si toglie il seme e si rinormalizza (stesso c per le due specie)
        a = 0.5 * (resto["up"][0] + resto["dn"][0])
        c = a / ETA
        du, dd = (du + 1j * a) / (1 - c), (dd + 1j * a) / (1 - c)
        d0u, d0d = d0u / (1 - c), d0d / (1 - c)
    tu = sr.riporta(z["wt"], z["ku"], du, d0u, ku)
    td = sr.riporta(z["wt"], z["kd"], dd, d0d, kd)
    su, sd = sp.Stato(tu, ku), sp.Stato(td, kd)
    lg = leggi_log(f[:-4] + ".log")
    if m_:
        d = float(m_.group(1).replace("p", ".") + "e-" + m_.group(2))
    elif "d_gfisso" in z.files and np.isfinite(z["d_gfisso"]):
        d = float(z["d_gfisso"])
    else:
        d = lg["delta"] or 1e-6
    x = dict(nome=nome, P=P, d=d, crit="poliKL" in nome, it=lg["it"], conv=lg["conv"], g=lg["g"][-1] if lg["g"] else np.nan,
             dg=(max(lg["g"][-3:]) - min(lg["g"][-3:])) if len(lg["g"]) >= 3 else np.nan, su=su, sd=sd,
             Q=z["xs"], gi=1e-5 * (z["p0"] - z["p0"].max()) - d, resto=resto)
    for nm, st, t in (("up", su, tu), ("dn", sd, td)):
        n_lib, k, nk = sp.densita(st, kmax=t["k"][-1])
        w = np.array([1e-6])
        eps = 2e-4
        salto = float(np.interp(st.kf - eps, k, nk) - np.interp(st.kf + eps, k, nk))
        x[nm] = dict(n_lib=n_lib, k=k, nk=nk, Z=float(1.0 / (1.0 - st.Dl(w).imag[0] / w[0])), lam0=st.lam0, salto=salto,
                     kt=t["k"], d0=t["d0"].real, dw1=-st.D(np.array([W1]), t["k"])[0].imag)
    return x


def figura(stati, titolo, path, scala_kf=False):
    """stati con col/ls/lw/lab gia' messi; scala_kf: ascisse in k/kF (famiglia a P diversi)"""
    fig = plt.figure(figsize=(10.5, 15.5), layout="constrained")
    gsp = fig.add_gridspec(5, 2, height_ratios=[1.15, 1, 1, 1, 1])
    a0 = fig.add_subplot(gsp[0, :])
    for s in stati:
        sel = (s["Q"] > 0.02) & (s["Q"] < 1.6)
        a0.semilogy(s["Q"][sel], -s["gi"][sel], color=s["col"], ls=s["ls"], lw=s["lw"], label=s["lab"])
    a0.axvline(1.0, color="#9a9a9a", lw=0.8, ls=":")
    a0.set_xlabel(r"$Q/Q_{FF}$")
    a0.set_ylabel(r"$-\mathrm{Re}\,\Gamma^{-1}(Q,0)$")
    a0.set_title(titolo, loc="left", fontsize=11)
    a0.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.85, facecolor="white", edgecolor="none")
    for j, spec in enumerate(("dn", "up")):
        nomesp = "minoritario" if spec == "dn" else "maggioritario"
        a1, a2, a3, a4 = (fig.add_subplot(gsp[i, j]) for i in (1, 2, 3, 4))
        w = np.geomspace(sr.WT[0], 10.0, 300)
        kfs = []
        for s in stati:
            st = s[spec]
            kf = (s["su"] if spec == "up" else s["sd"]).kf
            kfs.append(kf)
            u = kf if scala_kf else 1.0
            a1.loglog(w, np.maximum(-(s["su"] if spec == "up" else s["sd"]).Dl(w).imag / w, 1e-6), color=s["col"], ls=s["ls"], lw=s["lw"])
            a2.semilogy((st["kt"] - kf) / u, np.maximum(st["dw1"], 1e-12), color=s["col"], ls=s["ls"], lw=s["lw"])
            a3.plot(st["kt"] / u, st["d0"], color=s["col"], ls=s["ls"], lw=s["lw"])
            a4.plot(st["k"] / u, st["nk"], color=s["col"], ls=s["ls"], lw=s["lw"],
                    label=f"n/lib {st['n_lib']:.3f}, Z {st['Z']:.3f}, salto {st['salto']:.3f}")
        kf = 1.0 if scala_kf else kfs[-1]
        lk = r"k/k_F" if scala_kf else r"k"
        a1.set_xlabel(r"$\omega$")
        a1.set_ylabel(r"$-\mathrm{Im}\,\Sigma(k_F,i\omega)/\omega = 1/Z(\omega)-1$")
        a1.set_title(nomesp, loc="left", fontsize=10.5)
        lo = 0.95 if scala_kf else min(1.0, 0.95 * kf)
        hi = 1.0 / min(kfs) if scala_kf else 1.0
        a2.set_xlim(-lo, hi)
        vis = []
        for s, kf_ in zip(stati, kfs):
            u = kf_ if scala_kf else 1.0
            v = s[spec]["dw1"][(s[spec]["kt"] - kf_) / u >= -lo]
            vis.append(v[((s[spec]["kt"][(s[spec]["kt"] - kf_) / u >= -lo] - kf_) / u <= hi) & (v > 0)])
        vis = np.concatenate(vis) if vis else np.array([1.0])
        if vis.size:
            a2.set_ylim(0.5 * vis.min(), 2.0 * vis.max())
        a2.axvline(0.0, color="#9a9a9a", lw=0.8, ls=":")
        a2.set_xlabel(r"$(k-k_F)/k_F$" if scala_kf else r"$k-k_F$")
        a2.set_ylabel(rf"$-\mathrm{{Im}}\,\Sigma(k,i\omega)$, $\omega={W1:g}$")
        a3.set_xlim(0, 3.0 if scala_kf else kf + 2.0)
        a3.axvline(kf, color="#9a9a9a", lw=0.8, ls=":")
        a3.set_xlabel(rf"${lk}$")
        a3.set_ylabel(r"$\mathrm{Re}\,\Sigma(k,0)-\Sigma(k_F,0)$")
        xm = 2.5 if scala_kf else kf + 1.5
        kk = np.linspace(0, xm, 400)
        a4.plot(kk, (kk < kf).astype(float), color="#9a9a9a", lw=0.8, ls=":")
        a4.set_xlim(0, xm)
        a4.set_xlabel(rf"${lk}$")
        a4.set_ylabel(r"$n(k)$")
        a4.legend(loc="upper right", fontsize=(6.3 if len(stati) > 10 else 7) if len(stati) > 5 else 7.8)
        ins = a4.inset_axes([0.56, 0.06, 0.4, 0.25] if len(stati) > 10 else [0.56, 0.07, 0.4, 0.3])                  # zoom a kF: il salto vale Z
        for s, kf_ in zip(stati, kfs):
            st = s[spec]
            sel = np.abs(st["k"] - kf_) < 0.03
            ins.plot(st["k"][sel] - kf_, st["nk"][sel], color=s["col"], ls=s["ls"], lw=1.2)
        ins.axvline(0.0, color="#9a9a9a", lw=0.7, ls=":")
        ins.set_xlim(-0.03, 0.03)
        ins.set_title(r"$k-k_F$, zoom", fontsize=7.5)
        ins.tick_params(labelsize=7)
    fig.savefig(path + ".png", dpi=150)
    fig.savefig(path + ".pdf")
    plt.close(fig)
    print(f"scritto {path}.png")


def riga_tab(s):
    mst = 1.0 / (s["dn"]["Z"] * (1.0 + s["dn"]["lam0"]))
    return (f"  {fP(s['P'])}  {'critico' if s['crit'] else 'normale':8s}  {s['d']:10.2e}  {s['it']:4d}  {s['g']:+9.5f}  {s['dg']:8.1e}"
            f"  {s['up']['Z']:10.4f} {s['dn']['Z']:10.4f}  {s['up']['salto']:8.4f}  {s['dn']['salto']:8.4f}  {mst:7.2f}  {s['up']['n_lib']:8.4f}"
            f"  {s['dn']['n_lib']:8.4f}   {s['resto']['up'][0]:9.2e} ({s['resto']['up'][1]:7.1e})  {s['resto']['dn'][0]:9.2e} ({s['resto']['dn'][1]:7.1e})  {s['nome']}")


TESTA = ("   P     stato              d         it   g ultimo   |dg|3     Z_up(1e-6) Z_dn(1e-6)  salto up  salto dn  m*_dn   n/lib up  n/lib dn"
         "   resto seme up (spread in k)   dn")
os.makedirs(OUT, exist_ok=True)

if PSEL_FILE:
    # famiglia a g fisso: un file per P (storie a g fisso o a d* che ridanno quel g), colore per P, ascisse in k/kF
    stati = []
    for f in PSEL_FILE:
        P = float(re.match(r"M([\d.]+)", os.path.basename(f)).group(1))
        stati.append(carica(f, P))
    stati.sort(key=lambda s: s["P"])
    Pn = [s["P"] for s in stati if not s["crit"]]
    pur = mpl.colormaps["Purples"]
    for s in stati:
        if s["crit"]:
            s.update(col="#1a1a1a", ls="--", lw=1.6, lab=f"P {fP(s['P'])} critico (g {s['g']:+.4f})")
        else:
            t = (s["P"] - min(Pn)) / max(1e-9, max(Pn) - min(Pn)) if len(Pn) > 1 else 0.5
            s.update(col=pur(0.35 + 0.6 * t), ls="-", lw=1.5,
                     lab=f"P {fP(s['P'])}: d {s['d']:.1e}, g {s['g']:+.4f}{' conv' if s['conv'] else ''}")
    figura(stati, f"g fisso ~ {np.nanmedian([s['g'] for s in stati]):+.4f}: stati a P diversi (Matsubara)", f"{OUT}/{FAM}", scala_kf=True)
    tab = [TESTA] + [riga_tab(s) for s in stati]
    open(f"{OUT}/{FAM}.txt", "w").write("\n".join(tab) + "\n")
    print("\n".join(tab))
    sys.exit(0)

files = sorted(glob.glob(f"{R}/M0.*poliD*.npz"))
per_P = {}
for f in files:
    P = float(re.match(r"M([\d.]+)poliD", os.path.basename(f)).group(1))
    if PSEL and not any(abs(P - p) < 1e-9 for p in PSEL):
        continue
    lg = leggi_log(f[:-4] + ".log")
    g = lg["g"]
    dg = (max(g[-3:]) - min(g[-3:])) if len(g) >= 3 else np.inf
    buona = lg["conv"] or (lg["it"] >= IT_OK and dg < DG_OK)
    print(f"{os.path.basename(f)[:-4]:20s} it {lg['it']:3d}  |dg| {dg:8.1e}  {'CONV' if lg['conv'] else ''}  -> {'si' if (buona or TUTTE) else 'no'}")
    if buona or TUTTE:
        per_P.setdefault(P, []).append(f)
crit = {float(re.match(r"M([\d.]+)poliKL", os.path.basename(f)).group(1)): f for f in glob.glob(f"{R}/M0.*poliKL.npz")}

tab = [TESTA]
blu = mpl.colormaps["Blues"]
for P in sorted(per_P):
    Pc = min(crit, key=lambda p: abs(p - P)) if crit else None
    stati = [carica(f, P) for f in per_P[P]]
    stati.sort(key=lambda s: s["d"])
    if Pc is not None:
        c = carica(crit[Pc], Pc)
        c["lab"] = f"critico P {Pc:.2f} (poliKL, it {c['it']})"
        stati = [c] + stati
    dl = [s["d"] for s in stati if not s["crit"]]
    for s in stati:
        if s["crit"]:
            s.update(col="#1a1a1a", ls="--", lw=1.6)
        else:
            t = (np.log10(s["d"]) - np.log10(min(dl))) / max(1e-9, np.log10(max(dl)) - np.log10(min(dl))) if len(dl) > 1 else 0.5
            s.update(col=blu(0.95 - 0.6 * t), ls="-", lw=1.5,
                     lab=f"d = {s['d']:.1e}  (it {s['it']}, g {s['g']:+.3f}{', conv' if s['conv'] else ''})")
        tab.append(riga_tab(s))
    figura(stati, f"P = {P:.2f}: normali a distanza d fissata (Matsubara) contro critico", f"{OUT}/funzioni_P{P:.2f}")
open(f"{OUT}/funzioni_poliD.txt", "w").write("\n".join(tab) + "\n")
print("\n".join(tab))
