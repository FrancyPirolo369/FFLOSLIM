#!/usr/bin/env python3
"""Pseudogap dagli stati Matsubara SENZA prolungamento analitico (18 nov 2026), due quantita' esatte:
  N_s(0)/N_0 = 1/(1 + lambda0_s)   (T = 0, stato normale: Im Sigma(k, 0) = 0, A(k, 0) = delta(x + Re D(k, 0)), x = k^2 - kF^2;
                                     lambda0 = d Re D(k, 0)/dx a kF, dagli stati: Stato.lam0)
  n_s(iw) = int dnu N_s(nu) (w/pi)/(nu^2 + w^2) / N_0   (media di Poisson di N, sct_radiale.dos_iw): la finestra in cui lo pseudogap
                                     si richiude; vede solo N(nu) + N(-nu).  Controllo: n(iw -> 0) -> 1/(1 + lambda0).
Il resto del seme di Lorentziane negli stati poliD (costante -i a in k e w) si toglie come in funzioni_poliD.py.
Uso (radice di SLIM): python3 test/integration_audit/dos_famiglia.py OUTDIR NOME [--chiave P|d] STATO.npz [STATO.npz ...]
   --chiave P (default): colore per P (famiglia a g fisso);  --chiave d: colore per d (stesso P, sweep in d)
Uscita: OUTDIR/NOME.{png,pdf} e NOME.txt"""
import os
import re
import sys

for k_, v_ in dict(KR="32", NKT="44", QMAX="60", NQH="20", WT_MAX="2000", NWT="70").items():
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
    "legend.fontsize": 7.8, "axes.linewidth": 0.9, "lines.linewidth": 1.5, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False,
})
args = sys.argv[1:]
OUT, NOME = args[0], args[1]
chiave = "P"
if len(args) > 3 and args[2] == "--chiave":
    chiave, files = args[3], args[4:]
else:
    files = args[2:]
ETA = float(os.environ.get("SEME_ETA", "0.05"))
NL = float(os.environ.get("N_LIBERA", "0.5"))     # valore della DOS libera per spin nella convenzione delle figure (pipeline: 1/2)


def dos_iw_x(t, mu):
    """come sct_radiale.dos_iw, ma Re D e Im D interpolate LINEARI IN x = k^2 - mu (dos_iw interpola in asinh(x/1e-8): fra kF e il
    primo nodo, x ~ 2e-5, la pendenza di Re D viene stirata e a w < ~1e-5 il picco di quasiparticella perde peso, n(iw) -> 0.04-0.2
    invece di 1/(1 + lambda0); a w >= 1e-4 le due coincidono)"""
    x = t["k"] ** 2 - mu
    s = np.arcsinh(x / 1e-10)
    xf = 1e-10 * np.sinh(np.linspace(s[0], s[-1], 40001))
    n = np.empty(sr.WT.size)
    for j, w in enumerate(sr.WT):
        R, Wd = np.interp(xf, x, t["d"][j].real), np.interp(xf, x, -t["d"][j].imag)
        a, e = w + Wd, xf + R
        I = np.trapezoid(a / (e * e + a * a), xf)
        lo = np.arctan(e[0] / a[0]) - np.arctan((-mu + R[0]) / a[0])
        hi = 0.5 * np.pi - np.arctan(e[-1] / a[-1])
        n[j] = (I + lo + hi) / (0.5 * np.pi + np.arctan(mu / w))
    return n


def leggi(f):
    nome = os.path.basename(f)[:-4]
    P = float(re.match(r"M([\d.]+)", nome).group(1))
    z = np.load(f)
    du, dd, d0u, d0d = z["du"], z["dd"], z["d0u"], z["d0d"]
    wt = z["wt"]
    if "poliD" in nome:                                              # resto del seme (vedi funzioni_poliD.resto_seme)
        a = np.median([np.median(-(x[0].imag) + (x[1].imag - x[0].imag) * wt[0] / (wt[1] - wt[0])) for x in (du, dd)])
        c = a / ETA
        du, dd = (du + 1j * a) / (1 - c), (dd + 1j * a) / (1 - c)
        d0u, d0d = d0u / (1 - c), d0d / (1 - c)
    ku, kd = np.sqrt(1 + P), np.sqrt(1 - P)
    tu = sr.riporta(wt, z["ku"], du, d0u, ku)
    td = sr.riporta(wt, z["kd"], dd, d0d, kd)
    m_ = re.match(r"M[\d.]+poliD([\dp]+)em(\d+)", nome)
    if m_:
        d = float(m_.group(1).replace("p", ".") + "e-" + m_.group(2))
    elif "d_gfisso" in z.files and np.isfinite(z["d_gfisso"]):
        d = float(z["d_gfisso"])
    else:
        d = 1e-6
    g = np.nan
    lg = f[:-4] + ".log"
    if os.path.exists(lg):
        gs = re.findall(r"g ciclo ([-+][\d.]+)", open(lg, errors="ignore").read())
        g = float(gs[-1]) if gs else np.nan
    x = dict(nome=nome, P=P, d=d, g=g, crit="poliKL" in nome)
    for s, t, mu in (("up", tu, 1 + P), ("dn", td, 1 - P)):
        st = sp.Stato(t, np.sqrt(mu))
        x[s] = dict(n=NL * dos_iw_x(t, mu), N0=NL / (1.0 + st.lam0), lam0=st.lam0)
    return x


stati = sorted((leggi(f) for f in files), key=lambda s: (s["P"], -s["d"]) if chiave == "P" else (-s["d"],))
norm = [s for s in stati if not s["crit"]]
cm = mpl.colormaps["Purples" if chiave == "P" else "Blues"]
for s in stati:
    if s["crit"]:
        s.update(col="#1a1a1a", ls="--", lab=f"P {fP(s['P'])} critico (delta 1e-6)")
    else:
        if chiave == "P":
            v = [t["P"] for t in norm]
            t = (s["P"] - min(v)) / max(1e-9, max(v) - min(v)) if len(v) > 1 else 0.5
            s.update(col=cm(0.35 + 0.6 * t), lab=f"P {fP(s['P'])} (d {s['d']:.1e}, g {s['g']:+.3f})")
        else:
            v = [np.log10(t["d"]) for t in norm]
            t = (np.log10(s["d"]) - min(v)) / max(1e-9, max(v) - min(v)) if len(v) > 1 else 0.5
            s.update(col=cm(0.95 - 0.6 * t), lab=f"d {s['d']:.1e} (g {s['g']:+.3f})")
        s["ls"] = "-"

fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.6), layout="constrained", width_ratios=[1, 1, 0.8])
W = sr.WT
for j, (spec, tit) in enumerate((("dn", "minoritario"), ("up", "maggioritario"))):
    a = ax[j]
    for s in stati:
        a.semilogx(W, s[spec]["n"], color=s["col"], ls=s["ls"], label=s["lab"])
        a.plot([W[0] * 0.4], [s[spec]["N0"]], marker="<", ms=7, color=s["col"], clip_on=False)
    a.axhline(NL, color="#9a9a9a", lw=0.8, ls=":")
    a.set_xlabel(r"$\omega$  (larghezza della media di Poisson)")
    a.set_ylabel(r"$\langle N\rangle_\omega$ (libera = %g)" % NL)
    a.set_title(f"{tit}: triangoli = N(0) esatto", loc="left", fontsize=10)
    a.set_ylim(0, 1.08 * NL)
    a.set_xlim(W[0] * 0.3, 50)
a = ax[2]
xs = [s["P"] if chiave == "P" else s["d"] for s in stati]
for spec, mk, lab in (("dn", "o", "minoritario"), ("up", "s", "maggioritario")):
    a.plot(xs, [s[spec]["N0"] for s in stati], marker=mk, color="#4b3a8f" if spec == "dn" else "#9a8fc9", lw=1.2, label=lab)
if chiave == "d":
    a.set_xscale("log")
a.set_xlabel("P" if chiave == "P" else "d")
a.set_ylabel(r"$N(0) = N_{lib}/(1+\lambda_0)$")
a.set_ylim(0, 1.05 * NL)
a.axhline(NL, color="#9a9a9a", lw=0.8, ls=":")
a.legend(loc="lower right")
a.set_title("profondita' dello pseudogap a E$_F$", loc="left", fontsize=10)
ax[0].legend(loc="lower right", fontsize=7.2)
os.makedirs(OUT, exist_ok=True)
fig.savefig(f"{OUT}/{NOME}.png", dpi=150)
fig.savefig(f"{OUT}/{NOME}.pdf")
righe = ["   P      d          g        N_dn(0)     <N_dn> 1e-7    <N_dn> 1e-3 <N_dn> 1e-1  N_up(0)     <N_up> 1e-7 <N_up> 1e-3  stato   (libera = N_LIBERA)"]
for s in stati:
    nd, nu = s["dn"]["n"], s["up"]["n"]
    iw = lambda w: int(np.argmin(np.abs(np.log(W / w))))
    righe.append(f"  {fP(s['P'])}  {s['d']:9.2e}  {s['g']:+8.4f}   {s['dn']['N0']:9.4f}   {nd[0]:10.4f}   {nd[iw(1e-3)]:9.4f}   {nd[iw(1e-1)]:9.4f}"
                 f"   {s['up']['N0']:9.4f}  {nu[0]:9.4f}  {nu[iw(1e-3)]:9.4f}  {s['nome']}")
open(f"{OUT}/{NOME}.txt", "w").write("\n".join(righe) + "\n")
print("\n".join(righe))
print(f"scritto {OUT}/{NOME}.png")

# una figura per specie, un pannello per stato (piccoli multipli), critico in grigio come riferimento in ogni pannello
rif = next((s_ for s_ in stati if s_["crit"]), None)
for spec, tit in (("dn", "minoritario"), ("up", "maggioritario")):
    nn = len(stati)
    nc = 4 if nn > 4 else nn
    nr = int(np.ceil(nn / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(3.6 * nc, 2.9 * nr), layout="constrained", sharex=True, sharey=True, squeeze=False)
    for i, s_ in enumerate(stati):
        a = axs[i // nc, i % nc]
        a.axhline(NL, color="#9a9a9a", lw=0.8, ls=":")
        if rif is not None and s_ is not rif:
            a.semilogx(W, rif[spec]["n"], color="#9a9a9a", ls="--", lw=1.2, label=f"critico P {rif['P']:.2f}")
        a.semilogx(W, s_[spec]["n"], color=s_["col"] if not s_["crit"] else "#1a1a1a", lw=1.8, ls=s_["ls"])
        a.plot([W[0] * 0.4], [s_[spec]["N0"]], marker="<", ms=7, color=s_["col"] if not s_["crit"] else "#1a1a1a", clip_on=False)
        testa = f"P {fP(s_['P'])} critico" if s_["crit"] else (f"P {fP(s_['P'])}, d {s_['d']:.0e}, g {s_['g']:+.3f}" if chiave == "P" else f"d {s_['d']:.0e}, g {s_['g']:+.3f}")
        a.set_title(f"{testa}\nN(0) = {s_[spec]['N0']:.3f}  (libera {NL:g})", loc="left", fontsize=9)
        a.set_ylim(0, 1.08 * NL)
        a.set_xlim(W[0] * 0.3, 50)
        if i // nc == nr - 1:
            a.set_xlabel(r"$\omega$")
        if i % nc == 0:
            a.set_ylabel(r"$\langle N\rangle_\omega$")
        if i == 1 and rif is not None:
            a.legend(loc="lower right", fontsize=7.5)
    for j in range(nn, nr * nc):
        axs[j // nc, j % nc].axis("off")
    fig.suptitle(f"{tit}: N(ν) mediata su |ν| fino a circa ω (media di Poisson), convenzione N = ∫k dk A, libera = {NL:g} per spin.  "
                 f"A ω piccolo = N(0) (triangolo, esatto); dove torna a {NL:g} = larghezza dello pseudogap", fontsize=10, x=0.01, ha="left")
    fig.savefig(f"{OUT}/{NOME}_{spec}.png", dpi=150)
    fig.savefig(f"{OUT}/{NOME}_{spec}.pdf")
    plt.close(fig)
    print(f"scritto {OUT}/{NOME}_{spec}.png")
