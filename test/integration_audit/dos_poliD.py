#!/usr/bin/env python3
"""Densita' degli stati sull'asse immaginario per gli stati normali a distanza fissata (storie M<P>poliD<d>) contro gli stati
critici (poliKL), 18 nov 2026.  Niente prolungamento analitico: n(iw) = N(nu) mediata con il nucleo di Poisson w/(nu^2 + w^2)/pi
e divisa per la libera (sct_radiale.dos_iw); a w piccolo e' N vicino a nu = 0 (pseudogap: n < 1), per w grande tende a 1.
Gli stati possono essere a meta' convergenza: nel titolo il numero di iterazioni fatte (chiave k dello stato).
Uso (radice di SLIM): python3 test/integration_audit/dos_poliD.py OUT.png STATO.npz [STATO.npz ...]
Uscita: OUT.{png,pdf} e la tabella OUT.txt"""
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
import sct_radiale as sr                                            # noqa: E402

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "stixsans", "font.size": 10.5, "axes.labelsize": 11.5, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 8.5, "axes.linewidth": 1.0, "axes.facecolor": "white", "figure.facecolor": "white", "axes.grid": False,
    "lines.linewidth": 1.6, "legend.frameon": False,
})
out, files = sys.argv[1], sys.argv[2:]
stati = []
for f in files:
    nome = os.path.basename(f)[:-4]
    m = re.match(r"M([\d.]+)(\w+)", nome)
    P, suf = float(m.group(1)), m.group(2)
    z = np.load(f)
    ku, kd = np.sqrt(1 + P), np.sqrt(1 - P)
    tu = sr.riporta(z["wt"], z["ku"], z["du"], z["d0u"], ku)
    td = sr.riporta(z["wt"], z["kd"], z["dd"], z["d0d"], kd)
    nu, nd = sr.dos_iw(tu, 1 + P), sr.dos_iw(td, 1 - P)
    md = re.match(r"poliD(\d+)em(\d+)", suf.replace("p", "."))
    if suf.startswith("poliD"):
        dd = suf[5:].replace("em", "e-").replace("p", ".")
        lab = f"d = {dd}"
    else:
        lab = f"critico ({suf})"
    stati.append(dict(P=P, lab=lab, it=int(z["k"]) if "k" in z.files else -1, nu=nu, nd=nd, crit=not suf.startswith("poliD"),
                      d=float(suf[5:].replace("em", "e-").replace("p", ".")) if suf.startswith("poliD") else 0.0))
Ps = sorted({s["P"] for s in stati})
fig, ax = plt.subplots(len(Ps), 2, figsize=(10.5, 3.6 * len(Ps)), layout="constrained", squeeze=False)
cmap = mpl.colormaps["viridis"]
righe = []
for i, P in enumerate(Ps):
    ss = sorted([s for s in stati if s["P"] == P], key=lambda s: (not s["crit"], s["d"]))
    dl = [s["d"] for s in ss if not s["crit"]]
    for s in ss:
        if s["crit"]:
            c, ls, lw = "#111111", "--", 1.8
        else:
            t = (np.log10(s["d"]) - np.log10(min(dl))) / max(1e-9, np.log10(max(dl)) - np.log10(min(dl))) if len(dl) > 1 else 0.5
            c, ls, lw = cmap(0.1 + 0.75 * t), "-", 1.6
        for j, (key, spec) in enumerate((("nd", "minoritario"), ("nu", "maggioritario"))):
            ax[i, j].semilogx(sr.WT, s[key], ls=ls, lw=lw, color=c, label=f"{s['lab']}  (it {s['it']})")
            ax[i, j].set(title=f"P = {P:.2f}, {spec}", xlabel=r"$\omega/E_F$", ylabel=r"$n(i\omega)$ / libero", xlim=(1e-6, 30))
        righe.append(f"P {P:.2f} {s['lab']:>18s} it {s['it']:3d} | n_dn a w 1e-5 1e-4 1e-3 1e-2 1e-1: "
                     + " ".join(f"{np.interp(np.log(w), np.log(sr.WT), s['nd']):.3f}" for w in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1))
                     + " | n_up: " + " ".join(f"{np.interp(np.log(w), np.log(sr.WT), s['nu']):.3f}" for w in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)))
    for j in range(2):
        ax[i, j].axhline(1, color="0.6", lw=0.8, ls=":")
        ax[i, j].minorticks_on()
        ax[i, j].tick_params(direction="in", top=True, right=True, which="both")
    ax[i, 0].legend(loc="best")
for ext in ("png", "pdf"):
    fig.savefig(f"{out}.{ext}", dpi=200)
open(f"{out}.txt", "w").write("\n".join(righe) + "\n")
print("\n".join(righe))
print(f"{out}.png")
