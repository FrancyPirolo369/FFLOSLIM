#!/usr/bin/env python3
"""Residuo di quasiparticella Z(w) = 1/(1 - Im Sigma(k_F, iw)/w) dagli stati Matsubara (18 nov 2026): linea critica (poliKL, delta 1e-6),
fase normale a g = 0.0877 (storie Leonardo poliZp0p088) e stati a distanza fissata (poliD, anche non convergenti).
Uso (radice di SLIM): python3 test/integration_audit/zeta_quadro.py      uscita out/dfisso/zeta_<data>.{png,pdf}"""
import glob
import os
import re

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "stixsans", "font.size": 10.5, "axes.labelsize": 11.5, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 8.5, "axes.linewidth": 1.0, "axes.facecolor": "white", "figure.facecolor": "white", "axes.grid": False,
    "lines.linewidth": 1.6, "legend.frameon": False,
})
R = "out/report_20261103/mini_sct"
L = "out/leonardo_poliZ"
W = np.geomspace(1e-6, 1e-1, 60)


def zeta(f, P):
    z = np.load(f)
    wt, out = z["wt"], {}
    for kk, dk, kf, s in (("ku", "du", (1 + P) ** .5, "up"), ("kd", "dd", (1 - P) ** .5, "dn")):
        j = int(np.argmin(np.abs(z[kk] - kf)))
        im = np.interp(np.log(W), np.log(wt), z[dk][:, j].imag)
        out[s] = 1 / (1 - im / W)
    out["it"] = int(z["k"]) if "k" in z.files else -1
    return out


crit = {}
for f in sorted(glob.glob(f"{R}/M0.*poliKL.npz")):
    P = float(re.search(r"M([\d.]+)poliKL", f).group(1))
    if P >= 0.35:
        crit[P] = zeta(f, P)
norm = {}
for f in sorted(glob.glob(f"{L}/M0.*poliZp0p088.npz")):
    P = float(re.search(r"M([\d.]+)poliZ", f).group(1))
    lg = f[:-4] + ".log"
    if os.path.exists(lg) and "convergenza:" in open(lg).read():
        norm[P] = zeta(f, P)
# stati a d fissato: lo Z dall'ultima riga del log (stato d'USCITA del passo).  Lo stato salvato e' quello gia' mescolato col
# precedente, che nelle prime iterazioni contiene ancora la larghezza costante delle Lorentziane del seme: Z(w) -> 0 come w/eta.
dfis = {}
for f in sorted(glob.glob(f"{R}/M0.*poliD*.log")):
    m = re.search(r"M([\d.]+)poliD([\dp]+)em(\d+)", f)
    P, d = float(m.group(1)), float(m.group(2).replace("p", ".") + "e-" + m.group(3))
    righe = [r for r in open(f) if r.startswith("[M")]
    if not righe:
        continue
    zz = re.search(r"Z\(w 1e-6,1e-4,1e-2\) up ([\d.e-]+)/([\d.e-]+)/([\d.e-]+) m\* [\d.]+ dn ([\d.e-]+)/([\d.e-]+)/([\d.e-]+)", righe[-1])
    if zz:
        v = [float(x) for x in zz.groups()]
        dfis[(P, d)] = dict(up=np.array(v[:3]), dn=np.array(v[3:]), it=len(righe))
WZ = np.array([1e-6, 1e-4, 1e-2])

fig, ax = plt.subplots(1, 3, figsize=(13.6, 4.1), layout="constrained")
i1 = int(np.argmin(np.abs(W - 1e-6)))
for s, mk, lab in (("dn", "o", r"$Z_\downarrow$"), ("up", "s", r"$Z_\uparrow$")):
    Pc = sorted(crit)
    ax[0].semilogy(Pc, [crit[p][s][i1] for p in Pc], mk + "--", color="#111111", ms=5, lw=1.2, mfc="white" if s == "up" else "#111111",
                   label=f"{lab} linea critica ($\\delta = 10^{{-6}}$)")
    Pn = sorted(norm)
    ax[0].semilogy(Pn, [norm[p][s][i1] for p in Pn], mk + "-", color="#E4572E", ms=6, mfc="white" if s == "up" else "#E4572E",
                   label=f"{lab} fase normale, $g = 0.0877$")
ax[0].set(xlabel=r"$P$", ylabel=r"$Z(\omega = 10^{-6})$", title=r"$Z$ a $k_F$: linea critica e fase normale", xlim=(0.35, 0.95), ylim=(1e-3, 3))
ax[0].legend(loc="upper left", fontsize=7.8)
cmap = mpl.colormaps["viridis"]
for j, (s, tit) in enumerate((("dn", "minoritario"), ("up", "maggioritario")), start=1):
    a = ax[j]
    if 0.70 in crit:
        a.semilogx(W, crit[0.70][s], "--", color="#111111", label="0.70 critico")
    if 0.70 in norm:
        a.semilogx(W, norm[0.70][s], color="#E4572E", label="0.70 normale, g 0.0877")
    ds = sorted(d for (P, d) in dfis if abs(P - 0.42) < 1e-9)
    for i, d in enumerate(ds):
        x = dfis[(0.42, d)]
        a.semilogx(WZ, x[s], "o:", ms=5, color=cmap(0.1 + 0.75 * i / max(1, len(ds) - 1)), label=f"0.42, d = {d:.0e} (it {x['it']}, non ferma)")
    a.set(xlabel=r"$\omega/E_F$", ylabel=r"$Z(\omega) = 1/(1 - \mathrm{Im}\,\Sigma(k_F,i\omega)/\omega)$", title=f"{tit}: piatto = liquido di Fermi",
          yscale="log", ylim=(1e-3, 1))
    a.legend(loc="lower right", fontsize=7.8)
for a in ax:
    a.minorticks_on()
    a.tick_params(direction="in", top=True, right=True, which="both")
os.makedirs("out/dfisso", exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(f"out/dfisso/zeta_20261118.{ext}", dpi=200)
print("out/dfisso/zeta_20261118.png")
