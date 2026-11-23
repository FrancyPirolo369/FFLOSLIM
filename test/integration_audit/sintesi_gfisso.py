#!/usr/bin/env python3
"""Due figure per leggere lo sweep a coupling fisso (radice, ricetta poliD_nw1120_v1, g = 0.0952), 19 nov 2026.
 sintesi_gfisso_A: contro P  (a) distanza d* dalla criticita' (log) con la MSCT a g fisso critico a 0.40 (proxy.py, 18 nov) per
                   confronto; (b) Z(w=1e-6) a kF delle due specie; (c) N(0) esatto delle due specie (libera = 0.5).
 sintesi_gfisso_B: sei P scelte  (a) -Re Gamma^-1(Q,0) vicino a Q_FF; (b) -Im Sigma_dn(kF,iw)/w = 1/Z(w)-1; (c) n_dn(k), (d) n_up(k)
                   in unita' di kF.
Punti: le storie FATTO del registro radice_P<P>.log (pieni se VERIFICATO, vuoti se no) e il critico M0.40poliKLn1120.
Uso (radice di SLIM): python3 test/integration_audit/sintesi_gfisso.py OUTDIR"""
import glob
import math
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
import sct_radiale as sr                                            # noqa: E402
import sct_poli as sp                                               # noqa: E402

def fP(P):
    """P con due decimali, tre se servono (0.475, 0.525)"""
    return f"{P:.2f}" if abs(round(P, 2) - P) < 1e-9 else f"{P:.3f}"


mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "stixsans", "font.size": 10.5, "axes.labelsize": 11, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    "legend.fontsize": 8.5, "axes.linewidth": 0.9, "lines.linewidth": 1.7, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False,
})
OUT = sys.argv[1]
R = "out/report_20261103/mini_sct"
INK, MUTED = "#1f1f1f", "#8a8a8a"
C_DN, C_UP = "#3b5bdb", "#e8590c"          # minoritario / maggioritario (due identita')

# ---- punti: FATTO (+ esito) dai registri ----
punti = []
for f in sorted(glob.glob(f"{R}/radice_P*.log")):
    P = float(re.search(r"radice_P([\d.]+)\.log", f).group(1))
    t = open(f).read()
    fatti = re.findall(r" FATTO [\d.]+ ([\d.e+-]+) ([-+][\d.]+) (\S+)", t)
    if not fatti:
        continue
    d, g, storia = float(fatti[-1][0]), float(fatti[-1][1]), fatti[-1][2]
    ver = re.findall(r" (VERIFICATO_FS|VERIFICATO|NON_VERIFICATO) [\d.]+ " + re.escape(storia) + ":", t)
    punti.append(dict(P=P, d=d, g=g, storia=storia, ver=bool(ver) and ver[-1].startswith("VERIFICATO")))   # _FS = finestra + coupling
crit = dict(P=0.40, d=1e-6, g=float("nan"), storia="M0.40poliKLn1120", ver=True, crit=True)
gc = re.findall(r"g ciclo ([-+][\d.]+)", open(f"{R}/M0.40poliKLn1120.log").read())
crit["g"] = float(gc[-1])
punti.sort(key=lambda s: s["P"])


def carica(s):
    P = s["P"]
    ku, kd = math.sqrt(1 + P), math.sqrt(1 - P)
    z = np.load(f"{R}/{s['storia']}.npz")
    tu = sr.riporta(z["wt"], z["ku"], z["du"], z["d0u"], ku)
    td = sr.riporta(z["wt"], z["kd"], z["dd"], z["d0d"], kd)
    su, sd = sp.Stato(tu, ku), sp.Stato(td, kd)
    w = np.array([1e-6])
    s.update(su=su, sd=sd, Q=z["xs"], gi=1e-5 * (z["p0"] - z["p0"].max()) - s["d"],
             Zu=float(1 / (1 - su.Dl(w).imag[0] / w[0])), Zd=float(1 / (1 - sd.Dl(w).imag[0] / w[0])),
             N0u=0.5 / (1 + su.lam0), N0d=0.5 / (1 + sd.lam0))
    return s


for s in [crit] + punti:
    carica(s)

# MSCT (proxy.py, modo 'rand', g fisso al suo g_c(0.40) = -1.569; 18 nov, msct_dist_tol.py / msct_dist_lib.py): d(P) - d(0.40)
msct = {0.42: 4.0e-3, 0.45: 9.85e-3, 0.50: 1.88e-2, 0.60: 3.5e-2, 0.70: 4.92e-2, 0.80: 6.26e-2, 0.90: 7.62e-2}

# ================= A =================
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4), layout="constrained")
Ps = np.array([s["P"] for s in punti])
ok = np.array([s["ver"] for s in punti])
a = ax[0]
a.semilogy(list(msct), list(msct.values()), color=MUTED, ls="--", marker="s", ms=5, mfc="white", label="MSCT (proxy.py), g fisso al suo g$_c$(0.40)")
dd = np.array([s["d"] for s in punti])
a.semilogy(Ps, dd, color=INK, lw=1.4)
a.semilogy(Ps[ok], dd[ok], "o", color=INK, ms=7, label="SCT, g fisso = %.4f (verificati)" % crit["g"])
if (~ok).any():
    a.semilogy(Ps[~ok], dd[~ok], "o", mfc="white", mec=INK, ms=7, label="SCT, non verificato")
a.axvline(0.40, color=MUTED, lw=0.8, ls=":")
a.text(0.405, 4e-2, "P$_c$ = 0.40", color=MUTED, fontsize=9)
a.set_xlabel("P")
a.set_ylabel(r"distanza dalla criticita'  $d^* = -\max_Q \mathrm{Re}\,\Gamma^{-1}(Q,0)$")
a.set_title("quanto lo stato normale e' lontano dalla criticita'", loc="left", fontsize=10.5)
a.legend(loc="lower right")
for j, (key_u, key_d, tit, yl, lib) in enumerate((("Zu", "Zd", "salto alla superficie di Fermi", r"$Z(\omega=10^{-6})$ a $k_F$", None),
                                                    ("N0u", "N0d", "densita' di stati al livello di Fermi", r"$N(0)$ esatto (libera = 0.5)", 0.5))):
    a = ax[j + 1]
    for key, col, nome in ((key_u, C_UP, "maggioritario"), (key_d, C_DN, "minoritario")):
        y = np.array([s[key] for s in punti])
        a.plot(Ps, y, color=col, lw=1.4)
        a.plot(Ps[ok], y[ok], "o", color=col, ms=6, label=nome)
        if (~ok).any():
            a.plot(Ps[~ok], y[~ok], "o", mfc="white", mec=col, ms=6)
        a.plot([0.40], [crit[key]], "D", color=col, ms=6, mfc="white")
    if lib:
        a.axhline(lib, color=MUTED, lw=0.8, ls=":")
        a.text(0.405, lib + 0.008, "gas libero", color=MUTED, fontsize=9)
    a.set_xlabel("P")
    a.set_ylabel(yl)
    a.set_ylim(0, None)
    a.set_title(tit + "  (rombo = critico a 0.40)", loc="left", fontsize=10.5)
    a.legend(loc="lower right" if j == 1 else "upper left")
os.makedirs(OUT, exist_ok=True)
fig.suptitle(f"Sweep in P a coupling fisso g = {crit['g']:.4f} (Matsubara, NW 1120): ogni punto e' lo stato normale autoconsistente",
             x=0.01, ha="left", fontsize=11.5)
fig.savefig(f"{OUT}/sintesi_gfisso_A.png", dpi=150)
fig.savefig(f"{OUT}/sintesi_gfisso_A.pdf")
plt.close(fig)

# ================= B =================
scelti = [crit] + [s for s in punti if any(abs(s["P"] - p) < 1e-9 for p in (0.42, 0.45, 0.55, 0.70, 0.90))]
cm = mpl.colormaps["Purples"]
for i, s in enumerate(scelti):
    if s.get("crit"):
        s.update(col=INK, ls="--", lab=f"P 0.40 critico")
    else:
        t = (s["P"] - 0.42) / (0.90 - 0.42)
        s.update(col=cm(0.4 + 0.55 * t), ls="-", lab=f"P {fP(s['P'])}  (d* {s['d']:.1e})")
fig, ax = plt.subplots(2, 2, figsize=(12.5, 9), layout="constrained")
a = ax[0, 0]
for s in scelti:
    sel = (s["Q"] > 0.6) & (s["Q"] < 1.5)
    a.semilogy(s["Q"][sel], -s["gi"][sel], color=s["col"], ls=s["ls"], label=s["lab"])
a.axvline(1.0, color=MUTED, lw=0.8, ls=":")
a.set_xlabel(r"$Q/Q_{FF}$")
a.set_ylabel(r"$-\mathrm{Re}\,\Gamma^{-1}(Q,0)$")
a.set_title("propagatore di coppia: il minimo e' la distanza d* dalla criticita'", loc="left", fontsize=10.5)
a.legend(loc="lower left", fontsize=8)
a = ax[0, 1]
w = np.geomspace(sr.WT[0], 10.0, 300)
for s in scelti:
    a.loglog(w, -s["sd"].Dl(w).imag / w, color=s["col"], ls=s["ls"])
a.set_xlabel(r"$\omega$")
a.set_ylabel(r"$-\mathrm{Im}\,\Sigma_\downarrow(k_F,i\omega)/\omega = 1/Z(\omega)-1$")
a.set_title("smorzamento del minoritario: piatto = liquido di Fermi, altezza = 1/Z", loc="left", fontsize=10.5)
for j, (spec, tit) in enumerate((("sd", "minoritario"), ("su", "maggioritario"))):
    a = ax[1, j]
    for s in scelti:
        st = s[spec]
        n_lib, k, nk = sp.densita(st, kmax=st.kt[-1])
        a.plot(k / st.kf, nk, color=s["col"], ls=s["ls"])
    kk = np.linspace(0, 2.2, 300)
    a.plot(kk, (kk < 1).astype(float), color=MUTED, lw=0.8, ls=":")
    a.set_xlim(0, 2.2)
    a.set_ylim(0, 1.05)
    a.set_xlabel(r"$k/k_F$")
    a.set_ylabel(r"$n(k)$")
    a.set_title(f"occupazione del {tit}: il salto a $k_F$ vale Z", loc="left", fontsize=10.5)
fig.suptitle(f"Come cambiano gli stati lungo lo sweep a g = {crit['g']:.4f} (tratteggio nero = critico a P 0.40)", x=0.01, ha="left",
             fontsize=11.5)
fig.savefig(f"{OUT}/sintesi_gfisso_B.png", dpi=150)
fig.savefig(f"{OUT}/sintesi_gfisso_B.pdf")
plt.close(fig)
for s in [crit] + punti:
    print(f"P {s['P']:<5g}  d* {s['d']:.3e}  g {s['g']:+.5f}  Z up {s['Zu']:.4f} dn {s['Zd']:.4f}  N0 up {s['N0u']:.4f} dn {s['N0d']:.4f}  "
          f"{'verificato' if s['ver'] else 'NON verificato'}  {s['storia']}")
print(f"scritti {OUT}/sintesi_gfisso_A.png e _B.png")
