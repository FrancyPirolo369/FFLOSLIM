#!/usr/bin/env python3
"""DOS in frequenze reali contro Matsubara SULLA STESSA GRANDEZZA (18 nov 2026).
Matsubara da' solo la media di Poisson <N>_w = int dnu N(nu) (w/pi)/(nu^2 + w^2) (dos_famiglia.dos_iw_x) e N(0) esatto.
Qui si prende N(nu) in frequenze reali (plot_dos.dos dalle cube, allargamento GAMMA), se ne fa la stessa media di Poisson e si
sovrappone.  Fuori dalla finestra |nu| < WLIM si assume N = libera: <N> = <N_lib> (esatta) + <N - N_lib> (sulla finestra).
Convenzione N = int k dk A (libera 1/2 per spin).
Uso (radice di SLIM): python3 test/integration_audit/confronto_dos_rf.py OUT.png  P:RUN_DIR:STATO_MATSUBARA.npz [...]
   RUN_DIR = out/cluster/P0p40_L6tM ecc. (ultima iterazione con next_cubes)
Env: GAMMA (0.002), WLIM (12)"""
import glob
import os
import sys

for k_, v_ in dict(KR="32", NKT="44", QMAX="60", NQH="20", WT_MAX="2000", NWT="70").items():
    os.environ.setdefault(k_, v_)
sys.path.insert(0, "test/integration_audit")
sys.path.insert(0, "test")
import numpy as np                                                  # noqa: E402
import matplotlib as mpl                                            # noqa: E402
mpl.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
import sct_radiale as sr                                            # noqa: E402
import sct_poli as sp                                               # noqa: E402
from plot_dos import dos as dos_rf                                  # noqa: E402

GAMMA = float(os.environ.get("GAMMA", "0.002"))
WLIM = float(os.environ.get("WLIM", "12"))
W = sr.WT


def dos_iw_x(t, mu):
    x = t["k"] ** 2 - mu
    s = np.arcsinh(x / 1e-10)
    xf = 1e-10 * np.sinh(np.linspace(s[0], s[-1], 40001))
    n = np.empty(W.size)
    for j, w in enumerate(W):
        R, Wd = np.interp(xf, x, t["d"][j].real), np.interp(xf, x, -t["d"][j].imag)
        a, e = w + Wd, xf + R
        I = np.trapezoid(a / (e * e + a * a), xf)
        lo = np.arctan(e[0] / a[0]) - np.arctan((-mu + R[0]) / a[0])
        hi = 0.5 * np.pi - np.arctan(e[-1] / a[-1])
        n[j] = (I + lo + hi) / (0.5 * np.pi + np.arctan(mu / w))
    return n


def cube(run, spin):
    fs = sorted(glob.glob(f"{run}/iter*/next_cubes/A_komega_spin{spin}_iter*.npz"))
    return fs[-1]


out = sys.argv[1]
casi = [a.split(":") for a in sys.argv[2:]]
nu = np.arange(-WLIM, WLIM + 1e-9, 0.002)
fig, axs = plt.subplots(len(casi), 4, figsize=(17, 3.7 * len(casi)), layout="constrained", squeeze=False,
                        width_ratios=[1.2, 1, 1.2, 1])
for i, (Ps, run, fm) in enumerate(casi):
    P = float(Ps)
    z = np.load(fm)
    for j, (spin, spec, mu, tit) in enumerate((("down", "dn", 1 - P, "minoritario"), ("up", "up", 1 + P, "maggioritario"))):
        N, mu_rf, mass = dos_rf(cube(run, spin), nu, GAMMA, 8, 8.0)
        Nl = 0.5 * (nu > -mu_rf)
        ker = lambda w: (w / np.pi) / (nu ** 2 + w ** 2)
        lib = lambda w: 0.5 * (0.5 * np.pi + np.arctan(mu_rf / w)) / np.pi
        avg_rf = np.array([lib(w) + np.trapezoid((N - Nl) * ker(w), nu) for w in W]) / np.array([lib(w) for w in W]) * 0.5
        kf = np.sqrt(mu)
        t = sr.riporta(z["wt"], z["k" + spec[0]] if False else z["ku" if spec == "up" else "kd"], z["du" if spec == "up" else "dd"],
                       z["d0u" if spec == "up" else "d0d"], kf)
        st = sp.Stato(t, kf)
        nm = 0.5 * dos_iw_x(t, mu)
        N0m = 0.5 / (1 + st.lam0)
        a = axs[i, 2 * j]
        a.plot(nu, N, color="#2a78d6", lw=1.2, label=f"freq. reali {os.path.basename(run)} (Γ {GAMMA:g})")
        a.plot(nu, Nl, color="#9a9a9a", lw=0.8, ls=":")
        a.plot([0], [N0m], marker="o", ms=7, color="#eb6834", ls="none", label=f"Matsubara N(0) esatto = {N0m:.3f}")
        a.set_xlim(-1.5, 1.5)
        a.set_ylim(0, 0.62)
        a.set_xlabel(r"$\nu$")
        a.set_ylabel(r"$N(\nu)$")
        a.set_title(f"P {P:.2f} {os.path.basename(run.rstrip('/'))} {sorted(glob.glob(run + '/iter*/next_cubes'))[-1].split('/')[-2]}, {tit}: N(ν) in frequenze reali", loc="left", fontsize=9.5)
        a.legend(loc="lower right", fontsize=7.5)
        b = axs[i, 2 * j + 1]
        ok = W >= GAMMA                                         # sotto Gamma (= passo in nu) la media non e' calcolabile
        b.semilogx(W[ok], avg_rf[ok], color="#2a78d6", lw=1.6, label="freq. reali, mediata (da ω = Γ)")
        b.semilogx(W, nm, color="#eb6834", lw=1.6, ls="--", label=f"Matsubara {os.path.basename(fm)[:-4]}")
        b.axhline(0.5, color="#9a9a9a", lw=0.8, ls=":")
        b.axvline(GAMMA, color="#cfcfcf", lw=0.8)
        b.set_ylim(0, 0.55)
        b.set_xlabel(r"$\omega$  (larghezza della media)")
        b.set_ylabel(r"$\langle N\rangle_\omega$")
        b.set_title("stessa media di Poisson", loc="left", fontsize=9.5)
        b.legend(loc="lower right", fontsize=7.5)
        iw = lambda w: int(np.argmin(np.abs(np.log(W / w))))
        print(f"P {P:.2f} {spec}: N(0) rf {np.interp(0, nu, N):.3f}  Matsubara {N0m:.3f} | <N> a w 1e-2/1e-1/1: rf "
              + "/".join(f"{avg_rf[iw(x)]:.3f}" for x in (1e-2, 1e-1, 1.0)) + "  M " + "/".join(f"{nm[iw(x)]:.3f}" for x in (1e-2, 1e-1, 1.0)))
fig.savefig(out, dpi=150)
print("scritto", out)
