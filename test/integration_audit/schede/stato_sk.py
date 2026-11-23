#!/usr/bin/env python3
"""Le funzioni solite dagli stati del ciclo Matsubara: W, R, n(k), Gamma^-1(Q,0), n(iw).  Legge solo SK*_max.npz, griglie prese dal file.
Uso (radice di SLIM): python3 test/integration_audit/schede/stato_sk.py [P ...]   Pipeline L6tM sovrapposta su n(k) se la snap e' in out/cluster."""
import glob, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
INK, MUTED, GRID, SURF = "#1f1f1e", "#6b6b68", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.titlecolor": INK, "axes.grid": True, "grid.color": GRID, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9.5, "legend.frameon": False, "lines.linewidth": 1.7})
R = "out/report_20261103/mini_sct"
Ps = [float(x) for x in sys.argv[1:]] or [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.70]
col = plt.cm.viridis_r(np.linspace(0.12, 0.95, len(Ps)))


def tab(z, sp):
    return z["wt"], z["k" + sp], z["d" + sp]


def Dw(wt, d, x):
    l = np.log(x); lw = np.log(wt)
    j = np.clip(np.searchsorted(lw, l) - 1, 0, lw.size - 2)
    t = np.clip((l - lw[j]) / (lw[j + 1] - lw[j]), 0, 1)[:, None]
    return (1 - t) * d[j] + t * d[j + 1]


def Dk(kt, tb, x):
    j = np.clip(np.searchsorted(kt, x) - 1, 0, kt.size - 2)
    t = np.clip((x - kt[j]) / (kt[j + 1] - kt[j]), 0, 1)
    return (1 - t)[None, :] * tb[:, j] + t[None, :] * tb[:, j + 1]


def nk(wt, kt, d, mu):
    """n(k) = theta(-xi) + (1/pi) int_0^inf Re[G - G0] dw, con D bloccato fuori tabella."""
    kf = np.sqrt(mu)
    k = np.unique(np.concatenate((kf + np.geomspace(1e-5, 2.0, 220), np.maximum(kf - np.geomspace(1e-5, 0.999 * kf, 220), 1e-3), [kf])))
    w = np.geomspace(1e-9, 1e4, 700)
    D = Dk(kt, Dw(wt, d, w), k)
    xi = k * k - mu
    a = 1j * w[:, None] - xi[None, :]
    n = np.trapezoid((1 / (a - D) - 1 / a).real, w, axis=0) / np.pi + (xi < 0)
    tieni = np.abs(k - kf) > 3e-4        # a kF G0 e' singolare sui nodi in w: punti non affidabili
    return k[tieni], n[tieni]


def niw(wt, kt, d, mu):
    x = kt ** 2 - mu
    s = np.arcsinh(x / 1e-8)
    sf = np.linspace(s[0], s[-1], 6001)
    xf = 1e-8 * np.sinh(sf)
    o = []
    for j, w in enumerate(wt):
        Rr, W = np.interp(sf, s, d[j].real), np.interp(sf, s, -d[j].imag)
        a, e = w + W, xf + Rr
        o.append((np.trapezoid(a / (e * e + a * a), xf) + np.arctan(e[0] / a[0]) - np.arctan((-mu + Rr[0]) / a[0]) + 0.5 * np.pi - np.arctan(e[-1] / a[-1])) / (0.5 * np.pi + np.arctan(mu / w)))
    return np.array(o)


fig, ax = plt.subplots(2, 3, figsize=(15, 8.4), layout="constrained")
for c, P in zip(col, Ps):
    f = f"{R}/SK{P:.2f}_max.npz"
    if not os.path.exists(f):
        print("manca", f)
        continue
    z = np.load(f)
    wt, ku, du = tab(z, "u")
    _, kd, dd = tab(z, "d")
    n = (ku.size - 1) // 2
    et = f"P = {P:.2f}"
    ax[0, 0].plot(wt, -du[:, n].imag, color=c, label=et)
    ax[0, 1].plot(wt, du[:, n].real, color=c, label=et)
    ax[1, 2].plot(wt, niw(wt, ku, du, 1 + P), color=c, label=et)
    x = z["xs"]; y = z["p0"]
    ax[1, 1].plot(x, y, color=c, label=f"{et}: {float(z['cupola']):.1f} a {float(z['xtop']):.3f}")
    for a, kt, d, mu, s in ((ax[0, 2], ku, du, 1 + P, "up"), (ax[1, 0], kd, dd, 1 - P, "dn")):
        k, nn = nk(wt, kt, d, mu)
        a.plot(k / np.sqrt(mu), nn, color=c, label=et)
        sn = sorted(glob.glob(f"out/cluster/P0p{int(round(P * 100)):02d}_L6tM/snap/iter*.npz"))
        if sn:
            y2 = np.load(sn[-1], allow_pickle=True)
            kk, n2 = (y2["k"], y2["n_up"]) if s == "up" else (y2["k_dn"], y2["n_dn"])
            a.plot(np.asarray(kk) / np.sqrt(mu), n2, color=c, ls=(0, (2, 2)), lw=1.2)
ax[0, 0].set(xscale="log", yscale="log", title="W(kF, iω) = −Im Σ, spin up", xlabel="ω", ylabel="W", xlim=(1e-7, 10), ylim=(1e-7, 5))
ax[0, 0].legend(fontsize=8)
ax[0, 1].set(xscale="log", title="R(kF, iω) = Re Σ(kF, iω) − Σ(kF, 0), spin up", xlabel="ω", ylabel="R", xlim=(1e-7, 10))
ax[0, 1].set_yscale("symlog", linthresh=1e-3)
ax[0, 1].legend(fontsize=8)
ax[0, 2].set(title="n(k), spin up (tratteggio: pipeline L6tM)", xlabel="k / kF", ylabel="n(k)", xlim=(0, 1.8), ylim=(-0.02, 1.02))
ax[0, 2].legend(fontsize=8)
ax[1, 0].set(title="n(k), spin down (tratteggio: pipeline L6tM)", xlabel="k / kF", ylabel="n(k)", xlim=(0, 1.8), ylim=(-0.02, 1.02))
ax[1, 0].legend(fontsize=8)
ax[1, 1].axhline(0, color=MUTED, lw=0.8); ax[1, 1].axvline(1, color=MUTED, lw=0.8)
ax[1, 1].set(title="Γ⁻¹(Q, 0) − Γ⁻¹(Q_FF, 0)", xlabel="Q / Q_FF", ylabel="1e-5", xlim=(0.9, 1.25), ylim=(-500, 200))
ax[1, 1].legend(fontsize=8, loc="lower center")
ax[1, 2].set(xscale="log", title="n(iω), spin up: N mediata su |ν| ~ ω, / libero", xlabel="ω", ylabel="n", xlim=(1e-6, 10), ylim=(0, 1.05))
ax[1, 2].legend(fontsize=8)
fig.suptitle("Ciclo Matsubara: stati finali.  Sull'asse immaginario: Im Σ in frequenze reali richiederebbe la continuazione analitica", color=INK)
out = "out/report_20261103/stato_sk.png"
fig.savefig(out, dpi=115)
print("scritto", out)
