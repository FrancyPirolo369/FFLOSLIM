#!/usr/bin/env python3
"""Funzioni sulla linea critica: ciclo Matsubara (sct_poli) contro la pipeline in frequenze reali, P bassa (12 nov 2026).

Tutto sull'asse immaginario, dove i due codici si confrontano senza prolungamenti:
  - pipeline: Sigma(k, iw) = trasformata spettrale esatta delle righe Im Sigma(k, w) della cuba (static_gamma.sigma_iw_rows),
    con la parte statica presa dalla cuba: D_P(k, iw) = [S(k, iw) - S(k, 0)] + [Re Sigma(k, 0) - sigma0]  (= 0 a kF: sigma0 "fermi");
  - Matsubara: D(k, iw) = Sigma(k, iw) - Sigma(kF, 0) dello stato, spline in (k, ln w) come nel ciclo.
Confronti: profilo statico della coppia 1e5 [Pi(Q, 0) - Pi(Q_FF, 0)] (pipeline: -Re Pi, che li' ha il minimo); smorzamento -Im D(kF, iw);
D statica Re D(k, 0); D(k, iw) a k fissi; occupazione n(k) (Matsubara: Dyson; pipeline: density_results della stessa iterazione).
Uso (radice di SLIM): python3 test/integration_audit/confronto_pipeline.py [0.10 0.20 0.30]
Uscite: out/matsubara_buono/confronto_pipeline_P<P>.png e confronto_pipeline.txt"""
import glob
import os
import re
import sys

import numpy as np
from scipy.interpolate import RectBivariateSpline, CubicSpline

sys.argv = sys.argv[:1] + [a for a in sys.argv[1:]]
sys.path[:0] = ["test", "test/integration_audit"]
_arg = sys.argv[1:]
sys.argv = sys.argv[:1]                                   # static_gamma legge argv all'import
from static_gamma import load_cube, sigma_iw_rows        # noqa: E402

import matplotlib                                          # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                            # noqa: E402

R = os.environ.get("CP_R", "out/report_20261103/mini_sct")
OUT = os.environ.get("CP_OUT", "out/matsubara_buono")
PIPE = {0.10: "P0p10_d1e6x", 0.20: "P0p20_d1e6x", 0.30: "P0p30_d1e6x",        # pin sul massimo globale, delta 1e-6
        # P alte (13 nov): le run finali della pipeline che ci sono in locale (ricetta finale del 3 nov dove esiste)
        0.50: "P0p50_v30L", 0.65: "P0p65_v30L", 0.70: "P0p70_v30L", 0.75: "P0p75_v30L", 0.80: "P0p80_v30L", 0.85: "P0p85_cvugtO",
        0.90: "P0p90_hp10drgtO", 0.95: "P0p95_hp10drsgt", 0.97: "P0p97_m67ysgtLO"}
for _c in os.environ.get("CP_PIPE", "").split(","):                             # CP_PIPE="0.97:P0p97_m67ysgtL,..." cambia la run
    if ":" in _c:
        PIPE[float(_c.split(":")[0])] = _c.split(":")[1]
MATS_PREF = ("poliKL", "poliL", "w")
BLU, ARA = "#2a78d6", "#eb6834"                            # pipeline, Matsubara
INK, MUTED, GRID, SURF = "#1f1f1e", "#6b6b68", "#e4e3df", "#fcfcfb"


class StatoM:
    """D(k, iw) di uno stato Matsubara, letto direttamente dal file (spline cubiche in (k, ln w), come sct_poli.Stato)"""

    def __init__(self, z, spec, kf):
        self.kf = kf
        self.wt = z["wt"]
        self.k = z["ku" if spec == "up" else "kd"]
        d = z["du" if spec == "up" else "dd"]
        self.d0 = z["d0u" if spec == "up" else "d0d"].real
        lw = np.log(self.wt)
        self.sr = RectBivariateSpline(self.k, lw, d.real.T, kx=3, ky=3, s=0)
        self.si = RectBivariateSpline(self.k, lw, d.imag.T, kx=3, ky=3, s=0)
        self.c0 = CubicSpline(self.k, self.d0)

    def D(self, w, k):
        """(w.size, k.size), w > 0; sotto il primo nodo va verso D0 (come nel ciclo), sopra l'ultimo e' costante"""
        w, k = np.atleast_1d(w), np.atleast_1d(k)
        lx = np.log(np.clip(w, self.wt[0], self.wt[-1]))
        kk = np.clip(k, self.k[0], self.k[-1])
        K, X = np.broadcast_arrays(kk[None, :], lx[:, None])
        d = self.sr.ev(K, X) + 1j * self.si.ev(K, X)
        lo = w < self.wt[0]
        if lo.any():
            f = (w[lo] / self.wt[0])[:, None]
            d0 = self.c0(kk)[None, :]
            d[lo] = d0 + (d[lo] - d0) * f
        return d

    def nk(self, k):
        """n(k) = (1/pi) int_0^inf dw Re[G - G_a] (sct_poli.densita, G_a con mu0 = -1 toglie le code 1/iw e 1/(iw)^2)"""
        w = np.geomspace(1e-14, 1e10, 700)
        G = 1.0 / (1j * w[:, None] - (k * k - self.kf ** 2)[None, :] - self.D(w, k))
        a = 1j * w[:, None] - (k * k)[None, :] - 1.0
        Ga = 1.0 / a - (self.kf ** 2 + 1.0) / a ** 2
        return np.trapezoid((G - Ga).real, w, axis=0) / np.pi


class StatoP:
    """la stessa D dalla cuba della pipeline (righe in k, Im Sigma su w reale)"""

    def __init__(self, cb, kf):
        self.cb, self.kf, self.k = cb, kf, cb["k"]
        self.re0 = np.array([np.interp(0.0, cb["w"][r], cb["ReS"][r]) for r in range(self.k.size)]) - cb["sigma0"]

    def D(self, w, k):
        w, k = np.atleast_1d(w), np.atleast_1d(k)
        out = np.empty((w.size, k.size), dtype=complex)
        for i, kk in enumerate(k):
            j = int(np.clip(np.searchsorted(self.k, kk) - 1, 0, self.k.size - 2))
            t = (kk - self.k[j]) / (self.k[j + 1] - self.k[j])
            # primo punto a w = 1e-9 e non 0: le righe hanno un nodo in w = 0 e la forma chiusa ha log(z - a)
            S = sigma_iw_rows(self.cb["w"][j:j + 2], self.cb["ImS"][j:j + 2], np.concatenate(([1e-9], w)))
            S = S - S[:, :1].real + self.re0[j:j + 2, None]                    # parte statica dalla cuba
            out[:, i] = ((1 - t) * S[0] + t * S[1])[1:]
        return out


def ultima_iter(run):
    it = [int(re.search(r"iter(\d+)", d).group(1)) for d in glob.glob(f"out/cluster/{run}/iter*/next_cubes")
          if glob.glob(f"{d}/A_komega_spindown*.npz")]
    return max(it)


def g_pipe(run, it):
    for l in open(f"out/cluster/{run}/loop.log", errors="ignore"):
        if f"iter {it} PAIR:" in l:
            sh = float(l.split("shift=")[1].split()[0].rstrip(","))
            return -4 * np.pi * sh - 0.5 * np.log(2)
    return np.nan


def mats(P):
    for suf in MATS_PREF:
        f = f"{R}/M{P:.2f}{suf}.npz"
        if os.path.exists(f):
            tx = open(f[:-4] + ".log", errors="ignore").read() if os.path.exists(f[:-4] + ".log") else ""
            g = re.findall(r"g ciclo ([-+][\d.]+)", tx)
            return suf, np.load(f), (float(g[-1]) if g else np.nan), len(re.findall(r"\] cupola", tx))
    return None, None, np.nan, 0


def confronto(P):
    ku, kd = np.sqrt(1 + P), np.sqrt(1 - P)
    qff = ku - kd
    run = PIPE[P]
    it = ultima_iter(run)
    suf, z, gM, itM = mats(P)
    if z is None:
        return [f"P {P:.2f}: manca lo stato Matsubara"]
    gP = g_pipe(run, it)
    dens = np.load(f"out/cluster/{run}/iter{it:03d}/density/density_results.npz")
    pair = np.load(f"out/cluster/{run}/iter{it:03d}/density/proxy_pair_pinned.npz")
    righe = [f"P {P:.2f}   Matsubara M{P:.2f}{suf} (it {itM}, g {gM:+.4f})   pipeline {run} it{it} (g {gP:+.4f})   diff g {gM - gP:+.4f}"]

    # profilo statico della coppia
    q, om = pair["q"], pair["omega"]
    j0 = int(np.argmin(np.abs(om)))
    pp = -pair["RePi"][:, j0]
    profP = 1e5 * (pp - np.interp(qff, q, pp))
    xsM, profM = z["xs"], z["p0"]
    sel = (q / qff > 0.3) & (q / qff < 2.0)
    iP = np.flatnonzero(sel)[int(np.argmax(profP[sel]))]
    righe.append(f"    coppia: Q*/Q_FF  Mats {float(z['xtop']):.4f}  pipe {q[iP] / qff:.4f} (pin {float(pair['pair_q_selected']) / qff:.4f});"
                 f"  cupola 1e5 [Pi(Q*) - Pi(Q_FF)]  Mats {float(z['cupola']):.1f}  pipe {profP[iP]:.1f}")

    wt = np.geomspace(1e-5, 50.0, 60)
    fig, ax = plt.subplots(2, 3, figsize=(15.5, 8.6), layout="constrained")
    a = ax[0, 0]
    a.plot(xsM, profM, color=ARA, lw=1.6, label=f"Matsubara M{P:.2f}{suf}")
    a.plot(q / qff, profP, color=BLU, lw=1.6, marker="o", ms=3, label=f"pipeline {run} it{it}")
    hmax = max(float(np.max(profM[(xsM > 0.8) & (xsM < 1.3)])), float(np.max(profP[(q / qff > 0.8) & (q / qff < 1.3)])))
    a.set(xlim=(0.85, 1.25), ylim=(-0.8 * hmax, 1.3 * hmax), xlabel="Q / Q_FF", ylabel="1e5 [Π(Q,0) − Π(Q_FF,0)]",
          title="Profilo statico della coppia (cupola)")
    a.axvline(1.0, color=MUTED, lw=0.8)
    a.legend(fontsize=8)

    tab = {}
    for spec, kf, cbn in (("up", ku, "up"), ("dn", kd, "down")):
        cb = load_cube(glob.glob(f"out/cluster/{run}/iter{it:03d}/next_cubes/A_komega_spin{cbn}*.npz")[0])
        M, Pp = StatoM(z, spec, kf), StatoP(cb, kf)
        ls = "-" if spec == "up" else "--"
        # smorzamento a kF
        dM, dP = M.D(wt, [kf])[:, 0], Pp.D(wt, [kf])[:, 0]
        a = ax[0, 1]
        a.loglog(wt, -dM.imag, color=ARA, ls=ls, lw=1.5, label=f"Matsubara {spec}")
        a.loglog(wt, -dP.imag, color=BLU, ls=ls, lw=1.5, label=f"pipeline {spec}")
        # D statica
        kk = np.linspace(max(0.02, kf - 0.9), min(6.0, kf + 5.0), 160)
        a = ax[0, 2]
        a.plot(kk, M.D(np.array([1e-12]), kk)[0].real, color=ARA, ls=ls, lw=1.5, label=f"Matsubara {spec}")
        a.plot(kk, np.interp(kk, Pp.k, Pp.re0), color=BLU, ls=ls, lw=1.5, label=f"pipeline {spec}")
        # D(k, iw) a un k fuori da kF
        k1 = kf + 0.5
        d1M, d1P = M.D(wt, [k1])[:, 0], Pp.D(wt, [k1])[:, 0]
        a = ax[1, 0]
        a.semilogx(wt, d1M.real, color=ARA, ls=ls, lw=1.5, label=f"Re, Matsubara {spec}")
        a.semilogx(wt, d1P.real, color=BLU, ls=ls, lw=1.5, label=f"Re, pipeline {spec}")
        a = ax[1, 1]
        a.loglog(wt, -d1M.imag, color=ARA, ls=ls, lw=1.5, label=f"Matsubara {spec}")
        a.loglog(wt, -d1P.imag, color=BLU, ls=ls, lw=1.5, label=f"pipeline {spec}")
        # occupazione
        kn = np.unique(np.concatenate((np.linspace(0.01, 8.0, 400), kf + np.array([-1e-3, 1e-3]))))
        nM = M.nk(kn)
        kP = dens["k"]
        nP = dens[next(c for c in dens.files if c.endswith(f"_nk_{cbn}"))]
        a = ax[1, 2]
        a.semilogy(kn, np.maximum(nM, 1e-9), color=ARA, ls=ls, lw=1.5, label=f"Matsubara {spec} (Dyson)")
        a.semilogy(kP, np.maximum(nP, 1e-9), color=BLU, ls=ls, lw=1.5, label=f"pipeline {spec}")
        # occupazione fedele (occupazione.py): prima la griglia pulita di Gamma (100 nodi fino a 600), altrimenti quella fino a 1000
        fo = next((g for g in (f"{os.environ.get('CP_OCC', 'out/report_20261110')}/occ_M{P:.2f}{suf}_O{n}.npz" for n in ("100", "160"))
                   if os.path.exists(g)), "")
        if fo:
            zo = np.load(fo)
            a.semilogy(zo["k"], np.where(zo[f"nF_{spec}"] > 0, zo[f"nF_{spec}"], np.nan), color=ARA, ls="none",
                       marker="o" if spec == "up" else "s", ms=3.5, mfc=SURF, label=f"Matsubara {spec} fedele (τ < 0)")
        # tabella
        nl = kf * kf / (4 * np.pi)
        mm = kn <= 8.0
        nlM = np.trapezoid(kn[mm] * nM[mm], kn[mm]) / (2 * np.pi) / nl
        mp = kP <= 8.0
        nlP = np.trapezoid(kP[mp] * nP[mp], kP[mp]) / (2 * np.pi) / nl
        pos = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
        vM = np.interp(np.log(pos), np.log(wt), -dM.imag)
        vP = np.interp(np.log(pos), np.log(wt), -dP.imag)
        tab[spec] = (vM, vP)
        ks = kf + np.array([-0.3, 0.3, 1.0, 3.0])
        ks = ks[ks > 0]
        sM = M.D(np.array([1e-12]), ks)[0].real
        sP = np.interp(ks, Pp.k, Pp.re0)
        righe.append(f"    {spec}: -Im D(kF, iw) a w " + " ".join(f"{x:g}" for x in pos) + ":  Mats " + " ".join(f"{x:.4g}" for x in vM)
                     + "  | pipe " + " ".join(f"{x:.4g}" for x in vP))
        righe.append(f"        Mats/pipe " + " ".join(f"{x:.3f}" for x in vM / vP)
                     + "   | Re D(k, 0) a kF " + " ".join(f"{x - kf:+.1f}" for x in ks) + ":  Mats " + " ".join(f"{x:+.4f}" for x in sM)
                     + "  pipe " + " ".join(f"{x:+.4f}" for x in sP)
                     + f"   | n/lib (k < 8)  Mats {nlM:.4f}  pipe {nlP:.4f}")
        if spec == "dn":
            kq = np.array([2.0, 3.0, 4.0, 6.0, 8.0])
            righe.append("        n_dn(k) k^4 a k " + " ".join(f"{x:g}" for x in kq) + ":  Mats (Dyson) " + " ".join(f"{x:.4f}" for x in M.nk(kq) * kq ** 4)
                         + "  pipe " + " ".join(f"{x:.4f}" for x in np.interp(kq, kP, nP) * kq ** 4)
                         + (("  Mats fedele " + " ".join(f"{x:.4f}" for x in np.interp(kq, zo["k"], zo["nF_dn"]) * kq ** 4)) if fo else ""))
    ax[0, 1].set(xlabel="ω / E_F", ylabel="−Im D(kF, iω)", title="Smorzamento a kF")
    ax[0, 2].set(xlabel="k", ylabel="Re D(k, 0)", title="D statica")
    ax[1, 0].set(xlabel="ω / E_F", ylabel="Re D(kF + 0.5, iω)", title="D a k = kF + 0.5, parte reale")
    ax[1, 1].set(xlabel="ω / E_F", ylabel="−Im D(kF + 0.5, iω)", title="D a k = kF + 0.5, parte immaginaria")
    ax[1, 2].set(xlabel="k", ylabel="n(k)", title="Occupazione", ylim=(1e-7, 2.0))
    for a in ax.ravel()[1:]:
        a.legend(fontsize=7.5, ncol=2)
    fig.suptitle(f"P = {P:.2f}: Matsubara (arancio) contro frequenze reali (blu); continuo = up, tratteggiato = dn.   "
                 f"g Matsubara {gM:+.4f}, pipeline {gP:+.4f}", fontsize=11)
    os.makedirs(OUT, exist_ok=True)
    f = f"{OUT}/confronto_pipeline_P{P:.2f}.png"
    fig.savefig(f, dpi=120)
    plt.close(fig)
    righe.append(f"    figura {f}")
    return righe


if __name__ == "__main__":
    plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.grid": True, "grid.color": GRID,
                         "grid.linewidth": 0.6, "font.size": 9, "legend.frameon": False})
    Ps = [float(x) for x in _arg] or sorted(PIPE)
    tutte = []
    for P in Ps:
        r = confronto(P)
        print("\n".join(r), flush=True)
        tutte += r
    open(f"{OUT}/confronto_pipeline.txt", "w").write("\n".join(tutte) + "\n")
