#!/usr/bin/env python3
"""Punti nuovi della linea Matsubara (M<P>, Sigma corretta) contro i vecchi (SK<P>_max, prima della correzione della coda).
Una figura per P: ReGamma^-1(Q, 0) dell'ultima iterazione, W e R a kF in iw, ReSigma(k, 0) - Sigma(kF, 0).  Tabella: rapporti nuovo/vecchio.
In grigio, solo come riferimento, gli stati gia' presenti della pipeline (PIPE=0 per toglierli).
Uso (radice di SLIM): python3 test/integration_audit/schede/confronta_mats.py 0.20 0.75 0.75p 0.85p
Figure in out/report_20261103/mini_sct/confronto/."""
import glob
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.environ.get("CONF_R", "out/report_20261103/mini_sct")
OUT = os.environ.get("CONF_OUT", f"{R}/confronto/per_P")
PIPE = os.environ.get("PIPE", "1") != "0"
RUN = {0.10: "P0p10_L6tT", 0.20: "P0p20_L6tT", 0.30: "P0p30_L6tT", 0.40: "P0p40_L6tT", 0.50: "P0p50_v30L", 0.60: "P0p60_v30L", 0.65: "P0p65_v30L",
       0.70: "P0p70_v30L", 0.75: "P0p75_v30L", 0.80: "P0p80_v30L", 0.85: "P0p85_cvugtO"}
NUOVO, VECCHIO, RIF, INK, MUTED, GRIGLIA = "#2563a8", "#c8551b", "#9ca3af", "#1f2430", "#6b7280", "#e5e7eb"
PROVE = (1e-3, 1e-2, 0.16, 1.0, 8.0, 41.0)
plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 11, "axes.titlecolor": INK})


def g_da(files, P):
    g = float("nan")
    for fn in files:
        if not os.path.exists(fn):
            continue
        tag = None
        for l in open(fn, errors="ignore"):
            if l.startswith("== "):
                tag = l[3:].strip()
            m = re.match(r"P ([\d.]+): .*pin max Q/Q_FF ([\d.]+) shift \S+ g ([-+][\d.]+)", l)
            if m and abs(float(m.group(1)) - P) < 1e-6 and (tag is None or re.fullmatch(r"SK[\d.]+_max", tag)):
                g = float(m.group(3))
    return g


def d_da(log):
    if not os.path.exists(log):
        return float("nan")
    c = re.findall(r"\] cupola [-\d.]+e-5 a [\d.]+ Q_FF, D ([\d.]+)", open(log, errors="ignore").read())
    return float(c[-1]) if c else float("nan")


def righe(z, P):
    """W e R a kF, e D(k, 0), per le due specie."""
    o = {"wt": z["wt"]}
    for s, kk, dd, d0, mu in (("u", z["ku"], z["du"], z["d0u"], 1 + P), ("d", z["kd"], z["dd"], z["d0d"], 1 - P)):
        kf = np.sqrt(mu)
        j = int(np.argmin(np.abs(kk - kf)))
        o["W" + s], o["R" + s] = -dd[:, j].imag, dd[:, j].real
        o["k" + s], o["d0" + s] = kk - kf, d0.real
    return o


def a_nodi(wt, y, w):
    if w < wt[0] or w > wt[-1]:
        return float("nan")
    return float(np.interp(np.log(w), np.log(wt), y))


def gamma_pipeline(P):
    fs = sorted(glob.glob(f"out/cluster/{RUN.get(P, 'nessuna')}/iter*/pairbuild/pair/pair_gamma_table.npz"))
    if not fs:
        return None
    z = np.load(fs[-1], allow_pickle=True)
    q, w = np.asarray(z["q"]), np.asarray(z["omega"])
    r = np.asarray(z["ReInvGamma"])[:, int(np.argmin(np.abs(w)))]
    s = np.argsort(q)
    q, r = q[s], r[s]
    qff = np.sqrt(1 + P) - np.sqrt(1 - P)
    return q / qff, 1e5 * (r - np.interp(qff, q, r))


def stato_pipeline(P):
    for f in (f"{R}/da_pipeline/pipe{P:.2f}_k8.npz", f"{R}/da_pipeline/pipe{P:.2f}.npz"):
        if os.path.exists(f):
            return righe(np.load(f), P)
    return None


def figura(a):
    m = re.fullmatch(r"(0\.\d\d)(\w*)", a)
    sP, suf = m.group(1), m.group(2)
    P = float(sP)
    # le prove con griglie o delta diversi si confrontano col punto M<P> dello stesso codice
    rif_m = bool(re.fullmatch(r"d\d|f\d", suf))
    fn, fv = f"{R}/M{sP}{suf}.npz", f"{R}/M{sP}.npz" if rif_m else f"{R}/SK{sP}_max.npz"
    nome_v = "M" + sP if rif_m else "vecchio"
    if not os.path.exists(fn):
        print(f"{a}: manca {fn}")
        return
    zn = np.load(fn)
    zv = np.load(fv) if os.path.exists(fv) else None
    rn, rv = righe(zn, P), righe(zv, P) if zv is not None else None
    rp = stato_pipeline(P) if PIPE else None
    gp = gamma_pipeline(P) if PIPE else None
    gn, gv = g_da([f"{R}/linea_M{suf}.txt"], P), g_da([f"{R}/linea_M.txt"] if rif_m else [f"{R}/g_SK.txt", f"{R}/linea_SK.txt"], P)
    dn, dv = d_da(f"{R}/M{sP}{suf}.log"), d_da(f"{R}/M{sP}.log" if rif_m else f"{R}/SK{sP}_max.log")
    if dv > 20:     # il vecchio stato e' corso via: fuori scala e rapporti senza senso, non lo disegno
        print(f"\n{a}: vecchio stato corso via (D {dv:.0f}), non lo confronto")
        zv, rv = None, None

    cn = float(zn["cupola"])
    print(f"\n=== {a}   nuovo: g fine {gn:+.4f}, D {dn:.3f}, Q*/Q_FF {float(zn['xtop']):.4f}, cupola {cn:.1f}e-5, it {int(zn['k'])}")
    if zv is not None:
        print(f"          {nome_v}: g fine {gv:+.4f}, D {dv:.3f}, Q*/Q_FF {float(zv['xtop']):.4f}, cupola {float(zv['cupola']):.1f}e-5, it {int(zv['k'])}")
        print("      w      W_up nuovo  vecchio   n/v   |  W_dn nuovo  vecchio   n/v   |  R_up nuovo  vecchio   n/v   |  R_dn nuovo  vecchio   n/v")
        for w in PROVE:
            t = f"  {w:8.3g}"
            for y in ("Wu", "Wd", "Ru", "Rd"):
                n_, v_ = a_nodi(rn["wt"], rn[y], w), a_nodi(rv["wt"], rv[y], w)
                t += f"  {n_:10.4g} {v_:8.4g} {n_ / v_ if v_ else float('nan'):6.3f}  |"
            print(t.rstrip("|"))
        for s, nome in (("u", "up"), ("d", "dn")):
            comune = np.array([0.5, 1.0, 1.5])
            print(f"   D(k, 0) {nome}, k - kF = " + "  ".join(f"{x:g}: {np.interp(x, rn['k' + s], rn['d0' + s]):+.4f} / {np.interp(x, rv['k' + s], rv['d0' + s]):+.4f}" for x in comune) + "   (nuovo / vecchio)")

    fig, ax = plt.subplots(2, 3, figsize=(13.5, 7.4), layout="constrained")
    A = ax[0, 0]
    xs, ps = np.asarray(zn["xs"]), np.asarray(zn["p0"])
    o = np.argsort(xs)
    tops = [ps.max()]
    if zv is not None:
        xv, pv = np.asarray(zv["xs"]), np.asarray(zv["p0"])
        ov = np.argsort(xv)
        tops.append(pv.max())
    alto = 1.25 * max(max(tops), 4.0)
    basso = min(-0.35 * alto, -3.0)
    if gp is not None:
        A.plot(gp[0], gp[1], "-", color=RIF, lw=1.3, label="pipeline")
    if zv is not None:
        A.plot(xv[ov], pv[ov], "-", color=VECCHIO, lw=1.8, label=nome_v)
    A.plot(xs[o], ps[o], "-", color=NUOVO, lw=1.8, label="nuovo")
    A.axvline(1, color=MUTED, lw=0.9, ls=":")
    sopra = xs[o][ps[o] > basso]
    A.set(xlim=(max(sopra.min() - 0.03, 0.0) if sopra.size else 0.0, 1.3), ylim=(basso, alto), xlabel="$Q/Q_{FF}$", ylabel="Re$\\Gamma^{-1}(Q,0)$ rispetto a $Q_{FF}$  [$10^{-5}$]", title="Re$\\Gamma^{-1}$, ultima iterazione")
    A.legend(frameon=False)

    def linee(a_, y, log=True):
        for r_, c, lw in ((rp, RIF, 1.3), (rv, VECCHIO, 1.8), (rn, NUOVO, 1.8)):
            if r_ is None:
                continue
            v = r_[y]
            if log:
                k = v > 0
                a_.loglog(r_["wt"][k], v[k], "-", color=c, lw=lw)
            else:
                a_.semilogx(r_["wt"], v, "-", color=c, lw=lw)
        a_.set_xlabel("$\\omega$")

    linee(ax[0, 1], "Wu"); ax[0, 1].set(ylabel="$W_\\uparrow(k_F, i\\omega)$", title="Smorzamento maggioritario")
    linee(ax[0, 2], "Wd"); ax[0, 2].set(ylabel="$W_\\downarrow(k_F, i\\omega)$", title="Smorzamento minoritario")
    linee(ax[1, 1], "Ru", log=False); ax[1, 1].set(ylabel="$R_\\uparrow(k_F, i\\omega)$", title="Parte reale maggioritario")
    linee(ax[1, 2], "Rd", log=False); ax[1, 2].set(ylabel="$R_\\downarrow(k_F, i\\omega)$", title="Parte reale minoritario")

    C = ax[1, 0]
    for r_, c, lw, nome in ((rp, RIF, 1.3, "pipeline"), (rv, VECCHIO, 1.8, "vecchio"), (rn, NUOVO, 1.8, "nuovo")):
        if r_ is None:
            continue
        C.plot(r_["kd"], r_["d0d"], "-", color=c, lw=lw)
        C.plot(r_["ku"], r_["d0u"], "--", color=c, lw=lw)
    C.plot([], [], "-", color=MUTED, lw=1.5, label="$\\downarrow$")
    C.plot([], [], "--", color=MUTED, lw=1.5, label="$\\uparrow$")
    C.legend(frameon=False)
    C.set(xlabel="$k-k_F$", ylabel="Re$\\Sigma(k,0)-\\Sigma(k_F,0)$", title="Dispersione statica")
    for x in ax.flat:
        x.spines[["top", "right"]].set_visible(False)
        x.grid(color=GRIGLIA, lw=0.6)
    fig.suptitle(f"P = {sP}{' (' + suf + ')' if suf else ''}:  g fine nuovo {gn:+.4f}, {nome_v} {gv:+.4f}", color=INK, fontsize=12.5)
    os.makedirs(OUT, exist_ok=True)
    f = f"{OUT}/P{a}"
    fig.savefig(f + ".png", dpi=130)
    fig.savefig(f + ".pdf")
    plt.close(fig)
    print("   figura", f + ".png")


if __name__ == "__main__":
    for a in sys.argv[1:]:
        figura(a)
