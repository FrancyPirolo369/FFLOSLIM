#!/usr/bin/env python3
"""Run a g fisso (tag *_g40, 18 nov 2026): cosa succede iterazione per iterazione (freq_reali).
Per ogni run in CARTELLA (copie di out/P0p*_g40 dal cluster, con loop.log e snap/):
  - d = shift - max_Q ReGamma_raw^-1(Q, 0) per iterazione (dalle snap: tabella grezza e shift usato; controllo col loop.log)
    e dove sta il massimo (Q*/Q_FF);
  - smorzamento a k_F del minoritario e del maggioritario: -ImSigma fresca (checkpoint dei nodi) a w = 1e-3, 1e-2, 1e-1,
    alla riga calcolata piu' vicina a k_F; per l'iterazione 0 la riga del seme (SEMI/<tag>, cuba vestita);
  - densita' (n/libero) e contatto della Sigma mescolata;
  - la riga statica ReGamma^-1(Q, 0) - s per ogni iterazione.
Uso (radice di SLIM): python3 freq_reali/test/prove/analisi_g40.py CARTELLA [SEMI]
Uscita: CARTELLA/analisi_g40.{png,pdf}, CARTELLA/analisi_g40.txt"""
import glob
import os
import re
import sys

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
C = sys.argv[1]
SEMI = sys.argv[2] if len(sys.argv) > 2 else os.path.join(C, "semi")
WS = (1e-3, 1e-2, 1e-1)


def smorzamento_ck(ks, om, im, kf):
    j = int(np.argmin(np.abs(ks - kf)))
    o = np.argsort(om)
    return float(ks[j]), [float(-np.interp(w, om[o], im[j][o])) for w in WS]


def smorzamento_cuba(path, kf):
    z = np.load(path, allow_pickle=True)
    k, w, ims = z["k"], z["w"], z["ImS"]
    j = int(np.argmin(np.abs(k - kf)))
    return float(k[j]), [float(-np.interp(x, w[j], ims[j])) for x in WS]


runs = {}
for d in sorted(glob.glob(os.path.join(C, "P0p*_g40"))):
    tag = os.path.basename(d)
    P = float("0." + re.match(r"P0p(\d+)_", tag).group(1))
    kfu, kfd = (1 + P) ** 0.5, (1 - P) ** 0.5
    qff = kfu - kfd
    log = open(os.path.join(d, "loop.log")).read() if os.path.exists(os.path.join(d, "loop.log")) else ""
    dlog = [float(x) for x in re.findall(r"DISTANZA: d=([-+0-9.eE]+)", log)]
    gap = re.findall(r"GAP: up=([-+0-9.]+)% down=([-+0-9.]+)%", log)
    rec = []
    for f in sorted(glob.glob(os.path.join(d, "snap", "iter*.npz"))):
        it = int(os.path.basename(f)[4:7])
        z = np.load(f, allow_pickle=True)
        q, om = z["q"], z["omega"]
        iw = int(np.argmin(np.abs(om)))
        r0 = z["ReInvGamma"][:, iw]
        s = float(z["shift_used"])
        m = (q > 1e-9) & (q <= 2 * qff)
        jm = int(np.flatnonzero(m)[np.argmax(r0[m])])
        x = dict(it=it, d=s - float(r0[jm]), qmax=float(q[jm] / qff), C=float(z["pair_contact"]), q=q / qff, riga=r0 - s)
        fs = os.path.join(d, "snap", f"sigma{it:03d}.npz")
        if os.path.exists(fs):
            y = np.load(fs, allow_pickle=True)
            x["kdn"], x["Wdn"] = smorzamento_ck(y["ck_dn_k_sparse"], y["ck_dn_omega"], y["ck_dn_im_sparse"], kfd)
            x["kup"], x["Wup"] = smorzamento_ck(y["ck_up_k_sparse"], y["ck_up_omega"], y["ck_up_im_sparse"], kfu)
            for s_, key in (("down", "ndn"), ("up", "nup")):
                if f"dr_alpha_0.4_density_{s_}" in y.files:
                    x[key] = float(y[f"dr_alpha_0.4_density_{s_}"]) / ((1 - P if s_ == "down" else 1 + P) / 2)
        rec.append(x)
    seme = {}
    for s_, kf, key in (("down", kfd, "dn"), ("up", kfu, "up")):
        fs = glob.glob(os.path.join(SEMI, tag, f"A_komega_spin{s_}_reseed.npz"))
        if fs:
            seme[key] = smorzamento_cuba(fs[0], kf)
    runs[P] = dict(tag=tag, rec=rec, dlog=dlog, gap=gap, seme=seme, ferma="SOPRACRITICO" in log, qff=qff)

righe = []
for P, r in sorted(runs.items()):
    righe.append(f"== P {P:.2f} ({r['tag']}){' FERMATA SOPRACRITICO' if r['ferma'] else ''}: d dal loop.log " +
                 " ".join(f"{v:+.2e}" for v in r["dlog"]))
    if r["seme"]:
        righe.append("   seme (it 0): -ImSigma a k_F, w " + "/".join(f"{w:g}" for w in WS) + ":  dn " +
                     " ".join(f"{v:.3e}" for v in r["seme"].get("dn", (0, []))[1]) + "  up " + " ".join(f"{v:.3e}" for v in r["seme"].get("up", (0, []))[1]))
    for x in r["rec"]:
        righe.append(f"   it {x['it']:2d}: d {x['d']:+.3e} max a Q/Q_FF {x['qmax']:.4f}  C {x['C']:.4f}"
                     + (f"  -ImSigma_dn(kF) {' '.join(f'{v:.3e}' for v in x['Wdn'])}  up {' '.join(f'{v:.3e}' for v in x['Wup'])}" if "Wdn" in x else "")
                     + (f"  n/lib dn {x['ndn']:.4f} up {x['nup']:.4f}" if "ndn" in x else ""))
    if r["gap"]:
        righe.append("   GAP (loop.log, up/down %): " + "  ".join(f"{a}/{b}" for a, b in r["gap"]))
open(os.path.join(C, "analisi_g40.txt"), "w").write("\n".join(righe) + "\n")
print("\n".join(righe))

Ps = sorted(runs)
if not Ps:
    raise SystemExit("nessuna run *_g40 in " + C)
cmap = mpl.colormaps["viridis"]
col = {P: cmap(0.05 + 0.85 * i / max(1, len(Ps) - 1)) for i, P in enumerate(Ps)}
fig, ax = plt.subplots(1, 3, figsize=(13.4, 4.0), layout="constrained")
for P in Ps:
    r = runs[P]
    dd = r["dlog"] if r["dlog"] else [x["d"] for x in r["rec"]]       # dal loop.log: c'e' anche il d dell'iterazione fermata
    if dd:
        ax[0].plot(range(1, len(dd) + 1), dd, "o-", ms=4, color=col[P], label=f"P = {P:.2f}" + (" (fermata)" if r["ferma"] else ""))
    w = [(x["it"], x["Wdn"][1]) for x in r["rec"] if "Wdn" in x]
    if "dn" in r["seme"]:
        w = [(0, r["seme"]["dn"][1][1])] + w
    if w:
        ax[1].semilogy(*zip(*w), "o-", ms=4, color=col[P])
    if r["rec"]:
        x = r["rec"][-1]
        mm = x["q"] < 1.3
        ax[2].plot(x["q"][mm], 1e3 * x["riga"][mm], color=col[P])
ax[0].axhline(0, color="0.4", lw=0.8, ls="--")
ax[0].set(xlabel="iterazione", ylabel=r"$d = s - \max_Q \mathrm{Re}\,\Gamma_{\rm raw}^{-1}(Q,0)$", title="distanza dalla linea")
ax[1].set(xlabel="iterazione (0 = seme)", ylabel=r"$-\mathrm{Im}\,\Sigma_\downarrow(k_F,\ \omega = 10^{-2})$", title="smorzamento del minoritario")
ax[2].axhline(0, color="0.4", lw=0.8, ls="--")
ax[2].set(xlabel=r"$Q/Q_{FF}$", ylabel=r"$10^3\,[\mathrm{Re}\,\Gamma^{-1}(Q,0)]$ (ultima iterazione)", title="riga statica a g fisso")
ax[0].legend(loc="best")
for a in ax:
    a.minorticks_on()
    a.tick_params(direction="in", top=True, right=True, which="both")
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(C, f"analisi_g40.{ext}"), dpi=200)
print(os.path.join(C, "analisi_g40.png"))
