"""Stato delle run a P bassa con la ricetta finale (P0pXX_L6tT, 3 nov 2026), iterazione per iterazione.
Riga 1: disco ReGamma^-1(Q, 0) attorno a Q_FF rispetto al livello del pin (tabella dell'iterazione meno lo shift di
        Thouless; zero = critico).  Sopra zero = anello oltre il livello critico (ombreggiato per l'ultima tabella).
        Cerchi: esatto in Matsubara sulle cube d'ingresso di quella tabella, allineato a Q_FF.
Riga 2: densita' rispetto a quella libera allo stesso mu, cuba mescolata (piena) e passo grezzo alpha = 1 (vuota).
Riga 3: g di Thouless della tabella (loop.log) e g esatto sulle cube d'uscita di ogni iterazione.
Lanciare con: python3 test/integration_audit/schede/lowP_stato.py"""
import glob
import os
import re

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

import comune  # noqa: F401  (porta nella radice di SLIM)

RUNS = ["P0p10_L6tT", "P0p20_L6tT", "P0p30_L6tT", "P0p40_L6tT"]
E = "out/report_20261103/exact"
OUT = "out/report_20261103/lowP_stato.png"
gc = lambda v: -4.0 * np.pi * v - 0.5 * np.log(2.0)
SPIN = {"up": "#0072B2", "dn": "#D55E00"}

fig, axs = plt.subplots(3, len(RUNS), figsize=(4.4 * len(RUNS), 11), layout="constrained", squeeze=False)
for col, run in enumerate(RUNS):
    d = f"out/cluster/{run}"
    tabs = sorted(glob.glob(f"{d}/iter*/pairbuild/pair/pair_gamma_table.npz"))
    cmap = plt.get_cmap("viridis")
    ax = axs[0, col]
    for n, tp in enumerate(tabs):
        it = int(tp.split("/iter")[1][:3])
        t = np.load(tp, allow_pickle=True)
        pin = f"{d}/iter{it:03d}/density/proxy_pair_pinned.npz"
        if not os.path.exists(pin):
            continue
        sh = float(np.load(pin)["pair_shift"])
        qff = float(np.sqrt(t["mu_up"]) - np.sqrt(t["mu_dn"]))
        q, w = np.asarray(t["q"]), np.asarray(t["omega"])
        r = np.asarray(t["ReInvGamma"])[:, int(np.argmin(np.abs(w)))] - sh
        m = (q > 0.85 * qff) & (q < 1.15 * qff)
        c = cmap(n / max(len(tabs) - 1, 1))
        ax.plot(q[m] / qff, 1e5 * r[m], "-", color=c, lw=1.5, label=f"tabella it{it}")
        if tp == tabs[-1]:
            ax.fill_between(q[m] / qff, 0, 1e5 * r[m], where=r[m] > 0, color=c, alpha=0.2, label="oltre il livello critico")
        ef = f"{E}/exact_{run}_out{it - 1:03d}.npz"
        if os.path.exists(ef):
            e = np.load(ef)
            qe, re_ = np.asarray(e["q"]) / float(e["qff"]), np.asarray(e["re_inv_exact"])
            ie = int(np.argmin(np.abs(qe - 1.0)))
            k = (qe > 0.85) & (qe < 1.15)
            ax.plot(qe[k], 1e5 * (re_[k] - re_[ie] + r[int(np.argmin(np.abs(q - qff)))]), "o", mfc="none", color=c, ms=7)
    ax.axhline(0, color="0.3", lw=0.8)
    ax.axvline(1, color="0.6", ls=":", lw=0.8)
    ax.set(xlabel=r"Q / Q$_{FF}$", title=f"{run}")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=7.5, loc="lower center")

    ax = axs[1, col]
    for sp, key in (("up", 3), ("dn", 6)):
        its, mix, raw = [], [], []
        for f in sorted(glob.glob(f"{d}/iter*/density/density_summary.txt")):
            txt = open(f, errors="replace").read()
            a = re.search(r"^alpha_0\.4 .*$", txt, re.M)
            b = re.search(r"^alpha_1 .*$", txt, re.M)
            if a and b:
                its.append(int(f.split("/iter")[1][:3]))
                mix.append(float(a.group(0).split()[key].rstrip("%")))
                raw.append(float(b.group(0).split()[key].rstrip("%")))
        ax.plot(its, mix, "o-", color=SPIN[sp], label=f"{sp} cuba mescolata")
        ax.plot(its, raw, "o--", color=SPIN[sp], mfc="white", label=f"{sp} passo grezzo")
    ax.axhline(0, color="0.3", lw=0.8)
    ax.set(xlabel="iterazione")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=7.5)

    ax = axs[2, col]
    g = {}
    for line in open(f"{d}/loop.log", errors="replace"):
        mm = re.search(r"=== iter (\d+) PAIR: .*shift=(\S+)", line)
        if mm:
            g[int(mm.group(1))] = gc(float(mm.group(2)))
    ax.plot(list(g), list(g.values()), "s-", color="#0072B2", label="tabella (pin)")
    ex = []
    for ef in sorted(glob.glob(f"{E}/exact_{run}_out*.npz")):
        it = int(ef.split("_out")[1][:3])
        e = np.load(ef)
        qe, re_ = np.asarray(e["q"]), np.asarray(e["re_inv_exact"])
        ex.append((it, gc(re_[int(np.argmin(np.abs(qe - float(e["qff"]))))])))
    if ex:
        ax.plot([a + 1 for a, _ in ex], [b for _, b in ex], "o", color="black", mfc="#F0E442", ms=8,
                label="esatto sulle cube d'ingresso")
    ax.set(xlabel="iterazione (della tabella)")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=7.5)
axs[0, 0].set_ylabel(r"Re$\Gamma^{-1}$(Q,0) $-$ shift  [$10^{-5}$]  (0 = critico)")
axs[1, 0].set_ylabel("densita' - libera allo stesso mu  [%]")
axs[2, 0].set_ylabel(r"$g$ al pin Q$_{FF}$")
for ax in axs[1:].ravel():
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
fig.suptitle("P bassa, ricetta finale: anello oltre Q$_{FF}$ sopra il livello critico, densita', g")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=110)
print(OUT)
