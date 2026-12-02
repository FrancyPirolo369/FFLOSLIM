#!/usr/bin/env python3
"""Occupazione e contatto a k grande dagli output di occupazione.py (occ_<tag>_O<nodi>[_variante].npz), 12 nov 2026.
Pannelli, per specie (continuo = up, tratteggiato = dn):
  (a) n(k) in log-log: dalla G del ciclo (Dyson), prima passata (buche dello stato) e buche autoconsistenti (punto fisso);
      la retta punteggiata e' la legge di Tan C / (k^2 + a0/2)^2 con C = R(K_MAX) del conto principale;
  (b) R(k) = n(k) (k^2 + a0/2)^2, la funzione di contatto: a k grande deve essere piatta (= C) e uguale per le due specie;
  (c) quanta densita' sta oltre k: int_k^inf k' n(k') dk' / 2pi diviso la densita' di Luttinger kF^2 / 4pi (oltre K_MAX coda di Tan).
Uso (radice di SLIM): python3 test/integration_audit/contatto_plot.py M0.97poliKL   [CT_R = cartella degli npz, default out/report_20261110]
Uscita: out/matsubara_buono/contatto_<tag>.png"""
import glob
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RD = os.environ.get("CT_R", "out/report_20261110")
OUT = os.environ.get("CT_OUT", "out/matsubara_buono")
INK, MUTED, GRID, SURF = "#1f1f1e", "#6b6b68", "#e4e3df", "#fcfcfb"
# varianti: colore per il taglio in Q (sequenziale, un tono), il conto principale in arancio
STILE = {"": ("#eb6834", "QC 12 (principale)"), "_qcub6": ("#9ec5f0", "QC 6"), "_qcub12": ("#eb6834", "QC 12"),
         "_qcub16": ("#1c5cab", "QC 16"), "_qc6": ("#9ec5f0", "QC 6"), "_qc12": ("#eb6834", "QC 12"), "_qc16": ("#1c5cab", "QC 16"),
         "_qc20": ("#0b2e5c", "QC 20")}


GRIGLIA = os.environ.get("CT_GRIGLIA", "100")        # nodi della tabella di Gamma (O100 = fino a 600, la griglia pulita, 12 nov)


def carica(tag):
    """il conto principale occ_<tag>_O<GRIGLIA>.npz; con CT_VARIANTI=1 anche le varianti di controllo (taglio in Q)"""
    out = {}
    for f in sorted(glob.glob(f"{RD}/occ_{tag}_O*.npz")):
        m = re.match(rf"occ_{re.escape(tag)}_O(\d+)(.*)\.npz", os.path.basename(f))
        if not m or m.group(2) not in STILE or m.group(1) != GRIGLIA:
            continue
        if m.group(2) and os.environ.get("CT_VARIANTI", "0") != "1":
            continue
        out[(m.group(1), m.group(2))] = np.load(f)
    return out


def figura(tag):
    P = float(tag[1:5])
    kf = {"up": np.sqrt(1 + P), "dn": np.sqrt(1 - P)}
    dati = carica(tag)
    if not dati:
        print(f"{tag}: nessun occ_{tag}_O{GRIGLIA}.npz in {RD}")
        return
    chiavi = sorted(dati, key=lambda c: (-int(c[0]), c[1] not in ("", "_qcub12", "_qc12")))
    princ = dati[chiavi[0]]
    nuovo_fmt = "n1_up" in princ.files                     # 12 nov: buche autoconsistenti (prima passata salvata accanto al punto fisso)
    ARA, CHIARO = "#eb6834", "#f3b79d"
    fig, ax = plt.subplots(1, 3, figsize=(16.5, 5.4), layout="constrained")
    k = princ["k"]
    kc = princ["kchk"]
    rmax = 0.0
    for s, ls, mk in (("up", "-", "o"), ("dn", "--", "s")):
        nome = "maggioritario" if s == "up" else "minoritario"
        a2 = np.sqrt(princ[f"RF_{s}"] / princ[f"nF_{s}"]) - k ** 2                  # a0/2 da R = n (k^2 + a0/2)^2
        nF, RF = princ[f"nF_{s}"], princ[f"RF_{s}"]
        fuori = k >= kf[s]
        rmax = max(rmax, float(np.max(RF[k >= 4.0])) if (k >= 4.0).any() else float(RF[-1]))
        # Dyson dello stato e prima passata (riferimenti), poi il punto fisso
        ax[0].loglog(k, np.where(princ[f"nG_{s}"] > 0, princ[f"nG_{s}"], np.nan), color=MUTED, ls=ls, lw=1.1,
                     label="dalla G del ciclo (Dyson)" if s == "up" else None)
        ax[1].plot(k[fuori], princ[f"RG_{s}"][fuori], color=MUTED, ls=ls, lw=1.1, label="dalla G del ciclo (Dyson)" if s == "up" else None)
        if nuovo_fmt:
            ax[0].loglog(k, princ[f"n1_{s}"], color=CHIARO, ls=ls, lw=1.3, label="prima passata (buche dello stato)" if s == "up" else None)
            ax[1].plot(k[fuori], princ[f"R1_{s}"][fuori], color=CHIARO, ls=ls, lw=1.3, label="prima passata (buche dello stato)" if s == "up" else None)
        ax[0].loglog(k, np.where(nF > 0, nF, np.nan), color=ARA, ls=ls, lw=1.8, label=f"buche autoconsistenti, {nome}")
        ax[1].plot(k[fuori], RF[fuori], color=ARA, ls=ls, lw=1.8, marker=mk, ms=3, label=f"buche autoconsistenti, {nome}")
        if kc.size:
            ax[1].plot(kc, princ[f"Rchk_{s}"], color=ARA, ls="none", marker=mk, ms=5, mfc=SURF)
        C = float(RF[-1])                                   # il plateau: R all'ultimo k del conto (K_MAX)
        if s == "up":
            kt = np.geomspace(max(2.0, k[0]), 40.0, 100)
            ax[0].loglog(kt, C / (kt ** 2 + np.interp(kt, k, a2)) ** 2, color=INK, ls=":", lw=1.2, label=f"Tan, C = R({k[-1]:g}) = {C:.3g}")
        # densita' oltre k (occupazione usata + coda di Tan oltre K_MAX), in unita' della densita' di Luttinger
        nl = kf[s] ** 2 / (4 * np.pi)
        coda = RF[-1] / (4 * np.pi * (k[-1] ** 2 + a2[-1]))
        integ = k * nF / (2 * np.pi)
        oltre = np.array([np.trapezoid(integ[i:], k[i:]) for i in range(k.size)]) + coda
        tot = princ[f"nlib_{s}"]                            # uno scalare (buche autoconsistenti); prima una tabella per k_x
        tot = float(tot) if tot.ndim == 0 else float(tot[1, 1])
        ax[2].semilogy(k, oltre / nl, color=ARA, ls=ls, lw=1.8, label=f"{nome}: n / n_Luttinger totale = {tot:.4f}")
        ax[2].axvline(kf[s], color=GRID, lw=1)
    ax[0].set(xlabel="k  (unità di k_F medio)", ylabel="n(k)", title=f"Occupazione, P = {P:.2f}")
    ax[1].set(xlabel="k", ylabel="R(k) = n(k) (k² + a0/2)²", title="Funzione di contatto: piatta = C (Tan)", ylim=(0.0, 1.6 * rmax))
    ax[2].set(xlabel="k", ylabel="densità oltre k / densità di Luttinger", title="Dove sta la densità (righe verticali: k_F)")
    for a in ax:
        a.legend(fontsize=8)
    fig.suptitle(f"{tag}: continuo = maggioritario, tratteggiato = minoritario; simboli vuoti = oltre K_MAX (controllo della piattezza)",
                 fontsize=11)
    os.makedirs(OUT, exist_ok=True)
    f = f"{OUT}/contatto_{tag}.png"
    fig.savefig(f, dpi=120)
    plt.close(fig)
    print(f)


if __name__ == "__main__":
    plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.grid": True, "grid.color": GRID,
                         "grid.linewidth": 0.6, "font.size": 9, "legend.frameon": False})
    for t in sys.argv[1:] or ["M0.97poliKL"]:
        figura(t)
