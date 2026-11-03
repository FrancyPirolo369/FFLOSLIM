"""Occupazioni n(k) = integrale di A(k, omega) per omega < 0, piu' polarizzazioni sovrapposte.
Pieno = maggioritario, tratteggio = minoritario.
Lanciare con: python3 test/integration_audit/schede/nk.py"""
import numpy as np
import matplotlib.pyplot as plt

import comune

# ===== SCEGLI QUI =====
POLARIZZAZIONI = [0.30, 0.85, 0.97]
LOG = False                # True: assi log-log (coda C/k^4)
KMAX = 3.0                 # k massimo (solo con LOG = False)
# ======================

fig, ax = plt.subplots(figsize=(9, 6.5), layout="constrained")
for P, colore in zip(POLARIZZAZIONI, comune.COLORI):
    D = comune.carica(P)
    for spin, stile in (("up", "-"), ("dn", "--")):
        c = D[spin]
        n = [np.trapezoid(np.where(w < 0, A, 0.0), w) for w, A in zip(c["w"], c["A"])]
        ax.plot(c["k"], n, stile, color=colore, label=f"{D['nome']}, {spin}")

if LOG:
    ax.set(xscale="log", yscale="log", ylim=(1e-8, 1.5))
else:
    ax.set(xlim=(0, KMAX))
ax.set(xlabel=r"k / k$_F^0$", ylabel="n(k)", title="occupazioni (pieno up, tratteggio dn)")
ax.legend(frameon=False, fontsize=10)
ax.grid(alpha=0.3)
comune.salva(fig, "nk")
