"""Densita' degli stati N(omega) = integrale di k A(k, omega) dk (gas libero: 1/2), piu' polarizzazioni sovrapposte.
A ricostruita con Dyson da Sigma su una griglia in k 8 volte piu' fitta, allargata di GAMMA (test/plot_dos.py).
Lanciare con: python3 test/integration_audit/schede/dos.py"""
import glob
import sys

import numpy as np
import matplotlib.pyplot as plt

import comune

sys.path.insert(0, "test")
from plot_dos import dos  # noqa: E402

# ===== SCEGLI QUI =====
POLARIZZAZIONI = [0.10, 0.20, 0.30]
SPIN = "dn"                # "dn" minoritario, "up" maggioritario
WMIN, WMAX = -3.0, 3.0
GAMMA = 0.02               # allargamento di visualizzazione
# ======================

w = np.arange(WMIN, WMAX, 0.004)
fig, ax = plt.subplots(figsize=(9, 6.5), layout="constrained")
for P, colore in zip(POLARIZZAZIONI, comune.COLORI):
    D = comune.carica(P)
    cuba = glob.glob(f"out/cluster/{D['run']}/iter{D['it']:03d}/next_cubes/A_komega_spin{'down' if SPIN == 'dn' else 'up'}_*.npz")[0]
    N, _, _ = dos(cuba, w, GAMMA, 8, 8.0)
    ax.plot(w, N, color=colore, label=D["nome"])

ax.axhline(0.5, color="0.6", ls="--")
ax.set(xlabel=r"ω / E$_F^0$", ylabel="N(ω)", ylim=(0, None), title=f"densità degli stati, spin {SPIN}")
ax.legend(frameon=False)
ax.grid(alpha=0.3)
comune.salva(fig, f"dos_{SPIN}")
