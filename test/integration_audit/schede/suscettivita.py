"""Inverso della suscettivita' di coppia: ReGamma^-1(Q, Omega) contro Q / Q_FF a Omega fissato (striscia della tabella).
A OMEGA = 0 e' la suscettivita' statica: il massimo indica il canale (Q = 0 pBCS, Q = Q_FF FFLO).
Lanciare con: python3 test/integration_audit/schede/suscettivita.py"""
import numpy as np
import matplotlib.pyplot as plt

import comune

# ===== SCEGLI QUI =====
POLARIZZAZIONI = [0.30, 0.85, 0.97]     # oppure ad esempio [comune.carica(run="P0p97_m67ysgt", it=12)]
OMEGA = 0.0                             # striscia a questa frequenza
QMAX = 1.25                             # in unita' di Q_FF
RELATIVO = True                         # True: differenza da Q = 0, in unita' di 1e-5
# ======================

fig, ax = plt.subplots(figsize=(9, 6.5), layout="constrained")
for P, colore in zip(POLARIZZAZIONI, comune.COLORI):
    D = P if isinstance(P, dict) else comune.carica(P)
    q = np.asarray(D["tab"]["q"]).ravel()
    w = np.asarray(D["tab"]["omega"]).ravel()
    j = int(np.argmin(np.abs(w - OMEGA)))
    y = np.asarray(D["tab"]["ReInvGamma"])[:, j]
    if RELATIVO:
        y = 1e5 * (y - y[0])
    m = q <= QMAX * D["qff"]
    ax.plot(q[m] / D["qff"], y[m], color=colore, label=D["nome"])

ax.axvline(1.0, color="0.6", ls=":")
ax.set(xlabel="Q / Q_FF", ylabel=r"Re$\Gamma^{-1}$(Q, Ω)" + (r" − Re$\Gamma^{-1}$(0, Ω)  [10$^{-5}$]" if RELATIVO else ""),
       title=f"inverso della suscettività di coppia, Ω = {w[j]:.3g}")
ax.legend(frameon=False)
ax.grid(alpha=0.3)
comune.salva(fig, "suscettivita")
