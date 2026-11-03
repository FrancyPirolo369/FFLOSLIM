"""Peso spettrale di coppia 2m |ImGamma(Q, Omega)| al punto critico (la Gamma usata da Sigma), come la Fig. 7 dell'articolo.
STRISCIA_Q = None: mappa in (Q, Omega).  STRISCIA_Q = valore: striscia a Q fissato, contro Omega.
Lanciare con: python3 test/integration_audit/schede/spettro_coppia.py"""
import numpy as np
import matplotlib.pyplot as plt

import comune

# ===== SCEGLI QUI =====
P = 0.30
STRISCIA_Q = None          # None = mappa; un numero = striscia a quel Q (in unita' di k_F^0)
QMAX = 3.0                 # mappa: Q massimo
WMIN, WMAX = -2.0, 2.0     # finestra in Omega (ad alta P ad esempio -3, 90)
VMAX = 50.0                # mappa: massimo della scala di colore (lineare)
# ======================

D = comune.carica(P)
q, w = np.asarray(D["crit"]["q"]), np.asarray(D["crit"]["omega"])
img = np.pi * np.abs(np.asarray(D["crit"]["A_pair"]))           # 2m |ImGamma| = pi |A_pair|  (2m = 1)
m = (w >= WMIN) & (w <= WMAX)

fig, ax = plt.subplots(figsize=(9, 7), layout="constrained")
if STRISCIA_Q is None:
    qf = np.linspace(0, QMAX, 301)                               # righe Q interpolate: la griglia in Q della tabella e' rada
    mappa = np.array([np.interp(qf, q, img[:, j]) for j in np.flatnonzero(m)])
    im = ax.pcolormesh(qf, w[m], mappa, cmap="turbo", vmin=0, vmax=VMAX, shading="nearest", rasterized=True)
    fig.colorbar(im, ax=ax, label=r"2m |Im$\Gamma$(Q,Ω)|", extend="max")
    ax.plot(float(D["crit"]["pair_q_selected"]), 0, "*", color="w", ms=15, mec="k")
    ax.set(xlabel=r"Q / k$_F^0$", ylabel=r"Ω / E$_F^0$", xlim=(0, QMAX), ylim=(WMIN, WMAX))
    nome, dati = f"spettro_coppia_P{D['P']:.2f}", None
else:
    i = int(np.argmin(np.abs(q - STRISCIA_Q)))
    ax.semilogy(w[m], img[i, m], color="#0072B2")
    ax.set(xlabel=r"Ω / E$_F^0$", ylabel=r"2m |Im$\Gamma$(Q,Ω)|", title=f"Q = {q[i]:.3f}")
    ax.grid(alpha=0.3)
    nome, dati = f"spettro_coppia_P{D['P']:.2f}_Q{q[i]:.3f}", np.column_stack([w[m], img[i, m]])
fig.suptitle(D["nome"])
comune.salva(fig, nome, dati, "Omega  2m|ImGamma|")
