"""Funzione spettrale A(k, omega) di uno spin.
STRISCIA_K = None: mappa in (k, omega) (colore in log10).  STRISCIA_K = valore: striscia a k fissato, contro omega.
Lanciare con: python3 test/integration_audit/schede/akw.py"""
import numpy as np
import matplotlib.pyplot as plt

import comune

# ===== SCEGLI QUI =====
P = 0.97
SPIN = "dn"                # "dn" minoritario, "up" maggioritario
STRISCIA_K = None          # None = mappa; un numero = striscia a quel k (in unita' di k_F^0)
KMAX = 4.0                 # mappa: k massimo
WMIN, WMAX = -3.0, 10.0    # finestra in omega (polarone repulsivo a 0.97: ad esempio 90, 140)
# ======================

D = comune.carica(P)
c = D[SPIN]
k = np.asarray(c["k"])

fig, ax = plt.subplots(figsize=(9, 7), layout="constrained")
if STRISCIA_K is None:
    w = np.linspace(WMIN, WMAX, 600)
    righe = np.flatnonzero(k <= KMAX)
    A = np.array([np.interp(w, c["w"][j], c["A"][j]) for j in righe])       # ogni riga k ha la sua griglia in omega
    im = ax.pcolormesh(k[righe], w, np.log10(np.clip(A, 1e-4, None)).T, cmap="magma", vmin=-3, vmax=2, shading="nearest",
                       rasterized=True)
    fig.colorbar(im, ax=ax, label=r"log$_{10}$ A(k, ω)")
    for kf in (np.sqrt(D["mu_dn"]), np.sqrt(D["mu_up"])):
        ax.axvline(kf, color="w", ls="--", lw=0.8)
    ax.set(xlabel=r"k / k$_F^0$", ylabel=r"ω / E$_F^0$")
    nome, dati = f"akw_{SPIN}_P{D['P']:.2f}", None
else:
    j = int(np.argmin(np.abs(k - STRISCIA_K)))
    w, A = np.asarray(c["w"][j]), np.asarray(c["A"][j])
    m = (w >= WMIN) & (w <= WMAX)
    ax.semilogy(w[m], A[m], color="#0072B2")
    ax.set(xlabel=r"ω / E$_F^0$", ylabel="A(k, ω)", title=f"k = {k[j]:.3f}")
    ax.grid(alpha=0.3)
    nome, dati = f"akw_{SPIN}_P{D['P']:.2f}_k{k[j]:.3f}", np.column_stack([w[m], A[m]])
fig.suptitle(f"{D['nome']}, spin {SPIN}")
comune.salva(fig, nome, dati, "omega  A")
