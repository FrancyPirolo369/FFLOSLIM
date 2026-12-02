"""Self-energy Sigma(k, omega) di uno spin a k fissato (striscia), piu' polarizzazioni sovrapposte.
Pieno = ImSigma, tratteggio = ReSigma, punto = Sigma(k_F, 0).
Lanciare con: python3 test/integration_audit/schede/sigma.py"""
import numpy as np
import matplotlib.pyplot as plt

import comune

# ===== SCEGLI QUI =====
POLARIZZAZIONI = [0.30, 0.85]
SPIN = "dn"                # "dn" minoritario, "up" maggioritario
K = None                   # None = k_F dello spin; un numero = quel k
WMIN, WMAX = -100.0, 140.0 # finestra in omega (a 0.10-0.30 Sigma e' calcolata solo fino a 144)
# ======================

fig, ax = plt.subplots(figsize=(10, 6.5), layout="constrained")
for P, colore in zip(POLARIZZAZIONI, comune.COLORI):
    D = comune.carica(P)
    c = D[SPIN]
    k = np.asarray(c["k"])
    j = int(np.argmin(np.abs(k - (K if K is not None else np.sqrt(D["mu_dn" if SPIN == "dn" else "mu_up"])))))
    w = np.asarray(c["w"][j])
    m = (w >= WMIN) & (w <= WMAX)
    ax.plot(w[m], np.asarray(c["ImS"][j])[m], "-", color=colore, label=f"{D['nome']}, k = {k[j]:.3f}")
    ax.plot(w[m], np.asarray(c["ReS"][j])[m], "--", color=colore)
    ax.plot(0, float(c["sigma0"]), "o", color=colore)

ax.axhline(0, color="0.6", lw=0.8)
ax.set_xscale("symlog", linthresh=1.0)     # togliere questa riga per l'asse lineare
ax.set(xlabel=r"ω / E$_F^0$", ylabel=f"Σ_{SPIN}(k, ω)", title="self-energy (pieno Im, tratteggio Re)")
ax.legend(frameon=False)
ax.grid(alpha=0.3)
comune.salva(fig, f"sigma_{SPIN}")
