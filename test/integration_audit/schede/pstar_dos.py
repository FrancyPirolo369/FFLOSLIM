#!/usr/bin/env python3
"""p* (crossover di pseudogap, p* > p_c) dalle N_sigma(nu) in frequenze reali delle due serie a coupling fisso (2 dic 2026; domanda del
prof: "Riusciamo a definire una p* > p_c sotto la quale cominciano gli effetti precursori?").  Due criteri sulla buca a nu ~ 0:
  Pini:   p* = dove sparisce il MINIMO LOCALE vicino a nu = 0  -> misura: prominenza del minimo / N_min (va a zero);
  Ohashi-like (arXiv 2003.06095): pseudogap se il minimo vicino a nu = 0 e' almeno il 25% sotto il massimo che lo precede da nu < 0
          -> misura: D = 1 - N(nu_min) / max_{nu_min - W < nu < nu_min} N.
N dalle cache di sweep_dos_rf.py (ultima cuba, plot_dos.dos, kref 64, allargamento 0.002), lisciate con una gaussiana di larghezza SIG:
vicino a nu = 0 c'e' un rumore a denti (nodi omega della cuba) di 0.005-0.03 in N ad alta P, che da solo fa minimi locali.
Uso (da X_FFLO_SLIM): python3 test/integration_audit/schede/pstar_dos.py"""
import os
import numpy as np
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d

D = "out/integration_audit/dos_rf_20261129/"
OUT = "out/integration_audit/pstar_20261202/"
SERIE = [("pkA", "G = 0.0952", (0.45, 0.50, 0.55, 0.60, 0.70, 0.80, 0.90)),
         ("gm150", "g = -1.5", (0.20, 0.22, 0.25, 0.30, 0.35, 0.40))]
SIGS = (0.0, 0.002, 0.004, 0.008)    # gaussiana in nu (unita' di E_F), in piu' dell'allargamento lorentziano 0.002
FIN = 0.05                           # minimo cercato entro |nu| <= FIN
W = 0.30                             # massimo "che lo precede": entro nu_min - W .. nu_min
SOGLIA = 0.25


def buca(nu, N, sig):
    dnu = nu[1] - nu[0]
    Ns = gaussian_filter1d(N, sig / dnu, mode="nearest") if sig > 0 else N.copy()
    imin, pr = find_peaks(-Ns, prominence=0.0)
    vic = np.abs(nu[imin]) <= FIN
    if not vic.any():
        return dict(ok=False, Ns=Ns)
    j = np.flatnonzero(vic)[np.argmin(np.abs(nu[imin[vic]]))]
    i = imin[j]
    sx = (nu >= nu[i] - W) & (nu <= nu[i])
    iL = np.flatnonzero(sx)[np.argmax(Ns[sx])]
    return dict(ok=True, Ns=Ns, i=i, nu_min=nu[i], N_min=Ns[i], iL=iL, nu_L=nu[iL], N_L=Ns[iL], D=1 - Ns[i] / Ns[iL],
                prom=pr["prominences"][j] / Ns[i])


def rumore(nu, N):
    """rms di N - N lisciata (sig 0.008) a 0.02 < |nu| < 0.15, relativo a N: livello dei denti"""
    m = (np.abs(nu) > 0.02) & (np.abs(nu) < 0.15)
    Ns = gaussian_filter1d(N, 0.008 / (nu[1] - nu[0]), mode="nearest")
    return float(np.sqrt(np.mean(((N - Ns) / Ns)[m] ** 2)))


def p_soglia(P, y, s):
    """prima P (da sinistra) dove y scende sotto s, interpolazione lineare; None se mai"""
    for a in range(len(P) - 1):
        if y[a] >= s > y[a + 1]:
            return P[a] + (y[a] - s) / (y[a] - y[a + 1]) * (P[a + 1] - P[a])
    return None


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    righe, ris = [], {}
    for fam, tit, Ps in SERIE:
        for P in Ps:
            z = np.load(f"{D}P{P:.2f}".replace(".", "p") + f"_{fam}.npz")
            nu = z["nu"]
            for s in ("up", "dn"):
                N = z["N_" + s]
                ns = rumore(nu, N)
                for sig in SIGS:
                    b = buca(nu, N, sig)
                    ris[(fam, P, s, sig)] = b
                    if b["ok"]:
                        righe.append(f"{fam:6s} {P:.2f} {s:2s} {sig:.3f}  {b['nu_min']:+.4f} {b['N_min']:.4f}  {b['nu_L']:+.4f} {b['N_L']:.4f}  "
                                     f"{b['D']:.4f} {b['prom']:.4f}  {ns:.4f}")
                    else:
                        righe.append(f"{fam:6s} {P:.2f} {s:2s} {sig:.3f}  nessun minimo entro |nu| <= {FIN}            {ns:.4f}")
    intest = ("# serie P spin sig | nu_min N_min | nu_L N_L (max a sinistra entro W=0.3) | D_ohashi = 1 - N_min/N_L | prominenza/N_min (Pini) "
              "| rumore rms relativo dei denti")
    open(OUT + "buche.txt", "w").write(intest + "\n" + "\n".join(righe) + "\n")
    print(intest)
    print("\n".join(righe))
    print("\np* (D = 25%, Ohashi-like) e prominenza del minimo all'ultima P:")
    for fam, tit, Ps in SERIE:
        for s in ("up", "dn"):
            for sig in SIGS:
                Dv = [ris[(fam, P, s, sig)].get("D", 0.0) for P in Ps]
                pr = [ris[(fam, P, s, sig)].get("prom", 0.0) for P in Ps]
                ps = p_soglia(Ps, Dv, SOGLIA)
                print(f"  {tit:11s} {s}: sig {sig:.3f}  p*(25%) {'%.3f' % ps if ps else '--':>6s}   D: " + " ".join(f"{x:.3f}" for x in Dv)
                      + "   prom: " + " ".join(f"{x:.3f}" for x in pr))
