#!/usr/bin/env python3
"""La geometria (tangenza a Q_FF) frequenza per frequenza (4 nov 2026).  Per ogni w, peso W(Q; w) = int dtheta Re[radiale]:
sotto Q_FF le circonferenze non si toccano, sopra si tagliano, quindi il picco e' da un solo lato.  Linearizzando:
  W ~ Re[1 / sqrt(dQ + i Geff(w))],  Geff = (w + Gamma_up) / (2 kF_up) + (w + Gamma_dn) / (2 kF_dn)
che ha il massimo a dQ = Geff / sqrt(3) esatto (non a dQ = 0), e tende a Q_FF solo se Geff -> 0.
Stampa massimo trovato contro previsto, con e senza smorzamento, poi quali w fanno la cupola: W(Q_top) - W(Q_FF) per decade.
Uso (radice di SLIM): python3 test/integration_audit/modello_gusci.py RUN:IT Q_top/Q_FF [RUN:IT Q_top/Q_FF ...]"""
import glob
import sys

import numpy as np

from modello_cupola import radiale
from modello_potenze import NTH, OM, dalla_riga

GUSCI = [1e-5, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2]
XS = 1 + np.concatenate((-np.geomspace(0.3, 1e-4, 40), [0.0], np.geomspace(1e-4, 1.5, 300)))


def nodi(Q, mu, md):
    qff = np.sqrt(mu) - np.sqrt(md)
    th = np.concatenate((np.geomspace(1e-8, np.pi, NTH), np.linspace(0, np.pi, NTH)))
    if abs(Q - qff) > 1e-12:
        h = np.arccos(np.clip((mu + Q * Q - md) / (2 * np.sqrt(mu) * Q), -1, 1))
        g = np.geomspace(1e-9, 0.5, NTH // 3)
        th = np.concatenate((th, np.abs(h - g), h + g, [h]))
    return np.unique(th[(th >= 0) & (th <= np.pi)])


def peso(Q, a, b, mu, md):
    """W(Q) per ogni coppia (a, b): vettori lunghi come le frequenze."""
    th = nodi(Q, mu, md)
    out = np.empty((a.size, th.size))
    for i in range(0, th.size, 200):
        t = th[i:i + 200]
        out[:, i:i + 200] = radiale(a[:, None], b[:, None], Q, np.cos(t)[None, :], mu, md).real
    return np.trapezoid(out, th, axis=1) / (2 * np.pi ** 3)


def main():
    arg = sys.argv[1:]
    for s, xtop in zip(arg[0::2], arg[1::2]):
        run, it = s.split(":")
        xtop = float(xtop)
        up = np.load(glob.glob(f"{run}/iter{int(it):03d}/next_cubes/A_komega_spinup_*.npz")[0], allow_pickle=True)
        dn = np.load(glob.glob(f"{run}/iter{int(it):03d}/next_cubes/A_komega_spindown_*.npz")[0], allow_pickle=True)
        mu, md = float(up["mu_up"]), float(up["mu_dn"])
        ku, kd = np.sqrt(mu), np.sqrt(md)
        qff = ku - kd
        gu, _ = dalla_riga(up, ku)
        gd, _ = dalla_riga(dn, kd)
        print(f"\n{run} it{it}: Q_FF {qff:.5f}\n  w        | senza smorzamento: previsto trovato | con smorzamento: Geff  previsto trovato")
        for w in GUSCI:
            gau, gad = float(np.interp(w, OM, gu)), float(np.interp(w, OM, gd))
            riga = []
            for gs, gi in ((0.0, 0.0), (gau, gad)):
                a, b = np.array([w + gs]), np.array([w + gi])
                ge = (w + gs) / (2 * ku) + (w + gi) / (2 * kd)
                wq = np.array([peso(x * qff, a, b, mu, md)[0] for x in XS])
                riga.append((ge, 1 + ge / np.sqrt(3) / qff, XS[int(np.argmax(wq))]))
            print(f"  {w:8.0e} | {riga[0][1]:8.4f} {riga[0][2]:8.4f}            | {riga[1][0]:8.5f} {riga[1][1]:8.4f} {riga[1][2]:8.4f}", flush=True)
        for nome, a, b in (("con smorzamento", OM + gu, OM + gd), ("senza smorzamento", OM, OM)):
            d = peso(xtop * qff, a, b, mu, md) - peso(qff, a, b, mu, md)
            print(f"  {nome}: W(Q_top = {xtop} Q_FF) - W(Q_FF) per decade di w [1e-5], somma = {1e5 * np.trapezoid(d, OM):+.1f}")
            bordi = [1e-13, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 2000]
            print("    " + "  ".join(f"[{p:.0e},{q:.0e}] {1e5 * np.trapezoid(d[(OM >= p) & (OM <= q)], OM[(OM >= p) & (OM <= q)]):+.1f}" for p, q in zip(bordi, bordi[1:])))


if __name__ == "__main__":
    main()
