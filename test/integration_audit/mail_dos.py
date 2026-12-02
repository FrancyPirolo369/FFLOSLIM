#!/usr/bin/env python3
"""Scheda comune della densita' degli stati N_s(omega) = int k dk A_s(k, omega) (asintoto libero 1/2) per le P delle schede
della mail (stesse iterazioni di mail_package.py).  A ricostruita con Dyson da Sigma su k 8 volte piu' fitta, allargamento
di visualizzazione Gamma = 0.02 (test/plot_dos.py).  (a) N_dn e (b) N_up a bassa energia, (c) N_dn su tutta la scala del
minoritario (polarone repulsivo ad alta P).  Dati in scheda_dos.txt.
Uso (radice di SLIM): python3 test/integration_audit/mail_dos.py [CARTELLA_USCITA]"""
import glob
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "test")
sys.path.insert(0, "test/integration_audit")
from plot_dos import dos  # noqa: E402
from mail_package import OUT, SHEETS, it_dir, last_complete  # noqa: E402

COL = ["#D55E00", "#E69F00", "#009E73", "#0072B2", "#000000"]
W_LO = np.arange(-3.0, 3.0 + 1e-9, 0.004)


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else OUT
    os.makedirs(out_dir, exist_ok=True)
    plt.rcParams.update({"font.size": 13, "lines.linewidth": 1.8})
    fig, ax = plt.subplots(1, 3, figsize=(22, 6.8), layout="constrained")
    fh = open(os.path.join(out_dir, "scheda_dos.txt"), "w")
    fh.write("# Densita' degli stati N_s(omega) = int k dk A_s(k,omega) (libero: 1/2 sopra il fondo della banda); A da Dyson su k 8x piu' fitta,\n"
             "# allargamento di visualizzazione Gamma = 0.02.  Un blocco per P e finestra: colonne omega  N_up  N_dn\n")
    for (P, runs), col in zip(SHEETS, COL):
        run, it = last_complete(runs)
        if run is None:
            print(f"P {P:.2f}: niente in locale")
            continue
        up = glob.glob(it_dir(run, it, "next_cubes", "A_komega_spinup_iter*.npz"))[0]
        dn = glob.glob(it_dir(run, it, "next_cubes", "A_komega_spindown_iter*.npz"))[0]
        s0 = float(np.load(dn)["sigma0"])
        w_hi = np.linspace(-5.0, max(10.0, abs(s0) + 45.0), 2500)      # sotto il taglio k <= 8 dell integrale
        Nu, mu_up, _ = dos(up, W_LO, 0.02, 8, 8.0)
        Nd, mu_dn, _ = dos(dn, W_LO, 0.02, 8, 8.0)
        Ndh, _, _ = dos(dn, w_hi, 0.02, 8, 8.0)
        lab = f"P = {P:.2f}"
        ax[0].plot(W_LO, Nd, color=col, label=lab)
        ax[1].plot(W_LO, Nu, color=col, label=lab)
        ax[2].plot(w_hi, Ndh, color=col, label=lab)
        i0 = int(np.argmin(np.abs(W_LO)))
        print(f"P {P:.2f} ({run} it{it}): N_up(0) {Nu[i0]:.3f}  N_dn(0) {Nd[i0]:.3f}  (libero 0.5)")
        fh.write(f"\n# P = {P:.2f} ({run} it{it}), bassa energia: omega  N_up  N_dn\n")
        fh.writelines(f"{a:.4f} {b:.5e} {c:.5e}\n" for a, b, c in zip(W_LO, Nu, Nd))
        fh.write(f"\n# P = {P:.2f} ({run} it{it}), scala intera del minoritario: omega  N_dn\n")
        fh.writelines(f"{a:.4f} {b:.5e}\n" for a, b in zip(w_hi, Ndh))
    fh.close()
    for a, t in zip(ax, ("(a) minoritario, bassa energia", "(b) maggioritario, bassa energia",
                         "(c) minoritario, scala intera (polarone repulsivo ad alta P)")):
        a.axhline(0.5, color="0.5", lw=1, ls="--")
        a.axvline(0.0, color="0.7", lw=0.8)
        a.set(xlabel=r"ω / E$_F^0$", ylabel="N(ω)", title=t, ylim=(0, None))
        a.grid(alpha=0.3, lw=0.5)
        a.legend(frameon=False, fontsize=11)
    ax[2].text(0.98, 0.52, "libero: 1/2", transform=ax[2].get_yaxis_transform(), ha="right", va="bottom", color="0.4", fontsize=11)
    fig.suptitle("Densità degli stati sulla linea critica", fontsize=17)
    out = os.path.join(out_dir, "scheda_dos.png")
    fig.savefig(out, dpi=90)
    print(out)


if __name__ == "__main__":
    main()
