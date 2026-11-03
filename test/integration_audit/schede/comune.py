"""Caricamento dei dati per i plotter di questa cartella.

Unita': hbar = 1, 2m = 1 (eps_k = k^2), E_F^0 = (mu_up + mu_dn)/2 = 1, k_F^0 = 1.
carica(P) usa il run di default di quella P (dizionario RUN); carica(run="P0p30_d1e4", it=30) un run qualsiasi.
Senza it prende l'ultima iterazione che ha le cube in out/cluster/<run>.
"""
import glob
import os

import numpy as np

SLIM = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
os.chdir(SLIM)
CARTELLA = "out/report_20261030/singoli"          # dove finiscono figure e dati

# polarizzazione -> run di default
RUN = {0.10: "P0p10_d1e6x", 0.20: "P0p20_d1e6x", 0.30: "P0p30_d1e6x", 0.85: "P0p85_cvugtO", 0.90: "P0p90_hp10drgtO", 0.97: "P0p97_m67ysgt"}
COLORI = ["#D55E00", "#E69F00", "#009E73", "#0072B2", "#000000", "#CC79A7"]


def carica(P=None, run=None, it=None):
    """Dizionario con: up, dn (cube: k, w, A, ReS, ImS, sigma0), mu_up, mu_dn, P, qff,
    tab (tabella di Gamma^-1: q, omega, ReInvGamma, ImInvGamma) e crit (Gamma al punto critico: q, omega, A_pair = -ImGamma/pi,
    pair_q_selected), se ci sono."""
    run = run or RUN[P]
    d = os.path.join("out/cluster", run)
    if it is None:   # l'ultima con cube e tabella di Gamma; se nessuna ha la tabella, l'ultima con le cube
        con_cube = [x for x in glob.glob(f"{d}/iter[0-9][0-9][0-9]") if glob.glob(f"{x}/next_cubes/A_komega_spindown_*.npz")]
        complete = [x for x in con_cube if glob.glob(f"{x}/pairbuild/pair/pair_gamma_table.npz")]
        it = max(int(x[-3:]) for x in (complete or con_cube))
    base = f"{d}/iter{it:03d}"
    D = dict(run=run, it=it)
    D["up"] = np.load(glob.glob(f"{base}/next_cubes/A_komega_spinup_*.npz")[0], allow_pickle=True)
    D["dn"] = np.load(glob.glob(f"{base}/next_cubes/A_komega_spindown_*.npz")[0], allow_pickle=True)
    D["mu_up"] = float(np.asarray(D["up"]["mu_up"]).reshape(-1)[0])
    D["mu_dn"] = float(np.asarray(D["dn"]["mu_dn"] if "mu_dn" in D["dn"].files else D["dn"]["mu_down"]).reshape(-1)[0])
    D["P"] = (D["mu_up"] - D["mu_dn"]) / (D["mu_up"] + D["mu_dn"])
    D["qff"] = np.sqrt(D["mu_up"]) - np.sqrt(D["mu_dn"])
    if os.path.exists(f"{base}/pairbuild/pair/pair_gamma_table.npz"):
        D["tab"] = np.load(f"{base}/pairbuild/pair/pair_gamma_table.npz", allow_pickle=True)
    if os.path.exists(f"{base}/density/proxy_pair_pinned.npz"):
        D["crit"] = np.load(f"{base}/density/proxy_pair_pinned.npz")
    D["nome"] = f"P = {D['P']:.2f} ({run} it{it})"
    return D


def salva(fig, nome, dati=None, intestazione=""):
    """Salva la figura (e, se dati non e' None, il file di testo con le stesse colonne) in CARTELLA."""
    os.makedirs(CARTELLA, exist_ok=True)
    fig.savefig(f"{CARTELLA}/{nome}.png", dpi=100)
    if dati is not None:
        np.savetxt(f"{CARTELLA}/{nome}.txt", dati, header=intestazione)
    print(f"{CARTELLA}/{nome}.png")
