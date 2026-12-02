#!/usr/bin/env python3
"""Linea critica T = 0 dal ciclo Matsubara sct_poli (storie poliKL) con le densita' dell'occupazione fedele (13 nov 2026).

Per ogni P con stato M<P>poliKL e conto occ_M<P>poliKL_O<nodi>.npz (occupazione.py, buche autoconsistenti):
  g del ciclo, Q*/Q_FF e cupola dall'ultima riga del log; n/n_Luttinger delle due specie (punto fisso e prima passata), P effettiva,
  contatto C = R(K_MAX), spostamento di g dovuto alle buche corrette (dal pin).
Uscite in LC_OUT (default out/matsubara_buono/linea_critica_20261113): linea.txt, linea.csv, linea.png.
Uso (radice di SLIM): python3 test/integration_audit/linea_critica.py [0.10 0.20 ...]
La pipeline in frequenze reali entra solo come confronto (valori del quadro al 5 nov; a P >= 0.90 quelle run non sono ferme)."""
import glob
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.environ.get("LC_R", "out/report_20261103/mini_sct")
RO = os.environ.get("LC_OCC", "out/report_20261110")
OUT = os.environ.get("LC_OUT", "out/matsubara_buono/linea_critica_20261113")
SUF = os.environ.get("LC_SUF", "poliKL")
NODI = os.environ.get("LC_NODI", "100")
# pipeline in frequenze reali, pin sul massimo (quadro del 5 nov); FERME = run che non salivano piu' all'ultima iterazione
PIPE = {0.10: -2.448, 0.20: -1.412, 0.30: -0.585, 0.40: 0.113, 0.50: 0.442, 0.65: 0.840, 0.70: 1.002, 0.75: 1.148, 0.80: 1.370,
        0.85: 1.528, 0.90: 1.694, 0.95: 1.936, 0.97: 1.990}
NON_FERME = (0.90, 0.95, 0.97)
BLU, ARA, CHIARO = "#2a78d6", "#eb6834", "#f3b79d"
INK, MUTED, GRID, SURF = "#1f1f1e", "#6b6b68", "#e4e3df", "#fcfcfb"


def leggi(P):
    tag = f"M{P:.2f}{SUF}"
    fl, fo = f"{R}/{tag}.log", f"{RO}/occ_{tag}_O{NODI}.npz"
    if not (os.path.exists(fl) and os.path.exists(fo)):
        return None
    t = open(fl, errors="ignore").read()
    v = re.findall(r"\[\S+ it(\d+)\] cupola ([-\d.]+)e-5 a ([\d.]+) Q_FF, D ([\d.]+) -> ([\d.]+), g ciclo ([-+][\d.]+)", t)
    if not v:
        return None
    it, cup, x, d0, d1, g = v[-1]
    z = np.load(fo)
    ku2, kd2 = 1 + P, 1 - P
    nu, nd = float(z["nlib_up"]), float(z["nlib_dn"])
    n1u, n1d = float(z["nlib1_up"]), float(z["nlib1_dn"])
    pe = lambda a, b: (a * ku2 - b * kd2) / (a * ku2 + b * kd2)
    return dict(P=P, tag=tag, it=int(it), ferma="convergenza:" in t, g=float(g), cupola=float(cup), x=float(x), D=float(d1),
                nu=nu, nd=nd, n1u=n1u, n1d=n1d, peff=pe(nu, nd), peff1=pe(n1u, n1d), Cu=float(z["RF_up"][-1]), Cd=float(z["RF_dn"][-1]),
                kmax=float(z["k"][-1]), Rc=(float(z["Rchk_up"][-1]) if z["Rchk_up"].size else np.nan),
                dg=-4 * np.pi * float(z["pin"]), passate=int(z["passate"]), dku=float(z["dk"]), dkd=float(z["dk_dn"]))


def main():
    Ps = [float(a) for a in sys.argv[1:]] or sorted({float(re.search(r"M(\d\.\d+)", f).group(1)) for f in glob.glob(f"{R}/M0.*{SUF}.npz")})
    L = [r for r in (leggi(P) for P in Ps) if r]
    if not L:
        print("nessuno stato con il suo conto dell'occupazione")
        return
    os.makedirs(OUT, exist_ok=True)
    kmax = L[0]["kmax"]
    testa = (f"Linea critica T = 0, ciclo Matsubara sct_poli (storie {SUF}, delta 1e-6, pin sul massimo) con occupazione fedele a buche "
             f"autoconsistenti (Gamma 600/{NODI}, coda di Tan da k = {kmax:g}).\n"
             "g = accoppiamento critico del ciclo; dg = spostamento di g con le buche corrette (dal pin); Q*/Q_FF e cupola = posizione e altezza\n"
             "(1e-5, sopra Q_FF) del massimo statico; n/n_L = densita' su densita' di Luttinger (fra parentesi la prima passata, cioe' con le\n"
             f"buche dello stato del ciclo); C = R({kmax:g}) = contatto, uguale nelle due specie; g pipe = pipeline in frequenze reali (quadro del\n"
             "5 nov; * = run non ferma).\n")
    righe = [f"{'P':>5s} {'it':>3s} {'g':>9s} {'dg':>9s} {'Q*/Q_FF':>8s} {'cupola':>7s} {'D':>7s}   {'n/n_L up':>16s} {'n/n_L dn':>16s} {'P_eff':>7s} "
             f"{'C up':>6s} {'C dn':>6s} {'R(32)':>6s} | {'g pipe':>8s} {'g - pipe':>8s}"]
    for r in L:
        gp = PIPE.get(round(r["P"], 2))
        righe.append(f"{r['P']:5.2f} {r['it']:3d} {r['g']:+9.5f} {r['dg']:+9.1e} {r['x']:8.4f} {r['cupola']:7.1f} {r['D']:7.4f}   "
                     f"{r['nu']:.4f} ({r['n1u']:.4f}) {r['nd']:.4f} ({r['n1d']:.4f}) {r['peff']:7.4f} {r['Cu']:6.3f} {r['Cd']:6.3f} {r['Rc']:6.3f} | "
                     + (f"{gp:+8.3f}{'*' if round(r['P'], 2) in NON_FERME else ' '} {r['g'] - gp:+7.3f}" if gp is not None else f"{'-':>8s}  {'-':>7s}"))
    open(f"{OUT}/linea.txt", "w").write(testa + "\n" + "\n".join(righe) + "\n")
    with open(f"{OUT}/linea.csv", "w") as f:
        f.write("P,it,g,dg_buche,Qstar_su_QFF,cupola_1e-5,D,n_up,n_dn,n_up_prima,n_dn_prima,P_eff,C_up,C_dn,R32,g_pipeline\n")
        for r in L:
            gp = PIPE.get(round(r["P"], 2), float("nan"))
            f.write(f"{r['P']:.2f},{r['it']},{r['g']:.5f},{r['dg']:.2e},{r['x']:.4f},{r['cupola']:.1f},{r['D']:.4f},{r['nu']:.4f},{r['nd']:.4f},"
                    f"{r['n1u']:.4f},{r['n1d']:.4f},{r['peff']:.4f},{r['Cu']:.4f},{r['Cd']:.4f},{r['Rc']:.4f},{gp:.3f}\n")
    print(testa + "\n" + "\n".join(righe))

    P = np.array([r["P"] for r in L])
    g = np.array([r["g"] for r in L])
    ffl = np.array([r["x"] > 0.5 for r in L])
    plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.grid": True, "grid.color": GRID,
                         "grid.linewidth": 0.6, "font.size": 9.5, "legend.frameon": False})
    fig, ax = plt.subplots(2, 2, figsize=(14.5, 10.2), layout="constrained")

    a = ax[0, 0]                                             # diagramma di fase
    pp = np.array(sorted(PIPE))
    a.plot([PIPE[p] for p in pp], pp, color=BLU, lw=1.6, marker="o", ms=4, label="pipeline in frequenze reali", zorder=3)
    a.plot(g, P, color=ARA, lw=1.2, zorder=4)
    a.scatter(g[ffl], P[ffl], s=70, marker="o", color=ARA, edgecolor=SURF, linewidth=1.5, zorder=5, label="Matsubara, instabilità FFLO (Q* ≈ Q_FF)")
    a.scatter(g[~ffl], P[~ffl], s=60, marker="s", color=ARA, edgecolor=SURF, linewidth=1.5, zorder=5, label="Matsubara, instabilità a Q* → 0")
    a.text(-1.9, 0.86, "normale polarizzato", color=MUTED, fontsize=10.5)
    a.text(0.85, 0.16, "superfluido", color=MUTED, fontsize=10.5)
    a.set(xlabel="accoppiamento g", ylabel="polarizzazione P", ylim=(0, 1), title="Linea critica a T = 0")
    a.legend(fontsize=8.5, loc="lower right")

    a = ax[0, 1]                                             # Luttinger
    a.axhline(0, color=MUTED, lw=0.8)
    a.plot(P, 100 * (np.array([r["n1d"] for r in L]) - 1), color=CHIARO, ls="--", lw=1.4, marker="s", ms=4, mfc=SURF,
           label="minoritario, prima passata (buche dello stato del ciclo)")
    a.plot(P, 100 * (np.array([r["nu"] for r in L]) - 1), color=ARA, lw=1.8, marker="o", ms=5, label="maggioritario, buche autoconsistenti")
    a.plot(P, 100 * (np.array([r["nd"] for r in L]) - 1), color=ARA, ls="--", lw=1.8, marker="s", ms=5, label="minoritario, buche autoconsistenti")
    a.set(xlabel="polarizzazione P", ylabel="densità − densità di Luttinger  (%)", title="Conservazione: scarto dal teorema di Luttinger")
    a.legend(fontsize=8.5, loc="lower left")

    a = ax[1, 0]                                             # contatto
    a.plot(P, [r["Cu"] for r in L], color=ARA, lw=1.8, marker="o", ms=5, label=f"C = R({kmax:g}), maggioritario")
    a.plot(P, [r["Cd"] for r in L], color=ARA, ls="none", marker="s", ms=8, mfc="none", mew=1.4, label=f"C = R({kmax:g}), minoritario")
    for r in L:
        a.annotate(f"{r['Cu']:.3g}", (r["P"], r["Cu"]), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8, color=MUTED)
    a.set(xlabel="polarizzazione P", ylabel="contatto C  (plateau di n(k) (k² + a0/2)²)", title="Contatto lungo la linea critica",
          ylim=(0, 1.15 * max(r["Cu"] for r in L)))
    a.legend(fontsize=8.5, loc="upper left")

    a = ax[1, 1]                                             # scarto dalla pipeline
    a.axhline(0, color=MUTED, lw=0.8)
    con = [r for r in L if round(r["P"], 2) in PIPE]
    pc = np.array([r["P"] for r in con])
    dc = np.array([r["g"] - PIPE[round(r["P"], 2)] for r in con])
    nf = np.array([round(r["P"], 2) in NON_FERME for r in con])
    a.plot(pc, dc, color=MUTED, lw=1.0, zorder=2)
    a.scatter(pc[~nf], dc[~nf], s=55, color=ARA, edgecolor=SURF, linewidth=1.2, zorder=3, label="run della pipeline ferma")
    a.scatter(pc[nf], dc[nf], s=55, facecolor=SURF, edgecolor=ARA, linewidth=1.6, zorder=3, label="run della pipeline non ferma (g saliva ancora)")
    for p_, d_ in zip(pc, dc):
        a.annotate(f"{d_:+.3f}", (p_, d_), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8, color=MUTED)
    a.set(xlabel="polarizzazione P", ylabel="g Matsubara − g pipeline", title="Scarto dalla pipeline in frequenze reali")
    a.legend(fontsize=8.5, loc="upper left")

    fig.suptitle(f"Linea critica dal ciclo Matsubara ({SUF}, δ = 1e-6) con occupazione fedele a buche autoconsistenti", fontsize=12)
    fig.savefig(f"{OUT}/linea.png", dpi=120)
    plt.close(fig)
    print(f"\n{OUT}/linea.txt  linea.csv  linea.png")


if __name__ == "__main__":
    main()
