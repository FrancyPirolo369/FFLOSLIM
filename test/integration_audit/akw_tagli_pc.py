#!/usr/bin/env python3
"""A_sigma(k, w) a k fisso in funzione di w per i due stati critici della Fig. 2 dell'articolo (richiesta dei coautori, 30 nov 2026):
  stato critico p_c = 0.40, g_c = +0.113 (P0p40_L6tM it17)
  stato critico p_c = 0.20, g_c = -1.41  (P0p20_L6tM it5)
  (le serie a g fisso della Fig. 2 sono a 0.0952 e -1.5: lo stato critico rf a quei coupling sarebbe a P_c ~0.396 e ~0.191, mai girati)
k/kF_sigma = 0, 0.5, 0.9, 0.95, 1, 1.05, 1.1, 1.2.  Stessa costruzione delle mappe della Fig. 2 (figura_paper._akw): Sigma(k, w) dalle
righe della cuba, interpolata in k (Sigma e' liscia), A = (1/pi) (|ImS| + g) / ((w - (k^2 - mu) - (ReS - sigma0))^2 + (|ImS| + g)^2),
allargamento g = 0.002 (a k = kF, w = 0, ImS = 0: picco 1/(pi g) = 159).  Unita': E_F = (mu_up + mu_dn)/2 = 1, k_F^0 = 1, m = 1/2.
Uscite in OUT: Akw_<stato>_<spin>.txt (colonne w, A(k_1), ..., A(k_8)) e figura Akw_tagli_pc.{png,pdf}.
Uso (da X_FFLO_SLIM): OUT=... python3 test/integration_audit/akw_tagli_pc.py"""
import glob, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.environ.get("OUT", "../Akw_pc_20261130")
GAMMA = 0.002
XK = [0.0, 0.5, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2]
# griglia: passo 1e-3 su [-6, 15] (il minoritario a p_c 0.40 ha ~45% del peso sopra w = 3, gobba a w ~4-5) piu' una griglia logaritmica
# simmetrica attorno a 0 (|w| da 1e-8 a 0.05): il picco di quasiparticella a k ~ kF ha larghezza ~ Z g ~ 1e-5..1e-4
_lg = np.geomspace(1e-8, 0.05, 1500)
NU = np.unique(np.concatenate((np.linspace(-6.0, 15.0, 21001), -_lg, _lg, [0.0])))
# 30 nov (utente): niente coupling "nominale" delle serie: ogni stato critico porta il SUO g_c (ciclo in frequenze reali, quadro del 5 nov)
# 30 nov (utente): al posto del critico a -1.41 lo stato della serie gm150 a P = 0.20, che e' a g = -1.50 (stato NORMALE vicino alla
# criticita': d = 1.86e-4, P_c(-1.5) ~ 0.186).  Variabile STATI_SCELTI per rifare anche il vecchio (P0p20_L6tM).
TUTTI = {"P0p40_L6tM": (0.40, 17, "p_c = 0.40, g_c = ln(1/kF a2D) = +0.113 (stato critico)", "Akw_pc0.40"),
         "P0p20_gm150": (0.20, 23, "P = 0.20, g = ln(1/kF a2D) = -1.50 (stato normale vicino alla criticita': d = 1.86e-4, P_c(-1.5) ~ 0.186)",
                         "Akw_g-1.5_P0.20"),
         "P0p20_L6tM": (0.20, 5, "p_c = 0.20, g_c = ln(1/kF a2D) = -1.41 (stato critico)", "Akw_pc0.20")}
STATI = [(r, *TUTTI[r][:3]) for r in os.environ.get("STATI_SCELTI", "P0p40_L6tM P0p20_gm150").split()]
PREF = {r: TUTTI[r][3] for r in TUTTI}


def akw(path, kk, nu, gamma):
    """come figura_paper._akw"""
    c = np.load(path, allow_pickle=True)
    k, wr, re_, im_ = c["k"], c["w"], c["ReS"], c["ImS"]
    mu = float(c["mu_dn"] if "spindown" in os.path.basename(path) else c["mu_up"])
    s0 = float(c["sigma0"])
    keep = k <= kk.max() + 0.3
    k, wr, re_, im_ = k[keep], wr[keep], re_[keep], im_[keep]
    reW = np.array([np.interp(nu, wr[i], re_[i]) for i in range(k.size)])
    imW = np.array([np.interp(nu, wr[i], im_[i]) for i in range(k.size)])
    reK = np.array([np.interp(kk, k, reW[:, j]) for j in range(nu.size)]).T
    imK = np.array([np.interp(kk, k, imW[:, j]) for j in range(nu.size)]).T
    gg = np.abs(imK) + gamma
    wmin = max(w[0] for w in wr)
    wmax = min(w[-1] for w in wr)
    return (1 / np.pi) * gg / ((nu[None, :] - (kk[:, None] ** 2 - mu) - (reK - s0)) ** 2 + gg ** 2), mu, s0, (wmin, wmax)


def g_loop(run, it):
    try:
        for l in open(f"out/cluster/{run}/loop.log", errors="ignore"):
            m = re.search(r"iter (\d+) PAIR: .*shift=([-+\d.eE]+)", l)
            if m and int(m.group(1)) == it:
                return -4 * np.pi * float(m.group(2)) - 0.5 * np.log(2)
    except OSError:
        pass
    return None


CORTO = {"P0p40_L6tM": "critico p_c = 0.40, g_c = +0.113", "P0p20_L6tM": "critico p_c = 0.20, g_c = -1.41",
         "P0p20_gm150": "P = 0.20, g = -1.50 (normale, d = 1.9e-4)"}
os.makedirs(OUT, exist_ok=True)
ris = {}
for run, P, it, tit in STATI:
    g = g_loop(run, it)
    for spec, spin, mu0 in (("up", "spinup", 1 + P), ("dn", "spindown", 1 - P)):
        f = glob.glob(f"out/cluster/{run}/iter{it:03d}/next_cubes/A_komega_{spin}_iter*.npz")[0]
        kf = np.sqrt(mu0)
        A, mu, s0, (wlo, whi) = akw(f, kf * np.array(XK), NU, GAMMA)
        ris[(run, spec)] = A
        nome = f"{OUT}/{PREF[run]}_{spec}.txt"
        with open(nome, "w") as fo:
            fo.write(f"# A_{spec}(k, w) a k fisso, {tit}\n")
            fo.write(f"# run {run} iterazione {it} (cuba {os.path.basename(f)}), P = {P}, mu_{spec} = {mu:.6f}, kF_{spec} = sqrt(mu) = {kf:.6f}, "
                     f"sigma0 = {s0:.6f}" + (f", g del ciclo {g:+.4f}" if g is not None else "") + "\n")
            fo.write("# Unita': E_F = (mu_up + mu_dn)/2 = 1, k_F^0 = 1, eps_k = k^2 (m = 1/2).  A in unita' 1/E_F, int A dw = 1.\n")
            fo.write(f"# A = (1/pi) (|ImS| + g) / ((w - (k^2 - mu) - (ReS - sigma0))^2 + (|ImS| + g)^2), allargamento g = {GAMMA} (come le mappe della Fig. 2);\n")
            fo.write(f"# Sigma(k, w) dalle righe della cuba interpolata in k.  Griglia in w NON uniforme: passo 1e-3 su [-6, 15] piu' griglia logaritmica\n")
            fo.write("# per |w| fra 1e-8 e 0.05 (il picco a k ~ kF e' largo ~ Z g, 1e-5..1e-4): integrare con i trapezi sulla griglia data.\n")
            fo.write("# Norme int A dw su [-6, 15]: " + " ".join(f"{np.trapezoid(A[i], NU):.3f}" for i in range(len(XK))) + "\n")
            fo.write("# w        " + " ".join(f"k/kF={x:<6g}" for x in XK) + "\n")
            for j in range(NU.size):
                fo.write(f"{NU[j]:+.4f}  " + " ".join(f"{A[i, j]:.6e}" for i in range(len(XK))) + "\n")
        print(nome, "norma int A dw su [-6,15]: " + " ".join(f"{np.trapezoid(A[i], NU):.3f}" for i in range(len(XK))))

INK, MUTED, GRID = "#1f2430", "#6b7280", "#e5e7eb"
cols = plt.get_cmap("viridis")(np.linspace(0.0, 0.92, len(XK)))
fig, ax = plt.subplots(2, 2, figsize=(13, 8.5), layout="constrained", sharex=True)
for i, (run, P, it, tit) in enumerate(STATI):
    for j, spec in enumerate(("up", "dn")):
        a = ax[i, j]
        A = ris[(run, spec)]
        for n, x in enumerate(XK):
            a.plot(NU, A[n], color=cols[n], lw=1.4, label=f"k/kF$_σ$ = {x:g}")
        a.set_yscale("log")
        a.set_ylim(1e-3, 300)
        a.set_xlim(-3, 8)
        a.axvline(0, color=MUTED, lw=0.8, ls=":")
        a.grid(color=GRID, lw=0.6)
        a.spines[["top", "right"]].set_visible(False)
        a.set_title(f"{CORTO[run]}:  A$_{{{'↑' if spec == 'up' else '↓'}}}$(k, ω)", fontsize=11, loc="left")
        if i == 1:
            a.set_xlabel("ω / E_F")
        if j == 0:
            a.set_ylabel("A(k, ω)  [1/E_F]")
        if i == 0 and j == 1:
            a.legend(frameon=False, fontsize=9, loc="upper right", ncol=2)
zoom = fig  # (zoom in figura separata sotto)
fig.suptitle(f"Frequenze reali: A_σ(k, ω) a k fisso, allargamento {GAMMA} (come Fig. 2); a k = kF, ω = 0 il picco vale 1/(π·{GAMMA})",
             fontsize=12, x=0.01, ha="left")
fig.savefig(f"{OUT}/Akw_tagli_pc.png", dpi=150)
fig.savefig(f"{OUT}/Akw_tagli_pc.pdf")
print(f"{OUT}/Akw_tagli_pc.png")

fig, ax = plt.subplots(2, 2, figsize=(13, 8.5), layout="constrained", sharex=True)
for i, (run, P, it, tit) in enumerate(STATI):
    for j, spec in enumerate(("up", "dn")):
        a = ax[i, j]
        A = ris[(run, spec)]
        for n, x in enumerate(XK):
            a.plot(NU, A[n], color=cols[n], lw=1.4, label=f"k/kF$_σ$ = {x:g}")
        a.set_yscale("log")
        a.set_ylim(1e-2, 300)
        a.set_xlim(-0.05, 0.05)
        a.axvline(0, color=MUTED, lw=0.8, ls=":")
        a.grid(color=GRID, lw=0.6)
        a.spines[["top", "right"]].set_visible(False)
        a.set_title(f"{CORTO[run]}:  A$_{{{'↑' if spec == 'up' else '↓'}}}$(k, ω), |ω| ≤ 0.05", fontsize=11, loc="left")
        if i == 1:
            a.set_xlabel("ω / E_F")
        if j == 0:
            a.set_ylabel("A(k, ω)  [1/E_F]")
        if i == 0 and j == 1:
            a.legend(frameon=False, fontsize=9, loc="upper right", ncol=2)
fig.suptitle(f"Come sopra, zoom attorno a ω = 0 (allargamento {GAMMA})", fontsize=12, x=0.01, ha="left")
fig.savefig(f"{OUT}/Akw_tagli_pc_zoom.png", dpi=150)
fig.savefig(f"{OUT}/Akw_tagli_pc_zoom.pdf")
print(f"{OUT}/Akw_tagli_pc_zoom.png")
