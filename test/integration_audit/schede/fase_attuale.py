"""Diagramma di fase ATTUALE (3 nov 2026): per ogni P il g_c ESATTO (Thouless in Matsubara, test/static_gamma.py, regola
2D: il piu' alto fra ReGamma^-1(Q = 0) e ReGamma^-1(Q_FF)) sulle cube piu' recenti che ho in locale, contro la P_eff
misurata sulle stesse cube.  Ogni punto dice da dove viene (run, iterazione, ricetta) e in che stato e':
  certificato   passa test/integration_audit/certifica.py (deriva, residuo grezzo di Sigma, esatto);
  quasi fermo   ricetta v30L, deriva residua <= 0.005 (barra = certifica.py);
  finale        ricetta finale (3 nov), poche iterazioni: si muove ancora;
  vecchio       stato di una ricetta precedente (al piu' un passo con la finale): provvisorio;
  solo tabella  niente cube in locale: g della pipeline, P nominale.
Lanciare con: python3 test/integration_audit/schede/fase_attuale.py"""
import glob
import os

import numpy as np
import matplotlib.pyplot as plt

import comune

E = "out/report_20261103/exact"
OUT = "out/report_20261103/fase_attuale"
gc = lambda v: -4.0 * np.pi * v - 0.5 * np.log(2.0)

# ===== SCEGLI QUI =====
# P nominale, file dell'esatto, cartella delle cube (stesse dell'esatto), stato, deriva residua (certifica.py), barra, nota
PUNTI = [
    (0.10, "P0p10_L6tT_out000", "out/seeds_lowP/P0p10_L6t/iter000/next_cubes", "vecchio", 0.0, None,
     "seme d1e6x it8 vestito; run finale P0p10_L6tT al primo passo"),
    (0.20, "P0p20_L6tT_out001", "out/cluster/P0p20_L6tT/iter001/next_cubes", "finale", 0.0, None, "P0p20_L6tT it1"),
    (0.30, "P0p30_L6tT_out001", "out/cluster/P0p30_L6tT/iter001/next_cubes", "finale", 0.0, None, "P0p30_L6tT it1"),
    (0.40, "P0p40_L6tT_out001", "out/cluster/P0p40_L6tT/iter001/next_cubes", "finale", 0.0, None, "P0p40_L6tT it1"),
    (0.50, "P0p50_v30L_out016", "out/cluster/P0p50_v30L/iter016/next_cubes", "vecchio", 0.0, None, "v30L it16 (prima della soglia)"),
    (0.65, "P0p65_v30L_out008", "out/cluster/P0p65_v30L/iter008/next_cubes", "certificato", +0.0022, 0.0032, "v30L it8"),
    (0.70, "P0p70_v30L_out016", "out/cluster/P0p70_v30L/iter016/next_cubes", "quasi fermo", +0.0040, 0.0050, "v30L it16, sale +0.001/it"),
    (0.75, "P0p75_v30L_out008", "out/cluster/P0p75_v30L/iter008/next_cubes", "quasi fermo", +0.0024, 0.0034, "v30L it8"),
    (0.80, "P0p80_v30L_out008", "out/cluster/P0p80_v30L/iter008/next_cubes", "quasi fermo", -0.0035, 0.0045, "v30L it8"),
    (0.85, "P0p85_cvugtO_out010", "out/cluster/P0p85_cvugtO/iter010/next_cubes", "quasi fermo", +0.0043, 0.0053, "cvugtO it10"),
    (0.90, "P0p90_hp10drgtOvs_out001", "out/cluster/P0p90_hp10drgtOvs/iter001/next_cubes", "vecchio", 0.0, None,
     "hp10drgtO it20 + un passo finale; sale"),
    (0.98, "P0p98_a99Lvs_out001", "out/cluster/P0p98_a99Lvs/iter001/next_cubes", "vecchio", 0.0, None,
     "a99L (da sopra) + un passo finale; da sotto m68ysgtL 1.989"),
    (0.99, "P0p99_r98w_out020", "out/cluster/P0p99_r98w/iter020/next_cubes", "vecchio", 0.0, None, "r98w it20, sale"),
]
SOLO_TABELLA = [(0.60, 0.6854, "v30L it9-16"), (0.95, 1.9362, "hp10drsgtL it11-15"), (0.97, 1.9880, "m67ysgtLO it15, sale")]
# ======================

STILE = {"certificato": ("o", "#009E73", True), "quasi fermo": ("o", "#0072B2", True), "finale": ("s", "#D55E00", True),
         "vecchio": ("D", "#CC79A7", False), "solo tabella": ("^", "0.5", False)}


def p_eff(cd):
    n = {}
    for sp in ("up", "down"):
        c = np.load(glob.glob(f"{cd}/A_komega_spin{sp}_*.npz")[0], allow_pickle=True)
        k, w, A = np.asarray(c["k"]), np.asarray(c["w"]), np.asarray(c["A"])
        occ = np.array([np.trapezoid(np.where(w[i] <= 0.0, A[i], 0.0), w[i]) for i in range(k.size)])
        n[sp] = np.trapezoid(k * occ, k) / (2.0 * np.pi)
    return (n["up"] - n["down"]) / (n["up"] + n["down"])


righe = []
for P, ex, cd, st, drift, err, nota in PUNTI:
    e = np.load(f"{E}/exact_{ex}.npz")
    q, r, qff = np.asarray(e["q"]), np.asarray(e["re_inv_exact"]), float(e["qff"])
    r0, rf = r[int(np.argmin(np.abs(q)))], r[int(np.argmin(np.abs(q - qff)))]
    canale = "pBCS" if r0 >= rf else "FFLO"
    righe.append((P, p_eff(cd), gc(max(r0, rf)) + drift, err, st, canale, f"{ex}: {nota}"))
for P, g, nota in SOLO_TABELLA:
    righe.append((P, P, g, None, "solo tabella", "pBCS", f"tabella pipeline, {nota}"))
righe.sort()

fig, ax = plt.subplots(figsize=(9.5, 7.5), layout="constrained")
e0 = np.geomspace(1e-4, 1.0, 600)
ax.plot(0.5 * np.log(e0 / 2), e0 * np.sqrt(2 / e0 - 1), color="0.7", lw=1, label="campo medio")
nsct = np.loadtxt(os.path.join("test", "data", "nsct_critical_line.txt"))
nsct = nsct[np.argsort(nsct[:, 2])]
for i, ramo in enumerate(np.split(nsct, np.flatnonzero(np.diff(nsct[:, 2]) > 0.5) + 1)):
    ax.plot(ramo[:, 2], ramo[:, 3], "-.", color="0.7", lw=1, label="NSCT" if i == 0 else None)
ax.plot([g for _, _, g, *_ in righe], [pe for _, pe, *_ in righe], color="0.8", lw=1, zorder=1)
for P, pe, g, err, st, canale, _ in righe:
    m, c, pieno = STILE[st]
    ax.errorbar(g, pe, xerr=err, fmt=m, color=c, mfc=c if pieno else "white", mew=1.8, ms=8, capsize=3, zorder=3)
    ax.annotate(f"{P:g}", (g, pe), xytext=(7, -3), textcoords="offset points", fontsize=7.5, color="0.35")
for st, (m, c, pieno) in STILE.items():
    ax.plot([], [], m, color=c, mfc=c if pieno else "white", mew=1.8, ms=8, label=st)
ax.set(xlim=(-2.9, 2.4), ylim=(0.0, 1.02), xlabel=r"$g_c$ (Thouless esatta, regola 2D: Q = 0 o Q$_{FF}$)",
       ylabel=r"$P_{eff}$ (densita' misurate sulle stesse cube)", title="Linea critica SCT 2D: stato al 3 novembre")
ax.legend(frameon=False, loc="upper left", fontsize=9)
ax.grid(alpha=0.3)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(f"{OUT}.png", dpi=120)
with open(f"{OUT}.txt", "w") as fh:
    fh.write("# P_nom  P_eff   g_c      barra    stato         canale  provenienza\n")
    for P, pe, g, err, st, canale, nota in righe:
        fh.write(f"{P:5.3f}  {pe:.4f}  {g:+.4f}  {'-' if err is None else f'{err:.4f}':7s}  {st:12s}  {canale:5s}  {nota}\n")
print(open(f"{OUT}.txt").read())
print(f"{OUT}.png")
