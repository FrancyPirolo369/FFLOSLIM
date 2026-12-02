"""Il diagramma di fase_semplice.py con sopra i punti del ciclo indipendente in Matsubara (sct_radiale, valori in MATSUBARA).
Matsubara: P = nominale (kF fissati a sqrt(1 +- P)), tagli stretti tranne dove indicato; pin sul massimo.  Linea e simboli: come nelle note.
Valori al 3 nov 2026: g_c = Thouless esatta in Matsubara sulle cube piu' recenti (+ deriva residua dove stimata da
certifica.py), P = P_eff misurata sulle stesse cube.  Provenienza punto per punto in fase_attuale.py / .txt.
Lanciare con: python3 test/integration_audit/schede/fase_semplice.py"""
import os

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import Akima1DInterpolator

import comune  # noqa: F401  (porta nella radice di SLIM)

OUT = "out/report_20261103/fase_matsubara"
# ===== SCEGLI QUI =====
# P_eff, g_c, canale (degenere: Q = 0 e Q = Q_FF danno lo stesso g_c entro 0.0003)
PUNTI = [(0.1000, -2.4385, "FFLO"), (0.2005, -1.3629, "FFLO"), (0.2998, -0.5815, "FFLO"), (0.3974, -0.0201, "FFLO"),
         (0.5020, 0.4519, "FFLO"), (0.6000, 0.6854, "degenere"), (0.6520, 0.8421, "degenere"),
         (0.7027, 1.0062, "pBCS"), (0.7489, 1.1502, "pBCS"), (0.8039, 1.3669, "pBCS"), (0.8539, 1.5417, "pBCS"),
         (0.9032, 1.7044, "pBCS"), (0.9500, 1.9362, "pBCS"), (0.9693, 1.9899, "pBCS"), (0.9778, 2.0483, "pBCS"),
         (0.9883, 2.0259, "pBCS")]
# P, g_c, fermo.  Linea M<P>w (quadro 10 nov): WMAX 2e5, griglie f2, g fine; dPi ancora con la quadratura vecchia (NWD 70, NKC 30).
# Non fermi: .40 quasi, .55 (il pin salta fra disco e Q_FF), .90/.95/.97 = w3 alla 4a iterazione, g ciclo + .04 (scarto fine - ciclo delle w2 a P > .8).
MATSUBARA = [(0.10, -2.4186, True), (0.20, -1.3609, True), (0.30, -0.4778, True), (0.40, 0.2117, True),
             (0.50, 0.4994, True), (0.55, 0.6188, False), (0.60, 0.7493, True), (0.65, 0.8953, True),
             (0.70, 1.0626, True), (0.75, 1.2483, True), (0.80, 1.4531, True), (0.85, 1.7526, True),
             (0.90, 1.9015 + 0.04, False), (0.95, 2.1419 + 0.04, False), (0.97, 2.1766 + 0.04, False)]
# Pipeline con pin sul massimo, come Matsubara (G_PIPE del quadro).  La linea nera a P <= .40 viene da run con pin a Q_FF (qff-or-zero).
PIPE_MAX = [(0.10, -2.448), (0.20, -1.412), (0.40, 0.113), (0.50, 0.442), (0.65, 0.840), (0.70, 1.002), (0.75, 1.148),
            (0.80, 1.370), (0.85, 1.528), (0.90, 1.694), (0.95, 1.936), (0.97, 1.990)]
VERDE, VERDE_B = "#009E73", "#00523C"
MOSTRA_NSCT = True
MOSTRA_CAMPO_MEDIO = True
# ======================

# stile da articolo: serif, tacche verso l'interno su tutti i lati, niente griglia
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.size": 11,
                     "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
                     "xtick.minor.visible": True, "ytick.minor.visible": True, "axes.linewidth": 0.8})
# canale: marker, riempimento, bordo (stessa tinta piu' scura), etichetta
STILE = {"FFLO": ("s", "#D55E00", "#8F3D00", r"FFLO ($Q = Q_{FF}$)"),
         "degenere": ("D", "#CC79A7", "#8A4E70", r"degenere ($Q = 0 \simeq Q_{FF}$)"),
         "pBCS": ("o", "#0072B2", "#004A75", r"pBCS ($Q = 0$)")}
fig, ax = plt.subplots(figsize=(5.4, 4.4), layout="constrained")
if MOSTRA_CAMPO_MEDIO:
    e0 = np.geomspace(1e-4, 1.0, 600)
    ax.plot(0.5 * np.log(e0 / 2), e0 * np.sqrt(2 / e0 - 1), "--", color="0.55", lw=1.0, label="campo medio")
if MOSTRA_NSCT:
    nsct = np.loadtxt(os.path.join("test", "data", "nsct_critical_line.txt"))
    nsct = nsct[np.argsort(nsct[:, 2])]
    for i, ramo in enumerate(np.split(nsct, np.flatnonzero(np.diff(nsct[:, 2]) > 0.5) + 1)):
        ax.plot(ramo[:, 2], ramo[:, 3], "-.", color="0.55", lw=1.0, label="NSCT" if i == 0 else None)
# linea: spline di Akima modificata g(P) (niente oscillazioni fra i nodi), estremi = primo e ultimo punto
pp, gg = np.array([p for p, _, _ in PUNTI]), np.array([g for _, g, _ in PUNTI])
pf = np.linspace(pp[0], pp[-1], 600)
ax.plot(Akima1DInterpolator(pp, gg, method="makima")(pf), pf, "-", color="black", lw=1.4, zorder=1, label="SCT")
for ch, (m, c, bordo, lab) in STILE.items():
    sel = [(p, g) for p, g, x in PUNTI if x == ch]
    ax.plot([g for _, g in sel], [p for p, _ in sel], m, mfc=c, mec=bordo, mew=0.9, ms=6.5 if m != "D" else 6.0,
            ls="none", label=lab, zorder=3)
fe = [(p, g) for p, g, f in MATSUBARA if f]
no = [(p, g) for p, g, f in MATSUBARA if not f]
ax.plot([g for _, g in fe], [p for p, _ in fe], "o", mfc=VERDE, mec=VERDE_B, mew=0.8, ms=4.6, ls="none", zorder=5, label="Matsubara, fermo")
ax.plot([g for _, g in no], [p for p, _ in no], "o", mfc="white", mec=VERDE_B, mew=1.0, ms=4.6, ls="none", zorder=5, label="Matsubara, in corso")
ax.plot([g for _, g in PIPE_MAX], [p for p, _ in PIPE_MAX], "x", color="0.25", ms=6, mew=1.3, ls="none", zorder=4, label="pipeline, pin sul massimo")
ax.set(xlabel=r"$g_c = \frac{1}{2}\ln(\varepsilon_B / 2E_F)$", ylabel=r"$P$", xlim=(-3.6, 2.8), ylim=(0.0, 1.0))
ax.legend(frameon=False, loc="upper left", fontsize=9.5, handlelength=2.2)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}.{ext}", dpi=150)
print(f"{OUT}.png  {OUT}.pdf")
