"""Diagramma di fase con la PROVENIENZA di ogni punto: famiglia di ricetta (colore), stato di convergenza (pieno =
convergente, vuoto = ancora in salita / da forchetta), etichetta con la run.  Tutti i punti usano la bolla con la
sottrazione ovunque (prima della soglia del 2-3 nov).  Lanciare con: python3 test/integration_audit/schede/fase_provenienza.py"""
import numpy as np
import matplotlib.pyplot as plt

import comune

# ===== SCEGLI QUI =====
# P, g_c (canale Q=0 o Q_FF), stato, famiglia, run, nota (Lambda, pin, Sigma, storia del seme)
PUNTI = [
    (0.10, -2.4574, "conv", "d1e6x", "P0p10_d1e6x it8", "L6, pin massimo globale, Sigma senza eps-ir, finestra 144"),
    (0.20, -1.3852, "conv", "d1e6x", "P0p20_d1e6x it8", "idem"),
    (0.30, -0.5921, "conv", "d1e6x", "P0p30_d1e6x it8", "idem"),
    (0.40, -0.0291, "conv", "d1e6x", "P0p40_d1e6x", "idem"),
    (0.50, 0.4466, "conv", "v30L", "P0p50_v30L it9-16", "univoca L13, disk-max, eps-ir, w +-500; seme d6m vestito offline"),
    (0.60, 0.6854, "conv", "v30L", "P0p60_v30L it9-16", "idem; Q critico salta fra 0 e Q_FF"),
    (0.65, 0.8388, "conv", "v30L", "P0p65_v30L it5-8", "idem"),
    (0.70, 0.9832, "salita", "v30L", "P0p70_v30L it8", "idem, +0.002/it"),
    (0.75, 1.1447, "conv", "v30L", "P0p75_v30L it5-8", "idem"),
    (0.80, 1.3677, "conv", "v30L", "P0p80_v30L it5-8", "idem"),
    (0.85, 1.5310, "conv", "storia mista", "P0p85_cvugtO it4-10", "L13; storia cvu (SENZA sottrazione) -> gt -> O"),
    (0.90, 1.6968, "salita", "storia mista", "P0p90_hp10drgtO it20", "L13; storia hp10 (delta 1e-5) -> dr -> gt -> O, +0.003/it"),
    (0.95, 1.9362, "conv", "L13 alta P", "P0p95_hp10drsgtL it11-15", "L13 (gt a L10 fino a it12)"),
    (0.97, 1.9880, "salita", "L13 alta P", "P0p97_m67ysgtLO it15", "L13; fermo a 1.963-1.966 fino a it12 poi salto"),
    (0.98, 1.9972, "forchetta", "L13 alta P", "m68ysgtL / a99L", "forchetta 1.989-2.006; ultimo a99L esatto 2.047"),
    (0.99, 2.0399, "salita", "L13 alta P", "P0p99_r98w it23", "L13; it24-25 instabili"),
]
# ======================

COLORE = {"d1e6x": "#E69F00", "v30L": "#009E73", "storia mista": "#CC79A7", "L13 alta P": "#0072B2"}
fig, ax = plt.subplots(figsize=(10, 7.5), layout="constrained")
ax.plot([g for P, g, *_ in PUNTI], [P for P, *_ in PUNTI], color="0.75", lw=1, zorder=1)
for P, g, st, fam, run, nota in PUNTI:
    pieno = st == "conv"
    ax.plot(g, P, "o", ms=10, color=COLORE[fam], mfc=COLORE[fam] if pieno else "white", mew=2, zorder=3)
    ax.annotate(run, (g, P), xytext=(-8, 0), textcoords="offset points", ha="right", va="center", fontsize=7.5, color="0.3")
for fam, c in COLORE.items():
    ax.plot([], [], "o", color=c, ms=9, label=fam)
ax.plot([], [], "o", color="0.4", mfc="white", mew=2, ms=9, label="non convergente / forchetta")
ax.set(xlim=(-3.4, 2.4), ylim=(0.05, 1.02), xlabel=r"$g_c$", ylabel="P",
       title="Linea critica: da dove viene ogni punto (tutti con la bolla vecchia, sottrazione ovunque)")
ax.legend(frameon=False, loc="lower right", fontsize=9)
ax.grid(alpha=0.3)
fig.savefig(f"{comune.CARTELLA}/fase_provenienza.png", dpi=110)
with open(f"{comune.CARTELLA}/fase_provenienza.txt", "w") as fh:
    fh.write("# P  g_c  stato  famiglia  run  nota\n")
    for P, g, st, fam, run, nota in PUNTI:
        fh.write(f"{P:.2f}  {g:+.4f}  {st:9s}  {fam:12s}  {run:26s}  {nota}\n")
print(f"{comune.CARTELLA}/fase_provenienza.png")
