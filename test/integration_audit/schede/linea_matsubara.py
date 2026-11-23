#!/usr/bin/env python3
"""g_c(P) dal ciclo indipendente in Matsubara contro pipeline e linea libera.  Punti SK: ultimi noti + righe "^P" di g_SK.txt e linea_SK.txt se presenti."""
import glob, os, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
os.environ.setdefault("NWT", "25"); os.environ.setdefault("NOMG", "26")
sys.path.insert(0, "test/integration_audit")
import sct_radiale as s

INK, MUTED, GRID, SURF = "#1f1f1e", "#6b6b68", "#e4e3df", "#fcfcfb"
BLU, ARA, VER = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.grid": True, "grid.color": GRID, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "legend.frameon": False})
sk = {0.10: (-2.4197, 1.019, True), 0.20: (-1.3626, 1.045, True), 0.40: (0.0756, 1.035, False)}   # P: g, Q*/Q_FF, fermo
R = "out/report_20261103/mini_sct"
for fn in ("g_SK.txt", "linea_SK.txt"):
    if os.path.exists(f"{R}/{fn}"):
        tag = None
        for l in open(f"{R}/{fn}", errors="ignore"):
            if l.startswith("== "):
                tag = l[3:].strip()
            m = re.match(r"P ([\d.]+): .*pin max Q/Q_FF ([\d.]+) shift \S+ g ([-+][\d.]+)", l)
            if m and (fn == "linea_SK.txt" or (tag and tag.endswith("_max") and tag.startswith("SK"))):
                P = round(float(m.group(1)), 3)
                if not (P in (0.2,) and fn == "g_SK.txt"):
                    sk[P] = (float(m.group(3)), float(m.group(2)), fn == "linea_SK.txt" or P in (0.1, 0.2))
L6M = {0.10: -2.4481, 0.20: -1.4104, 0.40: 0.0895}
pip = {}
def ultimo(run):
    fs = sorted(glob.glob(f"out/cluster/{run}/snap/iter*.npz"))
    if not fs:
        return None
    return -4 * np.pi * float(np.load(fs[-1], allow_pickle=True)["shift_used"]) - 0.5 * np.log(2)
for P, run in ((0.10, "P0p10_L6tT"), (0.20, "P0p20_L6tT"), (0.30, "P0p30_L6tT"), (0.40, "P0p40_L6tT"), (0.45, "P0p45_v30L"), (0.50, "P0p50_v30L"), (0.55, "P0p55_v30L"), (0.60, "P0p60_v30L"), (0.65, "P0p65_v30L"), (0.70, "P0p70_v30L"), (0.75, "P0p75_v30L"), (0.80, "P0p80_v30L"), (0.85, "P0p85_cvugtO"), (0.90, "P0p90_hp10drgtO")):
    g = ultimo(run)
    print(f"{run}: {'manca' if g is None else f'{g:+.4f}'}")
    if g is not None:
        pip[P] = g
Pl = np.linspace(0.02, 0.75, 80)
gl = [s.g_di(s.chi_libero(p)) for p in Pl]
fig, ax = plt.subplots(figsize=(9, 5.6), layout="constrained")
ax.plot(Pl, gl, color=MUTED, lw=1.3, ls=(0, (4, 3)), label="linea libera (Σ = 0)")
if pip:
    x = sorted(pip)
    ax.plot(x, [pip[p] for p in x], color=VER, lw=2, marker="o", ms=4, label="pipeline, pin a Q_FF o sul disco (stati e iterazioni diversi)")
ax.plot(sorted(L6M), [L6M[p] for p in sorted(L6M)], ls="none", marker="s", ms=8, color=ARA, label="pipeline, pin sul massimo (L6tM, non convergente)")
ferm = [p for p in sorted(sk) if sk[p][2]]
nof = [p for p in sorted(sk) if not sk[p][2]]
ax.plot(ferm, [sk[p][0] for p in ferm], ls="none", marker="o", ms=10, color=BLU, mec=SURF, mew=1.5, label="Matsubara indipendente, Σ(k, iω)")
if nof:
    ax.plot(nof, [sk[p][0] for p in nof], ls="none", marker="o", ms=10, mfc=SURF, mec=BLU, mew=2, label="Matsubara indipendente, non ancora ferma")
for p in sorted(sk):
    ax.annotate(f"{sk[p][0]:+.3f}", (p, sk[p][0]), xytext=(10, -12), textcoords="offset points", color=INK, fontsize=9)
ax.set(xlabel="P", ylabel="g_c", title="Linea critica: ciclo indipendente in Matsubara")
ax.legend(loc="upper left", fontsize=9)
out = "out/report_20261103/linea_matsubara.png"
fig.savefig(out, dpi=130)
print("scritto", out)
print("P    g_SK    Q*/Q_FF  fermo")
for p in sorted(sk):
    print(f"{p:.2f} {sk[p][0]:+.4f} {sk[p][1]:.3f}   {sk[p][2]}")
