#!/usr/bin/env python3
"""Z e Sigma a kF delle run rf a d fissa (pkA, G = 0.0952; gm150, g = -1.5) contro il candidato Matsubara alla stessa d (29 nov).
Sull'asse immaginario, con la stessa definizione di verifica_radice.py:  D(k, iw) = Sigma(k, iw) - Sigma(kF, 0),
Z(w) = 1 / (1 - Im D(kF, iw) / w).  rf: confronto_pipeline.StatoP sull'ultima cuba (trasformata spettrale esatta delle righe);
Matsubara: confronto_pipeline.StatoM sullo stato candidato della radice.
Figura out/integration_audit/z_sigma_rf_20261129.png: per serie (righe) Z(w = 1e-4) contro P, e il rapporto M/rf dello smorzamento
-Im D(kF, iw) contro w (up, dn).  Tabella su stdout.
Uso (da X_FFLO_SLIM):  FFLO_pristinee/.venv/bin/python3 test/integration_audit/schede/z_sigma_rf.py"""
import glob
import os
import re
import sys

sys.path[:0] = ["test", "test/integration_audit"]
import numpy as np                                                  # noqa: E402
import confronto_pipeline as cp                                     # noqa: E402
import matplotlib                                                   # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402

R = "out/report_20261103/mini_sct/"
WZ = np.array([1e-6, 1e-4, 1e-3, 1e-2])
WT = np.geomspace(1e-5, 100.0, 50)
SERIE = (("gm150", "_gm150", "g = −1.5"), ("pkA", "", "G = 0.0952"))
ROSSO, BLU = "#D55E00", "#0072B2"

ris = {}
for suf, sfx, nome in SERIE:
    for d in sorted(glob.glob(f"out/cluster/P0p*_{suf}")):
        t = os.path.basename(d)
        P = float("0." + t.split("_")[0][3:])
        c = re.search(r"candidato (\S+)", open(f"{R}radice_P{P:.2f}{sfx}.esito").read()).group(1)
        z = np.load(R + c + ".npz")
        nc = sorted(glob.glob(f"{d}/iter*/next_cubes"))[-1]
        r = dict(P=P, serie=nome)
        for spec, kf, cbn in (("up", np.sqrt(1 + P), "up"), ("dn", np.sqrt(1 - P), "down")):
            cb = cp.load_cube(glob.glob(f"{nc}/A_komega_spin{cbn}_iter*.npz")[0])
            M, Pp = cp.StatoM(z, spec, kf), cp.StatoP(cb, kf)
            w = np.concatenate((WZ, WT))
            dM, dP = M.D(w, [kf])[:, 0], Pp.D(w, [kf])[:, 0]
            r[f"ZM_{spec}"] = 1 / (1 - dM[:WZ.size].imag / WZ)
            r[f"ZP_{spec}"] = 1 / (1 - dP[:WZ.size].imag / WZ)
            r[f"gam_{spec}"] = dM[WZ.size:].imag / dP[WZ.size:].imag
        ris[t] = r
        f = lambda a: " ".join(f"{x:.4f}" for x in a)
        print(f"{t:12s} P {P:.2f}  Z_up rf {f(r['ZP_up'])} | M {f(r['ZM_up'])}   Z_dn rf {f(r['ZP_dn'])} | M {f(r['ZM_dn'])}", flush=True)

print("\n(colonne di Z: w = " + ", ".join(f"{x:g}" for x in WZ) + ")")
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
fig, ax = plt.subplots(2, 3, figsize=(15, 8.4), layout="constrained")
for i, (suf, sfx, nome) in enumerate(SERIE):
    rr = sorted((r for r in ris.values() if r["serie"] == nome), key=lambda r: r["P"])
    Ps = np.array([r["P"] for r in rr])
    a = ax[i, 0]
    for spec, mk in (("up", "o"), ("dn", "s")):
        a.plot(Ps, [r[f"ZM_{spec}"][1] for r in rr], "-", marker=mk, color=ROSSO, ms=6, mec="white", lw=1.2, label=f"Matsubara Z{'↑' if spec == 'up' else '↓'}")
        a.plot(Ps, [r[f"ZP_{spec}"][1] for r in rr], "--", marker=mk, color=BLU, ms=6, mfc="white", lw=1.2, label=f"freq. reali Z{'↑' if spec == 'up' else '↓'}")
    a.set_xlabel("P")
    a.set_ylabel("Z(iω = 1e-4) a kF")
    a.set_ylim(bottom=0)
    a.set_title(f"({'ad'[i]}) {nome}: Z contro P", loc="left")
    a.legend(frameon=False, fontsize=8.5)
    cm = matplotlib.colormaps["Purples"]
    for j, spec in enumerate(("up", "dn")):
        a = ax[i, 1 + j]
        for r in rr:
            x = (r["P"] - Ps.min()) / max(Ps.max() - Ps.min(), 1e-9)
            a.semilogx(WT, r[f"gam_{spec}"], color=cm(0.35 + 0.6 * x), lw=1.5, label=f"P {r['P']:.2f}")
        a.axhline(1, color="#888888", lw=0.8, ls=":")
        a.set_ylim(0.8, 1.25)
        a.set_xlabel("ω (asse immaginario)")
        a.set_ylabel(f"−Im D{'↑' if spec == 'up' else '↓'}(kF, iω): Matsubara / freq. reali")
        a.set_title(f"({'bcef'[2 * i + j]}) {nome}: smorzamento a kF, {'maggioritario' if spec == 'up' else 'minoritario'}", loc="left")
        a.legend(frameon=False, fontsize=8, ncol=2)
fig.savefig("out/integration_audit/z_sigma_rf_20261129.png", dpi=150)
print("scritto out/integration_audit/z_sigma_rf_20261129.png")
