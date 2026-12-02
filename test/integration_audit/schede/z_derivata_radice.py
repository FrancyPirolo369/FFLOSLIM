#!/usr/bin/env python3
"""Z come derivata nella zona a radice (26 nov, utente): Z_der(w) = 1/(1 + dW/dw), W = -Im D(kF, iw), presa a w FISSA nella finestra
critica (dove W ~ C sqrt(w): 1/Z_der - 1 = C/(2 sqrt w)) invece che al plateau da liquido di Fermi w -> 0.  Serie a coupling fisso
(stati di verifica radice v3) + stati critici a 0.40 (delta 1e-6 e 1e-9).  Stampa Z_der, l'esponente locale di W e C = W/sqrt(w) a
w = 1e-6..1e-3; figura Z_der(P) per ogni w in scala lineare.
Uso (da X_FFLO_SLIM): FFLO_pristinee/.venv/bin/python3 test/integration_audit/schede/z_derivata_radice.py"""
import glob, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "out/report_20261103/mini_sct/"
WS = np.array([1e-6, 1e-5, 1e-4, 1e-3])
stati = [(0.40, R + "M0.40poliIR1em9.npz", "critico delta 1e-9"), (0.40, R + "M0.40poliKLn1120.npz", "critico delta 1e-6")]
for f in sorted(glob.glob(R + "radice_P*.esito")):
    P = float(re.search(r"radice_P([\d.]+)\.esito", f).group(1))
    stati.append((P, R + re.search(r"verifica (M\S+)", open(f).read()).group(1) + ".npz", "d*"))


def misura(fz):
    z = np.load(fz)
    wt = z["wt"]
    nk = (z["ku"].size - 1) // 2
    out = {}
    for sp, c in (("up", "du"), ("dn", "dd")):
        W = -z[c][:, nk].imag
        lw = np.log(wt)
        dW = np.gradient(W, wt)
        a = np.gradient(np.log(np.maximum(W, 1e-300)), lw)
        out[sp] = dict(Z=1 / (1 + np.exp(np.interp(np.log(WS), lw, np.log(dW)))), a=np.interp(np.log(WS), lw, a),
                       C=np.exp(np.interp(np.log(WS), lw, np.log(W))) / np.sqrt(WS))
    return out


ris = []
print("Z_der(w) = 1/(1 + dW/dw) | esponente locale di W | C = W/sqrt(w),  a w = " + " ".join(f"{x:.0e}" for x in WS))
for P, f, tag in stati:
    o = misura(f)
    ris.append((P, tag, o))
    for sp in ("up", "dn"):
        print(f"P {P:.3f} {tag:18s} {sp}: Z " + " ".join(f"{x:.4f}" for x in o[sp]["Z"]) + " | esp " + " ".join(f"{x:.2f}" for x in o[sp]["a"])
              + " | C " + " ".join(f"{x:6.2f}" for x in o[sp]["C"]))

INK, MUTED, GRID = "#1f2430", "#6b7280", "#e5e7eb"
COL = ["#123f7a", "#2a78d6", "#5b9ae0", "#9ec5f0"]
fig, ax = plt.subplots(1, 2, figsize=(14, 5.6), layout="constrained", sharey=False)
for a_, sp, tit in ((ax[0], "up", "(a) maggioritario"), (ax[1], "dn", "(b) minoritario")):
    for i, w in enumerate(WS):
        pts = [(P, o[sp]["Z"][i]) for P, tag, o in ris if tag == "d*"]
        p = np.array(pts)
        a_.plot(p[:, 0], p[:, 1], "o-", color=COL[i], ms=6, mec="white", mew=1, lw=1.6, label=f"Z_der a ω = {w:.0e}")
        for P, tag, o in ris:
            if tag != "d*":
                a_.plot(P, o[sp]["Z"][i], "D" if "1e-9" in tag else "s", color=COL[i], ms=8, mec=INK, mew=0.8, zorder=4)
    a_.plot([], [], "D", color="white", mec=INK, ms=8, label="critico a 0.40, δ 1e-9")
    a_.plot([], [], "s", color="white", mec=INK, ms=8, label="critico a 0.40, δ 1e-6")
    a_.axvline(0.40, color=INK, lw=1, ls=":")
    a_.set(xlim=(0.38, 0.92), ylim=(0, None), title=tit, xlabel="P", ylabel="Z_der = 1/(1 + dW/dω) a kF")
    a_.grid(color=GRID, lw=0.7)
    a_.spines[["top", "right"]].set_visible(False)
ax[0].legend(frameon=False, fontsize=9.5, loc="upper left")
fig.suptitle("Z come derivata a ω fissa (serie a G = 0.0952, Matsubara): ω = 1e-6 ≈ plateau da liquido di Fermi; ω = 1e-4–1e-3 dentro la zona a radice vicino a P_c",
             color=INK, fontsize=12, x=0.01, ha="left")
fig.savefig("out/integration_audit/z_derivata_radice.png", dpi=110)
print("out/integration_audit/z_derivata_radice.png")
