#!/usr/bin/env python3
"""Ciclo Matsubara contro pipeline, tutte le funzioni sullo stesso asse immaginario.  La cuba si porta su iw con la rappresentazione spettrale (esatta).
Uso (radice di SLIM): python3 .../schede/assi.py P SK.npz RUN ITER [ETICHETTA]   con NWT, NKT uguali a quelli dello stato SK.  Cube in out/cluster/RUN/iterITER/next_cubes."""
import glob, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
A = sys.argv[:]
sys.argv = ["x"]
sys.path[:0] = ["test", "test/integration_audit"]
import sct_radiale as s
from static_gamma import sigma_iw_rows, sigma_const, load_cube

INK, MUTED, GRID, SURF = "#1f1f1e", "#6b6b68", "#e4e3df", "#fcfcfb"
BLU, ARA = "#2a78d6", "#eb6834"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.titlecolor": INK, "axes.grid": True, "grid.color": GRID, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9.5, "legend.frameon": False, "lines.linewidth": 1.8})
P, fsk, run, it = float(A[1]), A[2], A[3], int(A[4])
et = A[5] if len(A) > 5 else run
WT, NKT = s.WT, s.NKT
z = np.load(fsk)
mat = {"up": dict(k=z["ku"], d=z["du"], d0=z["d0u"], mu=1 + P), "dn": dict(k=z["kd"], d=z["dd"], d0=z["d0d"], mu=1 - P)}
cub = {}
for sp, nome in (("up", "up"), ("dn", "down")):
    cb = load_cube(glob.glob(f"out/cluster/{run}/iter{it:03d}/next_cubes/A_komega_spin{nome}*.npz")[0])
    c, c1, _ = sigma_const(cb["w"], cb["ReS"], cb["ImS"])
    sw = sigma_iw_rows(cb["w"], cb["ImS"], WT)
    S = c[:, None] + 1j * c1[:, None] * WT[None, :] + sw - cb["sigma0"]    # D(k, iw) sulle righe della cuba: (Nk, Nw)
    re0 = np.array([np.interp(0.0, cb["w"][r], cb["ReS"][r]) for r in range(cb["k"].size)]) - cb["sigma0"]
    kk = mat[sp]["k"]
    j = np.clip(np.searchsorted(cb["k"], kk) - 1, 0, cb["k"].size - 2)
    t = np.clip((kk - cb["k"][j]) / (cb["k"][j + 1] - cb["k"][j]), 0, 1)
    cub[sp] = dict(k=kk, d=((1 - t)[:, None] * S[j] + t[:, None] * S[j + 1]).T, d0=(1 - t) * re0[j] + t * re0[j + 1] + 0j, mu=mat[sp]["mu"])
fig, ax = plt.subplots(2, 3, figsize=(14.5, 8), layout="constrained")
LS = {"up": "-", "dn": (0, (4, 2))}
print(f"{'w':>9} | W_up Matsubara  pipeline  rapp. | W_dn Matsubara  pipeline  rapp. | R_up Matsubara  pipeline | R_dn Matsubara  pipeline")
for j, w in enumerate(WT):
    if 3e-7 < w < 3:
        a, b, c, d = -mat["up"]["d"][j, NKT].imag, -cub["up"]["d"][j, NKT].imag, -mat["dn"]["d"][j, NKT].imag, -cub["dn"]["d"][j, NKT].imag
        print(f"{w:9.1e} | {a:13.3e} {b:9.3e} {b / a:6.2f} | {c:13.3e} {d:9.3e} {d / c:6.2f} | {mat['up']['d'][j, NKT].real:+13.3e} {cub['up']['d'][j, NKT].real:+9.3e} | {mat['dn']['d'][j, NKT].real:+13.3e} {cub['dn']['d'][j, NKT].real:+9.3e}")
a = ax[0, 0]
for sp in ("up", "dn"):
    a.plot(WT, -mat[sp]["d"][:, NKT].imag, color=BLU, ls=LS[sp], label=f"Matsubara {sp}")
    a.plot(WT, -cub[sp]["d"][:, NKT].imag, color=ARA, ls=LS[sp], label=f"{et} {sp}")
a.plot(WT, m_g := s.m.gamma_msct(P) * WT ** (2 / 3), color=MUTED, lw=1, ls=":", label="Eq. 52, γ ω^(2/3)")
a.set(xscale="log", yscale="log", title="W(kF, iω) = −Im Σ", xlabel="ω", ylabel="W", xlim=(1e-7, 10), ylim=(1e-6, 3))
a.legend(fontsize=8)
a = ax[0, 1]
for sp in ("up", "dn"):
    a.plot(WT, mat[sp]["d"][:, NKT].real, color=BLU, ls=LS[sp], label=f"Matsubara {sp}")
    a.plot(WT, cub[sp]["d"][:, NKT].real, color=ARA, ls=LS[sp], label=f"{et} {sp}")
a.set(xscale="log", yscale="symlog", title="R(kF, iω) = Re Σ(kF, iω) − Σ(kF, 0)", xlabel="ω", ylabel="R", xlim=(1e-7, 10))
a.set_yscale("symlog", linthresh=1e-3)
a.legend(fontsize=8)
a = ax[0, 2]
sel = [int(np.argmin(np.abs(WT - x))) for x in (1e-4, 1e-3, 1e-2)]
for col, tb, nm in ((BLU, mat, "Matsubara"), (ARA, cub, et)):
    t = tb["up"]
    dk = t["k"] - t["k"][NKT]
    for j, st in zip(sel, ("-", (0, (4, 2)), ":")):
        a.plot(dk, t["d"][j].imag / t["d"][j, NKT].imag, color=col, ls=st, label=f"{nm}, ω = {WT[j]:.0e}")
a.set(xscale="symlog", title="W(k, iω) / W(kF, iω), spin up", xlabel="k − kF", ylabel="rapporto", ylim=(0, 1.6))
a.set_xscale("symlog", linthresh=1e-5)
a.legend(fontsize=7.5)
a = ax[1, 0]
for sp in ("up", "dn"):
    a.plot(mat[sp]["k"] - mat[sp]["k"][NKT], mat[sp]["d0"].real, color=BLU, ls=LS[sp], label=f"Matsubara {sp}")
    a.plot(cub[sp]["k"] - cub[sp]["k"][NKT], cub[sp]["d0"].real - cub[sp]["d0"][NKT].real, color=ARA, ls=LS[sp], label=f"{et} {sp}")
a.set(title="Σ(k, 0) − Σ(kF, 0)", xlabel="k − kF", ylabel="D(k, 0)")
a.legend(fontsize=8)
a = ax[1, 1]
for sp in ("up", "dn"):
    a.plot(WT, s.dos_iw(mat[sp], mat[sp]["mu"]), color=BLU, ls=LS[sp], label=f"Matsubara {sp}")
    a.plot(WT, s.dos_iw(cub[sp], cub[sp]["mu"]), color=ARA, ls=LS[sp], label=f"{et} {sp}")
a.set(xscale="log", title="n(iω): N(ν) mediata su |ν| ~ ω, / libero", xlabel="ω", ylabel="n", xlim=(1e-6, 10))
a.legend(fontsize=8)
a = ax[1, 2]
a.axhline(0, color=MUTED, lw=0.8)
a.axvline(1, color=MUTED, lw=0.8)
a.plot(z["xs"], z["p0"], color=BLU, label="Matsubara")
f = sorted(glob.glob(f"out/cluster/{run}/snap/iter*.npz"))
g = [x for x in f if x.endswith(f"iter{it + 1:03d}.npz")] or f[-1:]
y = np.load(g[0], allow_pickle=True)
q, om, r = y["q"], y["omega"], y["ReInvGamma"][:, int(np.argmin(np.abs(y["omega"])))]
o = np.argsort(q); q, r = q[o], r[o]
qff = (1 + P) ** 0.5 - (1 - P) ** 0.5
a.plot(q / qff, 1e5 * (r - np.interp(qff, q, r)), color=ARA, marker="o", ms=3, label=f"{et} ({os.path.basename(g[0])[:-4]})")
a.set(title="Γ⁻¹(Q, 0) − Γ⁻¹(Q_FF, 0)", xlabel="Q / Q_FF", ylabel="1e-5", xlim=(0.97, 1.2), ylim=(-250, 220))
a.legend(fontsize=8)
fig.suptitle(f"P = {P:.2f}: {os.path.basename(fsk)[:-4]} contro {et} it{it}, sull'asse immaginario", color=INK)
out = f"out/report_20261103/assi_P{P:.2f}_{et}.png"
fig.savefig(out, dpi=115)
print("scritto", out)
