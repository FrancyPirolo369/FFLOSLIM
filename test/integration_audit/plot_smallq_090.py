#!/usr/bin/env python3
"""0.90 (P0p90_hp10drgtO, tabella it16 = cube it15): ReGamma^-1(Q, 0) a Q piccolo rispetto a Q = 0, produzione contro
le righe rifatte con varianti della bolla (test/integration_audit/rows_recipe.py: con e senza la sottrazione A0 della bolla, nodi p solo a kF o anche a
|Q -+ kF|) e contro l'esatto in Matsubara
(test/static_gamma.py, curva a + b Q^2 per i suoi punti Q = 0, 0.1, 0.25 Q_FF).  Pannello destro: la sola parte residua
della bolla (griglia A A - A0 A0), dove sta l'errore.
Uso (dalla radice di SLIM): python3 test/integration_audit/plot_smallq_090.py"""
import os

import numpy as np
import matplotlib.pyplot as plt

R = "out/report_20261102/rows"
qff = np.sqrt(1.9) - np.sqrt(0.1)


def prof(p):
    t = np.load(p, allow_pickle=True)
    q, w = t["q"], t["omega"]
    iw = int(np.argmin(np.abs(w)))
    tot, res = t["ReInvGamma"][:, iw], t["ReDeltaPiResidual"][:, iw]
    return q / qff, 1e5 * (tot - tot[0]), -1e5 * (res - res[0])     # -RePi: stesso segno di ReGamma^-1


rows = [("produzione: CON sottrazione, p solo a kF", "out/cluster/P0p90_hp10drgtO/iter016/pairbuild/pair/pair_gamma_table.npz", "0.45", "o", 4),
        ("CON sottrazione, p anche a |Q -+ kF|", f"{R}/shells/pair/pair_gamma_table.npz", "#0072B2", "s", 9),
        ("SENZA sottrazione, p solo a kF", f"{R}/nosub/pair/pair_gamma_table.npz", "#E69F00", "^", 10),
        ("SENZA sottrazione, p anche a |Q -+ kF|", f"{R}/nosub_shells/pair/pair_gamma_table.npz", "#009E73", "v", 10),
        ("IBRIDA: senza sottrazione per |Omega| < 10, con sopra", f"{R}/hybrid_wc10/pair/pair_gamma_table.npz", "#CC79A7", "*", 15)]
e = np.load("out/report_20261028/exact/exact_P0p90_hp10drgtO_it15.npz")
qe, ve = e["q"] / qff, 1e5 * (e["re_inv_exact"] - e["re_inv_exact"][0])
m = qe <= 0.3
b = np.linalg.lstsq(np.vstack([np.ones(m.sum()), qe[m] ** 2]).T, ve[m], rcond=None)[0]
x = np.linspace(0, 0.12, 200)

fig, (ax, ar) = plt.subplots(1, 2, figsize=(13, 5.5), layout="constrained")
ax.plot(x, b[0] + b[1] * x ** 2, "--", color="black", lw=1.5, label="esatto (Matsubara)")
tp = np.load(rows[0][1], allow_pickle=True)
iw0 = int(np.argmin(np.abs(tp["omega"])))
ref = tp["ReInvGammaReference"][:, iw0]
qr = tp["q"] / qff
kr = qr <= 0.12
need = b[0] + b[1] * qr[kr] ** 2 - 1e5 * (ref[kr] - ref[0])       # esatto - proxy analitico
ar.plot(qr[kr], need, "--", color="black", lw=1.5, label="residuo che servirebbe (esatto - proxy analitico del gas libero)")
for lab, p, c, mk, ms in rows:
    if not os.path.exists(p):
        continue
    q, tot, res = prof(p)
    k = q <= 0.12
    ax.plot(q[k], tot[k], marker=mk, color=c, ms=ms, lw=1 if ms < 6 else 0, label=lab)
    ar.plot(q[k], res[k], marker=mk, color=c, ms=ms, lw=1 if ms < 6 else 0, label=lab)
for a in (ax, ar):
    a.axvline(0.0345, color="0.7", lw=0.8, ls=":")
    a.axhline(0, color="0.85", lw=0.8)
    a.set_xlabel(r"Q / Q$_{FF}$")
    a.grid(alpha=0.3)
ax.text(0.036, -0.35, "pin di produzione", color="0.5", fontsize=9)
ax.set(ylabel=r"Re$\Gamma^{-1}$(Q, 0) - Re$\Gamma^{-1}$(0, 0)  [$10^{-5}$]", title="P = 0.90: disco a Q piccolo")
ar.set(ylabel=r"parte residua della bolla, rispetto a Q = 0  [$10^{-5}$]", title="solo la parte residua (A A - A0 A0)")
ax.legend(frameon=False, fontsize=9)
ar.legend(frameon=False, fontsize=9, loc="lower left")
fig.savefig(f"{R}/smallq_090.png", dpi=110)
print(f"{R}/smallq_090.png")
