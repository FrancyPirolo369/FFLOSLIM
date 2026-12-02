"""Gobba oltre Q_FF e smorzamento a bassa energia (3 nov 2026): ReGamma^-1(Q, 0) esatta (Matsubara) sulle cube di
P0p20_L6tT it4, cosi' com'e' e con ImSigma * w^2/(w^2 + 0.03^2) su entrambi gli spin, solo sul maggioritario, solo sul
minoritario (test/integration_audit/static_gamma_imcut.py, IMCUT_SPIN).  Allineate a Q_FF.
Lanciare con: python3 test/integration_audit/schede/imcut_spin.py"""
import numpy as np
import matplotlib.pyplot as plt

import comune  # noqa: F401

E = "out/report_20261103/imcut"
CASI = [("none", "cosi' com'e'", "black", "o-"), ("both", "smorzamento tolto sotto 0.03, entrambi gli spin", "#009E73", "s-"),
        ("up", "... solo maggioritario", "#0072B2", "^--"), ("dn", "... solo minoritario", "#D55E00", "v--")]
fig, ax = plt.subplots(figsize=(7, 4.8), layout="constrained")
for tag, lab, c, st in CASI:
    e = np.load(f"{E}/P020_it4_{tag}.npz")
    q, r = e["q"] / float(e["qff"]), e["re_inv_exact"]
    i = int(np.argmin(np.abs(q - 1)))
    m = q > 0.9
    ax.plot(q[m], 1e5 * (r[m] - r[i]), st, color=c, ms=5, lw=1.4, label=lab)
ax.axhline(0, color="0.5", lw=0.8)
ax.axvline(1, color="0.6", ls=":", lw=0.8)
ax.set(xlabel=r"Q / Q$_{FF}$", ylabel=r"Re$\Gamma^{-1}$(Q,0) $-$ Re$\Gamma^{-1}$(Q$_{FF}$,0)  [$10^{-5}$]",
       title="P = 0.20 (L6tT it4): la gobba oltre Q$_{FF}$ e lo smorzamento a bassa energia", ylim=(-500, 120))
ax.grid(alpha=0.3)
ax.legend(frameon=False, fontsize=9, loc="lower right")
fig.savefig(f"{E}/imcut_spin_P020.png", dpi=120)
print(f"{E}/imcut_spin_P020.png")
