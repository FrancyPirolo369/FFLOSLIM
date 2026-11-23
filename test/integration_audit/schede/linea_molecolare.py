#!/usr/bin/env python3
"""g_c contro la parte reale del minoritario a kF, pipeline e Matsubara: R_dn(iw) = Re Sigma_dn(kF, iw) - Sigma_dn(kF, 0) a w ~ 8.
Se Sigma_dn segue lo stato legato, R_dn ~ eps_B e g = (1/2) ln(eps_B/2EF) da' pendenza 1/2 in ln R: e' una relazione a due corpi."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "out/report_20261103/mini_sct/"
GP = {"0.65": 0.840, "0.70": 1.002, "0.75": 1.148, "0.80": 1.370}     # esatto sulle cube finali v30L
GM = {"0.65": 0.8843, "0.70": 1.0745, "0.75": 1.3340}                 # griglie fini, ciclo Matsubara prima dei job doppi


def rdn(f, w0):
    z = np.load(f)
    j = int(np.argmin(np.abs(z["wt"] - w0)))
    return float(z["dd"][j, z["kd"].size // 2].real), float(z["wt"][j])


for w0 in (1.7, 8.4, 41.0):
    rp = np.array([rdn(R + f"da_pipeline/pipe{P}.npz", w0)[0] for P in GP])
    rm = np.array([rdn(R + f"SK{P}_max.npz", w0)[0] for P in GM])
    gp, gm = np.array(list(GP.values())), np.array(list(GM.values()))
    c = np.polyfit(np.log(rp), gp, 1)
    print(f"w ~ {w0}: retta pipeline g = {c[0]:.3f} ln R {c[1]:+.3f}, scarto max {np.abs(np.polyval(c, np.log(rp)) - gp).max():.4f}; "
          + "Matsubara - retta: " + " ".join(f"{P} {g - np.polyval(c, np.log(r)):+.3f}" for P, g, r in zip(GM, gm, rm))
          + " | R Mats/pipe: " + " ".join(f"{a / b:.2f}" for a, b in zip(rm, rp)))
    if w0 == 8.4:
        cf, RP, RM = c, rp, rm

# P della pipeline che ha lo stesso R di Matsubara a 0.75
Pp = np.array([float(p) for p in GP])
print("Matsubara 0.75 ha lo stesso R della pipeline a P =", round(float(np.interp(np.log(RM[-1]), np.log(RP), Pp)), 3))

INK, MUTED, BLU, ARANCIO, GRIGIA = "#1f2430", "#6b7280", "#2563a8", "#c8551b", "#e5e7eb"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
fig, ax = plt.subplots(figsize=(6.4, 4.6), layout="constrained")
x = np.linspace(min(RP.min(), RM.min()) * 0.95, RP.max() * 1.05, 50)
ax.plot(x, np.polyval(cf, np.log(x)), color=MUTED, lw=1, ls=":", label=f"retta sulla pipeline, pendenza {cf[0]:.2f} in ln R")
ax.plot(RP, gp, "o", color=ARANCIO, ms=8, label="pipeline (v30L)")
ax.plot(RM, gm, "s", color=BLU, ms=8, label="Matsubara")
for P, a, b in zip(GP, RP, gp):
    ax.annotate(P, (a, b), textcoords="offset points", xytext=(7, -13), color=INK, fontsize=10)
for P, a, b in zip(GM, RM, gm):
    ax.annotate(P, (a, b), textcoords="offset points", xytext=(-30, 7), color=INK, fontsize=10)
ax.set_xscale("log")
ax.set_xticks([10, 15, 20, 30]); ax.set_xticklabels(["10", "15", "20", "30"]); ax.minorticks_off()
ax.set_xlabel(r"$R_\downarrow(k_F, i\omega\simeq 8)$"); ax.set_ylabel(r"$g_c$")
ax.set_title("Stessa retta, posizione diversa", color=INK)
ax.spines[["top", "right"]].set_visible(False); ax.grid(color=GRIGIA, lw=.6); ax.legend(frameon=False, loc="upper left")
for e in ("png", "pdf"):
    fig.savefig(R + "da_pipeline/linea_molecolare." + e, dpi=160)
print("scritto", R + "da_pipeline/linea_molecolare.png")
