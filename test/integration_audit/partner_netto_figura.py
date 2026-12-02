#!/usr/bin/env python3
"""Figura della prova partner netto (P 0.40, stato M0.40poliIR1em9, delta 1e-9): esponente locale di -Im Sigma_s(kF, iw) dopo un
passo con il partner vestito s D_partner, e il bosone (K(O) per finestre, parte dinamica al pin).  Da X_FFLO_SLIM."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = "out/integration_audit/delta0/"
r = np.load(D + "partner_netto_M0.40.npz")
b = np.load(D + "bosone_M0.40.npz")
wt = r["wt"]
WF = np.geomspace(wt[0], wt[-1], 600)


def esp(w, y, half=0.25):
    yf = np.exp(np.interp(np.log(WF), np.log(w), np.log(np.maximum(np.abs(y), 1e-300))))
    lw, ly = np.log10(WF), np.log10(yf)
    return np.array([np.polyfit(lw[m_], ly[m_], 1)[0] for m_ in (np.abs(lw[:, None] - lw[None, :]) <= half)])


INK, MUTED, GRID = "#1f2430", "#6b7280", "#e5e7eb"
COL = {0.01: "#9ec5f0", 0.1: "#5b9ae0", 1.0: "#123f7a", 3.0: "#eb6834"}
LAB = {0.01: "partner × 0.01 (quasi libero)", 0.1: "partner × 0.1", 1.0: "partner vero (= stato)", 3.0: "partner × 3 (più smorzato)"}
plt.rcParams.update({"font.size": 11.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.titlesize": 12, "axes.titlecolor": INK, "axes.titlelocation": "left"})
fig, ax = plt.subplots(1, 3, figsize=(18, 6.2), sharex=True, layout="constrained")
oa = float(b["o_anello"])
for a in ax:
    a.set_xscale("log")
    a.grid(color=GRID, lw=0.7)
    a.spines[["top", "right"]].set_visible(False)
    a.axvspan(oa, 1.0, color="#f1f5f9", zorder=0)
    a.axvline(oa, color=MUTED, lw=1, ls="--")
    a.set_xlim(1e-9, 1.0)
for a, sp_, tit in ((ax[0], "up", "(a) Σ↑(kF): partner = minoritario"), (ax[1], "dn", "(b) Σ↓(kF): partner = maggioritario")):
    for s in (0.01, 0.1, 3.0, 1.0):
        a.plot(WF, esp(wt, r[f"{s}|{sp_}"]), color=COL[s], lw=3 if s == 1.0 else 2, label=LAB[s], zorder=3 if s == 1.0 else 2)
    a.axhline(0.5, color=INK, lw=1, ls=":")
    a.axhline(2 / 3, color=MUTED, lw=1, ls=":")
    a.text(1.3e-9, 0.505, "1/2", color=INK, fontsize=10, va="bottom")
    a.text(1.3e-9, 0.672, "2/3", color=MUTED, fontsize=10, va="bottom")
    a.set(ylim=(0.1, 1.05), title=tit, xlabel="ω (unità E_F, asse immaginario)", ylabel="esponente locale di −Im Σ(kF, iω)")
ax[0].legend(frameon=False, fontsize=10, loc="lower left")
od = b["od"]
e = lambda y: np.gradient(np.log(np.abs(y)), np.log(od))
ax[2].plot(od, e(b["dyn"]), color=INK, lw=2.5, label="parte dinamica di Γ⁻¹ al pin Q*")
ax[2].plot(od, -e(b["K_anello"]), color="#123f7a", lw=2, label="−esp. di K(Ω): anello 1.01–1.06 Q_FF")
ax[2].plot(od, -e(b["K_tutto"]), color="#5b9ae0", lw=2, label="−esp. di K(Ω): 0.5–2 Q_FF")
ax[2].plot(od, -e(b["K_qff"]), color="#eb6834", lw=2, label="−esp. di K(Ω): Q_FF ± 0.5%")
ax[2].axhline(0.5, color=INK, lw=1, ls=":")
ax[2].axhline(1.0, color=MUTED, lw=1, ls=":")
ax[2].set(ylim=(-0.05, 1.1), title="(c) bosone dello stesso stato", xlabel="Ω (unità E_F, asse immaginario)", ylabel="esponente")
ax[2].legend(frameon=False, fontsize=10, loc="upper left", bbox_to_anchor=(0.0, 0.80))
ax[2].text(oa * 1.3, 0.02, f"Ω_anello = h/γ ≈ {oa:.0e}\n(parte dinamica = cupola {float(b['h']):.1e})", color=MUTED, fontsize=9.5, va="bottom")
fig.suptitle("P = 0.40, stato Matsubara M0.40poliIR1em9 (δ = 1e-9, Q* = 1.034 Q_FF): un passo di Σ a Γ fissa, partner vestito s·D_partner. "
             "Grigio = ω > Ω_anello", color=INK, fontsize=12.5, x=0.01, ha="left")
fig.savefig(D + "partner_netto.png", dpi=110)
print(D + "partner_netto.png")
