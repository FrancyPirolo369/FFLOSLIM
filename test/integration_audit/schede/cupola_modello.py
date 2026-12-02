"""Cupola oltre Q_FF: tabella contro modello senza pipeline (fermioni liberi + smorzamento misurato a kF), e densita' di un
passo a P = 0.40 con tre trattamenti dell'anello (4 nov 2026).
Ingressi: tabelle L6tT, out/report_20261103/ring_cap/modello_*.txt (test/integration_audit/modello_cupola.py),
ring_cap/{base,capped,pin_top}/density/density_results.npz.
Lanciare con: python3 test/integration_audit/schede/cupola_modello.py"""
import numpy as np
import matplotlib.pyplot as plt

import comune  # noqa: F401  (porta nella radice di SLIM)

R = "out/report_20261103/ring_cap"
CASI = [(0.10, "P0p10_L6tT", 2, "modello_P0p10.txt"), (0.20, "P0p20_L6tT", 4, "modello_P0p20.txt"),
        (0.30, "P0p30_L6tT", 5, "modello_P0p30.txt"), (0.40, "P0p40_L6tT", 5, "modello_P040.txt")]
TAB, MOD, LIB, ZERO = "#0072B2", "#D55E00", "#888888", "#444444"


def righe_modello(path):
    xs, out = None, {}
    for line in open(path):
        p = line.split()
        if p and p[0] == "s":
            xs = np.array([float(v) for v in p[1:] if v.replace(".", "").isdigit()][:15])
        elif xs is not None and len(p) >= 17:
            out.setdefault(float(p[0]), np.array([float(v) for v in p[1:16]]))  # 0.003 stampato come 0.00: tengo s = 0
    return xs, out


fig, axs = plt.subplots(2, 3, figsize=(15, 8.4), layout="constrained")
pan = [axs[0, 0], axs[0, 1], axs[1, 0], axs[1, 1]]
for ax, (P, run, it, fm) in zip(pan, CASI):
    t = np.load(f"out/cluster/{run}/iter{it:03d}/pairbuild/pair/pair_gamma_table.npz", allow_pickle=True)
    mu, md = 1 + P, 1 - P
    qff = np.sqrt(mu) - np.sqrt(md)
    q, w = np.asarray(t["q"]), np.asarray(t["omega"])
    iw = int(np.argmin(np.abs(w)))
    re = np.asarray(t["ReInvGamma"])[:, iw]
    iff = int(np.argmin(np.abs(q - qff)))
    m = (q > 0.96 * qff) & (q < 1.15 * qff)
    xs, mod = righe_modello(f"{R}/{fm}")
    ax.axhline(0, color=ZERO, lw=0.8)
    ax.plot(xs, mod[0.0], "-", color=LIB, lw=1.6, label="fermioni liberi (s = 0)")
    ax.plot(q[m] / qff, 1e5 * (re[m] - re[iff]), "-", color=TAB, lw=2, label=f"tabella della run (it{it})")
    ax.plot(xs, mod[1.0], "o-", color=MOD, lw=1.6, ms=4, label="modello: smorzamento misurato (s = 1)")
    top = 1e5 * (re[m] - re[iff]).max()
    ax.set(xlim=(0.96, 1.15), ylim=(-0.9 * max(top, 40), 1.35 * max(top, 40)), xlabel=r"Q / Q$_{FF}$",
           ylabel=r"Re$\Gamma^{-1}$(Q,0) $-$ Re$\Gamma^{-1}$(Q$_{FF}$,0)  [$10^{-5}$]", title=f"P = {P:.2f}")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")

# smorzamento scalato a P = 0.40: altezza non monotona
xs, mod = righe_modello(f"{R}/modello_P040.txt")
ss = sorted(s for s in mod if s > 0)
ax = axs[0, 2]
ax.plot(ss, [mod[s].max() for s in ss], "o-", color=MOD, lw=1.6, ms=5)
ax.set(xscale="log", xlabel="s (scala dello smorzamento misurato)", ylabel=r"altezza della cupola  [$10^{-5}$]",
       title="P = 0.40: altezza contro smorzamento (modello)")
ax.grid(alpha=0.25)

# densita'
ax = axs[1, 2]
lab = [("base", "pin a Q$_{FF}$\n(anello sopracritico)"), ("capped", "pin a Q$_{FF}$\nanello abbassato"), ("pin_top", "pin in cima\nalla cupola")]
val = []
for k, _ in lab:
    x = np.load(f"{R}/{k}/density/density_results.npz", allow_pickle=True)
    val.append((100 * (float(x["alpha_1_density_up"]) / 0.7 - 1), 100 * (float(x["alpha_1_density_down"]) / 0.3 - 1)))
val = np.array(val)
pos = np.arange(3)
b1 = ax.bar(pos - 0.19, val[:, 0], 0.34, color=TAB, label="maggioritario")
b2 = ax.bar(pos + 0.19, val[:, 1], 0.34, color=MOD, label="minoritario")
ax.bar_label(b1, fmt="%+.2f", fontsize=9, padding=2)
ax.bar_label(b2, fmt="%+.2f", fontsize=9, padding=2)
ax.axhline(0, color=ZERO, lw=0.8)
ax.set_xticks(pos, [l for _, l in lab], fontsize=9)
ax.set(ylabel="eccesso di densita', passo grezzo  [%]", title="P = 0.40: un passo di densita', stesse righe di k")
ax.margins(y=0.15)
ax.legend(frameon=False, fontsize=9)
ax.grid(alpha=0.25, axis="y")
fig.suptitle("La cupola viene dallo smorzamento; l'eccesso di densita' dall'anello lasciato sopra il livello critico")
fig.savefig(f"{R}/cupola_modello.png", dpi=110)
print(f"{R}/cupola_modello.png")
