#!/usr/bin/env python3
"""Stato in frequenze reali (run dfixg, d = d* di Matsubara) contro stato Matsubara alla stessa d, sull'asse immaginario (20 nov 2026).

Motivo: alla stessa d N(0) e Re Sigma(k, 0) vicino a kF coincidono, ma g no; il test statico esatto (static_gamma.py sulle stesse cube)
dice che lo scarto in g viene quasi tutto dallo STATO, non dal calcolo di Pi.  Qui si cerca dove i due stati differiscono:
  D(k, iw) = Sigma(k, iw) - Sigma(kF, 0)   (pipeline: trasformata spettrale esatta delle righe della cuba, confronto_pipeline.StatoP;
                                            Matsubara: spline dello stato, confronto_pipeline.StatoM)
  - smorzamento -Im D(kF, iw);  Re D(k, 0) da 0 a kF + 5;  D(k, iw) a k = kF + 1, kF + 3;  n_dn(k) k^4 (Matsubara Dyson, pipeline dal log).
  - direzione molle (nota del 13 nov): Delta g = (1/2) ln[D_dn^M(kF + 3, 0) / D_dn^P(kF + 3, 0)], da confrontare con lo scarto in g.
Uso (radice di SLIM, una P per processo):
  python3 test/integration_audit/confronto_stati_dfix.py P CUBEDIR STATO_MATSUBARA.npz [G_ESATTO_PIPE]
Uscite: out/dfisso/funzioni/stati_dfix_P<P>.png, testo su stdout."""
import os
import re
import sys

_arg = sys.argv[1:]
sys.path[:0] = ["test", "test/integration_audit"]
import numpy as np                                                  # noqa: E402
import confronto_pipeline as cp                                     # noqa: E402  (azzera sys.argv all'import)
import matplotlib.pyplot as plt                                     # noqa: E402

P, cubedir, fm = float(_arg[0]), _arg[1], _arg[2]
g_es = float(_arg[3]) if len(_arg) > 3 else np.nan
ku, kd = np.sqrt(1 + P), np.sqrt(1 - P)
z = np.load(fm)
tx = open(fm[:-4] + ".log", errors="ignore").read() if os.path.exists(fm[:-4] + ".log") else ""
gm = re.findall(r"g ciclo ([-+][\d.]+)", tx)
gM = float(gm[-1]) if gm else np.nan
run = cubedir.rstrip("/").split("/")[-3]
it = int(re.search(r"iter(\d+)", cubedir).group(1))
log = open(f"{os.path.dirname(os.path.dirname(cubedir.rstrip('/')))}/loop.log", errors="ignore").read()
nk4 = re.findall(rf"=== iter {it + 1} NK4dn: (.*?) ===", log) or re.findall(rf"=== iter {it} NK4dn: (.*?) ===", log)
nk4P = {float(a): float(b) for a, b in re.findall(r"k(\d+)=([\d.]+)", nk4[0])} if nk4 else {}

wt = np.geomspace(1e-5, 300.0, 70)
pos = np.array([1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0])
print(f"P {P:.2f}: pipeline {run} cube iter{it:03d}  |  Matsubara {os.path.basename(fm)[:-4]} (g {gM:+.4f})  |  g esatto dalle cube {g_es:+.4f}")
fig, ax = plt.subplots(2, 3, figsize=(16, 8.8), layout="constrained")
res = {}
for spec, kf, cbn in (("up", ku, "up"), ("dn", kd, "down")):
    cb = cp.load_cube(next(f for f in (os.path.join(cubedir, x) for x in os.listdir(cubedir)) if f"spin{cbn}" in f))
    M, Pp = cp.StatoM(z, spec, kf), cp.StatoP(cb, kf)
    ls = "-" if spec == "up" else "--"
    # smorzamento a kF
    dM, dP = M.D(wt, [kf])[:, 0], Pp.D(wt, [kf])[:, 0]
    ax[0, 0].loglog(wt, -dM.imag, color=cp.ARA, ls=ls, lw=1.5, label=f"Matsubara {spec}")
    ax[0, 0].loglog(wt, -dP.imag, color=cp.BLU, ls=ls, lw=1.5, label=f"freq. reali {spec}")
    # D statica larga
    kk = np.linspace(0.02, kf + 5.0, 260)
    sM = M.D(np.array([1e-12]), kk)[0].real
    sP = np.interp(kk, Pp.k, Pp.re0)
    ax[0, 1].plot(kk / kf, sM, color=cp.ARA, ls=ls, lw=1.5, label=f"Matsubara {spec}")
    ax[0, 1].plot(kk / kf, sP, color=cp.BLU, ls=ls, lw=1.5, label=f"freq. reali {spec}")
    ax[0, 2].plot(kk / kf, sM / np.where(np.abs(sP) > 1e-3, sP, np.nan), color=cp.INK, ls=ls, lw=1.5, label=spec)
    # D(k, iw) a kF + 1 e kF + 3
    for k1, a_re, a_im, mk in ((kf + 1.0, ax[1, 0], ax[1, 1], None), (kf + 3.0, ax[1, 0], ax[1, 1], "o")):
        d1M, d1P = M.D(wt, [k1])[:, 0], Pp.D(wt, [k1])[:, 0]
        lab = f"{spec} kF+{k1 - kf:.0f}"
        a_re.semilogx(wt, d1M.real, color=cp.ARA, ls=ls, lw=1.4, marker=mk, ms=2.5, markevery=6, label=f"Mats {lab}")
        a_re.semilogx(wt, d1P.real, color=cp.BLU, ls=ls, lw=1.4, marker=mk, ms=2.5, markevery=6, label=f"rf {lab}")
        a_im.loglog(wt, -d1M.imag, color=cp.ARA, ls=ls, lw=1.4, marker=mk, ms=2.5, markevery=6, label=f"Mats {lab}")
        a_im.loglog(wt, -d1P.imag, color=cp.BLU, ls=ls, lw=1.4, marker=mk, ms=2.5, markevery=6, label=f"rf {lab}")
    # tabella
    vM = np.interp(np.log(pos), np.log(wt), -dM.imag)
    vP = np.interp(np.log(pos), np.log(wt), -dP.imag)
    print(f"  {spec}: -Im D(kF, iw) a w " + " ".join(f"{x:g}" for x in pos))
    print(f"      Mats " + " ".join(f"{x:.4g}" for x in vM) + "\n      rf   " + " ".join(f"{x:.4g}" for x in vP)
          + "\n      M/rf " + " ".join(f"{x:.3f}" for x in vM / vP))
    ks = kf + np.array([-0.3, 0.3, 1.0, 2.0, 3.0, 5.0])
    ks = ks[ks > 0.02]
    sM = M.D(np.array([1e-12]), ks)[0].real
    sP = np.interp(ks, Pp.k, Pp.re0)
    print(f"      Re D(k, 0) a k - kF " + " ".join(f"{x - kf:+.1f}" for x in ks))
    print(f"      Mats " + " ".join(f"{x:+.4f}" for x in sM) + "\n      rf   " + " ".join(f"{x:+.4f}" for x in sP)
          + "\n      M/rf " + " ".join(f"{x:.3f}" for x in sM / sP))
    for dk in (1.0, 3.0):
        wq = np.array([1e-2, 1.0, 10.0, 100.0])
        aM, aP = M.D(wq, [kf + dk])[:, 0], Pp.D(wq, [kf + dk])[:, 0]
        print(f"      D(kF+{dk:.0f}, iw) a w " + " ".join(f"{x:g}" for x in wq) + ":  M/rf Re " + " ".join(f"{x:.3f}" for x in aM.real / aP.real)
              + "   Im " + " ".join(f"{x:.3f}" for x in aM.imag / aP.imag))
    res[spec] = (ks, sM, sP)
    if spec == "dn":
        kq = np.array([2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0])
        nM = M.nk(kq) * kq ** 4
        print("      n_dn(k) k^4 a k " + " ".join(f"{x:g}" for x in kq) + "\n      Mats (Dyson) " + " ".join(f"{x:.4f}" for x in nM)
              + "\n      rf (log)     " + " ".join(f"{nk4P.get(x, np.nan):.4f}" for x in kq))
        r3 = float(M.D(np.array([1e-12]), [kf + 3.0])[0, 0].real / np.interp(kf + 3.0, Pp.k, Pp.re0))
        print(f"  direzione molle: (1/2) ln[D_dn^M / D_dn^rf](kF + 3, 0) = {0.5 * np.log(r3):+.4f}   contro   g_M - g_esatto(rf) = {gM - g_es:+.4f}")

ax[0, 0].set(xlabel="ω / E_F", ylabel="−Im D(kF, iω)", title="smorzamento a kF")
ax[0, 1].set(xlabel="k / kF", ylabel="Re D(k, 0)", title="D statica (relativa a kF)")
ax[0, 2].set(xlabel="k / kF", ylabel="Matsubara / freq. reali", title="rapporto delle D statiche", ylim=(0.7, 1.4))
ax[0, 2].axhline(1.0, color=cp.MUTED, lw=0.8)
ax[1, 0].set(xlabel="ω / E_F", ylabel="Re D(k, iω)", title="D a kF+1 (linea) e kF+3 (cerchi), parte reale")
ax[1, 1].set(xlabel="ω / E_F", ylabel="−Im D(k, iω)", title="D a kF+1 (linea) e kF+3 (cerchi), parte immaginaria")
for a in ax.ravel():
    a.legend(fontsize=7, ncol=2)
ax[1, 2].axis("off")
fig.suptitle(f"P {P:.2f}, stessa d: Matsubara (arancio) contro frequenze reali {run} iter{it:03d} (blu); continuo = up, tratteggiato = dn.   "
             f"g Matsubara {gM:+.4f}, g esatto dalle cube rf {g_es:+.4f}", fontsize=11)
os.makedirs("out/dfisso/funzioni", exist_ok=True)
f = f"out/dfisso/funzioni/stati_dfix_P{P:.2f}.png"
fig.savefig(f, dpi=120)
print("  figura", f)
