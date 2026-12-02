#!/usr/bin/env python3
"""Read-only audit of saved SCT states; no production runs or state changes.

Run from X_FFLO_SLIM with the project Python, inside a memory-capped scope.
Outputs go to out/integration_audit/audit_scaling_d_20261126/.
"""
from pathlib import Path
import json
import re

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "out/report_20261103/mini_sct"
OUT = ROOT / "out/integration_audit/audit_scaling_d_20261126"
OUT.mkdir(parents=True, exist_ok=True)
lines = []


def say(s=""):
    lines.append(str(s))
    print(s, flush=True)


def read_state(name):
    log = (DATA / (name + ".log")).read_text()
    last = [s for s in log.splitlines() if "distanza " in s][-1]
    z = np.load(DATA / (name + ".npz"))
    out = dict(name=name, d=float(re.search(r"distanza ([\deE.+-]+)", last)[1]),
               g=float(re.search(r"g stato ([\deE.+-]+)", last)[1]),
               qstar=float(z["xtop"]), h=float(z["cupola"]) * 1e-5,
               converged=log.rstrip().endswith(": convergenza"))
    for sp, kk, dd in (("up", "ku", "du"), ("dn", "kd", "dd")):
        kf = np.sqrt(1 + float(re.search(r"M([\d.]+)", name)[1]) * (1 if sp == "up" else -1))
        ik = int(np.argmin(abs(z[kk] - kf)))
        assert abs(z[kk][ik] - kf) < 1e-10
        f = CubicSpline(np.log(z["wt"]), z[dd][:, ik])
        ws = np.array([1e-6, 0.1, 1, 10, 100, 1000, 2000])
        out["D_" + sp] = f(np.log(ws))
        out["Z_" + sp] = float(1 / (1 - f(np.log(1e-6)).imag / 1e-6))
    return out


names = ["M0.45poliIR1em6", "M0.45poliD1em5", "M0.45poliD1em4", "M0.45poliD1em3"]
states = [read_state(n) for n in names]
say("AUDIT 26 NOVEMBER 2026: existing states, no solver modifications")
say("P=0.45: d, g, Q*/Q_FF, dome height h, d/h, convergence, Z_frequency(up,dn)")
for s in states:
    say(f"{s['name']} {s['d']:.3e} {s['g']:+.6f} {s['qstar']:.7f} h={s['h']:.3e} d/h={s['d']/s['h']:.3g} conv={s['converged']} Z={s['Z_up']:.6g},{s['Z_dn']:.6g}")
say("Re D_dn(kF, iw), w=0.1,1,10,100,1000,2000 (D is shifted Sigma, NOT contact)")
for s in states:
    say(s["name"] + " " + " ".join(f"{x:.7g}" for x in s["D_dn"][1:].real))

d = np.array([s["d"] for s in states])
g = np.array([s["g"] for s in states])
say("Secants dg/dd: " + str(np.diff(g) / np.diff(d)))
ratio = (g[1] - g[2]) / (g[0] - g[1])
alpha = np.log10(ratio)
say(f"Three closest CONVERGED decade points: increment ratio={ratio:.8f}, alpha_eff={alpha:.8f}; sqrt prediction=sqrt(10)={np.sqrt(10):.8f}")
# Three-parameter interpolation, not an asymptotic estimate or statistical inference.
b = (g[0] - g[1]) / (d[1] ** alpha - d[0] ** alpha)
gc = g[0] + b * d[0] ** alpha
coef = np.polyfit(np.sqrt(d[:3]), g[:3], 1)
say(f"g=gc-b*d^alpha through these three points: gc={gc:.7f}, b={b:.7f}; interpolation only")
say(f"Least squares g=gc-b*sqrt(d): gc={coef[1]:.7f}; residuals={g[:3]-np.polyval(coef,np.sqrt(d[:3]))}")
for n in ["M0.45poliIR1em9", "M0.40poliIR1em6", "M0.40poliIR1em9", "M0.70poliIR1em6", "M0.70poliIR1em9", "M0.90poliIR1em6", "M0.90poliIR1em9"]:
    s = read_state(n)
    say(f"Branch/status: {n}, g={s['g']:+.6f}, Q*/Q_FF={s['qstar']:.7f}, conv={s['converged']}, Z_frequency={s['Z_up']:.6g},{s['Z_dn']:.6g}")

rows = []
for p in sorted(DATA.glob("radice_P*.esito")):
    match = re.fullmatch(r"radice_P([\d.]+)\.esito", p.name)
    if not match:
        continue
    t = p.read_text()
    if "\nVERIFICATO " not in t:
        continue
    P = float(match[1])
    s = read_state(re.search(r"verifica (M\S+)", t)[1])
    rows.append((P, s["d"], s["Z_up"], s["Z_dn"]))
series = np.array(sorted(rows))
say("Verified fixed G family: P d Z_up(1e-6) Z_dn(1e-6)")
for row in series:
    say(" ".join(f"{x:.9g}" for x in row))
fits = []
for pmax in (0.50, 0.55, 0.60):
    sel = series[:, 0] <= pmax
    pp, dd = series[sel, :2].T
    for power in (2.0, None):
        def residual(v):
            loga, pc = v[:2]
            beta = power if power is not None else v[2]
            return loga + beta * np.log(pp - pc) - np.log(dd)
        init, lo, hi = [-1, .38], [-30, .2], [30, pp.min()-1e-5]
        if power is None:
            init += [2.5]; lo += [.1]; hi += [8]
        fit = least_squares(residual, init, bounds=(lo, hi), xtol=1e-13, ftol=1e-13, gtol=1e-13)
        beta = power if power is not None else fit.x[2]
        f = dict(pmax=pmax, n=int(sel.sum()), beta=float(beta), pc=float(fit.x[1]),
                 A=float(np.exp(fit.x[0])), rms_log=float(np.sqrt(np.mean(fit.fun**2))), fixed_power=power is not None)
        fits.append(f)
        say("Fit d=A(P-P0)^beta, equal weight in log(d), no claimed confidence intervals: " + json.dumps(f))
say("Local exponents of Z(d), adjacent verified states with P<=0.60")
v = series[series[:, 0] <= .60]
for a, b in zip(v[:-1], v[1:]):
    say(f"P={a[0]:.3f}..{b[0]:.3f}: up={np.log(b[2]/a[2])/np.log(b[1]/a[1]):.5f}, dn={np.log(b[3]/a[3])/np.log(b[1]/a[1]):.5f}")

text = (ROOT / "out/integration_audit/scomposizione_pimax_P045.txt").read_text()
say("Frequency decomposition: corrected percentages from printed bin values")
for block in text.split("\n== ")[1:]:
    qblock = block.split("  Q*:")[1].split("  Q_FF:")[0]
    total = float(re.search(r"Delta Pi = ([+\d.e-]+)", qblock)[1])
    bins = re.findall(r"\|w\| in \[([^,]+), ([^)]+)\):\s+([+\d.e-]+)", qblock)
    mid = sum(float(x) for a, b, x in bins if float(a) >= .1 and float(b) <= 10)
    low = sum(float(x) for a, b, x in bins if float(b) <= .01)
    expected = float(re.search(r"Delta d = ([+\d.e-]+)", block)[1])
    say(f"{block.splitlines()[0]}: 0.1<=|w|<10: {100*mid/total:.3f}%, |w|<.01: {100*low/total:.3f}%, discrepancy={100*(total/expected-1):.3f}%")

if (OUT / "frozen_mass_dn.npz").exists():
    say("Controlled frozen-mass probe: baseline check and comparison with relaxed states")
    critical = read_state("M0.40poliIR1em9")
    normal = read_state("M0.40poliIR1em6")
    for spin in ("up", "dn"):
        f = np.load(OUT / f"frozen_mass_{spin}.npz")
        baseD = f["base"][-1] - f["base"][0]
        saved = critical["D_" + spin][4]
        full = normal["D_" + spin][4] - saved
        fine = f["refined_deltaD100"]
        error = abs(baseD - saved) / abs(saved)
        assert error < .005, (spin, error)
        say(f"{spin}: baseline D100={baseD}, saved={saved}, rel.error={error:.6g}; relaxed deltaD100={full}, frozen deltaD100={fine.sum()}")
        say(f"{spin}: refined signed Re fractions: ring={fine.real.sum(axis=0)[2]/fine.real.sum():.6g}, |Omega|<.01={fine.real.sum(axis=1)[:3].sum()/fine.real.sum():.6g}; relaxed/frozen Re response={full.real/fine.real.sum():.6g}")

(OUT / "results.txt").write_text("\n".join(lines)+"\n")
(OUT / "fits.json").write_text(json.dumps(dict(alpha_three_decades=float(alpha), gc_three_point_interpolation=float(gc), fits=fits), indent=2)+"\n")
np.savetxt(OUT / "fixed_g.tsv", series, header="P d Z_up_w1e-6 Z_dn_w1e-6")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), layout="constrained")
ds = np.geomspace(d[0], d[2], 200)
axes[0].semilogx(d[:3], g[:3], "o", label="Stati convergenti P=0.45")
axes[0].semilogx(ds, np.polyval(coef, np.sqrt(ds)), "--", label="Fit gc - b sqrt(d)")
axes[0].semilogx(ds, gc - ((g[0]-g[1])/(d[1]**alpha-d[0]**alpha))*ds**alpha, label=f"Interpolazione alpha={alpha:.3f}")
axes[0].set(xlabel="d", ylabel="g", title="La radice non descrive questi tre punti")
pp, dd = series[series[:, 0] <= .60, :2].T
axes[1].plot(pp, np.sqrt(dd), "o", label="Famiglia G=0.0952 verificata")
for f in fits:
    if f["pmax"] == .60:
        pf = np.linspace(max(f["pc"], .35)+1e-6, .60, 200)
        axes[1].plot(pf, np.sqrt(f["A"]*(pf-f["pc"])**f["beta"]), label=f"beta={f['beta']:.2f}; P0={f['pc']:.3f}")
axes[1].set(xlabel="P", ylabel="sqrt(d*)", title="d* quadratico richiede una retta")
for s in states:
    axes[2].semilogx([.1,1,10,100,1000,2000], s["D_dn"][1:].real, "o-", label=f"d={s['d']:.0e}")
axes[2].set(xlabel="omega", ylabel="Re D_down(kF, i omega)", title="La grande frequenza contiene lo shift statico")
for ax in axes:
    ax.grid(alpha=.25); ax.legend(fontsize=8)
fig.savefig(OUT / "audit.png", dpi=150)
fig.savefig(OUT / "audit.pdf")
