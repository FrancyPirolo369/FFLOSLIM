#!/usr/bin/env python3
"""Read saved gm150 states and registries; no solver calls or state changes.

Run with the project Python in a memory-capped scope. Fit parameters below
describe finite intervals; they are not independent critical-point estimates.
"""
from pathlib import Path
import json
import re

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "out/report_20261103/mini_sct"
OUT = ROOT / "out/integration_audit/audit_gm150_20261127"
OUT.mkdir(parents=True, exist_ok=True)
lines = []


def say(s=""):
    lines.append(str(s))
    print(s, flush=True)


def state(name, P):
    log = (DATA / f"{name}.log").read_text()
    headers = list(re.finditer(r"^== job \d+ giro .*$", log, re.M))
    last_run = log[headers[-1].start():] if headers else log
    with np.load(DATA / f"{name}.npz") as z:
        result = dict(name=name, P=P, qstar=float(z["xtop"]),
                      h=float(z["cupola"]) * 1e-5,
                      converged="convergenza:" in last_run)
        for spin, kkey, dkey, sign in (("up", "ku", "du", 1), ("dn", "kd", "dd", -1)):
            kf = np.sqrt(1 + sign * P)
            ik = int(np.argmin(abs(z[kkey] - kf)))
            assert abs(z[kkey][ik] - kf) < 1e-10
            w = np.array([1e-7, 3e-7, 1e-6, 1e-5, 1e-4])
            assert w.min() >= z["wt"].min() and w.max() <= z["wt"].max()
            dw = CubicSpline(np.log(z["wt"]), z[dkey][:, ik])(np.log(w))
            result["Z_" + spin] = (1 / (1 - dw.imag / w)).tolist()
        result["xs"] = z["xs"].copy()
        result["p0"] = z["p0"].copy() * 1e-5
    return result


def trials(path):
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        t = line.split()
        if len(t) < 7 or not re.fullmatch(r"[-+\d.eE]+", t[1]):
            continue
        rows.append(dict(d=float(t[0]), g=float(t[1]), name=t[6]))
    return rows


say("AUDIT g=-1.5, 27 Nov 2026. Saved data only.")
say("P d g(NW4480) Q*/QFF h d/h Z_up(1e-6) Z_dn(1e-6) status")
family = []
for path in sorted(DATA.glob("radice_P*_gm150.esito")):
    text = path.read_text()
    P = float(re.fullmatch(r"radice_P([\d.]+)_gm150.esito", path.name)[1])
    candidate = re.search(r"candidato (\S+)", text)[1]
    verified = re.search(r"verifica (\S+)", text)[1]
    status = text.strip().splitlines()[-1].split()[0]
    trial = next(t for t in trials(path.with_suffix(".txt")) if t["name"] == candidate)
    s = state(verified, P)
    s.update(d=trial["d"], g=float(re.search(r"a NW 4480: stato ([-\d.]+)", text)[1]),
             status=status, candidate=candidate)
    family.append(s)
    ratio = s["d"] / s["h"] if s["h"] > 0 else np.inf
    say(f"{P:.2f} {s['d']:.9g} {s['g']:+.6f} {s['qstar']:.9g} {s['h']:.6g} {ratio:.6g} "
        f"{s['Z_up'][2]:.7g} {s['Z_dn'][2]:.7g} {status}")

say("\nFirst four states: Z at w=1e-7,3e-7,1e-6,1e-5,1e-4")
for s in family[:4]:
    say(f"P={s['P']}: up={s['Z_up']}, dn={s['Z_dn']}")

say("\nAdjacent slopes, no Pc assumption (first five states)")
for a, b in zip(family[:4], family[1:5]):
    dp = b["P"] - a["P"]
    sd = (b["d"] - a["d"]) / dp
    sx = (np.sqrt(b["d"]) - np.sqrt(a["d"])) / dp
    sz = (b["Z_up"][2] - a["Z_up"][2]) / dp
    betaZ = np.log(b["Z_up"][2] / a["Z_up"][2]) / np.log(b["d"] / a["d"])
    pc = a["P"] - np.sqrt(a["d"]) / sx
    sz2 = (b["Z_up"][2] ** 2 - a["Z_up"][2] ** 2) / dp
    pz2 = a["P"] - a["Z_up"][2] ** 2 / sz2
    say(f"P {a['P']:.2f}..{b['P']:.2f}: slope d={sd:.7g}, sqrt(d)={sx:.7g}, "
        f"Z_up={sz:.7g}, alpha_Z(d)={betaZ:.6g}; zero of sqrt(d) secant={pc:.7g}")
    say(f"  slope Z_up^2={sz2:.7g}; zero of Z_up^2 secant={pz2:.7g} "
        "(a square-root fit to Z would infer a DIFFERENT zero)")

say("\nNear-critical descriptive fits, log(d) weights, no error bars, no independent Pc")
fits = []
for count in (3, 4, 5):
    pp = np.array([s["P"] for s in family[:count]])
    dd = np.array([s["d"] for s in family[:count]])
    for beta in (1., 2., None):
        def residual(v):
            power = beta if beta is not None else v[2]
            return v[0] + power * np.log(pp - v[1]) - np.log(dd)
        initial, lower, upper = [0., .185], [-30., -.5], [30., pp.min() - 1e-8]
        if beta is None:
            initial += [2.]; lower += [.05]; upper += [8.]
        fit = least_squares(residual, initial, bounds=(lower, upper),
                            xtol=1e-13, ftol=1e-13, gtol=1e-13)
        result = dict(n=count, beta=float(beta if beta is not None else fit.x[2]),
                      P0=float(fit.x[1]), A=float(np.exp(fit.x[0])),
                      rms_log=float(np.sqrt(np.mean(fit.fun**2))), fixed_beta=beta is not None)
        fits.append(result)
        say(json.dumps(result))

say("\nSame-P histories: B_secant = -Delta g / Delta sqrt(d).")
say("Constant B is required by g=gc-B sqrt(d); no estimate of gc is used.")
history = {}
for P in (.20, .22, .25, .30):
    rows = trials(DATA / f"radice_P{P:.2f}_gm150.txt")
    for row in rows:
        row.update(state(row["name"], P))
        say(f"P={P:.2f} d={row['d']:.9g} g={row['g']:+.6f} "
            f"Q={row['qstar']:.7g} h={row['h']:.6g} converged={row['converged']}")
    rows = sorted([s for s in rows if s["converged"]], key=lambda s: s["d"])
    history[P] = rows
    for a, b in zip(rows[:-1], rows[1:]):
        slope = -(b["g"] - a["g"]) / (np.sqrt(b["d"]) - np.sqrt(a["d"]))
        say(f"  d={a['d']:.4g}..{b['d']:.4g}: B_secant={slope:.7g}")
    if P == .20:
        xd = np.sqrt([s["d"] for s in rows])
        gg = np.array([s["g"] for s in rows])
        slope, intercept = np.polyfit(xd, gg, 1)
        say(f"  Fit g=gc-B sqrt(d): gc={intercept:.9g}, B={-slope:.9g}, "
            f"rms_g={np.sqrt(np.mean((gg-intercept-slope*xd)**2)):.9g}; finite-interval description only")

say("\nCritical-state logs at P=.20 (not used as gc)")
for name in ("M0.20poliKL", "M0.20poliIR1em6", "M0.20poliIR1em9"):
    text = (DATA / f"{name}.log").read_text()
    summary = [s for s in text.splitlines() if "g ciclo " in s][-1]
    say(name + ": formal convergence=" + str(text.rstrip().endswith(": convergenza")))
    say(summary)

(OUT / "results.txt").write_text("\n".join(lines) + "\n")
(OUT / "fits.json").write_text(json.dumps(fits, indent=2) + "\n")
serial = [{k: v for k, v in s.items() if k not in ("xs", "p0")} for s in family]
(OUT / "states.json").write_text(json.dumps(serial, indent=2) + "\n")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), layout="constrained")
pp = np.array([s["P"] for s in family[:5]])
dd = np.array([s["d"] for s in family[:5]])
ax = axes[0, 0]
ax.plot(pp, np.sqrt(dd), "o-", label="Serie g = -1.5, verificata")
coef = np.polyfit(pp[:2], np.sqrt(dd[:2]), 1)
xp = np.linspace(-coef[1]/coef[0], .35, 100)
ax.plot(xp, np.polyval(coef, xp), "--", label="Retta dai primi due punti")
ax.set(xlabel="P", ylabel="sqrt(d*)", title="Test senza fissare Pc")
ax.legend(fontsize=8)
ax = axes[0, 1]
for s in family[:3]:
    ax.plot(s["xs"], (s["h"] - s["p0"]) / s["d"], label=f"P={s['P']:.2f}, d/h={s['d']/s['h']:.2g}" if s["h"] > 0 else f"P={s['P']:.2f}, h=0")
ax.axhline(1, color="k", ls=":", lw=1)
ax.axvline(1, color="gray", ls="--", lw=1)
ax.set(xlim=(.97, 1.09), ylim=(-.03, 2), xlabel="Q/Q_FF", ylabel="[Pi_max - Pi(Q,0)] / d*",
       title="Il picco risolto vede anche Q_FF")
ax.legend(fontsize=8)
ax = axes[1, 0]
rows = history[.20]
xd = np.sqrt([s["d"] for s in rows])
gg = np.array([s["g"] for s in rows])
fitg = np.polyfit(xd, gg, 1)
ax.plot(xd, gg, "o", label="Stati convergenti, P=0.20")
ax.plot(xd, np.polyval(fitg, xd), "--", label="Fit gc - B sqrt(d)")
ax.set(xlabel="sqrt(d)", ylabel="g(P=0.20,d)", title="Controllo a P fisso")
ax.legend(fontsize=8)
ax = axes[1, 1]
ax.plot(pp, [s["Z_up"][2] for s in family[:5]], "o-", label="Z up")
ax.plot(pp, [s["Z_dn"][2] for s in family[:5]], "s-", label="Z down")
ax.set(xlabel="P", ylabel="Z a omega=1e-6", title="Z cresce e gia' cambia pendenza")
ax.legend(fontsize=8)
for ax in axes.flat:
    ax.grid(alpha=.25)
fig.savefig(OUT / "audit.png", dpi=160)
fig.savefig(OUT / "audit.pdf")
