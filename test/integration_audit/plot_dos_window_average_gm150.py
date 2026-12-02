#!/usr/bin/env python3
"""Positive, localized DOS averages using imaginary-frequency data only.

Let B(a)=integral N(e) L_a(e) de, L_a=a/[pi(e^2+a^2)]. Then
M(W)=2 B(W/2)-B(W)=integral N(e) K_W(e) de, with
K_W=6a^3/[pi(e^2+a^2)(e^2+4a^2)], a=W/2.
K_W is positive, normalized, and contains 90.9666% of its weight in [-W,W].
Unnormalize the cached Lorentzian averages BEFORE combining frequencies.
Spin averaging means sum of interacting means / sum of free means.
"""
from pathlib import Path
import json

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.integrate import quad
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "out/report_20261103/mini_sct"
OUT = ROOT / "out/integration_audit/audit_gm150_20261127"
states = [s for s in json.loads((OUT / "states.json").read_text()) if s["status"] == "VERIFICATO"]
cache = np.load(OUT / "dos_matsubara.npz")
wt = cache["wt"]
windows = np.array([.001, .01, .1])
W = np.geomspace(2*wt.min(), 10., 1600)


def free(w, mu):
    """Free Poisson mean divided by the constant free DOS at zero energy."""
    return .5 + np.arctan(mu/w)/np.pi


def direct_poisson(z, spin, mu, w_values):
    """Independent evaluation: interpolate Sigma in log(w), then integrate G.

    The preceding cached path interpolates the already integrated G instead.
    Both use the same piecewise linear interpolation in x=k^2-mu.
    """
    k = z["ku" if spin == "up" else "kd"]
    d = z["du" if spin == "up" else "dd"]
    dw = CubicSpline(np.log(z["wt"]), d, axis=0)(np.log(w_values))
    x = k*k-mu
    xf = np.unique(np.r_[x, 0., 1e-10*np.sinh(np.linspace(np.arcsinh(x[0]/1e-10), np.arcsinh(x[-1]/1e-10), 80001))])
    means = []
    for w, row in zip(w_values, dw):
        re = np.interp(xf, x, row.real)
        a = w-np.interp(xf, x, row.imag)
        assert np.min(a) > 0
        e = xf+re
        integral = np.trapezoid(a/(e*e+a*a), xf)
        lo = np.arctan(e[0]/a[0])-np.arctan((-mu+re[0])/a[0])
        hi = np.pi/2-np.arctan(e[-1]/a[-1])
        means.append((integral+lo+hi)/np.pi)
    return np.array(means)


kernel = lambda e: 6/(np.pi*(e*e+1)*(e*e+4))
norm = 2*quad(kernel, 0, np.inf, epsabs=1e-11)[0]
fraction = 2*quad(kernel, 0, 2, epsabs=1e-11)[0]
assert abs(norm-1) < 1e-10
assert abs(fraction-(4/np.pi*np.arctan(2)-.5)) < 1e-10

results, curves = [], {}
lines = [
    "Localized positive DOS averages from saved g=-1.5 Matsubara states.",
    "M_sigma(W)=2 B_sigma(W/2)-B_sigma(W); B is the UNNORMALIZED Poisson mean.",
    "K_W(e)=6a^3/[pi(e^2+a^2)(e^2+4a^2)], a=W/2, positive and normalized.",
    f"Kernel integral={norm:.12g}; weight within |energy|<W={fraction:.12g}.",
    "This is a smooth weighted average, NOT an exact rectangular-window average.",
    "The plotted deficit is 100*(1-(M_up+M_dn)/(M_free_up+M_free_dn)).",
    "The widths are analysis resolutions, not gap estimates or physical temperatures.",
    "Single-state results use the same T=0 state for every W.",
    "Bars use direct interpolation of the saved self-energy and integration of G.",
    "PCHIP versus cubic interpolation of integrated G and the direct route quantify",
    "interpolation sensitivity, not statistical errors or momentum-grid convergence.",
    "Reference for the underlying spectral representation: https://arxiv.org/html/2610.12339v1",
]
for s in states:
    P = s["P"]
    pieces, direct_parts, direct_frees, interp_parts = [], [], [], []
    with np.load(DATA / (s["name"] + ".npz")) as z:
        for spin, sign in (("up", 1), ("dn", -1)):
            mu = 1+sign*P
            b = cache[f"P{P:.2f}_{spin}"]*free(wt, mu)
            fp = PchipInterpolator(np.log(wt), b)
            fc = CubicSpline(np.log(wt), b)
            denom = 2*free(W/2, mu)-free(W, mu)
            numerator = 2*fp(np.log(W/2))-fp(np.log(W))
            alternate = 2*fc(np.log(W/2))-fc(np.log(W))
            ratio = numerator/denom
            assert np.min(numerator) > 0
            pieces.append((numerator, denom, alternate))
            sample_den = 2*free(windows/2, mu)-free(windows, mu)
            sample_interp = 2*fp(np.log(windows/2))-fp(np.log(windows))
            ws = np.r_[windows/2, windows]
            direct = direct_poisson(z, spin, mu, ws)
            sample_direct = 2*direct[:len(windows)]-direct[len(windows):]
            direct_parts.append(sample_direct)
            direct_frees.append(sample_den)
            interp_parts.append(sample_interp)
            entry = dict(P=P, spin=spin, W=windows.tolist(),
                         deficit_percent=(100*(1-sample_direct/sample_den)).tolist(),
                         direct_vs_interpolated_G_max_pp=float(np.max(100*abs(sample_direct-sample_interp)/sample_den)),
                         pchip_vs_cubic_max_pp=float(np.max(100*abs(numerator-alternate)/denom)))
            results.append(entry)
            lines.append(json.dumps(entry))
    numerator = pieces[0][0]+pieces[1][0]
    denom = pieces[0][1]+pieces[1][1]
    alternate = pieces[0][2]+pieces[1][2]
    ratio = numerator/denom
    ratio_alt = alternate/denom
    direct_num = sum(direct_parts)
    direct_den = sum(direct_frees)
    direct_ratio = direct_num/direct_den
    curves[f"P{P:.2f}"] = 100*(1-ratio)
    curves[f"P{P:.2f}_alt"] = 100*(1-ratio_alt)
    entry = dict(P=P, spin="total", W=windows.tolist(),
                 deficit_percent=(100*(1-direct_ratio)).tolist(),
                 direct_vs_interpolated_G_max_pp=float(np.max(100*abs(direct_num-sum(interp_parts))/direct_den)),
                 pchip_vs_cubic_max_pp=float(np.max(100*abs(ratio-ratio_alt))))
    # Optional operational recovery scale. It is NOT Delta_pg and depends on the kernel.
    deficit = 1-ratio
    maximum_index = int(np.argmax(deficit))
    target = .5*deficit[0]
    cross = np.flatnonzero((np.arange(W.size)>maximum_index) & (deficit <= target))
    entry["smallest_window_deficit_percent"] = float(100*deficit[0])
    entry["max_deficit_percent"] = float(100*deficit[maximum_index])
    entry["W_at_max_deficit"] = float(W[maximum_index])
    if cross.size:
        j = int(cross[0])
        f = PchipInterpolator(np.log(W), deficit-target)
        half = float(np.exp(brentq(f, np.log(W[j-1]), np.log(W[j]))))
        entry["W_half_recovery_operational_not_gap"] = half
        entry["W_half_over_minority_Fermi_energy"] = half/(1-P)
    results.append(entry)
    lines.append(json.dumps(entry))

(OUT / "dos_window_average_results.json").write_text(json.dumps(results, indent=2)+"\n")
(OUT / "dos_window_average_results.txt").write_text("\n".join(lines)+"\n")
np.savez(OUT / "dos_window_average.npz", W=W, **curves)
print("\n".join(lines), flush=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
fig, (bar, curve) = plt.subplots(1, 2, figsize=(12, 5.8))
fig.subplots_adjust(left=.075, right=.98, top=.79, bottom=.23, wspace=.23)
fig.suptitle(r"Quanto peso spettrale manca vicino a $E_F$? — $g=-1.5$", y=.96, fontsize=17)
fig.text(.5, .88, "Somma delle due specie, rispetto al gas libero; media con il 91% del peso entro ±W",
         ha="center", fontsize=11, color="#555555")
showP = [.20, .25, .35, .45]
total = {r["P"]: r for r in results if r["spin"] == "total"}
xp = np.arange(len(showP))
width = .24
for j, (w, color) in enumerate(zip(windows, ("#0072B2", "#009E73", "#E69F00"))):
    yy = [total[p]["deficit_percent"][j] for p in showP]
    bars = bar.bar(xp+(j-1)*width, yy, width, color=color,
                   label=rf"$W={w:g},E_F$", zorder=3)
    bar.bar_label(bars, labels=[f"{v:.0f}" for v in yy], padding=3, fontsize=10)
bar.set_xticks(xp, [f"{p:.2f}" for p in showP])
bar.set(xlabel=r"Polarizzazione $P$", ylabel="Peso mancante rispetto al gas libero (%)",
        ylim=(0, 40), title="Stima in tre finestre energetiche")
bar.legend(frameon=False, fontsize=9.5, loc="upper right")
bar.grid(axis="y", alpha=.2, zorder=0)

for P, color in zip(showP, ("#440154", "#31688e", "#35b779", "#d18b00")):
    yy = curves[f"P{P:.2f}"]
    alt = curves[f"P{P:.2f}_alt"]
    curve.semilogx(W, yy, color=color, lw=2, label=f"P = {P:.2f}")
    curve.fill_between(W, np.minimum(yy,alt), np.maximum(yy,alt), color=color, alpha=.15)
    curve.plot(windows, total[P]["deficit_percent"], "o", color=color, ms=4)
curve.set(xlim=(1e-4, 1), ylim=(0,40), xlabel=r"Semiampiezza efficace $W/E_F$",
          ylabel="Peso mancante (%)", title="Come cambia allargando la finestra")
curve.grid(alpha=.2)
curve.legend(frameon=False, loc="lower left", fontsize=10, ncol=2)
fig.text(.075, .115,
         "0% = nessuna perdita rispetto al gas libero. Le barre misurano una soppressione media, non la profondità di un minimo spettrale.",
         fontsize=10)
fig.text(.075, .055,
         "W è la finestra scelta per la misura: non è una stima automatica dell'ampiezza Δ dello pseudogap.",
         fontsize=10, color="#555555")
for extension in ("png", "pdf"):
    fig.savefig(OUT / f"dos_window_average_gm150.{extension}", dpi=180)
plt.close(fig)
