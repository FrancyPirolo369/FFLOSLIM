#!/usr/bin/env python3
"""Poisson-averaged DOS of saved, verified g=-1.5 states, without continuation.

Integrates the complete saved shifted self-energy, interpolated linearly in
x=k^2-kF^2 as in dos_famiglia.dos_iw_x. No seed subtraction or solver import.
Outside the saved k range the boundary self-energy is held constant; its
contribution and the effect of replacing it by the free tail are reported.
"""
from pathlib import Path
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "out/report_20261103/mini_sct"
OUT = ROOT / "out/integration_audit/audit_gm150_20261127"
states = json.loads((OUT / "states.json").read_text())
states = [s for s in states if s["status"] == "VERIFICATO"]


def average(wt, k, d, mu, count):
    x = k*k-mu
    sx = np.arcsinh(x / 1e-10)
    # Retain all original nodes as well as resolving the narrow kF peak.
    xf = np.unique(np.r_[x, 0., 1e-10*np.sinh(np.linspace(sx[0], sx[-1], count))])
    out, tail_difference = [], []
    for j, w in enumerate(wt):
        re = np.interp(xf, x, d[j].real)
        width = w - np.interp(xf, x, d[j].imag)
        assert np.min(width) > 0, "Non-positive Matsubara width"
        energy = xf + re
        integral = np.trapezoid(width / (energy*energy + width*width), xf)
        low = np.arctan(energy[0]/width[0]) - np.arctan((-mu+re[0])/width[0])
        high = np.pi/2 - np.arctan(energy[-1]/width[-1])
        free_low = np.arctan(x[0]/w) - np.arctan(-mu/w)
        free_high = np.pi/2 - np.arctan(x[-1]/w)
        free_integral = np.pi/2 + np.arctan(mu/w)
        out.append((integral + low + high) / free_integral)
        tail_difference.append(abs(low+high-free_low-free_high) / free_integral)
    return np.array(out), np.array(tail_difference)


results = []
lines = [
    "Poisson-averaged DOS, g=-1.5, 27 Nov 2026. No analytic continuation.",
    "R(w) = [-Im int k dk G(k,iw)] / [-Im int k dk G_free(k,iw)].",
    "The denominator includes the free band edge; R=1 for the free gas at every w.",
    "In the convention N_free(0)=1/2: Ntilde(w)=(R(w)/2)*(1/2+atan(mu/w)/pi).",
    "Ntilde(w) = int dnu N(nu) w/[pi*(nu^2+w^2)].",
    "Limit N(0)/N_free(0)=1/|1+lambda_k| assumes a regular normal Fermi liquid",
    "with Im Sigma(k,0)=0 and a single simple radial Fermi-surface root.",
    "The reported lambda_k is a finite-window fit (|k-kF|<0.003), not an exact",
    "derivative. Its DOS estimate may differ from the nearest-node limit.",
    "Quadrature refinement checks integration of the saved interpolation; it",
    "does not test convergence of the original self-energy momentum grid.",
    "A reduced DOS relative to the free gas is not by itself proof of a local",
    "spectral minimum, two peaks, or a pairing pseudogap. Z alone is insufficient.",
    "Finite-w averages probe only the energy-even part of N(nu); broadening",
    "is not an energy coordinate or a direct measurement of pseudogap width.",
]
free_checked = False
cache = {}
for s in states:
    P = s["P"]
    with np.load(DATA / (s["name"] + ".npz")) as z:
        wt = z["wt"]
        for spin, kk, dd, d0key, sign in (("up", "ku", "du", "d0u", 1), ("dn", "kd", "dd", "d0d", -1)):
            mu = 1+sign*P
            k, d, d0 = z[kk], z[dd], z[d0key].real
            coarse, tails = average(wt, k, d, mu, 40001)
            fine, _ = average(wt, k, d, mu, 80001)
            error = float(np.max(abs(fine-coarse)))
            assert error < 2e-4, (P, spin, error)
            if not free_checked:
                ref, _ = average(wt, k, np.zeros_like(d), mu, 40001)
                free_error = float(np.max(abs(ref-1)))
                assert free_error < 2e-4, free_error
                lines.append(f"Free-gas normalization check: maximum |R-1|={free_error:.3g}")
                free_checked = True
            kf = np.sqrt(mu)
            ik = int(np.argmin(abs(k-kf)))
            x = k*k-mu
            sel = abs(k-kf) < .003
            lam = float(np.polyfit(x[sel], d0[sel], 1)[0])
            static_ratio = 1/abs(1+lam)
            slopes = np.diff(d0)/np.diff(x)
            side_ratio = float(.5*(1/abs(1+slopes[ik-1])+1/abs(1+slopes[ik])))
            roots = int(np.count_nonzero(np.diff(np.sign(x+d0 + 1e-14))))
            samples = {str(w): float(np.interp(np.log(w), np.log(wt), fine)) for w in (1e-7, 1e-6, 1e-3, .1, 1, 10)}
            item = dict(P=P, spin=spin, name=s["name"], lambda_k=lam,
                        static_DOS_ratio=static_ratio, adjacent_slope_ratio=side_ratio,
                        radial_roots=roots, quadrature_max_change=error,
                        tail_change_max_w_le_1=float(np.max(tails[wt<=1])), samples=samples)
            results.append(item)
            lines.append(json.dumps(item))
            cache[f"P{P:.2f}_{spin}"] = fine
        cache["wt"] = wt

(OUT / "dos_matsubara_results.txt").write_text("\n".join(lines)+"\n")
(OUT / "dos_matsubara_results.json").write_text(json.dumps(results, indent=2)+"\n")
np.savez(OUT / "dos_matsubara.npz", **cache)
print("\n".join(lines), flush=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(11, 5.3), sharey=True)
fig.subplots_adjust(left=.09, right=.98, top=.79, bottom=.25, wspace=.12)
fig.suptitle(r"Peso spettrale a bassa energia dai dati Matsubara — $g=-1.5$", fontsize=16, y=.97)
fig.text(.5, .885, "Media della densità degli stati, senza continuazione analitica", ha="center", color="#555555")
for ax, spin, title in zip(axes, ("up", "dn"), (r"Maggioritario $\uparrow$", r"Minoritario $\downarrow$")):
    for P, color in zip((.20, .25, .35, .45), ("#440154", "#31688e", "#35b779", "#d18b00")):
        ax.semilogx(cache["wt"], cache[f"P{P:.2f}_{spin}"], color=color, lw=2, label=f"P = {P:.2f}")
    ax.axhline(1, color="#777777", ls="--", lw=1, label="Gas libero")
    ax.set(xlim=(1e-7, 10), ylim=(.5, 1.06), xlabel=r"$\omega/E_F$ (larghezza della media)", title=title)
    ax.grid(alpha=.2)
axes[0].set_ylabel("Media DOS / media DOS libera")
axes[0].legend(loc="lower right", fontsize=10, ncol=2, frameon=False)
fig.text(.09, .115,
         "Verso sinistra si misura il peso sempre più vicino all'energia di Fermi; il gas libero vale 1.", fontsize=10)
fig.text(.09, .055,
         "L'asse orizzontale è una larghezza di media, non la frequenza reale: queste curve non sono lo spettro N(ν).",
         fontsize=10, color="#555555")
for extension in ("png", "pdf"):
    fig.savefig(OUT / f"dos_matsubara_gm150.{extension}", dpi=170)
plt.close(fig)
