#!/usr/bin/env python3
"""Lo sketch: attorno a x = Q/Q_FF = 1, Gamma^-1 con il segno di Pini ~ c0 + c1 (x - 1) + B * [-(1 - x) ln|1 - x|] (eq. 39 di Sykora, Holder, Metzner 2018).
Controlli: 1) bolla libera 2D in forma chiusa; 2) adattamento a ReGamma^-1 degli stati SCT 2D e alle curve di Pini, Fig. 3 (lette dal PDF).
Uso (radice di SLIM): python3 test/integration_audit/schede/sketch_prof.py [fig3.npz]"""
import os
import sys
import numpy as np

R = "out/report_20261103/mini_sct/"


def libera(Q, ku, kd):
    b = Q * Q / 2 - (ku * ku + kd * kd)
    th = [np.geomspace(1e-11, np.pi, 40000), np.linspace(0, np.pi, 4001)]
    if Q > ku - kd:
        x0 = (ku * ku - kd * kd) / (2 * Q)
        r2 = ku * ku - Q * x0 - Q * Q / 4
        if r2 > 0:
            t = np.arccos(np.clip(x0 / np.sqrt(r2), -1, 1))
            th += [t + np.geomspace(1e-12, np.pi - t, 12000), t - np.geomspace(1e-12, t, 12000)]
    th = np.unique(np.concatenate(th))
    th = th[(th >= 0) & (th <= np.pi)]
    c, s = np.cos(th), np.sin(th)
    ru = -Q / 2 * c + np.sqrt(np.maximum(ku * ku - (Q / 2 * s) ** 2, 0))
    rd = Q / 2 * c + np.sqrt(np.maximum(kd * kd - (Q / 2 * s) ** 2, 0))
    L = lambda r: np.log(np.maximum(np.abs(2 * r * r + b), 1e-300))
    return np.trapezoid(np.log(abs(b)) - L(ru) - L(rd), th) / np.pi / (8 * np.pi)


print("1) bolla libera 2D, y = 8 pi [Pi(Q,0) - Pi(Q_FF,0)]; formula: x > 1: -2 ln x;  x < 1: -2 ln(2P + s) + ln(4 - Q^2) + 2 ln Q_FF, s = sqrt((Q_FF^2-Q^2)((ku+kd)^2-Q^2))")
for P in (0.2, 0.5, 0.75, 0.9):
    ku, kd = np.sqrt(1 + P), np.sqrt(1 - P)
    qf = ku - kd
    y0 = libera(qf, ku, kd)
    t = f"  P {P}: "
    for x in (0.2, 0.5, 0.9, 0.99, 1.01, 1.1, 1.3):
        Q = x * qf
        y = 8 * np.pi * (libera(Q, ku, kd) - y0)
        if x > 1:
            f = -2 * np.log(x)
        else:
            s_ = np.sqrt((qf * qf - Q * Q) * ((ku + kd) ** 2 - Q * Q))
            f = -2 * np.log(2 * P + s_) + np.log(4 - Q * Q) + 2 * np.log(qf)
        t += f"x {x}: {y:+.4f}/{f:+.4f}  "
    print(t)


def fit(x, y, w=0.12):
    """y con il segno di Pini; finestra |x-1| < w; confronto con e senza il termine dello sketch"""
    k = (np.abs(x - 1) < w) & (np.abs(x - 1) > 1e-6)
    u = 1 - x[k]
    A = np.column_stack((np.ones(u.size), u, u * u, -u * np.log(np.abs(u))))
    c, *_ = np.linalg.lstsq(A, y[k], rcond=None)
    r = y[k] - A @ c
    c0, *_ = np.linalg.lstsq(A[:, :3], y[k], rcond=None)
    r0 = y[k] - A[:, :3] @ c0
    return c, np.sqrt(np.mean(r ** 2)), np.sqrt(np.mean(r0 ** 2)), int(k.sum())


print("2) adattamento per |x-1| < .12: y = c0 + c1 u + c2 u^2 + B (-u ln|u|), u = 1 - x;  rms con e senza il termine, stesse unita'")
for t, P in (("M0.10", .1), ("M0.20w", .2), ("M0.30", .3), ("M0.40", .4), ("M0.65w", .65), ("M0.75w", .75), ("M0.80w", .8)):
    f = R + t + ".npz"
    if not os.path.exists(f):
        continue
    z = np.load(f)
    x, p = np.asarray(z["xs"]), np.asarray(z["p0"])
    o = np.argsort(x)
    u, i = np.unique(x[o], return_index=True)
    y = -p[o][i]         # segno di Pini, in 1e-5
    c, rm, r0, n = fit(u, y)
    print(f"  2D {t:7s} B {c[3]:9.2f}e-5   rms con {rm:7.3f}  senza {r0:7.3f}   punti {n}")
if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
    z = np.load(sys.argv[1])
    for p in ("0_434", "0_640", "0_700", "0_800"):
        Q, G = z[p + "_Q"], z[p + "_Y"]
        pp = float(p.replace("_", "."))
        qf = (1 + pp) ** (1 / 3) - (1 - pp) ** (1 / 3)
        o = np.argsort(Q)
        c, rm, r0, n = fit(Q[o] / qf, 1e3 * G[o], 0.2)
        print(f"  3D Pini p {pp:.3f} B {c[3]:8.3f}e-3   rms con {rm:7.4f}  senza {r0:7.4f}   punti {n} (|x-1| < .2)")
