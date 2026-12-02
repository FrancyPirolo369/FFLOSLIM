#!/usr/bin/env python3
"""La cupola oltre Q_FF viene dal solo smorzamento? Modello senza pipeline (4 nov 2026).
Fermioni liberi (xi = k^2 - mu_s) piu' uno smorzamento locale misurato a kF, Pi(Q, 0) in Matsubara:
  G_s(k, iw)^-1 = i sgn(w) (|w| + s * Gamma_s(|w|)) - xi_s(k),
  Gamma_s(w) = (w / pi) int dx |ImSigma_s(kF, x)| / (x^2 + w^2)     (dalla riga kF della cuba, parte simmetrica)
  Pi(Q) = int dw/(2 pi) int d^2k/(2 pi)^2 G_up(k, iw) G_dn(Q - k, -iw)
L'integrale radiale e' analitico (fratti semplici sulle 4 radici), restano w e theta con nodi graduati.
s scala lo smorzamento: s = 0 fermioni liberi (cuspide a Q_FF), s = 1 smorzamento misurato.
Stampa Pi(Q) - Pi(Q_FF) in unita' 1e-5, stessa normalizzazione di ReGamma^-1 nella tabella.
Uso (radice di SLIM): python3 test/integration_audit/modello_cupola.py RUN IT [s1:s2:...]"""
import glob
import sys

import numpy as np

NTH = int(__import__("os").environ.get("NTH", "1200"))
NOM = int(__import__("os").environ.get("NOM", "900"))


def radiale(a, b, Q, c, mu, md):
    """int_0^inf k dk / [(k^2 - mu - i a)(k^2 - 2 k Q c + Q^2 - md + i b)] sulle 4 radici."""
    z1 = np.sqrt(mu + 1j * a)
    d = np.sqrt(Q * Q * c * c - Q * Q + md - 1j * b + 0j)
    z1, d = np.broadcast_arrays(z1, d)
    r = np.stack((z1, -z1, Q * c + d, Q * c - d))
    tot = 0j
    for j in range(4):
        den = 1.0 + 0j
        for i in range(4):
            if i != j:
                den = den * (r[j] - r[i])
        tot = tot - r[j] / den * np.log(-r[j])
    return tot


def pi_q(Q, om, ga, gb, mu, md, qff):
    x = Q / qff
    th = np.concatenate((np.geomspace(1e-6, np.pi, NTH), np.linspace(0, np.pi, NTH)))
    if abs(Q - qff) > 1e-12:  # angolo dove le due circonferenze si tagliano (Q > Q_FF) o si sfiorano: nodi fitti attorno
        cth = np.clip((mu + Q * Q - md) / (2 * np.sqrt(mu) * Q), -1, 1)
        h = np.arccos(cth)
        g = np.geomspace(1e-7, 0.5, NTH // 3)
        th = np.concatenate((th, np.abs(h - g), h + g, [h]))
    th = np.unique(th[(th >= 0) & (th <= np.pi)])
    a, b = om + ga, om + gb
    out = np.empty((om.size, th.size), dtype=float)
    for i in range(0, th.size, 200):
        t = th[i:i + 200]
        out[:, i:i + 200] = radiale(a[:, None], b[:, None], Q, np.cos(t)[None, :], mu, md).real
    per_w = np.trapezoid(out, th, axis=1)
    return float(np.trapezoid(per_w, om)) / (2 * np.pi ** 3)


def main():
    run, it = sys.argv[1], int(sys.argv[2])
    scale = [float(v) for v in sys.argv[3].split(":")] if len(sys.argv) > 3 else [0, 0.03, 0.1, 0.3, 1.0]
    up = np.load(glob.glob(f"{run}/iter{it:03d}/next_cubes/A_komega_spinup_*.npz")[0], allow_pickle=True)
    dn = np.load(glob.glob(f"{run}/iter{it:03d}/next_cubes/A_komega_spindown_*.npz")[0], allow_pickle=True)
    mu, md = float(up["mu_up"]), float(up["mu_dn"])
    qff = np.sqrt(mu) - np.sqrt(md)
    om = np.geomspace(1e-7, 2000.0, NOM)

    def gamma(c, kf):
        i = int(np.argmin(np.abs(np.asarray(c["k"]) - kf)))
        wr, im = np.asarray(c["w"][i]), np.abs(np.asarray(c["ImS"][i]))
        k = np.isfinite(wr) & np.isfinite(im)
        wr, im = wr[k], im[k]
        o, idx = np.unique(wr, return_index=True)
        im = im[idx]
        g = np.array([(w / np.pi) * np.trapezoid(im / (o * o + w * w), o) for w in om])
        print(f"   riga k = {float(np.asarray(c['k'])[i]):.4f}  |ImS| w=1e-3,1e-2,3e-2: " + " ".join(f"{np.interp(w, o, im):.4f}" for w in (1e-3, 1e-2, 3e-2))
              + f"  Gamma(iw) w=1e-3,1e-2,3e-2: " + " ".join(f"{np.interp(w, om, g):.4f}" for w in (1e-3, 1e-2, 3e-2)))
        return g

    print(f"{run} it{it}: mu {mu} {md}  Q_FF {qff:.5f}")
    gu, gd = gamma(up, np.sqrt(mu)), gamma(dn, np.sqrt(md))
    xs = np.array([0.90, 0.95, 0.98, 0.99, 1.0, 1.005, 1.01, 1.02, 1.03, 1.04, 1.05, 1.07, 1.10, 1.15, 1.2])
    print("s      " + " ".join(f"{x:7.3f}" for x in xs) + "   max a Q/QFF, altezza")
    for s in scale:
        p = np.array([pi_q(x * qff, om, s * gu, s * gd, mu, md, qff) for x in xs])
        r = 1e5 * (p - p[4])
        im = int(np.argmax(r))
        print(f"{s:6g} " + " ".join(f"{v:7.1f}" for v in r) + f"   {xs[im]:.3f} {r[im]:.1f}", flush=True)


if __name__ == "__main__":
    main()
