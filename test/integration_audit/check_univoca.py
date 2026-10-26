#!/usr/bin/env python3
"""Controllo di un'iterazione con la ricetta univoca (26 ott): seme contro uscita, per ogni run passata come argomento.
  - loop.log: tempo, BUBBLE-BOUND, contact, shift -> g = -4 pi shift - ln2/2
  - coppia (iterNNN/pairbuild/pair/pair_gamma_table.npz + density/proxy_pair_pinned.npz): forma del disco ReG^-1(Q,0)
    a Q = 0 / 0.25 / 0.5 / 0.75 / 1 qff rispetto al massimo, pin, contact per fasce di Q
  - minoritario (cube in uscita iterNNN/next_cubes contro il seme seeds_warm o la cartella data): sigma0_dn, banda della
    quasiparticella E_qp(k) per k in [0, 1.5 kF_up] (quante k sotto zero oltre kF_dn: la firma della m93z), n_dn(k)
    integrata bene (attorno ai picchi) e regola di somma
Uso (dalla radice di SLIM): python3 test/integration_audit/check_univoca.py RUN[:IT[:SEMEDIR]] ...
  es. python3 test/integration_audit/check_univoca.py P0p97_m67yu:1:out/cluster/P0p97_m67y/iter002/next_cubes"""
import glob
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.getcwd())


def qp_band(c, kmax):
    k, s0, mu = np.asarray(c["k"]), float(c["sigma0"]), float(c["mu_dn"])
    ks, es = [], []
    for i in np.flatnonzero(k <= kmax):
        w, re_ = c["w"][i], c["ReS"][i] - s0
        f = w - (k[i] ** 2 - mu) - re_
        m = np.abs(w) < 0.5
        idx = np.flatnonzero(m[:-1] & m[1:] & (np.sign(f[:-1]) * np.sign(f[1:]) < 0))
        if idx.size:
            j = idx[np.argmin(np.abs(w[idx]))]
            ks.append(k[i])
            es.append(w[j] - f[j] * (w[j + 1] - w[j]) / (f[j + 1] - f[j]))
    return np.array(ks), np.array(es)


def nk_good(c):
    k, s0, eta, mu = np.asarray(c["k"]), float(c["sigma0"]), float(c["eta"]), float(c["mu_dn"])
    out = []
    for w, re_, im, kk in zip(c["w"], c["ReS"], c["ImS"], k):
        f = w - (kk ** 2 - mu) - (re_ - s0)
        g = np.abs(im) + eta
        extra = [-np.geomspace(1e-9, 1e-2, 150), np.geomspace(1e-9, 1e-2, 150)]
        for i in np.flatnonzero(np.sign(f[:-1]) * np.sign(f[1:]) < 0):
            wc = w[i] - f[i] * (w[i + 1] - w[i]) / (f[i + 1] - f[i])
            gc = max(np.interp(wc, w, g) / max(abs((f[i + 1] - f[i]) / (w[i + 1] - w[i])), 1e-12), 1e-14)
            span = max(200 * gc, 2 * (w[i + 1] - w[i]))
            u = np.linspace(-np.arctan(span / gc), np.arctan(span / gc), 1001)
            extra.append(wc + gc * np.tan(u))
        x = np.unique(np.clip(np.concatenate([w] + extra), w[0], w[-1]))
        fx = x - (kk ** 2 - mu) - (np.interp(x, w, re_) - s0)
        gx = np.abs(np.interp(x, w, im)) + eta
        a = gx / np.pi / (fx * fx + gx * gx)
        out.append((np.trapezoid(a[x <= 0], x[x <= 0]), np.trapezoid(a, x)))
    return k, np.array(out)


for arg in sys.argv[1:]:
    parts = arg.split(":")
    run, it = parts[0], int(parts[1]) if len(parts) > 1 else 1
    d = os.path.join("out/cluster", run)
    seed_dir = parts[2] if len(parts) > 2 else None
    print(f"\n==================== {run} it{it} ====================")
    log = open(os.path.join(d, "loop.log")).read()
    for pat in (rf"iter {it} TIME: [0-9.]+ min", rf"iter {it} BUBBLE-BOUND: .*?(?= ===)", rf"iter {it} PAIR: .*?(?= ===)",
                rf"iter {it} GAP: .*?(?= ===)"):
        m = re.search(pat, log)
        print("   " + (m.group(0).strip() if m else f"(manca {pat})"))
    m = re.search(rf"iter {it} PAIR: .*shift=([-0-9.]+)", log)
    if m:
        print(f"   g = -4 pi shift - ln2/2 = {-4 * np.pi * float(m.group(1)) - np.log(2) / 2:.4f}")
    itd = os.path.join(d, f"iter{it:03d}")
    tp = os.path.join(itd, "pairbuild/pair/pair_gamma_table.npz")
    pp = os.path.join(itd, "density/proxy_pair_pinned.npz")
    if os.path.exists(tp) and os.path.exists(pp):
        t, p = np.load(tp, allow_pickle=True), np.load(pp)
        q, w = np.asarray(t["q"]).ravel(), np.asarray(t["omega"]).ravel()
        i0 = int(np.argmin(np.abs(w)))
        qff = np.sqrt(float(t["mu_up"])) - np.sqrt(float(t["mu_dn"]))
        re0 = np.asarray(t["ReInvGamma"])[:, i0]
        disk = q <= qff * (1 + 1e-9)
        top = re0[disk].max()
        print(f"   pin Q* = {float(p['pair_q_selected']) / qff:.3f} qff; forma del disco [1e-5] a Q = 0/0.25/0.5/0.75/1 qff: "
              + " ".join(f"{1e5 * (re0[np.argmin(np.abs(q - f * qff))] - top):+.1f}" for f in (0, 0.25, 0.5, 0.75, 1.0)))
        qa, wa, A = np.asarray(p["q"]), np.asarray(p["omega"]), np.asarray(p["A_pair"])
        occ = np.array([np.trapezoid(a[wa <= 0], wa[wa <= 0]) for a in A])
        tot = -np.trapezoid(qa * occ, qa) / (2 * np.pi)
        bands = []
        for lo, hi in ((0, 0.3), (0.3, 0.6), (0.6, 1.0), (1.0, 2.0), (2.0, 1e9)):
            mq = (qa >= lo * qff) & (qa < hi * qff)
            bands.append(-np.trapezoid(qa[mq] * occ[mq], qa[mq]) / (2 * np.pi) if mq.sum() > 1 else 0.0)
        print(f"   Delta^2 {tot:.3f} (contact {tot / 4:.3f}); per fasce Q/qff [0,.3,.6,1,2,inf]: " + " ".join(f"{b:.3f}" for b in bands))
    out_c = glob.glob(os.path.join(itd, "next_cubes/A_komega_spindown_iter*.npz"))
    for lab, cdir in (("seme", seed_dir), ("uscita", os.path.join(itd, "next_cubes") if out_c else None)):
        if not cdir:
            continue
        f = glob.glob(os.path.join(cdir, "A_komega_spindown_iter*.npz"))
        if not f:
            print(f"   {lab}: manca la cuba in {cdir}")
            continue
        c = np.load(f[0])
        kfu, kfd = np.sqrt(float(c["mu_up"])), np.sqrt(float(c["mu_dn"]))
        ks, es = qp_band(c, 1.5 * kfu)
        below = ks[(es < 0) & (ks > kfd * 1.02)]
        k, nk = nk_good(c)
        mk = k <= 8
        n_dn = np.trapezoid(k[mk] * nk[mk, 0], k[mk])
        sel = [0.0, 0.5 * kfd, kfd, 2 * kfd, 0.5 * kfu, kfu - 0.1, kfu]
        band = " ".join((f"{np.interp(x, ks, es):+.4f}" if x <= ks.max() else "  >0.5 ") for x in sel) if ks.size > 1 else "-"
        print(f"   {lab:6s}: sigma0_dn {float(c['sigma0']):+8.2f}; E_qp a k = 0, kFd/2, kFd, 2kFd, kFu/2, kFu-0.1, kFu: {band}")
        print(f"           righe con E_qp < 0 oltre kF_dn: {below.size}" + (f" (k {below.min():.2f}-{below.max():.2f})" if below.size else "")
              + f"; n_dn (int k n dk, integrata bene, k<=8) {n_dn:.5f}; regola di somma {nk[mk, 1].min():.4f}-{nk[mk, 1].max():.4f}")
