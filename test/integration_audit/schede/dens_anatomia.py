#!/usr/bin/env python3
"""Anatomia della differenza di densita' fra due stati Matsubara alla stessa P (es. M0.70w, Luttinger ok, e M0.70w3, n_dn -14%).
n_s = int k dk/2pi n(k), n(k) = 1/2 + 1/pi int Re G(k, iw) (lutt2.n_k), G^-1 = iw - (k^2 - mu) - D(k, iw), D = R - iW.
  1. n(k) dei due stati a k scelti e contributi di k < kF e kF < k < K1
  2. stati ibridi: lo stato B con un pezzo di D preso da A (R o W; fasce di w; fasce di k) -> quanta parte di n_B - n_A sposta ogni pezzo
Uso (radice di SLIM, NWT/NKT/KR come gli stati): dens_anatomia.py P A.npz B.npz [specie up|dn]"""
import sys
import numpy as np
A_ = sys.argv[:]
sys.argv = ["x"]
sys.path[:0] = ["test", "test/integration_audit", "test/integration_audit/schede"]
import lutt2

P, fa, fb = float(A_[1]), A_[2], A_[3]
sp = A_[4] if len(A_) > 4 else "dn"
mu = 1 - P if sp == "dn" else 1 + P
kf = np.sqrt(mu)
K1 = 4.0
za, zb = np.load(fa), np.load(fb)
c = "d" if sp == "dn" else "u"
kt, wt = za["k" + c], za["wt"]
assert np.allclose(kt, zb["k" + c]) and np.allclose(wt, zb["wt"]), "griglie diverse"
Da, Db = za["d" + c], zb["d" + c]
kk = lutt2.griglia(kf, K1)
n0 = mu / (4 * np.pi)


def dens(D):
    nk = lutt2.n_k(kk, kt, D, wt, mu)
    return nk, np.trapezoid(nk * kk, kk) / (2 * np.pi) / n0


na, Na = dens(Da)
nb, Nb = dens(Db)
print(f"P {P}, specie {sp}: kF {kf:.4f}.  n/n_lib (k < {K1}): A {Na:.4f}  B {Nb:.4f}  B - A {Nb - Na:+.4f}")
dentro = kk <= kf
for nome, s in (("k < kF", dentro), (f"kF < k < {K1}", ~dentro)):
    a = np.trapezoid((na * kk)[s], kk[s]) / (2 * np.pi) / n0
    b = np.trapezoid((nb * kk)[s], kk[s]) / (2 * np.pi) / n0
    print(f"  contributo {nome:12s}: A {a:.4f}  B {b:.4f}  B - A {b - a:+.4f}")
print("  n(k):   k/kF " + " ".join(f"{x:8.3g}" for x in (0.0, 0.5, 0.9, 0.99, 1.01, 1.1, 1.5, 2.0, 3.0, 4.0 / kf)))
for nome, n in (("A", na), ("B", nb)):
    print(f"          {nome}    " + " ".join(f"{np.interp(x * kf, kk, n):8.4f}" for x in (0.0, 0.5, 0.9, 0.99, 1.01, 1.1, 1.5, 2.0, 3.0, 4.0 / kf)))

print("\n  stati ibridi: B con il pezzo di A indicato; 'quota' = parte di (B - A) che sparisce mettendo il pezzo di A")
ibridi = [("R tutta", lambda w, k: np.ones((w.size, k.size), bool), "R"), ("W tutta", lambda w, k: np.ones((w.size, k.size), bool), "W")]
for lo, hi in ((0, 0.1), (0.1, 1), (1, 10), (10, 1e9)):
    ibridi.append((f"D, w in [{lo:g},{hi:g})", lambda w, k, lo=lo, hi=hi: ((w >= lo) & (w < hi))[:, None] & np.ones(k.size, bool)[None, :], "D"))
for lo, hi in ((0, 0.9), (0.9, 1.1), (1.1, 2), (2, 1e9)):
    ibridi.append((f"D, k/kF in [{lo:g},{hi:g})", lambda w, k, lo=lo, hi=hi: np.ones(w.size, bool)[:, None] & ((k / kf >= lo) & (k / kf < hi))[None, :], "D"))
for nome, maschera, cosa in ibridi:
    m = maschera(wt, kt)
    D = Db.copy()
    if cosa == "R":
        D = np.where(m, Da.real, Db.real) + 1j * Db.imag
    elif cosa == "W":
        D = Db.real + 1j * np.where(m, Da.imag, Db.imag)
    else:
        D = np.where(m, Da, Db)
    _, N = dens(D)
    print(f"    {nome:22s}: n {N:.4f}   quota {(Nb - N) / (Nb - Na):+.2f}")

print("\n  D a kF e lontano (R, W) nei due stati, w = " + " ".join(f"{x:7.3g}" for x in (1e-3, 0.03, 0.3, 1, 3, 10, 30, 100, 200)))
for kx in (0.0, 0.5, 1.0, 2.0, 4.0 / kf):
    j = int(np.argmin(np.abs(kt - kx * kf)))
    for nome, D in (("A", Da), ("B", Db)):
        sel = [int(np.argmin(np.abs(wt - x))) for x in (1e-3, 0.03, 0.3, 1, 3, 10, 30, 100, 200)]
        print(f"    k/kF {kt[j] / kf:5.2f} {nome}  R " + " ".join(f"{Da[i, j].real if nome == 'A' else Db[i, j].real:7.2f}" for i in sel)
              + "  | W " + " ".join(f"{-(Da if nome == 'A' else Db)[i, j].imag:7.2f}" for i in sel))
