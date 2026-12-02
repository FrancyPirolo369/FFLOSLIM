#!/usr/bin/env python3
"""Veste un seme per la ricetta univoca (2026-10-26), come i semi della mappa del 21 ott (out/leonardo_seeds ->
out/leonardo_seeds_dressed).  Serve per i semi nati con la finestra di Sigma a 144 e senza --high-k-dress (hp10,
d6m, ...): con la ricetta univoca la prima bolla tiene il residuo fino a soglia vestita + 80 (~150 a 0.95) e
vede righe larghe solo eta (ImSigma = 0 oltre 144, righe nude oltre k = 8) -> |ImPi| oltre 1/8 a Omega ~ 154
(P0p95_hp10it4u, 26 ott: 3723 celle, peggiore -2.94, run fermata da BUBBLE-BOUND).
  - righe k < k_update (8): ImSigma oltre l'ultimo nodo non nullo del lato w > 0 continuata col valore al bordo;
    ReSigma lasciata com'e' (la prima Sigma della run la ricalcola);
  - righe k >= k_update: lato w > 0 dalla riga di bordo traslata lungo la dispersione (density.dress_high_k_translate)
    con la sua ReSigma dalla KK, sommata alla forma chiusa (polo di buca) gia' nella riga;
  - A ricostruita con Dyson sulle stesse griglie per riga.
Uso (dalla radice di SLIM): python3 test/dress_seed.py CARTELLA_CUBE CARTELLA_USCITA
Prova (26 ott, bolla della 0.95 hp10 it4 a Q = 0 / qff / 7.2 / 15, ricetta della mappa senza sottrazione): ImPi peggiore
-0.15 / -10.3 / -18.1 / -11.8 col seme nudo, -0.30 / -0.18 / -0.19 / -0.20 col seme vestito.  Sul lato w > 0 riproduce
la sostanza dei semi della mappa (out/leonardo_seeds_dressed), non i poli di buca delle righe alte (li riscrive la
prima Sigma della run)."""
import glob
import os
import sys

sys.path.insert(0, os.getcwd())
import numpy as np

from fflo.density import dress_high_k_translate
from fflo.kramers_kronig import kk_re_pv_linear

K_UPDATE = 8.0


def dress(path, out_dir):
    z = np.load(path, allow_pickle=True)
    d = {k: np.array(z[k]) for k in z.files}
    k, w, wb = d["k"], d["w"], d["w_base"]
    re, im = np.array(d["ReS"], float), np.array(d["ImS"], float)
    s0, eta, mass = float(d["sigma0"]), float(d["eta"]), float(d["mass"])
    mu = float(d["mu_up"] if str(d["spin"]) == "up" else d["mu_dn"])
    low = k < K_UPDATE - 1e-12
    # 1. righe aggiornate: ImS oltre l'ultimo nodo non nullo del lato w > 0 = valore al bordo
    for i in np.flatnonzero(low):
        nz = np.flatnonzero((w[i] > 0) & (np.abs(im[i]) > 1e-12))
        if nz.size:
            j = nz[-1]
            im[i, j + 1:] = np.where(w[i, j + 1:] > 0, im[i, j], im[i, j + 1:])
    # 2. righe oltre k_update: lato w > 0 traslato dalla riga di bordo (su w_base), Re dalla KK del pezzo aggiunto
    full = np.array([np.interp(wb, w[i], im[i]) for i in range(k.size)])
    dressed = dress_high_k_translate(full, k, wb, K_UPDATE, mass)
    for i in np.flatnonzero(~low):
        piece = np.where(wb > 0, np.minimum(dressed[i], 0.0), 0.0)
        if np.any(piece < 0):
            re[i] += np.interp(w[i], wb, kk_re_pv_linear(wb, piece))
            im[i] += np.interp(w[i], wb, piece)
    # 3. Dyson
    g = np.abs(im) + eta
    x = w - (k[:, None] ** 2 / mass - mu) - (re - s0)
    d["A"] = g / np.pi / (x * x + g * g)
    d["ReS"], d["ImS"] = re, im
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, os.path.basename(path))
    np.savez(out, **d)
    return out


if __name__ == "__main__":
    for f in sorted(glob.glob(os.path.join(sys.argv[1], "A_komega_spin*_iter*.npz"))):
        print(dress(f, sys.argv[2]))
