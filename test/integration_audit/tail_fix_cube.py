#!/usr/bin/env python3
"""Coda di ImSigma oltre la finestra ricalcolata con la forma 2D del continuo vestito, e KK della coda fino a infinito
(28 ott, prova offline: la produzione non e' toccata).

Oltre w_update_max (396) le cube hanno ImSigma COPIATA dalla cuba precedente (in pratica dal seme: piatta) fino a 630 e
zero oltre: la KK perde la coda, che a 396 vale ancora ~-1.1 (0.98) e non e' asintotica (ln^2 << pi^2: plateau di
unitarieta' del continuo 2D).  Qui, riga per riga e per i due spin:
  1. fit di  ImSigma_M(w) = -C pi^2 / (ln^2((w - T)/E) + pi^2)  sulla parte fresca [T + 50, 396], T = minimo di |ImSigma|
     sul lato w > 0 (la buca alla soglia del continuo);
  2. ImSigma oltre 396 = ImSigma_M (al posto del pezzo copiato);
  3. ReSigma += KK[ImSigma_M su (396, inf)] - KK[ImSigma vecchia su (396, 630)]  (la KK e' lineare: equivale a togliere
     il termine noto da ImSigma, fare la KK della differenza e riaggiungere la KK esatta del termine noto);
  4. sigma0 nuovo = sigma0 + Delta ReSigma(kF, 0);  A rifatta con Dyson (come test/dress_seed.py).
Righe senza coda (|ImSigma(396)| < 1e-3) o fit cattivo (scarto rms > 5%): coda continuata con la stessa forma attaccata
al bordo (T = 0.25 * bordo, E = 0.2 * bordo).
Uso (radice di SLIM): python3 test/integration_audit/tail_fix_cube.py CARTELLA_CUBE CARTELLA_USCITA [W_EDGE]"""
import glob
import os
import sys

sys.path.insert(0, os.getcwd())
import numpy as np
from scipy.optimize import curve_fit

from fflo.pair_gamma import kk_pv_linear_at

W_EDGE = float(sys.argv[3]) if len(sys.argv) > 3 else 396.029
K_FIT_MAX = 15.0   # oltre, la soglia della riga (~k^2/2 + |sigma0|) e la sua gobba stanno a 300-600: a W_EDGE niente coda
W_INF = 1.0e12


def model(w, C, T, E):
    x = np.maximum(np.asarray(w, float) - T, 1e-12)
    return -C * np.pi ** 2 / (np.log(x / E) ** 2 + np.pi ** 2)


def fix(path, out_dir):
    z = np.load(path, allow_pickle=True)
    d = {k: np.array(z[k]) for k in z.files}
    k, w = d["k"], d["w"]
    re, im = np.array(d["ReS"], float), np.array(d["ImS"], float)
    s0, eta, mass = float(d["sigma0"]), float(d["eta"]), float(d["mass"])
    spin = str(d["spin"])
    mu = float(d["mu_up"] if spin == "up" else d["mu_dn"])
    fine = np.geomspace(W_EDGE, W_INF, 6000)
    dre0, nfit, nfall = np.zeros(k.size), 0, 0
    worst = 0.0
    iref, dre_ref = None, None
    for i in range(k.size):
        wi, ii = w[i], im[i]
        if k[i] > K_FIT_MAX:
            # coda lontana ~indipendente da k (righe <= 15: -1.1..-1.3 a w = 0): stessa Delta ReSigma dell'ultima riga
            if dre_ref is not None:
                dre = np.interp(wi, w[iref], dre_ref)
                re[i] += dre
                dre0[i] = float(np.interp(0.0, wi, dre))
            continue
        edge = float(np.interp(W_EDGE, wi, ii))
        if abs(edge) < 1e-3:
            continue
        pos = (wi > 30) & (wi < W_EDGE - 60)
        T = float(wi[pos][np.argmin(np.abs(ii[pos]))]) if pos.any() else 0.25 * W_EDGE
        m = (wi >= T + 50) & (wi <= W_EDGE)
        ok = False
        if m.sum() >= 6:
            try:
                (C, E), _ = curve_fit(lambda x, C, E: model(x, C, T, E), wi[m], ii[m], p0=(abs(edge) * 1.2, 80.0),
                                      bounds=([0.0, 1.0], [1e3, 1e4]), maxfev=20000)
                rms = np.sqrt(np.mean((model(wi[m], C, T, E) - ii[m]) ** 2)) / max(np.abs(ii[m]).max(), 1e-12)
                ok = rms < 0.05
            except RuntimeError:
                ok = False
        if not ok:
            T, E = 0.25 * W_EDGE, 0.2 * W_EDGE
            C = -edge / (np.pi ** 2 / (np.log((W_EDGE - T) / E) ** 2 + np.pi ** 2))
            nfall += 1
        else:
            nfit += 1
            worst = max(worst, rms)
        beyond = wi > W_EDGE
        # kk_pv_linear_at vale solo per punti dentro l'intervallo dei nodi: nodi a zero sotto il bordo (gradino in W_EDGE)
        below = np.concatenate([wi[wi < W_EDGE - 1e-6], [W_EDGE - 1e-6]])
        nodes = np.concatenate([below, np.unique(np.concatenate([fine, wi[beyond]]))])
        vals = np.concatenate([np.zeros(below.size), model(nodes[below.size:], C, T, E)])
        new_tail = kk_pv_linear_at(nodes, vals, wi)
        old_tail = kk_pv_linear_at(wi, np.where(beyond, ii, 0.0), wi)
        dre = np.asarray(new_tail).ravel() - np.asarray(old_tail).ravel()
        re[i] += dre
        im[i] = np.where(beyond, model(wi, C, T, E), ii)
        dre0[i] = float(np.interp(0.0, wi, dre))
        iref, dre_ref = i, dre
    kf = np.sqrt(mu * mass) if mass != 1.0 else np.sqrt(mu)
    ds0 = float(np.interp(kf, k, dre0))
    s0n = s0 + ds0
    g = np.abs(im) + eta
    x = w - (k[:, None] ** 2 / mass - mu) - (re - s0n)
    d["A"] = g / np.pi / (x * x + g * g)
    d["ReS"], d["ImS"], d["sigma0"] = re, im, np.array(s0n)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, os.path.basename(path))
    np.savez(out, **d)
    print(f"{os.path.basename(path)}: righe con fit {nfit} (rms peggiore {worst:.3f}), di ripiego {nfall}; "
          f"sigma0 {s0:+.4f} -> {s0n:+.4f} (Delta {ds0:+.4f}); Delta ReSigma(k, 0) da {dre0.min():+.3f} a {dre0.max():+.3f}")
    return out


if __name__ == "__main__":
    for f in sorted(glob.glob(os.path.join(sys.argv[1], "A_komega_spin*_iter*.npz"))):
        fix(f, sys.argv[2])
