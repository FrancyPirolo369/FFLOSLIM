"""Cube di partenza per subcritical delta piccolo (2026-10-19): eta della cuba e nodi geometrici vicino a omega = 0.

Ogni anello della catena (Sigma -> cuba -> bolla -> Gamma -> Sigma) interpola sopra la propria griglia; con delta
1e-6 la scala infrarossa delta / s del modo critico scende a 1e-6..1e-5, sotto il passo di w_base (1e-3), e
l'allargamento eta = 1e-3 delle G taglia la dinamica di coppia prima di delta.  Qui, una volta all'inizio della run:
  - eta della cuba sostituito (lo step densita' lo ricopia nelle cube successive);
  - nodi +-[w_ir, w_top) a ppd per decade inseriti in w_base e in ogni riga (Sigma interpolata PCHIP sui nodi
    nuovi, A ricostruita con Dyson); _build_w_row li conserva (finestra protetta attorno a 0).
Idempotente: se eta e nodi ci sono gia' restituisce il percorso originale.
"""
import os

import numpy as np
from scipy.interpolate import PchipInterpolator


def ir_nodes(w_ir, w_top, ppd):
    if not (w_ir > 0.0 and w_top > w_ir):
        return np.empty(0)
    n = max(1, int(np.ceil(np.log10(w_top / w_ir) * ppd)))
    x = np.geomspace(w_ir, w_top, n + 1)[:-1]
    return np.concatenate([-x[::-1], x])


def ensure(path, out_dir, eta=0.0, w_ir=0.0, w_top=1.0e-3, ppd=6.0):
    """Restituisce il percorso di una cuba con eta (se > 0) e nodi IR (se w_ir > 0); scrive in out_dir se serve."""
    z = np.load(path, allow_pickle=True)
    c = {k: z[k] for k in z.files}
    x = ir_nodes(float(w_ir), float(w_top), float(ppd))
    wb = np.asarray(c["w_base"], float)
    missing = x[[np.min(np.abs(wb - v)) > 1e-15 * max(1.0, abs(v)) for v in x]] if x.size else x
    eta_ok = not (eta > 0.0) or abs(float(c["eta"]) - float(eta)) <= 1e-15
    if eta_ok and missing.size == 0:
        return path
    if eta > 0.0:
        c["eta"] = np.array(float(eta))
    if missing.size:
        c["w_base"] = np.unique(np.concatenate([wb, missing]))
        k = np.asarray(c["k"], float)
        W, R, I = np.asarray(c["w"], float), np.asarray(c["ReS"], float), np.asarray(c["ImS"], float)
        spin = str(np.asarray(c["spin"]).reshape(-1)[0]) if "spin" in c else ("up" if "spinup" in path else "down")
        mu = float(np.asarray(c["mu_up"] if spin == "up" else c.get("mu_dn", c.get("mu_down"))).reshape(-1)[0])
        mass, s0, e = float(c["mass"]), float(c["sigma0"]), float(c["eta"])
        nw = W.shape[1] + missing.size
        Wn, Rn, In_ = np.empty((k.size, nw)), np.empty((k.size, nw)), np.empty((k.size, nw))
        for i in range(k.size):
            row = W[i]
            add = missing[[np.min(np.abs(row - v)) > 1e-15 * max(1.0, abs(v)) for v in missing]]
            new = np.sort(np.concatenate([row, add]))
            if new.size < nw:          # un nodo IR era gia' nella riga: ripeti l'ultimo (righe di lunghezza uguale)
                new = np.concatenate([new, np.full(nw - new.size, new[-1])])
            o = np.argsort(row)
            u, iu = np.unique(row[o], return_index=True)
            Rn[i] = PchipInterpolator(u, R[i][o][iu], extrapolate=True)(new)
            In_[i] = np.minimum(PchipInterpolator(u, I[i][o][iu], extrapolate=True)(new), 0.0)
            Wn[i] = new
        xi = (k ** 2 / mass - mu)[:, None]
        g = 1.0 / (Wn - xi - (Rn - s0) - 1j * In_ + 1j * e)
        c["w"], c["ReS"], c["ImS"], c["A"] = Wn, Rn, In_, -g.imag / np.pi
    os.makedirs(out_dir, exist_ok=True)
    dst = os.path.join(out_dir, os.path.basename(path))
    np.savez(dst, **c)
    return dst
