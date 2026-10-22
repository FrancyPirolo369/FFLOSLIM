#!/usr/bin/env python3
"""Convergenza della griglia d'uscita in omega di Sigma (2026-10-08).

ImSigma(k, w) si calcola punto per punto, quindi la griglia d'uscita conta solo per la ricostruzione (PCHIP in
omega verso la griglia della cube, poi KK).  Qui, sulle stesse righe e con gli stessi ingressi di sigma_audit.py
(variante base), ImSigma si calcola esattamente nei punti medi fra i nodi di produzione e si confronta con la PCHIP
dei valori di produzione: lo scarto per banda di |w| e' l'errore di ricostruzione.  Con --tailcell si rifa'
anche la variante SIGMA_PN_TAILCELL 0.005 (suddivisione delle celle larghe della tabella di coppia in Omega).

Uso (dalla radice di SLIM, con tetto di memoria):
    python3 test/integration_audit/sigma_wmid.py --run P0p90_L6c --it 3 [--tailcell]"""
from __future__ import annotations

import os

os.environ.setdefault("SIGMA_PN_PINTMAX", "12")
os.environ.setdefault("SIGMA_PN_RING_MODE", "exact_window")
os.environ.setdefault("SIGMA_PN_ANGLE_EXACT_CUT", "1")
os.environ.setdefault("SIGMA_PN_Q_GL_N", "16")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.interpolate import PchipInterpolator  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sigma_audit as sa  # noqa: E402
from fflo.density import memory_safe_im_sigma  # noqa: E402

BANDS = ((0.0, 0.02), (0.02, 0.2), (0.2, 2.0), (2.0, 20.0), (20.0, 1e9))


def im_rows(ctx, spin, tag, mukey, rows, w, workers, ck):
    pq, pw, pa = sa.shifted(ctx["table"], ctx["q_sel"], False)
    return memory_safe_im_sigma(
        spin=spin, cube=ctx["seeds"]["down" if spin == "up" else "up"], pair_q=pq, pair_omega=pw, pair_a=pa,
        k_target=rows, omega_target=w, physics=ctx["phys"], qff=ctx["q_sel"], sigma_nk=rows.size,
        sigma_k_feature_fraction=0.0, n_theta=32, omega_chunk=1000, workers=workers, checkpoint=ck)


def bands(w, ref, x):
    out = []
    for lo, hi in BANDS:
        m = (np.abs(w) >= lo) & (np.abs(w) < hi)
        den = np.sum(np.abs(ref[m]))
        out.append(np.sum(np.abs(x[m] - ref[m])) / den if den > 0 else np.nan)
    return out


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="P0p90_L6c")
    ap.add_argument("--it", type=int, default=3)
    ap.add_argument("--base", default=os.path.join(HERE, "out", "cluster"))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--tailcell", action="store_true")
    a = ap.parse_args(argv)
    ctx = sa.setup(a.run, a.it, a.base)
    outdir = Path(HERE) / "out" / "integration_audit"
    res = {}
    print("bande |w|: " + "  ".join(f"[{lo:g},{hi:g})" for lo, hi in BANDS))
    for spin, tag, mukey in sa.SPINS:
        kf, idx, rows = sa.rows_for(ctx, tag, mukey)
        w = np.asarray(ctx["s"][f"ck_{tag}_omega"], float).ravel()
        # valori sui nodi di produzione calcolati con lo stesso motore (variante base di sigma_audit.py, stesso
        # ambiente); se manca, quelli della snap (attenzione: calcolati con le impostazioni della run)
        aud = Path(sa.out_path(a.run, a.it))
        z = np.load(aud, allow_pickle=True) if aud.exists() else None
        if z is not None and f"im_{tag}_base" in z.files and np.allclose(z[f"rows_{tag}"], rows):
            prod = np.asarray(z[f"im_{tag}_base"], float)
        else:
            prod = np.asarray(ctx["s"][f"ck_{tag}_im_sparse"], float)[idx]
            print(f"   [{tag}] nodi dalla snap (impostazioni della run)")
        wm = 0.5 * (w[:-1] + w[1:])
        wm = wm[np.abs(wm) > 1e-9]
        im_mid = im_rows(ctx, spin, tag, mukey, rows, wm, a.workers, outdir / f"ck_wmid_{a.run}_{tag}.npz")
        res[f"mid_{tag}"] = im_mid; res[f"wm_{tag}"] = wm; res[f"rows_{tag}"] = rows
        print(f"== {tag}: errore PCHIP sui punti medi (L1 relativo per banda)")
        for i, kk in enumerate(rows):
            interp = PchipInterpolator(w, prod[i], extrapolate=False)(wm)
            lin = np.interp(wm, w, prod[i])
            e_p = bands(wm, im_mid[i], interp); e_l = bands(wm, im_mid[i], lin)
            print(f"   k={kk:6.3f} (k/kF={kk / kf:5.2f}) PCHIP " + " ".join(f"{x:8.1e}" for x in e_p)
                  + "  | lineare " + " ".join(f"{x:8.1e}" for x in e_l))
        if a.tailcell:
            old = os.environ.get("SIGMA_PN_TAILCELL")
            os.environ["SIGMA_PN_TAILCELL"] = "0.005"
            try:
                im_tc = im_rows(ctx, spin, tag, mukey, rows, w, a.workers, outdir / f"ck_wtc_{a.run}_{tag}.npz")
            finally:
                if old is None:
                    os.environ.pop("SIGMA_PN_TAILCELL", None)
                else:
                    os.environ["SIGMA_PN_TAILCELL"] = old
            res[f"tailcell_{tag}"] = im_tc
            print(f"== {tag}: tailcell 0.005 contro produzione (L1 relativo per banda)")
            for i, kk in enumerate(rows):
                print(f"   k={kk:6.3f} " + " ".join(f"{x:8.1e}" for x in bands(w, prod[i], im_tc[i])))
        for f in outdir.glob(f"ck_w*_{a.run}_{tag}.npz"):
            f.unlink()
    np.savez_compressed(outdir / f"sigma_wmid_{a.run}_it{a.it}.npz", **res)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
