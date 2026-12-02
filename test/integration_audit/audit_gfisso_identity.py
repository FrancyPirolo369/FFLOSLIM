#!/usr/bin/env python3
"""Read-only audit of the fixed-g branch; never calls main or computes Sigma.

Run from X_FFLO_SLIM, under systemd-run with MemoryMax and timeout 300.
Default: synthetic bubble to test the REAL passo branch and interpolation.
--static: also recompute the saved state's static bubble with production
quadratures (closed part + interpolated remainder, exactly as tabella_pi).
This does not measure a fixed-point residual or a Jacobian eigenvalue.
"""
import argparse
import contextlib
import io
import os
from pathlib import Path

# Recipe in sct_poli.slurm plus launch_dfisso.sh; explicit env overrides win.
RECIPE = dict(WORKERS="2", WMAX="2e5", NW="280", NOMG="32", OMG_MAX="600",
              NWT="70", WT_MAX="2000", NKT="44", KR="32", QMAX="60",
              NQL="12", NQH="20", WIN_MIN="0", NWD="186", DPI_W="500",
              DPI_WMIN="1e-9", NUQMAX="1e7", NU="115", POLI_PASSO_O="1",
              POLI_NQR_ALTE="24", SIG_EMAX="1e7", NSE="260", NSM="140",
              SIG_QUAD="simpson", SIG_LOG="1")
for key, value in RECIPE.items():
    os.environ.setdefault(key, value)

import numpy as np
import sct_poli as sp


class GammaReady(Exception):
    pass


def stop_before_sigma(*args):
    raise GammaReady


def capture(tu, td, P, tab, delta, target=None, previous=None, factor=1e9,
            pin="max"):
    """Execute the real production branch, intercept immediately before Sigma."""
    old_table, old_S, old_delta = sp.tabella_pi, sp._tab_S, sp.m.DELTA
    old_env = os.environ.copy()
    old_P = sp._P.copy()
    try:
        sp._P.clear()
        if previous is not None:
            sp._P["d_gfisso"] = previous
        os.environ.pop("G_FISSO", None)
        if target is not None:
            os.environ["G_FISSO"] = repr(target)
        os.environ.update(G_DPASSO=repr(factor), G_DMIN="1e-7", G_DMAX="0.3",
                          POLI_RESTO_PIENO="0")
        sp.m.DELTA = delta
        sp.tabella_pi = lambda *args: tab.copy()
        sp._tab_S = stop_before_sigma
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                sp.passo(tu, td, P, pin)
            except GammaReady:
                pass
            else:
                raise AssertionError("Sigma interception was not reached")
        result = {"ginv": sp._P["ginv"].copy(),
                  "distance": sp._P.get("d_gfisso", delta)}
        frequencies = np.array([-1e8, -1e-7, 0, 1e-12, 1e-9, 1e-8,
                                1e-7, 1e-3, 0.9, 1.1, 600, 1e8])
        for cubic in ("0", "1"):
            os.environ["GI_CUBICA"] = cubic
            result["interp" + cubic] = sp._gi_vec(frequencies).copy()
        return result
    finally:
        sp.tabella_pi, sp._tab_S, sp.m.DELTA = old_table, old_S, old_delta
        sp._P.clear()
        sp._P.update(old_P)
        sp._SPL.clear()
        os.environ.clear()
        os.environ.update(old_env)


def static_table(q, su, sd):
    """Static column of tabella_pi, using its exact quadrature and Q splines."""
    qr = np.unique(np.concatenate((sp.righe_resto(su.kf**2, sd.kf**2, q[-1]),
                                   [q[0], q[-1]])))
    sp._P.update(q=q, q_r=qr, su=su, sd=sd)
    blocks = np.array_split(np.arange(qr.size), 4)
    with sp._pool() as pool:
        closed = pool.submit(sp._colonna_chiusa, 0.0)
        pieces = list(pool.map(sp._colonna_resto,
                              [(0.0, int(b[0]), int(b[-1])+1) for b in blocks]))
        closed = closed.result()
    remainder = np.concatenate(pieces)[:, None]
    return closed + sp.spline_a_tratti(qr, remainder, q,
                                      [su.kf-sd.kf, su.kf+sd.kf])[:, 0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=Path,
                        default=Path("out/report_20261103/mini_sct/M0.45poliD1em4.npz"))
    parser.add_argument("--P", type=float, default=0.45)
    parser.add_argument("--delta", type=float, default=1e-4)
    parser.add_argument("--static", action="store_true")
    args = parser.parse_args()
    P, delta = args.P, args.delta
    ku, kd = np.sqrt(1+P), np.sqrt(1-P)
    with np.load(args.seed) as z:
        tu = sp.sr.riporta(z["wt"], z["ku"], z["du"], z["d0u"], ku)
        td = sp.sr.riporta(z["wt"], z["kd"], z["dd"], z["d0d"], kd)
        same_grid = True
        for name, current in (("wt", sp.WT), ("ku", sp.sr.griglia_k(ku)),
                              ("kd", sp.sr.griglia_k(kd))):
            same_shape = z[name].shape == current.shape
            same_grid &= same_shape and np.allclose(z[name], current, rtol=1e-13, atol=0)
            print("grid_max_change_"+name,
                  np.max(np.abs(z[name]-current)) if same_shape else "different shape",
                  flush=True)
        for name, state, suffix in (("up", tu, "u"), ("down", td, "d")):
            if state["d"].shape == z["d"+suffix].shape:
                print("restart_max_change_"+name,
                      np.max(np.abs(state["d"]-z["d"+suffix])), flush=True)
        print("saved_d_gfisso:", z["d_gfisso"] if "d_gfisso" in z else "absent",
              "saved_g_fisso:", z["g_fisso"] if "g_fisso" in z else "absent",
              flush=True)
    if not same_grid:
        raise ValueError("Use the seed's exact grids for a meaningful comparison")
    qff = ku-kd
    q = np.unique(sp.m.righe_q(1+P, 1-P))
    qm = sp.m.maglia_q(1+P, 1-P, q)
    su, sd = sp.Stato(tu, ku), sp.Stato(td, kd)
    if args.static:
        print("Computing real static bubble; dynamic columns remain synthetic.", flush=True)
        pstatic = static_table(q, su, sd)
    else:
        print("Synthetic bubble: branch identity only, not a physical SCT test.", flush=True)
        pstatic = 0.2 - 0.02*(q-1.025*qff)**2
    tab = (pstatic[:, None] - np.log1p(sp.m.OMG)[None, :]/(8*np.pi)
           + 1j*0.01*np.tanh(sp.m.OMG)[None, :])
    p0 = sp.PchipInterpolator(q, tab[:, 0].real)(qm)
    win = (qm > float(os.environ["WIN_MIN"])*qff) & (qm < 2*qff)
    peak = float(np.max(p0[win]))
    fr = sum(np.trapezoid(sp.hbes(-(1+P+1j*w), -(1-P-1j*w), qff), w)
             for (w,) in sp.m.nodi_w(0.0)).real/(4*np.pi**2)
    s0 = sp.sr.chi_libero(P) if P <= 0.8 else fr-np.log(2*sp.m.WMAX)/(8*np.pi)
    g = float(sp.sr.g_di(peak+delta-fr+s0))
    print(f"g_calibrated={g:.17g} peak={peak:.17g} fr={fr:.17g} s0={s0:.17g}", flush=True)
    print(f"d_at_rounded_g={-(round(g,5)+0.5*np.log(2))/(4*np.pi)+fr-s0-peak:.17g}")
    print(f"d_at_handout_g={-(-0.07758+0.5*np.log(2))/(4*np.pi)+fr-s0-peak:.17g}")
    baseline = capture(tu, td, P, tab, delta)
    fixed = capture(tu, td, P, tab, delta, target=g)
    other_pin = capture(tu, td, P, tab, 0.123, target=g, pin="qff")
    for key in ("ginv", "interp0", "interp1"):
        error = float(np.max(np.abs(baseline[key]-fixed[key])))
        leak = float(np.max(np.abs(fixed[key]-other_pin[key])))
        print(f"{key}: fixed_d_vs_fixed_g={error:.3e}, DELTA_pin_leak={leak:.3e}")
        assert error < 2e-13 and leak < 2e-13
    assert abs(fixed["distance"]-delta) < 2e-14
    positive_below_floor = g + 4*np.pi*(delta-0.5e-7)
    floored = capture(tu, td, P, tab, delta, target=positive_below_floor)
    assert floored["distance"] == 1e-7
    print("positive_d_lib=5e-8 reaches floor=1e-7: floor does NOT prove d_lib<0")
    capped = capture(tu, td, P, tab, delta, target=g, previous=delta/10, factor=3)
    assert np.isclose(capped["distance"], 3*delta/10, rtol=1e-12, atol=0)
    print(f"limiter_previous_d=d/10: distance={capped['distance']:.17g}")
    print("PASS: production branch identity, pin/DELTA independence, both interpolators, floor and limiter")
    print("NOT TESTED: full Sigma residual, eigenvalues, convergence of the fixed-g iteration")


if __name__ == "__main__":
    main()
