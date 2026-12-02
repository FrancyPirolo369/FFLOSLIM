#!/usr/bin/env python3
"""Controlled mass perturbation on cached P=.40 state, with fixed G and Pi shape.

Uses production Sigma quadrature and decomposes its change by bosonic Q,Omega.
Not a self-consistent solution. Execute with ricetta_poliIR.env under MemoryMax.
"""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from scipy.integrate import simpson
import mini_sct as m
import sct_poli as sp

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out/integration_audit/audit_scaling_d_20261126"
OUT.mkdir(exist_ok=True, parents=True)
P = .40
ku, kd = np.sqrt(1+P), np.sqrt(1-P)
qff = ku-kd
state = np.load(ROOT / "out/report_20261103/mini_sct/M0.40poliIR1em9.npz")
cache = np.load(ROOT / "out/integration_audit/delta0/tab_M0.40poliIR1em9.npz")
tu, td = sp.carica_stato(state, ku, kd)
assert np.allclose(cache["q"], np.unique(m.righe_q(1+P,1-P)))
assert np.allclose(cache["omg"], m.OMG)
m.DELTA = 1e-9
info = sp.parte_gamma(tu, td, P, "max", tab=cache["tab"])
for spec, k in (("up", kd), ("dn", ku)):
    sp._P["ks_"+spec] = np.array([k])
    sp._P["AS_"+spec] = sp._prep_AS(spec, np.array([k]))

Q = (sp._P["qm"][:-1]+sp._P["qm"][1:])/2
fq = Q/(2*np.pi)
qedges = np.array([0,.99,1.012,1.06,2,np.inf])*qff
oedges = np.array([0,1e-6,1e-4,1e-2,1,10,np.inf])
qb = np.searchsorted(qedges, Q, side="right")-1
d0 = 1e-9
dm = 1e-6


def integrate(spec, w, refinement=1):
    """Return absolute Sigma at base mass, and mass-change contribution bins.

    Exact same panels/integration as _sig_w, but one external k. Bin attribution
    uses quadrature-node indicator functions; total is additive and independently
    checked against _sig_w. Refinement probes bin and integral quadrature error.
    """
    pt = sp._P[spec]
    k = sp._P["ks_"+spec][0]
    qc, AS = sp._P["AS_"+spec]
    iq = np.clip(np.searchsorted(qc,Q)-1,0,len(qc)-2)
    tq = (Q-qc[iq])/(qc[iq+1]-qc[iq])
    e = np.geomspace(float(os.environ["SIG_EMIN"]),float(os.environ["SIG_EMAX"]),int(os.environ["NSE"])*refinement)
    if w:
        mm = np.geomspace(float(os.environ["SIG_EMIN"]),w/2,int(os.environ["NSM"])*refinement)
        panels = [(0,-1,e),(w,1,e),(0,1,mm),(w,-1,mm)]
    else:
        panels = [(0,-1,e),(0,1,e)]
    base = 0j
    bins = np.zeros((len(oedges)-1,len(qedges)-1),complex)
    for anc, sign, ee in panels:
        O = anc+sign*ee
        gi = sp._gi_vec(O)
        C0 = sp._celle(gi)*fq
        Cd = (sp._celle(gi-(dm-d0))-sp._celle(gi))*fq
        nu = O-w
        an = np.maximum(np.abs(nu),sp.NUQ[0])
        r, zz = pt.poli(an)
        jn = np.clip(np.searchsorted(sp.LNU,np.log(an))-1,0,sp.NU-2)
        tn = np.clip((np.log(an)-sp.LNU[jn])/(sp.LNU[jn+1]-sp.LNU[jn]),0,1)[:,None]
        A = -r[0]*sp.ang1(Q[None,:],k,zz[0][:,None])-r[1]*sp.ang1(Q[None,:],k,zz[1][:,None])
        Ak = (1-tn)*AS[0][jn]+tn*AS[0][jn+1]
        A += (1-tq)*Ak[:,iq]+tq*Ak[:,iq+1]
        A = np.where((nu<0)[:,None],np.conj(A),A)
        base += simpson(np.sum(A*C0,axis=1)*ee,x=np.log(ee))/(2*np.pi)
        v = A*Cd
        ob = np.searchsorted(oedges,np.abs(O),side="right")-1
        for bq in range(bins.shape[1]):
            vv = v[:,qb==bq].sum(axis=1)
            for bo in range(bins.shape[0]):
                bins[bo,bq] += simpson(vv*(ob==bo)*ee,x=np.log(ee))/(2*np.pi)
    return base,bins


lines=[]
def say(s):
    print(s,flush=True);lines.append(s)

say(f"Frozen shape/partner P={P}, Q*/Q_FF={info['xtop']:.6g}, base d={d0}, perturbed d={dm}; no fixed-point iteration")
say("Bin decomposition is by BOSONIC |Omega| and Q, unlike the bubble test's fermionic |omega|.")
results={}
for spec in ("up","dn"):
    target="dn" if spec=="up" else "up"
    for w in (0.,.1,1.,10.,100.):
        base,bins=integrate(spec,w)
        results[(spec,w)]=(base,bins)
        say(f"Sigma_{target}, omega={w:g}: base={base}, deltaSigma={bins.sum()}")
    # Independent check of copied contraction and panel normalization.
    prod=sp._sig_w((spec,-1))[0]
    assert np.allclose(prod,results[(spec,0.)][0],rtol=1e-10,atol=1e-10),(prod,results[(spec,0.)][0])
    zero=results[(spec,0.)][1]
    for w in (.1,1.,10.,100.):
        change=results[(spec,w)][1]-zero
        say(f"deltaD_{target}(i{w:g})={change.sum()}; deltaSigma(iw)={results[(spec,w)][1].sum()}; -deltaSigma(0)={-zero.sum()}")
        say("  Re deltaD by Q bins [0,.99,1.012,1.06,2,inf] Q_FF: "+str(change.real.sum(axis=0)))
        say("  Re deltaD by |Omega| bins [0,1e-6,1e-4,.01,1,10,inf]: "+str(change.real.sum(axis=1)))
    finer0=integrate(spec,0.,2)[1]
    finer100=integrate(spec,100.,2)[1]
    coarse=results[(spec,100.)][1]-zero
    fine=finer100-finer0
    say(f"Quadrature x2 deltaD_{target}(i100)={fine.sum()}; relative change={abs(fine.sum()-coarse.sum())/abs(fine.sum()):.4g}")
    np.savez(OUT/f"frozen_mass_{target}.npz",w=np.array([0.,.1,1.,10.,100.]),
             base=np.array([results[(spec,w)][0] for w in (0.,.1,1.,10.,100.)]),
             delta_bins=np.array([results[(spec,w)][1] for w in (0.,.1,1.,10.,100.)]),
             qedges=qedges,oedges=oedges,refined_deltaD100=fine)
(OUT/"frozen_mass.txt").write_text("\n".join(lines)+"\n")
