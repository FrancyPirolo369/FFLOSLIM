import sys, glob, os
import numpy as np
sys.argv=["x"]
exec(open("test/integration_audit/schede/stato_sk.py").read().split("fig, ax =")[0])
R="out/report_20261103/mini_sct"
print("n = int k dk/(2pi) n(k); Luttinger = kF^2/(4pi).  Matsubara e L6tM sugli stessi tagli in k")
print("  stato        spin  n(k) min/max  | n<kF+.6/Lutt  n<kF+2/Lutt | L6tM n<kF+.6/Lutt  n<kF+2/Lutt  tutta | scarto tagli L6tM")
for tag,P in (("SK0.20_max",.20),("SK0.20_kr3",.20),("SK0.20_uv",.20)):
    z=np.load(f"{R}/{tag}.npz")
    sn=sorted(glob.glob(f"out/cluster/P0p{int(round(P*100)):02d}_L6tM/snap/iter*.npz"))
    y=np.load(sn[-1],allow_pickle=True)
    for s,mu,kk,nn in (("u",1+P,y["k"],y["n_up"]),("d",1-P,y["k_dn"],y["n_dn"])):
        wt,kt,d=tab(z,s)
        kf=np.sqrt(mu); L=kf*kf/(4*np.pi)
        k,n=nk(wt,kt,d,mu)
        I=lambda kk_,nn_,c: np.trapezoid((kk_*nn_)[kk_<c],kk_[kk_<c])/(2*np.pi)/L
        kk=np.asarray(kk);nn=np.asarray(nn)
        print(f"  {tag:11s} {s}   {n.min():+.3f} {n.max():.3f}  | {I(k,n,kf+.6):.4f}  {I(k,n,kf+2):.4f} | {I(kk,nn,kf+.6):.4f}  {I(kk,nn,kf+2):.4f}  {I(kk,nn,1e9):.4f}")
