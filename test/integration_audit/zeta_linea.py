#!/usr/bin/env python3
"""Tabella delle storie ad accoppiamento fissato (launch_zeta.sh): per ogni M<P>poliZ<g>, dall'ultima riga del log,
distanza dalla criticita', Z a tre frequenze e massa efficace delle due specie.  Uso (da test/): python3 integration_audit/zeta_linea.py"""
import glob, os, re
R = os.environ.get("QUADRO_R", "../out/report_20261103/mini_sct")
F = r"([-+\d.eE]+)"
pat = re.compile(r"\[(\S+) it(\d+)\].*?D " + F + " -> " + F + r".*?Z\(w 1e-6,1e-4,1e-2\) up " + F + "/" + F + "/" + F + r" m\* " + F
                 + " dn " + F + "/" + F + "/" + F + r" m\* " + F + r" \| distanza " + F + " g stato " + F)
print(f"{'storia':24s} {'it':>3s} {'stato':>6s} {'distanza':>10s} {'g stato':>8s} | {'Z up 1e-6':>9s} {'1e-4':>7s} {'1e-2':>7s} {'m* up':>7s} | "
      f"{'Z dn 1e-6':>9s} {'1e-4':>7s} {'1e-2':>7s} {'m* dn':>7s}")
for f in sorted(glob.glob(f"{R}/M0.*poliZ*.log")):
    t = open(f, errors="ignore").read()
    v = pat.findall(t)
    if not v:
        print(f"{os.path.basename(f)[:-4]:24s}  nessuna iterazione finita"); continue
    u = v[-1]
    st = "FERMA" if "convergenza:" in t else ("ERR" if "Traceback" in t else "gira")
    print(f"{u[0]:24s} {int(u[1]):3d} {st:>6s} {float(u[12]):10.2e} {float(u[13]):+8.4f} | {float(u[4]):9.4f} {float(u[5]):7.4f} {float(u[6]):7.4f} "
          f"{float(u[7]):7.3f} | {float(u[8]):9.4f} {float(u[9]):7.4f} {float(u[10]):7.4f} {float(u[11]):7.3f}")
