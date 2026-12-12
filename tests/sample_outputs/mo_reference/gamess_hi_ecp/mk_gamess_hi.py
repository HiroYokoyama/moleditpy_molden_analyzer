"""Write a GAMESS input for HI with def2-TZVP and the def2 ECP on I, from PySCF's basis data."""
from pyscf import gto
L = "SPDFGHI"
def shells(el):
    out = []
    for sh in gto.basis.load("def2-tzvp", el):
        l, prims = sh[0], sh[1:]
        for col in range(1, len(prims[0])):
            rows = [(p[0], p[col]) for p in prims if abs(p[col]) > 0]
            out.append(f"   {L[l]} {len(rows)}")
            out += [f"   {i:3d} {e:.10E} {c:.10E}" for i, (e, c) in enumerate(rows, 1)]
    return out
ncore, ecp = gto.basis.load_ecp("def2-tzvp", "I")
pots = dict(ecp)
lmax = max(l for l in pots if l >= 0) + 1
def block(l, label):
    terms = []
    for n, plist in enumerate(pots.get(l, [])):
        terms += [(c, n, z) for z, c in plist]
    if not terms:
        terms = [(0.0, 2, 1.0)]
    return [f"{len(terms)}      ----- {label} -----"] + [f"  {c:.10E} {n} {z:.10E}" for c, n, z in terms]
ecp_lines = ["H-ECP NONE", f"I-ECP GEN {ncore} {lmax}"]
ecp_lines += block(-1, f"{L[lmax].lower()}-ul potential")
for l in range(lmax):
    ecp_lines += block(l, f"{L[l].lower()}-ul potential")
geo = [("H", 1.0, "0.000000   0.000000   0.000000"), ("I", 53.0, "0.000000   0.000000   1.609000")]
s = [" $CONTRL SCFTYP=RHF DFTTYP=B3LYP RUNTYP=ENERGY ISPHER=1 PP=READ NPRINT=7 $END",
     " $SYSTEM MWORDS=100 $END", " $GUESS GUESS=HUCKEL PRTMO=.TRUE. $END", " $SCF CONV=1.0E-7 $END",
     " $DATA", "HI B3LYP/def2-TZVP with the def2 ECP on I (from PySCF basis data), r(HI)=1.609 A", "C1"]
for el, z, xyz in geo:
    s.append(f"{el} {z:4.1f}   {xyz}")
    s += shells(el)
    s.append("")
s += [" $END", " $ECP"] + ecp_lines + [" $END", ""]
open("hi_ecp_gamess.inp", "w").write("\n".join(s))
print("ncore", ncore, "lmax", lmax, "ecp l:", sorted(pots), "r-powers:", {l: [n for n, p in enumerate(v) if p] for l, v in pots.items()})
