from pyscf import gto, scf
from pyscf.tools import molden, cubegen
import sys
name, basis, cart = sys.argv[1], sys.argv[2], sys.argv[3] == "cart"
atom = """O    0.0000000000   0.0000000000   0.0000000000
H    0.7569503273   0.0000000000   0.5858822766
H   -0.7569503273   0.0000000000   0.5858822766"""
mol = gto.M(atom=atom, basis=basis, cart=cart, verbose=4, output=name + ".out")
mf = scf.RHF(mol); mf.conv_tol = 1e-11; mf.kernel()
molden.from_scf(mf, name + ".molden")
nocc = mol.nelectron // 2
for label, i in (("homo", nocc - 1), ("lumo", nocc), ("mid", mf.mo_coeff.shape[1] // 2), ("high", mf.mo_coeff.shape[1] - 5)):
    cubegen.orbital(mol, f"{name}_{label}_mo{i+1}.cube", mf.mo_coeff[:, i], nx=80, ny=80, nz=80)
