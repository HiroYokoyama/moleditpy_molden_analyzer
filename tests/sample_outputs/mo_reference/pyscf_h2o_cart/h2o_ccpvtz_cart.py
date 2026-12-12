"""H2O RHF/cc-pVTZ with Cartesian functions (6D/10F); Molden file and 40^3 cubes."""
import numpy as np
import pyscf
from pyscf import gto, scf
from pyscf.tools import molden, cubegen

mol = gto.M(
    atom="""O 0.00000000 0.00000000 0.00000000
            H 0.75695033 0.00000000 0.58588228
            H -0.75695033 0.00000000 0.58588228""",
    basis="cc-pvtz", cart=True, unit="Angstrom",
    verbose=4, output="h2o_ccpvtz_cart.out",
)
mf = scf.RHF(mol)
mf.conv_tol = 1e-10
e = mf.kernel()
molden.from_scf(mf, "h2o_ccpvtz_cart.molden")

nocc = mol.nelectron // 2
homo, lumo = nocc - 1, nocc
S = mf.get_ovlp()
c = mf.mo_coeff
pop = c * (S @ c)  # Mulliken AO populations per MO
f_ao = [i for i, lab in enumerate(mol.ao_labels()) if lab.split()[2][1] == "f"]
f_share = pop[f_ao].sum(axis=0)
virt = np.arange(lumo, c.shape[1])
fmo = int(virt[np.argmax(f_share[virt])])

with open("h2o_ccpvtz_cart_summary.txt", "w") as out:
    out.write(f"PySCF {pyscf.__version__}\n")
    out.write(f"RHF/cc-pVTZ cart=True  nao={mol.nao}  E={e:.10f} Eh  converged={mf.converged}\n")
    for name, k in (("HOMO", homo), ("LUMO", lumo), ("f virtual", fmo)):
        out.write(f"{name}: MO {k + 1} (1-based), {k} (0-based), "
                  f"E={mf.mo_energy[k]:.6f} Eh, f share={f_share[k]:.3f}\n")
    top = virt[np.argsort(f_share[virt])[::-1][:5]]
    out.write("top f-share virtuals (1-based): " +
              ", ".join(f"{k + 1}:{f_share[k]:.3f}" for k in top) + "\n")

for tag, k in (("homo", homo), ("lumo", lumo), (f"mo{fmo + 1}", fmo)):
    cubegen.orbital(mol, f"h2o_ccpvtz_cart_{tag}.cube", c[:, k], nx=40, ny=40, nz=40)
