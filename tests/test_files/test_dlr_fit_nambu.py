# Test file
# Goal : DLR fit of the cluster Green function (pyqcm.dlr_fit), in the anomalous (Nambu) case, with
#        and without the positivity constraint on the residues.
#        Compares the real-frequency spectral functions of ED and of the positive fit.
#
# This test is skipped (exit 0) if pydlr is not installed.
# --------------------------------------------------------------------------------
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    import pydlr
except ImportError:
    print("pydlr not installed -- skipping test_dlr_fit_nambu")
    sys.exit(0)

import pyqcm
from pyqcm.dlr_fit import DLR_fit

def check(I, label, ax):
    # plain DLR: interpolation at the DLR nodes, accurate on the imaginary axis
    F = DLR_fit(I, eps=1e-10)
    err = F.error()
    print(f'{label}: plain DLR, {len(F.poles)} poles, Matsubara error = {err:.2e}')
    assert err < 1e-8, f'{label}: DLR fit error too large ({err})'

    # positive residues: genuine Lehmann representation
    Fp = DLR_fit(I, eps=1e-10, psd=True)
    errp = Fp.error()
    W, V = Fp.lehmann()
    z = np.array([0.3j, 1.0j, 0.5 + 0.2j])
    GL = np.einsum('na,zn,nb->zab', V, 1/(z[:, None] - W[None, :]), V.conj())
    errL = np.abs(Fp.Green_function(z) - GL).max()
    print(f'{label}: positive fit, Matsubara error = {errp:.2e}, Lehmann form: {len(W)} poles, deviation from the fit = {errL:.2e}')
    assert errp < 1e-2, f'{label}: positive fit error too large ({errp})'
    assert errL < 1e-10, f'{label}: Lehmann form does not reproduce the fit ({errL})'

    Fp.plot_spectral(w=8, eta=0.2, trace=True, plt_ax=ax)
    ax.set_title(label + ax.get_title(), fontsize=6)


fig, ax = plt.subplots(1, 1, figsize=(6, 4))

CM = pyqcm.cluster_model(4, name='clus_sc')
clus = pyqcm.cluster(CM, [(i, 0, 0) for i in range(4)])
model_sc = pyqcm.lattice_model('1D_4_sc', clus, ((4, 0, 0),))
model_sc.interaction_operator('U')
model_sc.hopping_operator('t', (1, 0, 0), -1)
model_sc.anomalous_operator('D', (1, 0, 0), 1)
model_sc.set_target_sectors(['R0:S0'])
model_sc.set_parameters("""
U=4
mu=1.5
t=1
D=0.3
""")
I = pyqcm.model_instance(model_sc)
check(I, 'anomalous ', ax)

plt.tight_layout()
plt.savefig('test_dlr_fit_nambu.pdf')
