# Test file
# Goal : DLR fit of the cluster Green function (pyqcm.dlr_fit), in the normal and complex
#        cases (see test_dlr_fit_nambu.py for the anomalous case), with the Lehmann (band Lanczos) and continued-fraction solvers, with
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
    print("pydlr not installed -- skipping test_dlr_fit")
    sys.exit(0)

import pyqcm
from pyqcm.dlr_fit import DLR_fit
from model_1D import model1D

model = model1D(4, sym=False)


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


fig, ax = plt.subplots(1, 3, figsize=(14, 4))

# normal, real Hilbert space
model.set_target_sectors(['R0:N4:S0'])
model.set_parameters("""
U=4
mu=2
t=1
tp=-0.3
D=0
ti=0
""")
I = pyqcm.model_instance(model)
check(I, 'normal ', ax[0])

# complex hopping
model.set_target_sectors(['R0:N4:S0'])
model.set_parameter('D', 0)
model.set_parameter('mu', 2)
model.set_parameter('ti', 0.3)
I = pyqcm.model_instance(model)
check(I, 'complex ', ax[1])

# continued-fraction solver: no exact Lehmann representation, wmax estimated from moments
pyqcm.set_global_parameter('GF_method', 'F')
model.set_parameter('ti', 0)
I = pyqcm.model_instance(model)
check(I, 'CF solver ', ax[2])
pyqcm.set_global_parameter('GF_method', 'L')

plt.tight_layout()
plt.savefig('test_dlr_fit.pdf')
