# Test file
# Goal : neural-network surrogate of the ED of a cluster model (pyqcm.lehmann_net), which learns the
#        self-energy (causal by construction) in the basis of symmetric orbitals: data generation, short training, save/load round trip, isometry of the
#        amplitudes, comparison with ED, and replacement of the ED by the network in lattice model
#        instances (pyqcm.set_surrogate / qcm.set_qmatrix), including the fallback on ED outside the
#        training domain. Also checks that injecting the exact ED Lehmann representation into a lattice
#        model instance reproduces the ED results.
#        The training is far too short to be accurate: this only checks that the pipeline works.
#
# This test is skipped (exit 0) if PyTorch is not installed.
# --------------------------------------------------------------------------------
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')

# do not import torch here: pyqcm.lehmann_net must be imported first (OpenMP runtime conflict, see that module)
import importlib.util
if importlib.util.find_spec('torch') is None:
    print("PyTorch not installed -- skipping test_lehmann_net")
    sys.exit(0)

import pyqcm
from pyqcm.lehmann_net import LehmannSurrogate, blocks_to_site, lehmann_np

# 4-site Hubbard chain with reflection symmetry (2 irreducible representations), in a 1D lattice
L = 4
CM = pyqcm.cluster_model(L, name='chain4', generators=[[4, 3, 2, 1]])
clus = pyqcm.cluster(CM, [(i, 0, 0) for i in range(L)])
model = pyqcm.lattice_model('1D_4_net', clus, ((L, 0, 0),))
model.interaction_operator('U')
model.hopping_operator('t', (1, 0, 0), -1)
sec = 'R0:N4:S0/R1:N4:S0'
model.set_target_sectors([sec])
model.set_parameters("""
    U = 4
    mu = 2
    t = 1
""")
I0 = pyqcm.model_instance(model)  # creates the cluster operators U, t, mu

# ---- exact injection: the ED solution, given back through set_qmatrix, reproduces the ED results
model.set_parameter('U', 3.7)
I_ed = pyqcm.model_instance(model)
E_ed = I_ed.ground_state()[0][0]
blocks = I_ed.qmatrix_blocks()
I_in = pyqcm.model_instance(model)
I_in.set_qmatrix(E_ed, blocks)
z, k = 0.3 + 0.2j, np.array([0.13, 0, 0])
assert abs(I_in.ground_state()[0][0] - E_ed) < 1e-12
assert np.abs(I_in.cluster_Green_function(z) - I_ed.cluster_Green_function(z)).max() < 1e-12
assert np.abs(I_in.CPT_Green_function(z, k) - I_ed.CPT_Green_function(z, k)).max() < 1e-12
assert abs(I_in.cluster_averages()['t'][0] - I_ed.cluster_averages()['t'][0]) < 1e-10
print('exact injection: OK')

# ---- training
S = LehmannSurrogate(CM, {'U': (1.0, 8.0), 'mu': (0.0, 4.0), 't': 1.0}, sectors=sec)
S.generate(200, verb=False)
print('blocks learned:', S.channels, 'dimensions', S.Ls)
assert len(S.channels) == 2
hist = S.train(epochs=20, verb=10)
assert hist[-1][2] < hist[0][2] * 1.5, 'validation loss increased'
S.save('lehmann_net.pt')

S2 = LehmannSurrogate.load('lehmann_net.pt', CM)
v = {'U': 4.3, 'mu': 2.1}
E, up, down = S2.predict_blocks(v)
for w, V in up:
    assert np.abs(V.conj().T @ V - np.eye(V.shape[1])).max() < 1e-10, 'the amplitudes are not an isometry'
zz = np.array([0.5j, 1.0 + 0.1j])
assert np.abs(S.Green_function(v, zz) - S2.Green_function(v, zz)).max() < 1e-12, 'save/load round trip failed'
assert abs(S.predict_energy(v) - S2.predict_energy(v)) < 1e-12
wr = np.linspace(-8, 8, 801) + 1e-3j
ImS = [np.linalg.eigvalsh((x - x.conj().T)/2j).max() for x in S2.self_energy(v, wr)]
assert max(ImS) < 1e-12, 'the self-energy of the network is not causal'
*_, err, E_ED, E_net = S2.compare(v, trace=True, file='test_lehmann_net.pdf')
print(f'relative error on the real axis after a short training: {err:.2e}; E0: ED {E_ED:.4f}, network {E_net:.4f}')

# ---- the network as a solver in lattice model instances
S2.attach()
model.set_parameter('U', 4.3)
model.set_parameter('mu', 2.1)
I = pyqcm.model_instance(model)
assert I.surrogate_used == [True]
w, V = blocks_to_site(up, S2.T)
assert np.abs(I.cluster_Green_function(z) - lehmann_np(w, V, z)[0]).max() < 1e-12, 'injected Green function'
assert abs(I.ground_state()[0][0] - E) < 1e-12, 'injected ground state energy'
I.CPT_Green_function(z, k)
Sig_net = S2.self_energy({'U': 4.3, 'mu': 2.1}, np.array([z]))[0]
assert np.abs(I.cluster_self_energy(z) - Sig_net).max() < 1e-10, 'self-energy of the injected instance'
print('averages with the network:', I.averages(pr=False))
model.set_parameter('U', 9.0)  # outside the training box: fallback on ED
I = pyqcm.model_instance(model)
assert I.surrogate_used == [False]
assert S2.n_injected == 1 and S2.n_fallback == 1
S2.detach()
I = pyqcm.model_instance(model)
assert I.surrogate_used == [False] and S2.n_fallback == 1
print('surrogate solver: OK')
