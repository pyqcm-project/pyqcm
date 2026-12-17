"""
Neural-network surrogate for the exact diagonalization (ED) of a pyqcm cluster model.

The network maps the parameters of a cluster model (e.g. U, mu, t, bath parameters) to the ground
state energy and to the self-energy of the cluster, from which the cluster Green function is built:

    G(z) = [z - h - Gamma(z) - Sigma(z)]^{-1}

where h is the one-body matrix of the cluster and Gamma(z) its hybridization function with the bath;
both are known exactly from the parameters (they are not learned). The self-energy is represented as

    Sigma[a,b](z) = Sigma_inf[a,b] + sum_n W[n,a] conj(W[n,b]) / (z - s[n])        (n = 1..M)

with a Hermitian static part Sigma_inf (Hartree-Fock) and M poles s[n] with positive semidefinite
residues: Sigma is causal by construction, and so is every quantity derived from it (e.g. the lattice
Green function in CDMFT or CPT, which is built from Sigma). Learning G directly does not guarantee this:
the exact G vanishes at the poles of Gamma (bath energies), and an approximate G that does not would
give a self-energy with poles of the wrong sign there, hence negative spectral weights on the lattice.

Everything is done in the basis of symmetric orbitals of the cluster (see the 'generators' argument of
``pyqcm.cluster_model``), in which G, h, Gamma and Sigma are block diagonal, one block per irreducible
representation r (and per spin when spin up and down are distinct). The network respects the cluster
symmetry exactly.

The Lehmann representation of G, needed by the C++ code, is obtained exactly by treating the poles of
Sigma as additional bath orbitals: G is the cluster block of the resolvent of the Hermitian matrix

    H_aug = [[h + Sigma_inf,  Theta^T,  W^T],
             [conj(Theta),    diag(e),  0  ],
             [conj(W),        0,        diag(s)]]

(Theta, e: amplitudes and energies of the bath), whose diagonalization gives the poles of G and an
isometric amplitude matrix (exact sum rule).

The loss is computed on the Green function:

    loss = sum_r [ < ||G_r,net(i w_k) - G_r,ED(i w_k)||^2 >_k + real_weight * < eta^2 ||G_r,net(w + i eta) - G_r,ED(w + i eta)||^2 >_w ]
           + sigma_weight * < ||Sigma_r,net(i w_k) - Sigma_r,ED(i w_k)||^2 >_k / <||Sigma_ED||^2>
           + energy_weight * < ((E_net - E_ED) / std(E_ED))^2 >

on a logarithmic grid of imaginary frequencies and on real frequencies (broadening eta) drawn at random
at each step.

Usage:

    import pyqcm
    from pyqcm.lehmann_net import LehmannSurrogate

    CM = pyqcm.cluster_model(4, name='clus', generators=[[4, 3, 2, 1]])
    ... define the operators U, t, mu ...

    S = LehmannSurrogate(CM, {'U': (0, 8), 'mu': (0, 4), 't': 1.0}, sectors='R0:N4:S0/R1:N4:S0')
    S.generate(2000)              # ED on 2000 random points of the parameter box
    S.train(epochs=500)
    S.save('surrogate.pt')

    S = LehmannSurrogate.load('surrogate.pt', CM)
    E, blocks, blocks_down = S.predict_blocks({'U': 4, 'mu': 2})   # energy and Lehmann blocks of G
    w, V = S.predict({'U': 4, 'mu': 2})               # Lehmann representation of G in the site basis
    G = S.Green_function({'U': 4, 'mu': 2}, z)        # array (len(z), L, L), site basis
    Sig = S.self_energy({'U': 4, 'mu': 2}, z)         # array (len(z), L, L), site basis
    S.compare({'U': 4, 'mu': 2}, w=8, eta=0.1)        # spectral function: ED vs network

Replacing the ED by the network in lattice computations (CDMFT, CPT, VCA...):

    S.attach()                    # same as pyqcm.set_surrogate(CM, S)
    I = pyqcm.model_instance(model)   # the cluster Green function now comes from the network
    ...
    S.detach()

Each new lattice model instance then asks the surrogate for the Green function and ground state energy of
the systems that use the cluster model CM (through ``qcm.set_qmatrix()``) before any ED is done. If the
parameters of a system fall outside the training domain, the ED is done as usual (fallback=True, the
default) or an exception is raised (fallback=False). Instances whose Green function comes from the network
do not provide quantities that require the wavefunction (e.g. the averages of interaction operators, which
are NaN).

Import order: on macOS, pyqcm and PyTorch each bring their own OpenMP runtime. This module sets
KMP_DUPLICATE_LIB_OK=TRUE before importing torch so that both can coexist; for this to work, import
pyqcm.lehmann_net before torch (or set this environment variable yourself before starting Python).

Limitations:
    * the ED must use the Lehmann (band Lanczos) solver: global parameter GF_method = 'L' (the default),
      since the training targets come from qcm.qmatrix_blocks();
    * the ground-state sector(s) must be specified (``sectors``). If the ground state changes sector within
      the parameter box, G is discontinuous there and the errors of the network concentrate near these
      boundaries.
"""

import os
import time
import numpy as np

# pyqcm and PyTorch each load their own OpenMP runtime (libomp) on macOS; without this, the second
# one aborts the program ("OMP: Error #15"). Each library only runs its own parallel regions, which
# is the case where this workaround is safe in practice. Set it before torch is imported.
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import pyqcm
from pyqcm import qcm

ED_LABEL = 999983  # label of the ED instances used by the surrogate (avoids clobbering other instances)
UP_DOWN = 4        # bit of the mixing state for distinct spin-up and spin-down Green functions
VERSION = 3        # version of the file format of save()


####################################################################################################
# ED, one-body matrices and symmetric orbitals

def ed_blocks(CM, values, sectors, label=ED_LABEL):
    """
    Solves the cluster model by ED and returns its Lehmann representation in the basis of symmetric orbitals.

    :param cluster_model CM: the cluster model
    :param {str: float} values: values of the operators
    :param str sectors: target Hilbert space sectors
    :param int label: label of the ED instance
    :returns: (E, sector, blocks, blocks_down, mixing): ground state energy and sector, list of (w, Q) for
        each irrep (G_r[a,b] = sum_n Q[n,a] conj(Q[n,b])/(z - w[n])), same for spin down (None if spin up
        and down are not distinct), mixing state
    """
    CM.new_model_instance(values, sectors, label)
    E, sec = qcm.ground_state_solve(label)
    mixing = qcm.mixingC(label)
    up = [(np.asarray(w, dtype=float), np.asarray(Q)) for w, Q in qcm.qmatrix_blocks(label, False)]
    down = None
    if mixing & UP_DOWN:
        down = [(np.asarray(w, dtype=float), np.asarray(Q)) for w, Q in qcm.qmatrix_blocks(label, True)]
    return E, sec, up, down, mixing


def one_body(label, spin_down=False):
    """
    One-body matrix of the cluster and Lehmann representation of the hybridization function of an ED
    instance (no diagonalization needed), in the site basis and in the convention of qcm.qmatrix_blocks().

    :param int label: label of the ED instance
    :param bool spin_down: if True, the spin-down part
    :returns: (h, e, Theta): G^{-1}(z) = z - h - Gamma(z) - Sigma(z), with
        Gamma[a,b](z) = sum_i Theta[i,a] conj(Theta[i,b]) / (z - e[i])
    """
    h = np.asarray(qcm.hopping_matrix(int(spin_down), 0, label, 0))
    if qcm.model_sizeC(qcm.parametersC(label)[1])[1] == 0:  # no bath
        return h, np.zeros(0), np.zeros((0, h.shape[0]))
    e, Th = qcm.hybridization(spin_down, label)
    # the amplitudes returned by qcm.hybridization() are the complex conjugates of those of the
    # convention of qmatrix_blocks()
    return h, np.asarray(e, dtype=float), np.asarray(Th).conj()


def block_transforms(S, dims, n_mixed):
    """
    Matrices T_r such that the amplitudes in the site basis are Q_site = Q_r @ T_r.

    :param S: (n_sites, n_sites) matrix, S[i,a] = component on site a of symmetric orbital i
    :param [int] dims: number of symmetric orbitals in each irrep
    :param int n_mixed: number of Nambu/spin components
    :returns: list of arrays T_r of shape (n_mixed*dims[r], n_mixed*n_sites)
    """
    ns = S.shape[0]
    off = np.concatenate(([0], np.cumsum(dims))).astype(int)
    T = []
    for r, d in enumerate(dims):
        t = np.zeros((n_mixed*d, n_mixed*ns), dtype=complex)
        for m in range(n_mixed):
            t[m*d:(m+1)*d, m*ns:(m+1)*ns] = S[off[r]:off[r]+d]
        T.append(t)
    return T


def blocks_to_site(blocks, T):
    """Lehmann representation (w, Q) in the site basis from the blocks (list of (w_r, Q_r))"""
    W = [w for (w, q) in blocks if len(w)]
    Q = [q @ T[r] for r, (w, q) in enumerate(blocks) if len(w)]
    return np.concatenate(W), np.vstack(Q)


def matrix_to_site(blocks, T):
    """matrix (..., L, L) in the site basis from its blocks (list of arrays (..., L_r, L_r), None if absent)"""
    X = None
    for r, b in enumerate(blocks):
        if b is None: continue
        Y = np.einsum('ai,...ij,jb->...ab', T[r].T, b, T[r].conj())
        X = Y if X is None else X + Y
    return X


def _real_if_close(X, tol=1e-12):
    X = np.asarray(X)
    if np.iscomplexobj(X) and np.abs(X.imag).max(initial=0) < tol:
        return X.real.copy()
    return X


def lehmann_np(w, Q, z):
    """G[k,a,c] = sum_n Q[n,a] conj(Q[n,c]) / (z_k - w[n]) (numpy)"""
    z = np.atleast_1d(z)
    return np.einsum('na,kn,nc->kac', Q, 1.0/(z[:, None] - w[None, :]), Q.conj())


def lehmann_from_sigma(h, e, Th, sinf, s, W, wtol=1e-14):
    """
    Exact Lehmann representation of G = [z - h - Gamma - Sigma]^{-1}, the poles of Sigma being treated as
    additional bath orbitals (diagonalization of the augmented one-body matrix).

    :param h: (L, L) one-body matrix of the cluster
    :param e, Th: bath energies (nb,) and amplitudes (nb, L)
    :param sinf: (L, L) static part of Sigma
    :param s, W: poles (M,) and amplitudes (M, L) of Sigma
    :param float wtol: poles of G with a total weight below wtol are discarded
    :returns: (w, Q): poles and isometric amplitudes of G (convention of qcm.qmatrix_blocks())
    """
    L = h.shape[0]
    B = np.hstack((Th.T, W.T))
    D = np.concatenate((e, s))
    H = np.block([[h + sinf, B], [B.conj().T, np.diag(D).astype(B.dtype)]])
    E, U = np.linalg.eigh(H)
    Q = U[:L, :].T
    keep = np.sum(np.abs(Q)**2, axis=1) > wtol
    return E[keep], Q[keep]


####################################################################################################
# torch utilities

def lehmann_gf(w, V, z):
    """
    Green function of a batch of Lehmann representations.

    :param w: poles, tensor (B, M) (real)
    :param V: amplitudes, tensor (B, M, L)
    :param z: complex frequencies, tensor (Nz,)
    :returns: tensor (B, Nz, L, L), G[b,k,a,c] = sum_n V[b,n,a] conj(V[b,n,c]) / (z_k - w[b,n])
    """
    D = 1.0 / (z[None, :, None] - w[:, None, :])                       # (B, Nz, M)
    Vc = V.to(D.dtype)
    return torch.einsum('bna,bkn,bnc->bkac', Vc, D, Vc.conj())


def sigma_gf(z, h, e, Th, sinf, s, W):
    """
    Self-energy and Green function of a batch, G = [z - h - Gamma - Sigma]^{-1}.

    :param z: complex frequencies, tensor (Nz,)
    :param h: one-body matrices (B, L, L)
    :param e, Th: bath energies (B, nb) and amplitudes (B, nb, L)
    :param sinf: static part of Sigma (B, L, L)
    :param s, W: poles (B, M) and amplitudes (B, M, L) of Sigma
    :returns: (Sigma, G), tensors (B, Nz, L, L)
    """
    L = h.shape[-1]
    I = torch.eye(L, dtype=z.dtype, device=z.device)
    Sig = sinf.to(z.dtype)[:, None] + lehmann_gf(s, W, z)
    A = z[None, :, None, None] * I - h.to(z.dtype)[:, None] - lehmann_gf(e, Th, z) - Sig
    return Sig, torch.linalg.inv(A)


class SelfEnergyNet(nn.Module):
    """
    Multilayer perceptron: normalized parameters -> (ground state energy, [(Sigma_inf, poles s, amplitudes W)]),
    one triplet per block (channel) c of the self-energy.

    :param int n_in: number of input parameters
    :param [int] Ls: dimension of each block
    :param [int] Ms: number of poles of the self-energy in each block
    :param (int) hidden: widths of the hidden layers
    :param anchors: list of initial positions of the poles of each block
    :param scales: list of scales of the displacements of the poles of each block
    :param sinf0: list of initial values (L x L) of Sigma_inf in each block
    :param sigW: list of scales of the amplitudes W in each block
    :param bool is_complex: if True, the amplitudes and Sigma_inf are complex
    :param float E_mean: mean of the ground state energy over the training set
    :param float E_std: standard deviation of the ground state energy over the training set
    """

    def __init__(self, n_in, Ls, Ms, hidden, anchors, scales, sinf0, sigW, is_complex, E_mean=0.0, E_std=1.0):
        super().__init__()
        self.Ls, self.Ms, self.is_complex = list(Ls), list(Ms), is_complex
        f = 2 if is_complex else 1
        layers, n = [], n_in
        for h in hidden:
            layers += [nn.Linear(n, h), nn.SiLU()]
            n = h
        self.body = nn.Sequential(*layers)
        self.head_inf = nn.ModuleList([nn.Linear(n, L * L * f) for L in self.Ls])
        self.head_s = nn.ModuleList([nn.Linear(n, M) for M in self.Ms])
        self.head_W = nn.ModuleList([nn.Linear(n, M * L * f) for L, M in zip(self.Ls, self.Ms)])
        self.head_E = nn.Linear(n, 1)
        # Sigma_inf starts at its mean, the poles at the anchors; the amplitudes start from a random matrix
        for hi, hs, hw in zip(self.head_inf, self.head_s, self.head_W):
            for x in (hi, hs):
                nn.init.zeros_(x.weight)
                nn.init.zeros_(x.bias)
            nn.init.normal_(hw.weight, std=1e-2)
            nn.init.normal_(hw.bias, std=1.0)
        nn.init.zeros_(self.head_E.weight)
        nn.init.zeros_(self.head_E.bias)
        for c in range(len(self.Ls)):
            self.register_buffer(f'anchors_{c}', torch.as_tensor(anchors[c]))
            self.register_buffer(f'scale_{c}', torch.as_tensor(scales[c]))
            # stored as a real tensor (L, L, 2) when complex: module.to(dtype) would discard imaginary parts
            S0 = torch.as_tensor(np.asarray(sinf0[c]) if not torch.is_tensor(sinf0[c]) else sinf0[c])
            if is_complex and S0.ndim == 2:
                S0 = torch.stack((S0.real, S0.imag), dim=-1) if S0.is_complex() else torch.stack((S0, torch.zeros_like(S0)), dim=-1)
            elif not is_complex and S0.is_complex():
                S0 = S0.real
            self.register_buffer(f'sinf0_{c}', S0)
            self.register_buffer(f'sigW_{c}', torch.as_tensor(float(sigW[c])))
        self.register_buffer('E_mean', torch.as_tensor(float(E_mean)))
        self.register_buffer('E_std', torch.as_tensor(float(E_std)))

    def _matrix(self, X, *shape):
        if self.is_complex:
            X = X.view(-1, *shape, 2)
            return torch.complex(X[..., 0], X[..., 1])
        return X.view(-1, *shape)

    def forward(self, x):
        h = self.body(x)
        E = self.E_mean + self.E_std * self.head_E(h)[:, 0]
        out = []
        for c, (L, M) in enumerate(zip(self.Ls, self.Ms)):
            A = self._matrix(self.head_inf[c](h), L, L)
            S0 = getattr(self, f'sinf0_{c}')
            if self.is_complex: S0 = torch.complex(S0[..., 0], S0[..., 1])
            sinf = S0 + 0.5 * (A + A.mH)
            s = getattr(self, f'anchors_{c}') + getattr(self, f'scale_{c}') * self.head_s[c](h)
            W = getattr(self, f'sigW_{c}') * self._matrix(self.head_W[c](h), M, L)
            out.append((sinf, s, W))
        return E, out


####################################################################################################
# surrogate

class LehmannSurrogate:
    """
    Neural-network surrogate of the ED solution of a cluster model (learns the self-energy, see the module
    documentation).

    :param cluster_model CM: the pyqcm cluster model
    :param {str: float or (float, float)} parameters: values of the operators of the model. A float
        is a fixed value, a 2-tuple (min, max) a range in which the parameter varies (these are the
        inputs of the network). Operators not listed have the value zero
    :param str sectors: target Hilbert space sectors of the ED (e.g. 'R0:N4:S0'; several sectors
        separated by '/')
    :param n_poles: number of poles of the self-energy in each block: an int (the same for all blocks), a
        list (one per block, in the order of self.channels), or None: set from the training data (1.5 times
        the 90th percentile of the number of ED poles of G carrying a non-negligible weight, minus the
        number of cluster and bath orbitals of the block)
    :param (int) hidden: widths of the hidden layers
    :param bool complex_amplitudes: if None, determined from the ED data
    :param str device: torch device
    :param int seed: random seed (network initialization, sampling)
    :param bool fallback: when used as a solver (attach()), if True, systems whose parameters fall outside
        the training domain are solved by ED; if False, an exception is raised
    :param float extrapolate: fraction of the range of each varying parameter by which the network may be
        used beyond the training box when used as a solver

    :ivar channels: list of (spin_down, r) for the blocks learned (irrep r)
    :ivar int n_injected: number of times the network replaced the ED (as a solver)
    :ivar int n_fallback: number of times the ED was used because the parameters were outside the domain
    """

    def __init__(self, CM, parameters, sectors, n_poles=None, hidden=(128, 128, 128),
                 complex_amplitudes=None, device='cpu', seed=0, fallback=True, extrapolate=0.0):
        self.CM = CM
        self.sectors = sectors
        self.fixed = {}
        self.ranges = {}
        for name, v in parameters.items():
            try:
                qcm.matrix_elements(CM.name, name)
            except Exception:
                raise ValueError(f"'{name}' is not an operator of the cluster model '{CM.name}'")
            if isinstance(v, (tuple, list)):
                if len(v) != 2 or not v[0] < v[1]:
                    raise ValueError(f"the range of '{name}' must be a 2-tuple (min, max) with min < max")
                self.ranges[name] = (float(v[0]), float(v[1]))
            else:
                self.fixed[name] = float(v)
        if len(self.ranges) == 0:
            raise ValueError('at least one parameter must vary, i.e. be given as a range (min, max)')
        self.names = list(self.ranges)
        self.lo = np.array([self.ranges[x][0] for x in self.names])
        self.hi = np.array([self.ranges[x][1] for x in self.names])
        self.n_poles = n_poles
        self.hidden = tuple(hidden)
        self.complex_amplitudes = complex_amplitudes
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.fallback = fallback
        self.extrapolate = extrapolate
        self.net = None
        self.history = []
        self.channels = None  # set by the first ED
        self.n_injected, self.n_fallback = 0, 0
        self._warned = set()
        # training data
        self.P = np.zeros((0, len(self.names)))  # parameters of the samples
        self.E = []                               # ground state energies
        self.data = []                            # for each sample, list over channels of (w, Q, h, e, Theta)
        if pyqcm.get_global_parameter('GF_method') not in ('L', b'L', ord('L')):
            raise ValueError("the global parameter GF_method must be 'L' (Lehmann representation from ED)")

    # -----------------------------------------------------------------------------------------------
    def values(self, p):
        """dict of operator values from an array of varying parameters (in the order of self.names)"""
        v = dict(self.fixed)
        v.update({x: float(p[i]) for i, x in enumerate(self.names)})
        return v

    def normalize(self, P):
        """maps the parameters onto [-1, 1]"""
        return 2.0 * (np.atleast_2d(P) - self.lo) / (self.hi - self.lo) - 1.0

    def _as_array(self, values):
        """array (N x n_param) of varying parameters from a dict or a list of dicts"""
        if isinstance(values, dict): values = [values]
        P = []
        for v in values:
            missing = [x for x in self.names if x not in v]
            if missing: raise ValueError(f'missing values for the parameters {missing}')
            P.append([v[x] for x in self.names])
        return np.array(P, dtype=float)

    # -----------------------------------------------------------------------------------------------
    def _set_structure(self, mixing):
        """block structure of the Green function, from the ED instance just solved"""
        S, dims, nm = qcm.symmetry_basis(ED_LABEL)
        self.S, self.dims, self.n_mixed, self.mixing = np.asarray(S), list(dims), int(nm), int(mixing)
        self.T = block_transforms(self.S, self.dims, self.n_mixed)
        spins = (False, True) if mixing & UP_DOWN else (False,)
        self.channels = [(sd, r) for sd in spins for r in range(len(dims)) if dims[r] > 0]
        self.Ls = [self.n_mixed * self.dims[r] for (sd, r) in self.channels]

    def _one_body_channels(self, label):
        """for each channel, (h_r, e_r, Theta_r) in the basis of symmetric orbitals, from an ED instance"""
        ob = {sd: one_body(label, sd) for sd in set(sd for sd, r in self.channels)}
        out = []
        for sd, r in self.channels:
            h, e, Th = ob[sd]
            T = self.T[r]
            hr = _real_if_close(T.conj() @ h @ T.T)
            Thr = Th @ T.conj().T
            keep = np.sum(np.abs(Thr)**2, axis=1) > 1e-12
            out.append((hr, e[keep], _real_if_close(Thr[keep])))
        return out

    def _channel_data(self, up, down, ob):
        """list over channels of (w, Q, h, e, Theta), poles of G of negligible weight discarded"""
        out = []
        for (sd, r), (h, e, Th) in zip(self.channels, ob):
            w, Q = (down if sd else up)[r]
            keep = np.sum(np.abs(Q)**2, axis=1) > 1e-12
            out.append((w[keep], Q[keep], h, e, Th))
        return out

    def _one_body_values(self, values):
        """one-body data of each channel for given values of the varying parameters (ED instance, no solve)"""
        v = dict(self.fixed)
        v.update(values)
        self.CM.new_model_instance(v, self.sectors, ED_LABEL)
        return self._one_body_channels(ED_LABEL)

    def ED(self, values):
        """
        ED solution for given values of the varying parameters (dict); the fixed parameters are added.

        :returns: (E, blocks, blocks_down): ground state energy, list over irreps of (w, Q), same for spin
            down (None if spin up and down are not distinct)
        """
        v = dict(self.fixed)
        v.update(values)
        E, sec, up, down, mixing = ed_blocks(self.CM, v, self.sectors)
        return E, up, down

    # -----------------------------------------------------------------------------------------------
    def add_samples(self, P, verb=True):
        """
        Adds training samples: ED on the given points of the parameter space.

        :param P: array (N x n_param) of values of the varying parameters (in the order of self.names),
            or list of dicts
        :param bool verb: if True, prints the progress
        """
        if isinstance(P, (dict, list)) and len(P) and isinstance(P[0] if isinstance(P, list) else P, dict):
            P = self._as_array(P)
        P = np.atleast_2d(np.asarray(P, dtype=float))
        t0 = time.time()
        for i, p in enumerate(P):
            E, sec, up, down, mixing = ed_blocks(self.CM, self.values(p), self.sectors)
            if self.channels is None:
                self._set_structure(mixing)
            elif mixing != self.mixing:
                raise ValueError(f'the mixing state of the ED solution changed ({self.mixing} -> {mixing}) '
                                 f'at {self.values(p)}: check the target sectors')
            self.E.append(float(E))
            self.data.append(self._channel_data(up, down, self._one_body_channels(ED_LABEL)))
            if verb and (i+1) % max(1, len(P)//10) == 0:
                print(f'ED: {i+1}/{len(P)} samples ({time.time()-t0:.1f} s)')
        self.P = np.vstack((self.P, P))

    def generate(self, n, verb=True):
        """
        Adds n training samples drawn uniformly in the parameter box.
        """
        P = self.lo + (self.hi - self.lo) * self.rng.random((n, len(self.names)))
        self.add_samples(P, verb)

    # -----------------------------------------------------------------------------------------------
    def _padded_targets(self):
        """for each channel, padded tensors (w, Q, h, e, Theta) of all samples"""
        dtype = complex if self.is_complex else float
        out = []
        N = len(self.data)
        for c, L in enumerate(self.Ls):
            M = max(len(d[c][0]) for d in self.data)
            nb = max(len(d[c][3]) for d in self.data)
            W, Q = np.zeros((N, M)), np.zeros((N, M, L), dtype=dtype)
            H = np.zeros((N, L, L), dtype=dtype)
            e, Th = np.zeros((N, nb)), np.zeros((N, nb, L), dtype=dtype)
            for k, d in enumerate(self.data):
                w, q, h, eb, th = d[c]
                W[k, :len(w)] = w
                Q[k, :len(w)] = q if self.is_complex else q.real
                H[k] = h if self.is_complex else np.real(h)
                e[k, :len(eb)] = eb
                Th[k, :len(eb)] = th if self.is_complex else np.real(th)
            out.append(tuple(torch.as_tensor(x, device=self.device) for x in (W, Q, H, e, Th)))
        return out

    def _sigma_ED(self, d, z):
        """exact self-energy of a sample in one channel, z - h - Gamma - G^{-1} (numpy)"""
        w, Q, h, e, Th = d
        G = lehmann_np(w, Q, z)
        return z[:, None, None] * np.eye(h.shape[0]) - h - lehmann_np(e, Th, z) - np.linalg.inv(G)

    def _build_net(self, eta):
        """builds the network from the training data (number of poles, anchors, scales of each block)"""
        nc = len(self.channels)
        if self.complex_amplitudes is None:
            self.is_complex = any(np.abs(np.imag(x)).max(initial=0) > 1e-12 for d in self.data
                                  for ch in d for x in (ch[1], ch[2], ch[4]))
        else:
            self.is_complex = bool(self.complex_amplitudes)
        allw = np.concatenate([ch[0] for d in self.data for ch in d])
        self.wmin, self.wmax = float(allw.min()), float(allw.max())
        if self.n_poles is None:
            Ms = []
            for c, L in enumerate(self.Ls):
                counts = [np.sum(np.sum(np.abs(d[c][1])**2, axis=1) > 1e-4) for d in self.data]
                nb = np.median([len(d[c][3]) for d in self.data])
                Ms.append(int(max(2*L, np.ceil(1.5 * np.percentile(counts, 90)) - L - nb)))
        elif np.ndim(self.n_poles) == 0:
            Ms = [max(int(self.n_poles), 1) for L in self.Ls]
        else:
            if len(self.n_poles) != nc:
                raise ValueError(f'n_poles must have {nc} elements (one per block {self.channels})')
            Ms = [max(int(m), 1) for m in self.n_poles]
        self.Ms = Ms

        # initialization from the exact self-energies of (a subset of) the training set:
        #   * Sigma_inf = M1 - h, M1 being the first moment of G;
        #   * total weight of the poles of Sigma = M2 - M1^2 - Theta^T Theta^* (M2: second moment of G);
        #   * anchors of the poles: quantiles of the spectral weight -Tr Im Sigma(w + i eta')
        sub = self.rng.permutation(len(self.data))[:300]
        span = self.wmax - self.wmin + 1e-12
        wg = np.linspace(self.wmin - 0.1*span, self.wmax + 0.1*span, 400)
        eta_a = max(eta, 0.02*span)
        anchors, scales, sinf0, sigW = [], [], [], []
        for c, (L, M) in enumerate(zip(self.Ls, Ms)):
            sinf, msig = [], []
            dens = np.zeros(len(wg))
            for k in sub:
                w, Q, h, e, Th = self.data[k][c]
                M1 = Q.T @ np.diag(w) @ Q.conj()
                M2 = Q.T @ np.diag(w**2) @ Q.conj()
                sinf.append(M1 - h)
                msig.append(np.trace(M2 - M1 @ M1 - Th.T @ Th.conj()).real)
                Sig = self._sigma_ED(self.data[k][c], wg + 1j*eta_a)
                dens += np.maximum(-np.trace(Sig, axis1=1, axis2=2).imag, 0.0)
            S0 = np.mean(sinf, axis=0)
            sinf0.append(S0 if self.is_complex else S0.real)
            sigW.append(np.sqrt(max(np.mean(msig), 1e-8) / (M * L)))
            cw = np.cumsum(dens) + 1e-12 * np.arange(1, len(wg)+1)
            cw /= cw[-1]
            a = np.interp((np.arange(M) + 0.5) / M, cw, wg)
            spacing = np.gradient(a) if M > 1 else np.array([1.0])
            anchors.append(a)
            scales.append(np.maximum(np.abs(spacing), 1e-2 * span))
        E = np.array(self.E)
        self.net = SelfEnergyNet(len(self.names), self.Ls, Ms, self.hidden, anchors, scales, sinf0, sigW,
                                 self.is_complex, E.mean(), max(E.std(), 1e-6))
        self.net.to(self.device, dtype=torch.float64)

    # -----------------------------------------------------------------------------------------------
    def train(self, epochs=500, batch_size=64, lr=1e-3, val_fraction=0.1, eta=0.1, n_matsubara=48,
              n_real=128, real_weight=1.0, sigma_weight=1.0, energy_weight=1.0, verb=50):
        """
        Trains the network on the ED samples.

        :param int epochs: number of passes through the training set
        :param int batch_size: number of samples per optimization step
        :param float lr: initial learning rate (Adam, with cosine decay)
        :param float val_fraction: fraction of the samples kept for validation
        :param float eta: broadening of the real-frequency part of the loss
        :param int n_matsubara: number of imaginary frequencies (logarithmic grid)
        :param int n_real: number of real frequencies (drawn at random at each step)
        :param float real_weight: weight of the real-frequency part of the loss
        :param float sigma_weight: weight of the self-energy part of the loss (imaginary axis, relative to the
            mean squared self-energy of the training set)
        :param float energy_weight: weight of the ground-state energy part of the loss (relative to the
            standard deviation of the energy over the training set)
        :param int verb: prints the losses every verb epochs (0: never)
        :returns: the list of (epoch, training loss, validation loss, (relative validation error of G on
            the imaginary axis, on the real axis, of Sigma on the imaginary axis, mean absolute error on the
            ground state energy))
        """
        if len(self.data) == 0: raise ValueError('no training data: call generate() or add_samples() first')
        if self.net is None: self._build_net(eta)
        self.eta = eta
        N = len(self.data)
        perm = self.rng.permutation(N)
        n_val = max(1, int(val_fraction * N)) if N > 1 else 0
        val_idx, train_idx = perm[:n_val], perm[n_val:]
        X = torch.as_tensor(self.normalize(self.P), device=self.device)
        Et = torch.as_tensor(np.array(self.E), device=self.device)
        targets = self._padded_targets()
        E_std = self.net.E_std

        Emax = max(abs(self.wmin), abs(self.wmax), 1e-3)
        z_mats = 1j * torch.as_tensor(np.geomspace(1e-2 * Emax, 1e2 * Emax, n_matsubara), device=self.device)
        w_lo, w_hi = self.wmin - 3*eta, self.wmax + 3*eta

        def exact(idx, z):
            """exact (Sigma, G) of the samples idx, for each channel"""
            out = []
            for (Wt, Qt, H, e, Th) in targets:
                G = lehmann_gf(Wt[idx], Qt[idx], z)
                L = H.shape[-1]
                I = torch.eye(L, dtype=z.dtype, device=z.device)
                Sig = z[None, :, None, None]*I - H[idx].to(z.dtype)[:, None] - lehmann_gf(e[idx], Th[idx], z) - torch.linalg.inv(G)
                out.append((Sig, G))
            return out

        # scale of the self-energy on the imaginary axis
        with torch.no_grad():
            s2 = 0.0
            for b in range(0, len(train_idx), 256):
                idx = train_idx[b:b+256]
                s2 += sum(S_.abs().pow(2).sum((-1, -2)).mean(-1).sum().item() for S_, G_ in exact(idx, z_mats))
            s2 = max(s2 / len(train_idx), 1e-12)

        def predicted(idx, z):
            E, out = self.net(X[idx])
            res = []
            for (sinf, s, W), (Wt, Qt, H, e, Th) in zip(out, targets):
                res.append(sigma_gf(z, H[idx], e[idx], Th[idx], sinf, s, W))
            return E, res

        def loss_fn(idx, z_real):
            E, pm = predicted(idx, z_mats)
            _, pr = predicted(idx, z_real)
            em, er = exact(idx, z_mats), exact(idx, z_real)
            lm = sum((G - Gt).abs().pow(2).sum((-1, -2)).mean() for (S_, G), (St, Gt) in zip(pm, em))
            ls = sum((S_ - St).abs().pow(2).sum((-1, -2)).mean() for (S_, G), (St, Gt) in zip(pm, em)) / s2
            lr_ = (eta**2) * sum((G - Gt).abs().pow(2).sum((-1, -2)).mean() for (S_, G), (St, Gt) in zip(pr, er))
            le = ((E - Et[idx]) / E_std).pow(2).mean()
            return lm + real_weight * lr_ + sigma_weight * ls + energy_weight * le

        def rel_error(idx):
            """relative errors of G (imaginary and real axes) and of Sigma (imaginary axis), error on E"""
            with torch.no_grad():
                zr = torch.as_tensor(np.linspace(w_lo, w_hi, 400) + 1j*eta, device=self.device)
                err = []
                E = None
                for z in (z_mats, zr):
                    E, p = predicted(idx, z)
                    q = exact(idx, z)
                    num = sum((G - Gt).abs().pow(2).sum((1, 2, 3)) for (S_, G), (St, Gt) in zip(p, q))
                    den = sum(Gt.abs().pow(2).sum((1, 2, 3)) for (St, Gt) in q)
                    err.append((num / den).sqrt().mean().item())
                    if z is z_mats:
                        num = sum((S_ - St).abs().pow(2).sum((1, 2, 3)) for (S_, G), (St, Gt) in zip(p, q))
                        den = sum(St.abs().pow(2).sum((1, 2, 3)) for (St, Gt) in q)
                        err_sigma = (num / den).sqrt().mean().item()
                err.append(err_sigma)
                err.append((E - Et[idx]).abs().mean().item())
                return tuple(err)

        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        steps = epochs * max(1, int(np.ceil(len(train_idx) / batch_size)))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        best, best_state = np.inf, None
        t0 = time.time()
        for epoch in range(1, epochs+1):
            self.net.train()
            sh = self.rng.permutation(train_idx)
            tot = 0.0
            for b in range(0, len(sh), batch_size):
                idx = sh[b:b+batch_size]
                z_real = torch.as_tensor(w_lo + (w_hi - w_lo)*self.rng.random(n_real) + 1j*eta, device=self.device)
                loss = loss_fn(idx, z_real)
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                tot += loss.item() * len(idx)
            tot /= len(train_idx)
            if n_val:
                self.net.eval()
                with torch.no_grad():
                    zr = torch.as_tensor(np.linspace(w_lo, w_hi, n_real) + 1j*eta, device=self.device)
                    vl = loss_fn(val_idx, zr).item()
            else:
                vl = tot
            if vl < best:
                best = vl
                best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
            if verb and (epoch % verb == 0 or epoch == epochs):
                rel = rel_error(val_idx if n_val else train_idx)
                self.history.append((epoch, tot, vl, rel))
                print(f'epoch {epoch:5d}: training loss = {tot:.3e}, validation loss = {vl:.3e}, '
                      f'validation errors: G (relative) imaginary axis {rel[0]:.2e}, real axis {rel[1]:.2e}, '
                      f'Sigma (relative) {rel[2]:.2e}, E0 {rel[3]:.2e}  ({time.time()-t0:.0f} s)')
        self.net.load_state_dict(best_state)
        self.net.eval()
        return self.history

    # -----------------------------------------------------------------------------------------------
    def _forward(self, values):
        """energy and list over channels of (Sigma_inf, s, W) for a single dict of values, as numpy arrays"""
        X = torch.as_tensor(self.normalize(self._as_array(values)), device=self.device)
        self.net.eval()
        with torch.no_grad():
            E, out = self.net(X)
        return float(E[0]), [tuple(x[0].cpu().numpy() for x in o) for o in out]

    def predict_sigma(self, values):
        """
        Self-energy predicted by the network, in the basis of symmetric orbitals.

        :param dict values: values of the varying parameters
        :returns: (E, list over channels of (Sigma_inf, s, W)), the self-energy of channel c being
            Sigma[a,b](z) = Sigma_inf[a,b] + sum_n W[n,a] conj(W[n,b]) / (z - s[n])
        """
        return self._forward(values)

    def predict_blocks(self, values, ob=None):
        """
        Ground state energy and Lehmann representation of G predicted by the network, in the basis of
        symmetric orbitals (the format of qcm.qmatrix_blocks() and of model_instance.set_qmatrix()).

        :param dict values: values of the varying parameters
        :param ob: (optional) one-body data of each channel (h, e, Theta), from the ED instance to which the
            result is destined; computed from values if None
        :returns: (E, blocks, blocks_down): energy, list over all irreps r of (w_r, V_r) (empty arrays for
            irreps without symmetric orbitals), same for spin down (None if spin up and down are not distinct)
        """
        if ob is None: ob = self._one_body_values(values)
        E, sig = self._forward(values)
        g = len(self.dims)
        empty = (np.zeros(0), np.zeros((0, 0)))
        up = [empty] * g
        down = [empty] * g if self.mixing & UP_DOWN else None
        for (sd, r), (h, e, Th), (sinf, s, W) in zip(self.channels, ob, sig):
            wq = lehmann_from_sigma(h, e, Th, sinf, s, W)
            if sd: down[r] = wq
            else: up[r] = wq
        return E, up, down

    def predict_energy(self, values):
        """ground state energy predicted by the network"""
        return self._forward(values)[0]

    def _spin(self, up, down, spin_down):
        if spin_down:
            if down is None: raise ValueError('spin_down=True impossible: spin up and down are not distinct')
            return down
        return up

    def predict(self, values, spin_down=False):
        """
        Lehmann representation of G predicted by the network, in the site basis.

        :param dict values: values of the varying parameters
        :param bool spin_down: if True, the spin-down part (only if spin up and down are distinct)
        :returns: (w, V), sorted by increasing w, such that G[a,b](z) = sum_n V[n,a] conj(V[n,b]) / (z - w[n])
        """
        E, up, down = self.predict_blocks(values)
        w, V = blocks_to_site(self._spin(up, down, spin_down), self.T)
        order = np.argsort(w)
        return w[order], _real_if_close(V[order])

    def Green_function(self, values, z, spin_down=False):
        """
        Green function predicted by the network (site basis).

        :param dict values: values of the varying parameters
        :param z: array of complex frequencies
        :param bool spin_down: if True, the spin-down part
        :returns: array (len(z), L, L)
        """
        w, V = self.predict(values, spin_down)
        return lehmann_np(w, V, z)

    def Green_function_ED(self, values, z, spin_down=False):
        """Green function from ED (same conventions as Green_function())"""
        E, up, down = self.ED(values)
        return lehmann_np(*blocks_to_site(self._spin(up, down, spin_down), self.T), z)

    def self_energy(self, values, z, spin_down=False):
        """
        Self-energy predicted by the network (site basis).

        :param dict values: values of the varying parameters
        :param z: array of complex frequencies
        :param bool spin_down: if True, the spin-down part
        :returns: array (len(z), L, L)
        """
        z = np.atleast_1d(z)
        E, sig = self._forward(values)
        blocks = [None] * len(self.dims)
        for (sd, r), (sinf, s, W) in zip(self.channels, sig):
            if sd == spin_down:
                blocks[r] = sinf[None] + lehmann_np(s, W, z)
        if all(b is None for b in blocks):
            raise ValueError('spin_down=True impossible: spin up and down are not distinct')
        return matrix_to_site(blocks, self.T)

    def self_energy_ED(self, values, z, spin_down=False):
        """Self-energy from ED (same conventions as self_energy())"""
        z = np.atleast_1d(z)
        E, up, down = self.ED(values)
        ob = self._one_body_channels(ED_LABEL)
        B = self._spin(up, down, spin_down)
        blocks = [None] * len(self.dims)
        for (sd, r), (h, e, Th) in zip(self.channels, ob):
            if sd == spin_down:
                blocks[r] = self._sigma_ED((B[r][0], B[r][1], h, e, Th), z)
        return matrix_to_site(blocks, self.T)

    # -----------------------------------------------------------------------------------------------
    def compare(self, values, w=None, eta=None, orbs=None, trace=False, offset=None, spin_down=False,
                file=None, plt_ax=None):
        """
        Compares the spectral functions A(w) = -Im G(w + i eta)/pi from ED (solid) and from the
        network (dashed), for the diagonal elements of the Green function (site basis).

        :param dict values: values of the varying parameters
        :param w: the frequency range is from -w to w if w is a float, (w[0], w[1]) if w is a tuple,
            or an explicit array of real frequencies. Default: the range of the poles of non-negligible
            weight of this instance, with a margin
        :param float eta: Lorentzian broadening (default: that of the training)
        :param [int] orbs: orbitals to plot (starting at 1); all of them if None
        :param bool trace: if True, plots the trace instead of the diagonal elements
        :param float offset: vertical offset between successive orbitals
        :param bool spin_down: if True, the spin-down part
        :param str file: if not None, saves the plot in a file with that name
        :param matplotlib.axes.Axes plt_ax: optional matplotlib axis
        :returns: (w, A_ED, A_net, relative error of G on the real axis, E_ED, E_net)
        """
        if eta is None: eta = getattr(self, 'eta', 0.1)
        E_ED, up, down = self.ED(values)
        We, Qe = blocks_to_site(self._spin(up, down, spin_down), self.T)
        if w is None:
            # window containing the poles of non-negligible weight of this instance
            q = np.sum(np.abs(Qe)**2, axis=1)
            Ws = We[q > 1e-3 * q.max()]
            w = (Ws.min() - 1.0 - 5*eta, Ws.max() + 1.0 + 5*eta)
        z = pyqcm.frequency_array(w, eta)
        G, Gn = lehmann_np(We, Qe, z), self.Green_function(values, z, spin_down)
        E_net = self.predict_energy(values)
        err = np.linalg.norm(G - Gn) / np.linalg.norm(G)
        if trace:
            A = -np.trace(G, axis1=1, axis2=2).imag[:, None] / np.pi
            An = -np.trace(Gn, axis1=1, axis2=2).imag[:, None] / np.pi
            labels = ['Tr']
        else:
            O = range(G.shape[1]) if orbs is None else [o-1 for o in orbs]
            A = np.array([-G[:, o, o].imag / np.pi for o in O]).T
            An = np.array([-Gn[:, o, o].imag / np.pi for o in O]).T
            labels = [str(o+1) for o in O]
        if offset is None: offset = 1.1 * np.max(A)

        ax = plt_ax
        if ax is None:
            plt.figure()
            plt.gcf().set_size_inches(13.5/2.54, 9/2.54)
            ax = plt.gca()
        wr = z.real
        for j in range(A.shape[1]):
            ax.plot(wr, A[:, j] + offset*j, '-', lw=0.8, color='k', label='ED' if j == 0 else None)
            ax.plot(wr, An[:, j] + offset*j, '--', lw=0.8, color='r', label='network' if j == 0 else None)
        ax.set_yticks(offset * np.arange(A.shape[1]), labels)
        ax.set_xlim(wr[0], wr[-1])
        ax.set_xlabel(r'$\omega$')
        ax.axvline(0, ls='solid', lw=0.5)
        ax.legend(fontsize=6)
        ax.set_title(', '.join(f'{x} = {values[x]:.3g}' for x in self.names)
                     + '\n' + rf'$\eta$ = {eta:g}, relative error = {err:.1e}, '
                     + rf'$E_0$ = {E_ED:.4f} (ED), {E_net:.4f} (network)', fontsize=7)
        if plt_ax is None:
            if file is not None:
                plt.savefig(file)
                plt.close()
            else:
                plt.show()
        return wr, A, An, err, E_ED, E_net

    # -----------------------------------------------------------------------------------------------
    # use as a solver in lattice computations

    def domain_values(self, values, tol=1e-8):
        """
        Checks whether a set of operator values (e.g. those of a cluster in a lattice model instance) is
        within the domain of the network.

        :param {str: float} values: values of the operators of the cluster model (missing ones are zero)
        :param float tol: tolerance on the fixed parameters and on the boundaries of the ranges
        :returns: (dict of values of the varying parameters, None) if within the domain,
            (None, reason) otherwise
        """
        for k, x in values.items():
            if k not in self.ranges and k not in self.fixed and abs(x) > tol:
                return None, f"the operator '{k}' (= {x:g}) is not a parameter of the surrogate"
        for k, f in self.fixed.items():
            if abs(values.get(k, 0.0) - f) > tol:
                return None, f"'{k}' = {values.get(k, 0.0):g} instead of the fixed value {f:g}"
        v = {}
        for i, k in enumerate(self.names):
            x = values.get(k, 0.0)
            m = self.extrapolate * (self.hi[i] - self.lo[i]) + tol
            if x < self.lo[i] - m or x > self.hi[i] + m:
                return None, f"'{k}' = {x:g} outside the range [{self.lo[i]:g}, {self.hi[i]:g}]"
            v[k] = x
        return v, None

    def _warn(self, msg, key=None):
        """prints msg once for each key (default: the message itself)"""
        key = msg if key is None else key
        if key not in self._warned:
            self._warned.add(key)
            print('LehmannSurrogate: ' + msg)

    def inject(self, I, sys=0):
        """
        Sets the Green function and ground state energy of system sys of the lattice model instance I from
        the network (called by pyqcm.model_instance when the surrogate is attached; see attach()).

        :param pyqcm.model_instance I: the lattice model instance (just created, not yet solved)
        :param int sys: label of the system
        :returns: True if the network was used, False if the parameters are outside its domain (fallback on ED)
        """
        if self.net is None: raise RuntimeError('the surrogate has not been trained')
        lab = I.label * I.model.nsys + sys
        vals, name = qcm.parametersC(lab)
        if name != self.CM.name:
            raise ValueError(f"system {sys} uses the cluster model '{name}', not '{self.CM.name}'")
        sec = getattr(I.model, 'target_sectors', None)
        if sec is not None and len(sec) == I.model.nsys and sec[sys] != self.sectors:
            self._warn(f"system {sys}: target sectors '{sec[sys]}' differ from those of the training ('{self.sectors}')", key='sectors')
        v, reason = self.domain_values(vals)
        if v is None:
            if not self.fallback:
                raise ValueError(f'parameters outside the domain of the surrogate: {reason}')
            self._warn(f'parameters outside the domain of the network ({reason}): ED is used instead '
                       f'(this message is printed once)', key='domain')
            self.n_fallback += 1
            return False
        mixing = qcm.mixingC(lab)
        if mixing != self.mixing:
            raise ValueError(f'the mixing state of system {sys} ({mixing}) differs from that of the training ({self.mixing})')
        # the one-body matrices are those of the instance itself (no diagonalization needed)
        E, up, down = self.predict_blocks(v, ob=self._one_body_channels(lab))
        I.set_qmatrix(E, up, down, sys=sys)
        self.n_injected += 1
        return True

    def attach(self):
        """Replaces the ED of the cluster model by the network in the lattice model instances created afterwards"""
        pyqcm.set_surrogate(self.CM, self)

    def detach(self):
        """Restores the ED of the cluster model"""
        if pyqcm.surrogates.get(self.CM.name) is self:
            pyqcm.set_surrogate(self.CM, None)

    # -----------------------------------------------------------------------------------------------
    def save(self, file, save_data=True):
        """
        Saves the trained surrogate (and optionally its training data, to continue training later).

        :param str file: name of the file
        :param bool save_data: if True, the ED training data are saved as well
        """
        d = {
            'version': VERSION,
            'cluster_model': self.CM.name, 'sectors': self.sectors, 'fixed': self.fixed,
            'ranges': self.ranges, 'n_poles': self.n_poles, 'Ms': self.Ms, 'hidden': self.hidden,
            'is_complex': self.is_complex, 'wmin': self.wmin, 'wmax': self.wmax,
            'S': self.S, 'dims': self.dims, 'n_mixed': self.n_mixed, 'mixing': self.mixing,
            'channels': self.channels, 'Ls': self.Ls,
            'fallback': self.fallback, 'extrapolate': self.extrapolate,
            'eta': getattr(self, 'eta', 0.1), 'history': self.history,
            'state': self.net.state_dict(),
        }
        if save_data:
            d['P'], d['E'], d['data'] = self.P, self.E, self.data
        torch.save(d, file)

    @classmethod
    def load(cls, file, CM, device='cpu'):
        """
        Loads a surrogate saved by save().

        :param str file: name of the file
        :param cluster_model CM: the cluster model (needed for comparisons with ED, further training and
            use as a solver)
        :param str device: torch device
        :returns: the surrogate
        """
        d = torch.load(file, map_location=device, weights_only=False)
        if d.get('version', 1) < VERSION:
            raise ValueError(f'{file} was saved by an older version of lehmann_net (the network learned the Green '
                             f'function instead of the self-energy): retrain it')
        if d['cluster_model'] != CM.name:
            print(f"WARNING: the surrogate was trained on the cluster model '{d['cluster_model']}', not '{CM.name}'")
        params = dict(d['fixed'])
        params.update(d['ranges'])
        S = cls(CM, params, d['sectors'], n_poles=d['n_poles'], hidden=d['hidden'],
                complex_amplitudes=d['is_complex'], device=device, fallback=d['fallback'],
                extrapolate=d['extrapolate'])
        S.is_complex, S.wmin, S.wmax, S.eta = d['is_complex'], d['wmin'], d['wmax'], d['eta']
        S.S, S.dims, S.n_mixed, S.mixing = d['S'], d['dims'], d['n_mixed'], d['mixing']
        S.channels, S.Ls, S.Ms = d['channels'], d['Ls'], d['Ms']
        S.T = block_transforms(S.S, S.dims, S.n_mixed)
        S.history = d['history']
        st = d['state']
        nc = len(S.channels)
        S.net = SelfEnergyNet(len(S.names), S.Ls, S.Ms, S.hidden,
                              [st[f'anchors_{c}'] for c in range(nc)], [st[f'scale_{c}'] for c in range(nc)],
                              [st[f'sinf0_{c}'] for c in range(nc)], [st[f'sigW_{c}'] for c in range(nc)],
                              S.is_complex)
        S.net.to(S.device, dtype=torch.float64)
        S.net.load_state_dict(st)
        S.net.eval()
        if 'P' in d:
            S.P, S.E, S.data = d['P'], d['E'], d['data']
        return S


####################################################################################################

def strip_training_data(file, out=None):
    """
    Removes the ED training data from a file written by LehmannSurrogate.save(), keeping only what is
    needed to use the network (weights, parameter ranges, block structure, training history). The
    stripped surrogate can be loaded and used as before, but not trained further unless new samples
    are added.

    :param str file: name of the file
    :param str out: name of the output file (default: overwrites file)
    :returns: (size before, size after) in bytes
    """
    d = torch.load(file, map_location='cpu', weights_only=False)
    for key in ('P', 'E', 'data', 'W', 'Q'):  # 'W', 'Q': files written by the first version
        d.pop(key, None)
    out = file if out is None else out
    before = os.path.getsize(file)
    torch.save(d, out)
    return before, os.path.getsize(out)
