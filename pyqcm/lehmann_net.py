"""
Neural-network surrogate for the exact diagonalization (ED) of a pyqcm cluster model.

The network maps the parameters of a cluster model (e.g. U, mu, t, bath parameters) to the ground
state energy and to a Lehmann representation of the cluster Green function. The latter is learned
in the basis of symmetric orbitals of the cluster (see the 'generators' argument of
``pyqcm.cluster_model``), in which the Green function is block diagonal, one block per irreducible
representation r (and per spin when spin up and down are distinct):

    G_r[a,b](z) = sum_n V_r[n,a] conj(V_r[n,b]) / (z - w_r[n])        (n = 1..M_r)

(the convention of ``qcm.qmatrix_blocks()``), where, for each block,

    * the M_r pole energies w_r[n] are free outputs (initialized at anchors, i.e., weighted
      quantiles of the ED poles of that block in the training set);
    * the M_r x L_r amplitude matrix V_r is an isometry, V_r^dagger V_r = 1, which enforces the
      anticommutation sum rule (exact 1/z tail, spectral weight 1 for every orbital). The raw output
      X of the network is mapped onto an isometry by Loewdin orthonormalization,
      V = X (X^dagger X)^{-1/2}, computed during training by a Newton-Schulz iteration
      (differentiable without the instabilities of an eigendecomposition);
    * every residue is positive by construction, so the Green function is causal.

Learning the blocks separately makes the network respect the cluster symmetry exactly, reduces the
size of its outputs, and is the form in which the result is given back to the C++ code.

The loss is computed on the Green function itself, not on the poles and amplitudes, so that it is
insensitive to the ordering of the poles, to their gauge (phases) and to truncation:

    loss = sum_r [ < ||G_r,net(i w_k) - G_r,ED(i w_k)||^2 >_k + real_weight * < eta^2 ||G_r,net(w + i eta) - G_r,ED(w + i eta)||^2 >_w ]
           + energy_weight * < ((E_net - E_ED) / std(E_ED))^2 >

on a logarithmic grid of imaginary frequencies and on real frequencies (broadening eta) drawn at
random at each step. The imaginary-axis part alone does not determine the positions of the poles
(analytic continuation); the real-axis part does, at resolution eta.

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
    E, blocks, blocks_down = S.predict_blocks({'U': 4, 'mu': 2})   # energy and Lehmann blocks
    w, V = S.predict({'U': 4, 'mu': 2})               # Lehmann representation in the site basis
    G = S.Green_function({'U': 4, 'mu': 2}, z)        # array (len(z), L, L), site basis
    S.compare({'U': 4, 'mu': 2}, w=8, eta=0.1)        # spectral function: ED vs network

Replacing the ED by the network in lattice computations (CDMFT, CPT, VCA...):

    S.attach()                    # same as pyqcm.set_surrogate(CM, S)
    I = pyqcm.model_instance(model)   # the cluster Green function now comes from the network
    ...
    S.detach()

Each new lattice model instance then asks the surrogate for the Green function and ground state
energy of the systems that use the cluster model CM (through ``qcm.set_qmatrix()``) before any ED
is done. If the parameters of a system fall outside the training domain, the ED is done as usual
(fallback=True, the default) or an exception is raised (fallback=False). Instances whose Green
function comes from the network do not provide quantities that require the wavefunction (e.g. the
averages of interaction operators, which are NaN).

Import order: on macOS, pyqcm and PyTorch each bring their own OpenMP runtime. This module sets
KMP_DUPLICATE_LIB_OK=TRUE before importing torch so that both can coexist; for this to work, import
pyqcm.lehmann_net before torch (or set this environment variable yourself before starting Python).

Limitations:
    * the ED must use the Lehmann (band Lanczos) solver: global parameter GF_method = 'L' (the
      default), since the training targets come from qcm.qmatrix_blocks();
    * the ground-state sector(s) must be specified (``sectors``). If the ground state changes sector
      within the parameter box, G is discontinuous there and the errors of the network concentrate
      near these boundaries.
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


####################################################################################################
# ED and symmetric orbitals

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


def lehmann_np(w, Q, z):
    """G[k,a,c] = sum_n Q[n,a] conj(Q[n,c]) / (z_k - w[n]) (numpy)"""
    z = np.atleast_1d(z)
    return np.einsum('na,kn,nc->kac', Q, 1.0/(z[:, None] - w[None, :]), Q.conj())


####################################################################################################
# torch utilities

def lowdin(X, exact=False, n_iter=24):
    """
    Loewdin orthonormalization V = X (X^dagger X)^{-1/2} (the isometry closest to X).

    :param X: tensor (..., M, L), M >= L
    :param bool exact: if True, uses an eigendecomposition (no gradient needed, e.g. at inference).
        Otherwise, uses a coupled Newton-Schulz iteration, whose gradient is well behaved even when
        eigenvalues of X^dagger X are degenerate.
    :param int n_iter: number of Newton-Schulz iterations
    :returns: V, with V^dagger V = 1
    """
    S = X.mH @ X
    L = S.shape[-1]
    I = torch.eye(L, dtype=S.dtype, device=S.device).expand_as(S)
    # small regularization: X^dagger X must be positive definite
    tr = torch.diagonal(S, dim1=-2, dim2=-1).real.sum(-1)[..., None, None]
    S = S + (1e-14 if exact else 1e-8) * tr / L * I
    if exact:
        e, U = torch.linalg.eigh(S)
        return X @ (U @ torch.diag_embed(e.rsqrt().to(U.dtype)) @ U.mH)
    c = torch.linalg.matrix_norm(S, ord='fro')[..., None, None]
    Y, Z = S / c, I.clone()
    for _ in range(n_iter):
        T = 0.5 * (3.0 * I - Z @ Y)
        Y, Z = Y @ T, T @ Z
    return X @ (Z / torch.sqrt(c))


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


class LehmannNet(nn.Module):
    """
    Multilayer perceptron: normalized parameters -> (ground state energy, [(poles w_c, isometric amplitudes V_c)]),
    one pair (w_c, V_c) per block (channel) c of the Green function.

    :param int n_in: number of input parameters
    :param [int] Ls: dimension of each block
    :param [int] Ms: number of poles of each block
    :param (int) hidden: widths of the hidden layers
    :param anchors: list of initial positions of the poles of each block
    :param scales: list of scales of the displacements of the poles of each block
    :param bool is_complex: if True, the amplitudes are complex
    :param float E_mean: mean of the ground state energy over the training set
    :param float E_std: standard deviation of the ground state energy over the training set
    """

    def __init__(self, n_in, Ls, Ms, hidden, anchors, scales, is_complex, E_mean=0.0, E_std=1.0):
        super().__init__()
        self.Ls, self.Ms, self.is_complex = list(Ls), list(Ms), is_complex
        layers, n = [], n_in
        for h in hidden:
            layers += [nn.Linear(n, h), nn.SiLU()]
            n = h
        self.body = nn.Sequential(*layers)
        self.head_w = nn.ModuleList([nn.Linear(n, M) for M in self.Ms])
        self.head_x = nn.ModuleList([nn.Linear(n, M * L * (2 if is_complex else 1)) for L, M in zip(self.Ls, self.Ms)])
        self.head_E = nn.Linear(n, 1)
        # poles start at the anchors; amplitudes start from a random (generic, full-rank) matrix
        for hw, hx in zip(self.head_w, self.head_x):
            nn.init.zeros_(hw.weight)
            nn.init.zeros_(hw.bias)
            nn.init.normal_(hx.weight, std=1e-2)
            nn.init.normal_(hx.bias, std=1.0)
        nn.init.zeros_(self.head_E.weight)
        nn.init.zeros_(self.head_E.bias)
        for c, (a, s) in enumerate(zip(anchors, scales)):
            self.register_buffer(f'anchors_{c}', torch.as_tensor(a))
            self.register_buffer(f'scale_{c}', torch.as_tensor(s))
        self.register_buffer('E_mean', torch.as_tensor(float(E_mean)))
        self.register_buffer('E_std', torch.as_tensor(float(E_std)))

    def forward(self, x, exact=False):
        h = self.body(x)
        E = self.E_mean + self.E_std * self.head_E(h)[:, 0]
        out = []
        for c, (L, M) in enumerate(zip(self.Ls, self.Ms)):
            w = getattr(self, f'anchors_{c}') + getattr(self, f'scale_{c}') * self.head_w[c](h)
            X = self.head_x[c](h)
            if self.is_complex:
                X = X.view(-1, M, L, 2)
                X = torch.complex(X[..., 0], X[..., 1])
            else:
                X = X.view(-1, M, L)
            out.append((w, lowdin(X, exact=exact)))
        return E, out


####################################################################################################
# surrogate

class LehmannSurrogate:
    """
    Neural-network surrogate of the ED solution of a cluster model.

    :param cluster_model CM: the pyqcm cluster model
    :param {str: float or (float, float)} parameters: values of the operators of the model. A float
        is a fixed value, a 2-tuple (min, max) a range in which the parameter varies (these are the
        inputs of the network). Operators not listed have the value zero
    :param str sectors: target Hilbert space sectors of the ED (e.g. 'R0:N4:S0'; several sectors
        separated by '/')
    :param n_poles: number of poles of each block of the Green function: an int (the same for all blocks),
        a list (one per block, in the order of self.channels), or None: set from the training data to the
        1.5 times the 90th percentile of the number of ED poles carrying a non-negligible weight in each block
    :param (int) hidden: widths of the hidden layers
    :param bool complex_amplitudes: if None, determined from the ED data
    :param str device: torch device
    :param int seed: random seed (network initialization, sampling)
    :param bool fallback: when used as a solver (attach()), if True, systems whose parameters fall outside
        the training domain are solved by ED; if False, an exception is raised
    :param float extrapolate: fraction of the range of each varying parameter by which the network may be
        used beyond the training box when used as a solver

    :ivar channels: list of (spin_down, r) for the blocks of the Green function learned (irrep r)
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
        self.data = []                            # for each sample, list over channels of (w, Q)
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

    def _channel_data(self, up, down):
        """list over channels of (w, Q), poles of negligible weight discarded"""
        out = []
        for sd, r in self.channels:
            w, Q = (down if sd else up)[r]
            keep = np.sum(np.abs(Q)**2, axis=1) > 1e-12
            out.append((w[keep], Q[keep]))
        return out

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
            self.data.append(self._channel_data(up, down))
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
        """padded ED poles and amplitudes of all samples, for each channel, as tensors"""
        dtype = complex if self.is_complex else float
        out = []
        for c, L in enumerate(self.Ls):
            M = max(len(d[c][0]) for d in self.data)
            W = np.zeros((len(self.data), M))
            Q = np.zeros((len(self.data), M, L), dtype=dtype)
            for k, d in enumerate(self.data):
                w, q = d[c]
                W[k, :len(w)] = w
                Q[k, :len(w)] = q if self.is_complex else q.real
            out.append((torch.as_tensor(W, device=self.device), torch.as_tensor(Q, device=self.device)))
        return out

    def _build_net(self):
        """builds the network from the training data (number of poles, anchors, scales of each block)"""
        nc = len(self.channels)
        if self.complex_amplitudes is None:
            self.is_complex = any(np.abs(np.imag(q)).max(initial=0) > 1e-12 for d in self.data for (w, q) in d)
        else:
            self.is_complex = bool(self.complex_amplitudes)
        if self.n_poles is None:
            Ms = []
            for c, L in enumerate(self.Ls):
                counts = [np.sum(np.sum(np.abs(d[c][1])**2, axis=1) > 1e-4) for d in self.data]
                # margin above the typical number of significant poles: the network fits better with spare
                # poles (tested on a 4-site chain: 11 -> 2.6%, 16 -> 1.4%, 22 -> 1.2% relative error of G)
                Ms.append(int(max(L, np.ceil(1.5 * np.percentile(counts, 90)))))
        elif np.ndim(self.n_poles) == 0:
            Ms = [max(int(self.n_poles), L) for L in self.Ls]
        else:
            if len(self.n_poles) != nc:
                raise ValueError(f'n_poles must have {nc} elements (one per block {self.channels})')
            Ms = [max(int(m), L) for m, L in zip(self.n_poles, self.Ls)]
        self.Ms = Ms
        anchors, scales, allw_all = [], [], []
        for c, M in enumerate(Ms):
            allw = np.concatenate([d[c][0] for d in self.data])
            allq = np.concatenate([np.sum(np.abs(d[c][1])**2, axis=1) for d in self.data])
            allw_all.append(allw)
            # anchors: weighted quantiles of the ED poles (spectral-weight distribution of the training set)
            order = np.argsort(allw)
            cw = np.cumsum(allq[order])
            cw /= cw[-1]
            a = np.interp((np.arange(M) + 0.5) / M, cw, allw[order])
            spacing = np.gradient(a) if M > 1 else np.array([1.0])
            anchors.append(a)
            scales.append(np.maximum(np.abs(spacing), 1e-2 * (allw.max() - allw.min() + 1e-12)))
        allw = np.concatenate(allw_all)
        self.wmin, self.wmax = float(allw.min()), float(allw.max())
        E = np.array(self.E)
        self.net = LehmannNet(len(self.names), self.Ls, Ms, self.hidden, anchors, scales, self.is_complex,
                              E.mean(), max(E.std(), 1e-6))
        self.net.to(self.device, dtype=torch.float64)

    # -----------------------------------------------------------------------------------------------
    def train(self, epochs=500, batch_size=64, lr=1e-3, val_fraction=0.1, eta=0.1, n_matsubara=48,
              n_real=128, real_weight=1.0, energy_weight=1.0, verb=50):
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
        :param float energy_weight: weight of the ground-state energy part of the loss (relative to the
            standard deviation of the energy over the training set)
        :param int verb: prints the losses every verb epochs (0: never)
        :returns: the list of (epoch, training loss, validation loss, (relative validation error of G on
            the imaginary axis, on the real axis, mean absolute error on the ground state energy))
        """
        if len(self.data) == 0: raise ValueError('no training data: call generate() or add_samples() first')
        if self.net is None: self._build_net()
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

        def loss_fn(idx, z_real):
            E, out = self.net(X[idx])
            lm, lr_ = 0.0, 0.0
            for (w, V), (Wt, Qt) in zip(out, targets):
                Wt, Qt = Wt[idx], Qt[idx]
                lm = lm + (lehmann_gf(w, V, z_mats) - lehmann_gf(Wt, Qt, z_mats)).abs().pow(2).sum((-1, -2)).mean()
                lr_ = lr_ + (eta**2) * (lehmann_gf(w, V, z_real) - lehmann_gf(Wt, Qt, z_real)).abs().pow(2).sum((-1, -2)).mean()
            le = ((E - Et[idx]) / E_std).pow(2).mean()
            return lm + real_weight * lr_ + energy_weight * le

        def rel_error(idx):
            """mean relative error of G on the imaginary axis and on the real axis, mean absolute error on E"""
            with torch.no_grad():
                E, out = self.net(X[idx], exact=True)
                zr = torch.as_tensor(np.linspace(w_lo, w_hi, 400) + 1j*eta, device=self.device)
                err = []
                for z in (z_mats, zr):
                    num, den = 0.0, 0.0
                    for (w, V), (Wt, Qt) in zip(out, targets):
                        G, Gt = lehmann_gf(w, V, z), lehmann_gf(Wt[idx], Qt[idx], z)
                        num = num + (G - Gt).abs().pow(2).sum((1, 2, 3))
                        den = den + Gt.abs().pow(2).sum((1, 2, 3))
                    err.append((num / den).sqrt().mean().item())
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
                      f'E0 {rel[2]:.2e}  ({time.time()-t0:.0f} s)')
        self.net.load_state_dict(best_state)
        self.net.eval()
        return self.history

    # -----------------------------------------------------------------------------------------------
    def _forward(self, values):
        """energies (B,) and list over channels of (w (B, M), V (B, M, L)), poles sorted, as numpy arrays"""
        X = torch.as_tensor(self.normalize(self._as_array(values)), device=self.device)
        self.net.eval()
        with torch.no_grad():
            E, out = self.net(X, exact=True)
        res = []
        for w, V in out:
            w, V = w.cpu().numpy(), V.cpu().numpy()
            order = np.argsort(w, axis=1)
            res.append((np.take_along_axis(w, order, axis=1), np.take_along_axis(V, order[:, :, None], axis=1)))
        return E.cpu().numpy(), res

    def predict_blocks(self, values):
        """
        Ground state energy and Lehmann representation predicted by the network, in the basis of symmetric
        orbitals (the format of qcm.qmatrix_blocks() and of model_instance.set_qmatrix()).

        :param dict values: values of the varying parameters
        :returns: (E, blocks, blocks_down): energy, list over all irreps r of (w_r, V_r) (empty arrays for
            irreps without symmetric orbitals), same for spin down (None if spin up and down are not distinct)
        """
        E, res = self._forward(values)
        g = len(self.dims)
        empty = (np.zeros(0), np.zeros((0, 0)))
        up = [empty] * g
        down = [empty] * g if self.mixing & UP_DOWN else None
        for (sd, r), (w, V) in zip(self.channels, res):
            if sd: down[r] = (w[0], V[0])
            else: up[r] = (w[0], V[0])
        return float(E[0]), up, down

    def predict_energy(self, values):
        """ground state energy predicted by the network (float for a dict, array for a list of dicts)"""
        E, _ = self._forward(values)
        return float(E[0]) if isinstance(values, dict) else E

    def _spin(self, up, down, spin_down):
        if spin_down:
            if down is None: raise ValueError('spin_down=True impossible: spin up and down are not distinct')
            return down
        return up

    def predict(self, values, spin_down=False):
        """
        Lehmann representation predicted by the network, in the site basis.

        :param dict values: values of the varying parameters
        :param bool spin_down: if True, the spin-down part (only if spin up and down are distinct)
        :returns: (w, V), sorted by increasing w, such that G[a,b](z) = sum_n V[n,a] conj(V[n,b]) / (z - w[n])
        """
        E, up, down = self.predict_blocks(values)
        w, V = blocks_to_site(self._spin(up, down, spin_down), self.T)
        order = np.argsort(w)
        w, V = w[order], V[order]
        if np.abs(V.imag).max(initial=0) < 1e-12: V = V.real
        return w, V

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

    def _warn(self, msg):
        if msg not in self._warned:
            self._warned.add(msg)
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
            self._warn(f"system {sys}: target sectors '{sec[sys]}' differ from those of the training ('{self.sectors}')")
        v, reason = self.domain_values(vals)
        if v is None:
            if not self.fallback:
                raise ValueError(f'parameters outside the domain of the surrogate: {reason}')
            self._warn(f'parameters outside the domain of the network ({reason}): ED is used instead '
                       f'(this message is printed once)')
            self.n_fallback += 1
            return False
        mixing = qcm.mixingC(lab)
        if mixing != self.mixing:
            raise ValueError(f'the mixing state of system {sys} ({mixing}) differs from that of the training ({self.mixing})')
        E, up, down = self.predict_blocks(v)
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
            'version': 2,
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
        if d.get('version', 1) < 2:
            raise ValueError(f'{file} was saved by an older version of lehmann_net (site basis): retrain it')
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
        S.net = LehmannNet(len(S.names), S.Ls, S.Ms, S.hidden, [st[f'anchors_{c}'] for c in range(nc)],
                           [st[f'scale_{c}'] for c in range(nc)], S.is_complex)
        S.net.to(S.device, dtype=torch.float64)
        S.net.load_state_dict(st)
        S.net.eval()
        if 'P' in d:
            S.P, S.E, S.data = d['P'], d['E'], d['data']
        return S
