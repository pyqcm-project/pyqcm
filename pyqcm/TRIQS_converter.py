"""
TRIQS <-> pyqcm converter layer.

This module bridges pyqcm's Green-function objects and TRIQS ``Gf``/``BlockGf``
containers.  pyqcm represents one-particle quantities as *callables* of a complex
frequency ``z`` (``cluster_Green_function``, ``cluster_self_energy``,
``hybridization_function``), backed internally by an exact Lehmann (Q-matrix)
representation.  TRIQS stores the same quantities sampled on explicit meshes
(``MeshImFreq``, ``MeshReFreq``) grouped into ``BlockGf``.  This layer reconciles
the two.

Conventions
-----------
* Lehmann form (from :meth:`pyqcm.model_instance.qmatrix`):

      G_{ab}(z) = sum_m Q[m, a] * conj(Q[m, b]) / (z - W[m])

  with poles ``W`` of shape ``(M,)`` and amplitude matrix ``Q`` of shape
  ``(M, L)`` -- rows index the poles, columns index the orbitals,
  ``L = model.dimGFC[clus]`` (note: this is the transpose of the layout stated
  in the ``qmatrix`` docstring; the indexing here matches ``fixed_qmatrix``,
  which reads orbital weights as ``|Q[:, site]|**2``).  This is exact (no
  mesh-sampling error) and yields analytic high-frequency behaviour.

* pyqcm Green functions already include the chemical potential, so the frequency
  argument is simply ``z = i*w_n`` (Matsubara) or ``z = w + i*eta`` (real axis).

* Block / Nambu structure is dictated by ``model.mixing`` (see :func:`block_layout`):

      0 -- normal              : G is (n x n), spin up == spin down
      1 -- anomalous (Nambu)   : G is (2n x 2n)
      2 -- spin-flip           : G is (2n x 2n)
      3 -- anomalous+spin-flip : G is (4n x 4n) full Nambu
      4 -- spin-asymmetric     : G is (n x n), computed twice (spin_down)

TRIQS is imported lazily so this module can be imported (and inspected) without
TRIQS installed; only the conversion functions require it.
"""

import numpy as np


# =============================================================================
# Lazy TRIQS import
# =============================================================================
def _triqs():
    """Imports and returns the TRIQS Gf symbols, with a helpful error if absent."""
    try:
        from triqs.gf import Gf, BlockGf, MeshImFreq, MeshReFreq
    except ImportError as e:  # pragma: no cover - depends on user environment
        raise ImportError(
            "TRIQS is required for pyqcm.TRIQS_converter. "
            "Install it (https://triqs.github.io) to use the conversion functions."
        ) from e
    return Gf, BlockGf, MeshImFreq, MeshReFreq


# =============================================================================
# Block / Nambu layout
# =============================================================================
def block_layout(I, clus=0):
    """
    Returns the TRIQS block structure corresponding to pyqcm's mixing state.

    :param model_instance I: a (solved) pyqcm model instance
    :param int clus: cluster label
    :returns: a list of ``(block_name, dim, spin_down)`` triples.  ``dim`` is the
        matrix dimension of the block; ``spin_down`` is the flag to pass to the
        pyqcm accessor for that block.  All blocks share ``dim = model.dimGFC[clus]``.
    """
    m = int(I.model.mixing)
    d = int(I.model.dimGFC[clus])
    if m == 0:                      # normal: up and down identical
        return [("up", d, False), ("down", d, False)]
    if m == 4:                      # spin-asymmetric: compute each spin
        return [("up", d, False), ("down", d, True)]
    if m in (1, 3):                 # (full) Nambu
        return [("nambu", d, False)]
    if m == 2:                      # spin-flip
        return [("ud", d, False)]
    raise ValueError("unknown mixing state {}".format(m))


# =============================================================================
# Mesh helpers
# =============================================================================
def mesh_to_z(mesh, eta=0.0):
    """
    Returns the array of complex frequencies ``z`` for a TRIQS mesh, in mesh order.

    For a Matsubara mesh, ``z = i*w_n``.  For a real-frequency mesh,
    ``z = w + i*eta`` (a finite ``eta`` is needed for pyqcm real-axis evaluation).

    :param mesh: a TRIQS ``MeshImFreq`` or ``MeshReFreq``
    :param float eta: real-axis broadening (ignored on a Matsubara mesh)
    :returns: ndarray(complex) of frequencies aligned with ``for w in mesh``
    """
    is_real = "ReFreq" in type(mesh).__name__ or "ReTime" in type(mesh).__name__
    z = []
    for w in mesh:
        c = complex(w)
        z.append(c.real + 1j * eta if is_real else c)
    return np.asarray(z, dtype=complex)


# =============================================================================
#  pyqcm  ->  TRIQS
# =============================================================================
def _fill_gf(mesh, sampler, dim, eta=0.0):
    """Builds a single TRIQS Gf of shape (dim, dim) from ``sampler(z) -> matrix``."""
    Gf, _, _, _ = _triqs()
    is_real = "ReFreq" in type(mesh).__name__ or "ReTime" in type(mesh).__name__
    g = Gf(mesh=mesh, target_shape=(dim, dim))
    for w in mesh:
        c = complex(w)
        z = c.real + 1j * eta if is_real else c
        g[w] = np.asarray(sampler(z), dtype=complex)
    return g


def to_blockgf(I, mesh, kind="G", clus=0, eta=0.0, from_lehmann=None):
    """
    Converts a pyqcm cluster quantity to a TRIQS ``BlockGf`` on the given mesh.

    :param model_instance I: a solved pyqcm model instance
    :param mesh: a TRIQS ``MeshImFreq`` or ``MeshReFreq``
    :param str kind: one of ``'G'`` (Green function), ``'Sigma'`` (self-energy),
        ``'hyb'`` (hybridization function)
    :param int clus: cluster label
    :param float eta: real-axis broadening (used only for a real-frequency mesh)
    :param bool from_lehmann: for ``kind='G'``, build the block exactly from the
        Q-matrix (Lehmann sum) instead of sampling.  Defaults to True for ``'G'``
        and is forced False otherwise (Sigma/hyb have no exposed Lehmann form).
    :returns: a TRIQS ``BlockGf``
    """
    _, BlockGf, _, _ = _triqs()

    if from_lehmann is None:
        from_lehmann = (kind == "G")
    if from_lehmann and kind != "G":
        raise ValueError("from_lehmann is only available for kind='G'")

    layout = block_layout(I, clus)

    # Exact Lehmann path (cluster Green function only).  qmatrix is per-system;
    # map the cluster label to its system label.
    if from_lehmann:
        sys = _sys_of_clus(I, clus)
        W, Q = I.qmatrix(sys)
        W = np.asarray(W)
        Q = np.asarray(Q)
        names, blocks = [], []
        for name, dim, _spin in layout:
            names.append(name)
            blocks.append(_lehmann_gf(mesh, W, Q, dim, eta))
        return BlockGf(name_list=names, block_list=blocks)

    # Sampling path
    def sampler_for(spin_down):
        if kind == "G":
            return lambda z: I.cluster_Green_function(z, clus=clus, spin_down=spin_down)
        if kind == "Sigma":
            return lambda z: I.cluster_self_energy(z, clus=clus, spin_down=spin_down)
        if kind == "hyb":
            return lambda z: I.hybridization_function(z, clus=clus, spin_down=spin_down)
        raise ValueError("kind must be 'G', 'Sigma' or 'hyb'")

    names, blocks = [], []
    cache = {}  # reuse identical blocks (mixing 0: up == down)
    for name, dim, spin in layout:
        if spin not in cache:
            cache[spin] = _fill_gf(mesh, sampler_for(spin), dim, eta)
        names.append(name)
        blocks.append(cache[spin].copy())
    return BlockGf(name_list=names, block_list=blocks)


def _lehmann_gf(mesh, W, Q, dim, eta=0.0):
    """
    Builds one Gf exactly from the Lehmann data.

    With ``Q`` of shape ``(M, L)`` (rows = poles, columns = orbitals) and poles
    ``W``, the block on orbitals ``0:dim`` is

        G_{ab}(z) = sum_m Q[m, a] * conj(Q[m, b]) / (z - W[m]).
    """
    Gf, _, _, _ = _triqs()
    Qb = Q[:, :dim]                             # columns = orbitals of this block
    Qbc = Qb.conj()
    is_real = "ReFreq" in type(mesh).__name__
    g = Gf(mesh=mesh, target_shape=(dim, dim))
    for w in mesh:
        c = complex(w)
        z = c.real + 1j * eta if is_real else c
        g[w] = Qb.T @ ((1.0 / (z - W))[:, None] * Qbc)
    return g


def _sys_of_clus(I, clus):
    """Returns the system label backing a given cluster label (best effort)."""
    sc = getattr(I.model, "sys_clus", None)
    if sc is not None:
        for s, c in enumerate(sc):
            if c == clus:
                return s
    return clus


# Convenience wrappers ---------------------------------------------------------
def green_function(I, mesh, clus=0, eta=0.0, from_lehmann=True):
    """Cluster Green function as a TRIQS ``BlockGf`` (exact Lehmann by default)."""
    return to_blockgf(I, mesh, "G", clus, eta, from_lehmann)


def self_energy(I, mesh, clus=0, eta=0.0):
    """Cluster self-energy as a TRIQS ``BlockGf`` (sampled)."""
    return to_blockgf(I, mesh, "Sigma", clus, eta, from_lehmann=False)


def hybridization(I, mesh, clus=0, eta=0.0):
    """Cluster hybridization function as a TRIQS ``BlockGf`` (sampled)."""
    return to_blockgf(I, mesh, "hyb", clus, eta, from_lehmann=False)


# =============================================================================
#  TRIQS  ->  pyqcm
# =============================================================================
def blockgf_to_dict(G, eta=0.0):
    """
    Extracts a TRIQS ``BlockGf`` into plain arrays for use inside pyqcm.

    :param BlockGf G: the TRIQS block Green function
    :param float eta: real-axis broadening recorded in the returned frequencies
        (only meaningful on a real-frequency mesh)
    :returns: dict ``block_name -> (z, values)`` where ``z`` is ndarray(nw) of
        complex frequencies and ``values`` is ndarray(nw, dim, dim).
    """
    out = {}
    for name, g in G:
        z = mesh_to_z(g.mesh, eta)
        out[name] = (z, np.asarray(g.data, dtype=complex))
    return out


def write_hybrid_file(filename, w, weight, k, hybrid, mixing, eta=0.0):
    """
    Writes a hybridization function in pyqcm's external ``hybrid_file`` HDF5 format.

    This is the channel by which a TRIQS-computed hybridization drives a pyqcm
    model created with ``lattice_model(..., hybrid_file=filename)``.

    :param str filename: output HDF5 file
    :param ndarray w: frequencies, shape (nw,). If ``eta`` is zero (or None), these are
        Matsubara frequencies on the imaginary axis; otherwise they are real frequencies
        and the actual frequency used is ``w + 1j*eta``.
    :param ndarray weight: integration weights for ``w``, shape (nw,)
    :param ndarray k: wavevectors, shape (nk, 3)
    :param ndarray hybrid: hybridization, complex, shape (nw, nk, d, d)
    :param int mixing: pyqcm mixing state the array was built for
    :param float eta: imaginary part added to the frequency on the real axis. If zero (or
        None), ``w`` is taken to lie on the imaginary (Matsubara) axis.
    """
    import h5py

    w = np.asarray(w)
    weight = np.asarray(weight)
    k = np.asarray(k)
    hybrid = np.asarray(hybrid, dtype=complex)
    if hybrid.ndim != 4:
        raise ValueError("hybrid must have shape (nw, nk, d, d)")
    if hybrid.shape[0] != w.shape[0] or hybrid.shape[1] != k.shape[0]:
        raise ValueError("hybrid shape inconsistent with w and k")

    with h5py.File(filename, "w") as f:
        f.create_dataset("w", data=w, dtype=w.dtype)
        f.create_dataset("weight", data=weight, dtype=weight.dtype)
        f.create_dataset("k", data=k, dtype=k.dtype)
        f.create_dataset("hybrid_real", data=hybrid.real, dtype=float)
        f.create_dataset("hybrid_imag", data=hybrid.imag, dtype=float)
        f.create_dataset("mixing", data=int(mixing), dtype=int)
        f.create_dataset("eta", data=float(eta if eta else 0.0), dtype=float)


def hybrid_grid_from_triqs(G_delta, k=None, weight=None):
    """
    Assembles a pyqcm ``(nw, nk, d, d)`` hybridization grid from a TRIQS Gf.

    Use this together with :func:`write_hybrid_file` to feed a TRIQS hybridization
    into pyqcm.  The Gf is expected on a (positive) Matsubara mesh; a purely local
    (k-independent) hybridization is broadcast over the supplied k-grid.

    :param G_delta: a TRIQS ``Gf`` (single block) for the local hybridization Delta(i w_n)
    :param ndarray k: wavevectors (nk, 3); defaults to a single Gamma point
    :param ndarray weight: integration weights for the frequencies; defaults to ones
    :returns: tuple ``(w, weight, k, hybrid)`` ready for :func:`write_hybrid_file`
    """
    z = mesh_to_z(G_delta.mesh)
    w = np.asarray(z.imag, dtype=float)         # Matsubara: z = i w_n
    data = np.asarray(G_delta.data, dtype=complex)   # (nw, d, d)
    if k is None:
        k = np.zeros((1, 3))
    k = np.asarray(k)
    nk = k.shape[0]
    if weight is None:
        weight = np.ones_like(w)
    hybrid = np.broadcast_to(data[:, None, :, :], (data.shape[0], nk) + data.shape[1:])
    return w, np.asarray(weight, dtype=float), k, np.ascontiguousarray(hybrid)
