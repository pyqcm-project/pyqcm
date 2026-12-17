#####################################
Green function algebraic structures
#####################################

The module ``pyqcm.green_structure`` provides three equivalent representations
of a scalar (or matrix-valued) analytic function with poles confined to the
real axis -- the generic analytic structure of a retarded/advanced Green
function or self-energy -- along with conversions between them and a small
algebra (evaluation, addition, subtraction) on each. Every class comes in a
scalar flavor and a matrix (block) flavor with the same name suffixed by
``_matrix``; for a 1x1 block the matrix classes coincide exactly with their
scalar counterparts.

The three representations
==========================

- **Lehmann representation**
  (:class:`~pyqcm.green_structure.lehmann` / :class:`~pyqcm.green_structure.lehmann_matrix`):
  the sum-over-poles form :math:`f(z)=\sum_i R_i/(z-W_i)`, directly exposing
  the poles :math:`W_i` and (non-negative, in the matrix case
  positive-semidefinite) residues :math:`R_i`. This is what an exact
  diagonalization solver naturally produces.

- **Jacobi continued fraction**
  (:class:`~pyqcm.green_structure.continued_fraction` / :class:`~pyqcm.green_structure.continued_fraction_matrix`):
  the nested-fraction form produced by the Lanczos algorithm, with
  coefficients that are cheap to extend one stage at a time and that admit
  *terminators*: closed-form tails that turn a finite, discrete-pole fraction
  into one with a continuous spectrum (a semi-infinite chain's surface Green
  function, computed by Sancho-Rubio decimation in the matrix case).

- **Rational fraction**
  (:class:`~pyqcm.green_structure.rational_fraction` / :class:`~pyqcm.green_structure.rational_fraction_matrix`):
  the ratio-of-polynomials form :math:`f(z)=P(z)/Q(z)`, useful as an
  intermediate step (e.g. products and partial-fraction decompositions) and
  directly convertible to and from the Lehmann form via polynomial roots.

Every class implements ``evaluate(z)`` (vectorized over an array of complex
frequencies ``z``), conversions to the other representations, and
``add_to(X)``. Each also exposes ``moments`` / ``modified_moments`` (Lehmann
side) and ``from_moments`` / ``from_modified_moments`` (continued-fraction
side) implementing the (modified) Chebyshev algorithm, so a continued fraction
can be reconstructed directly from moments of the spectral weight without
going through an explicit Lehmann representation.

Subtraction and the bi-orthogonal Lanczos algorithm
======================================================

Unlike addition, the difference of two positive spectral measures is not
itself positive in general, so the ordinary (self-adjoint) Lanczos recursion
used by ``to_continued_fraction`` -- which needs a positive starting weight to
build an orthonormal Krylov basis -- cannot produce a continued fraction for
:math:`f(z)-g(z)`. Following the bi-orthonormalization algorithm described by
A. Foley (thèse, Annexe A.2), :meth:`lehmann.subtract_to_continued_fraction`
rewrites the difference as a single resolvent matrix element
:math:`\langle G|(z-H)^{-1}|D\rangle` of the pooled (block-)diagonal
Hamiltonian of both operands' poles, between *two different* bra/ket vectors,
and applies a two-sided Lanczos recursion (:func:`biorthogonal_lanczos`) that
builds independent left and right Krylov bases instead of a single orthonormal
one. The resulting :class:`~pyqcm.green_structure.continued_fraction` allows a
signed weight (encoded as a possibly negative ``B``, see its class
docstring): its ``evaluate()`` remains meaningful, but ``to_lehmann()`` (and
therefore ``add_to()``) is not, since it assumes a non-negative residue.

The matrix case follows the same construction with amplitude blocks in place
of scalar amplitudes (:meth:`lehmann_matrix.subtract_to_continued_fraction`,
:func:`block_biorthogonal_lanczos`); the resulting
:class:`~pyqcm.green_structure.continued_fraction_matrix` carries an
independent bra-side coefficient array, again meaningful for ``evaluate()``
only. The block algorithm additionally requires the total number of pooled
poles to be a multiple of the matrix size ``L`` (it does not implement
look-ahead deflation), and raises a clear error otherwise.

Scalar classes
================

.. autoclass:: pyqcm.green_structure.lehmann
    :members:
    :special-members: __init__

.. autoclass:: pyqcm.green_structure.continued_fraction
    :members:
    :special-members: __init__

.. autoclass:: pyqcm.green_structure.rational_fraction
    :members:
    :special-members: __init__

.. autofunction:: pyqcm.green_structure.biorthogonal_lanczos

Matrix (block) classes
=========================

The matrix classes carry the same three representations to L x L matrix
functions :math:`G(z)` analytic off the real axis, with the block Stieltjes
structure :math:`G(z)=\sum_i Q_{:,i}Q_{:,i}^\dagger/(z-W_i)`: the poles
:math:`W_i` are real scalars shared by all matrix entries, and the residue at
each pole is a rank-one Hermitian positive-semidefinite matrix built from a
length-L Lehmann amplitude vector :math:`Q_{:,i}`.

.. autoclass:: pyqcm.green_structure.lehmann_matrix
    :members:
    :special-members: __init__

.. autoclass:: pyqcm.green_structure.continued_fraction_matrix
    :members:
    :special-members: __init__

.. autoclass:: pyqcm.green_structure.rational_fraction_matrix
    :members:
    :special-members: __init__

.. autofunction:: pyqcm.green_structure.block_biorthogonal_lanczos
