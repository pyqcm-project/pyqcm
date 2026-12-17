import copy
import os
import re
import sys
import time
import traceback

import numpy as np

try:
    from . import qcm
except ImportError:
    print(
        "pyqcm was unable to load the QCM library. You will not be able to run simulations..."
    )
    print("Please reinstall pyqcm!")
    traceback.print_exc()
    qcm = None

des_dict = {}  # use to store description lines in output files. filename->current description line
json_output = False
warnings = False

####################################################################################################
# INITIALIZATION

try:
    from ._version import commit_id as __commit_id__
    from ._version import version as __version__
except ImportError:
    __version__ = "unknown"
    __commit_id__ = "unknown"

np.set_printoptions(precision=6, linewidth=500, suppress=True, sign=" ")

####################################################################################################
# GLOBAL MODULE VARIABLES

solver = None

# Surrogate solvers (e.g. neural networks, see pyqcm.lehmann_net) that replace the ED of a cluster model:
# cluster-model name -> object with a method inject(instance, sys) -> bool, which sets the Green function
# of system sys of the lattice model instance (through qcm.set_qmatrix()) and returns True, or returns
# False if it cannot (e.g. parameters outside its domain), in which case the ED is done as usual.
surrogates = {}


def set_surrogate(cluster_model, surrogate):
    """
    Replaces the exact diagonalization of a cluster model by a surrogate (e.g. a trained neural network,
    see :class:`pyqcm.lehmann_net.LehmannSurrogate`) in all lattice model instances created afterwards.

    :param cluster_model cluster_model: the cluster model (or its name)
    :param surrogate: object with a method ``inject(instance, sys)`` (returns True if it has set the Green
        function of system ``sys`` of ``instance``, False to fall back on ED). None removes the surrogate.
    :returns: None
    """
    name = cluster_model if isinstance(cluster_model, str) else cluster_model.name
    if surrogate is None:
        surrogates.pop(name, None)
    else:
        if not callable(getattr(surrogate, 'inject', None)):
            raise TypeError('the surrogate must have a method inject(instance, sys)')
        surrogates[name] = surrogate

# special wavevectors
graphene_M = (2 / 3) * np.array((1, 0, 0))
graphene_K = (2 / 3) * np.array([1, 1 / np.sqrt(3), 0])

# names of clusters
cluster_model_names = set()

####################################################################################################
# EXCEPTIONS


class OutOfBoundsError(Exception):
    def __init__(self, message, max_value):
        self.message = message
        self.max_value = max_value

    def __str__(self):
        return self.message + f" The maximum value is {self.max_value}."


class TooManyIterationsError(Exception):
    def __init__(self, max_iteration):
        self.max_iteration = max_iteration

    def __str__(self):
        return "The number of iterations has exceeded {:d}!".format(self.max_iteration)


class SolverError(Exception):
    pass


class MissingArgError(TypeError):
    pass


class MinimizationError(Exception):
    def __init__(self, message):
        super().__init__(message)
        self.message = message

    def __str__(self):
        return f"{self.message}"


class ParseError(Exception):
    pass


def script_file():
    return os.path.basename(sys.argv[0])


####################################################################################################
# CLASSES


####################################################################################################
class cluster_model:
    """
    Class that contains the impurity (or cluster) model

    :param int n_sites: number of physical sites
    :param int n_bath: number of bath orbitals
    :param str name: name of the cluster model (important if there are more than one cluster models)
    :param list[list[int]] generators: permutations that generate the point group
    :param bool bath_irrep: if True, the elements of 'generators' associated to bath orbitals are phases (integers, in multiple of 2*pi/G, where G is the number of group elements)

    :ivar str name: name of the model
    :ivar int n_sites: number of physical sites
    :ivar int n_bath: number of bath orbitals
    :ivar list[list[int]] generators: symmetry generators
    :ivar bool is_closed: True if the model can no longer be modified by adding operators

    """

    def __init__(
        self, n_sites, n_bath=0, name="clus", generators=None, bath_irrep=False
    ):
        self.name = name
        if name in cluster_model_names:
            raise ValueError(
                "the name '{:s}' has already been used for another cluster model".format(
                    name
                )
            )
        cluster_model_names.add(name)
        self.n_sites = n_sites
        self.n_bath = n_bath
        self.generators = generators
        self.bath_irrep = bath_irrep
        self.gbath = None
        self.is_closed = False
        self.operators = []  # list of (op_name, op_type, elem, is_complex)
        qcm.new_model(name, n_sites, n_bath, generators, bath_irrep)

    # -----------------------------------------------------------------------------------------------
    def new_operator(self, op_name, op_type, elem):
        """creates a new operator from its matrix elements

        :param str op_name: name of the operator
        :param str op_type: type of operator ('one-body', 'anomalous', 'interaction', 'Hund', 'Heisenberg', 'X', 'Y', 'Z', 'general_interaction')
        :param [(int,int,float)] elem: array of matrix elements (list of tuples). For the type 'general_interaction', the two indices are compound (two-orbital) indices; use :func:`~pyqcm.cluster_model.general_interaction_operator` instead, which builds them from the two-body matrix elements.
        :returns: None

        """

        if self.is_closed:
            raise ValueError(
                "cluster_model.new_operator() cannot be called any more : the model is closed"
            )

        if "_" in op_name:
            raise ValueError(
                'names of operators must not include the character "_" (underline)'
            )

        if op_type == "anomalous":
            for x in elem:
                if x[0] >= x[1]:
                    raise ValueError(
                        f"anomalous matrix elements of {op_name} must be such that row index < column index"
                    )

        qcm.new_operator(self.name, op_name, op_type, elem)
        self.operators.append((op_name, op_type, elem, False))

    # -----------------------------------------------------------------------------------------------
    def new_operator_complex(self, op_name, op_type, elem):
        """creates a new operator from its complex-valued matrix elements

        :param str op_name: name of the operator
        :param str op_type: type of operator ('one-body', 'anomalous', 'general_interaction')
        :param [(int, int, complex)] elem: array of matrix elements (list of tuples). For the type 'general_interaction', the two indices are compound (two-orbital) indices; use :func:`~pyqcm.cluster_model.general_interaction_operator` instead, which builds them from the two-body matrix elements.
        :returns: None

        """

        if self.is_closed:
            raise ValueError(
                "cluster_model.new_operator() cannot be called any more : the model is closed"
            )

        if "_" in op_name:
            raise ValueError(
                'names of operators must not include the character "_" (underline)'
            )

        if op_type == "anomalous":
            for x in elem:
                if x[0] >= x[1]:
                    raise ValueError(
                        f"anomalous matrix elements of {op_name} must be such that row index < column index"
                    )

        qcm.new_operator_complex(self.name, op_name, op_type, elem)
        self.operators.append((op_name, op_type, elem, True))

    # -----------------------------------------------------------------------------------------------
    def general_interaction_operator(self, op_name, elem, spin_dependent=False):
        r"""creates a new interaction operator from a general two-body matrix

        The operator created is

        .. math::
            H = \sum_{ijkl}\sum_{\sigma\sigma'} v_{ijkl}\,
                c^\dagger_{i\sigma}c^\dagger_{j\sigma'}c_{k\sigma'}c_{l\sigma}

        the sum over the spins :math:`\sigma,\sigma'` being performed automatically (unless
        ``spin_dependent`` is True). For instance, the Hubbard interaction :math:`U\sum_i n_{i\uparrow}n_{i\downarrow}`
        on a two-site cluster corresponds to the elements ``[(1,1,1,1,0.5), (2,2,2,2,0.5)]``, the
        value of the operator (its coefficient in the Hamiltonian) then being :math:`U`.

        The operator is Hermitian by construction : the Hermitian conjugate of the term (i,j,k,l) is
        the term (l,k,j,i), with the complex conjugate value, and it is added automatically if it is
        not part of the list. Note also that the terms (i,j,k,l) and (j,i,l,k) are one and the same.

        Since the operator is defined on the cluster model and has no counterpart on the lattice, the
        associated parameter is cluster-specific : it is called ``<op_name>_1`` for the first cluster,
        ``<op_name>_2`` for the second one, etc. (see :func:`~pyqcm.lattice_model.set_parameters`).

        :param str op_name: name of the operator
        :param [(int,int,int,int,complex)] elem: array of matrix elements (i,j,k,l,v). The orbital
            labels start at 1 and go up to n_sites+n_bath (bath orbitals are labelled after the
            physical sites). If ``spin_dependent`` is True, they are spin-orbital labels instead,
            i.e. they go up to 2*(n_sites+n_bath), the spin-down label of an orbital being its
            spin-up label plus n_sites+n_bath.
        :param bool spin_dependent: if True, the labels are spin-orbital labels and no sum over spins is performed
        :returns: None

        """

        n = self.n_sites + self.n_bath
        E = general_interaction_matrix_elements(elem, n, spin_dependent=spin_dependent)
        if len(E) == 0:
            raise ValueError(
                "the general interaction operator '{:s}' has no nonzero matrix elements".format(
                    op_name
                )
            )
        if isinstance(E[0][2], complex):
            self.new_operator_complex(op_name, 'general_interaction', E)
        else:
            self.new_operator(op_name, 'general_interaction', E)

    # -----------------------------------------------------------------------------------------------
    def update_operator(self, op_name, elem, spin_dependent=False):
        """redefines an existing operator from a new list of matrix elements

        Unlike :func:`~pyqcm.cluster_model.new_operator`, this can be called after the model is closed.
        The type of the operator is that of the existing operator of that name, and the new matrix
        elements must not change its mixing state (e.g. add spin-flip terms to an operator that had none).
        The Hilbert space realizations of the operator are rebuilt when next needed.

        If the operator derives from a lattice operator (e.g. defined by :func:`~pyqcm.lattice_model.hopping_operator`),
        the intra-cluster matrix elements of the lattice operator are replaced as well, on all clusters
        hosting this cluster model (and their replicas), so that the lattice and cluster one-body
        Hamiltonians stay consistent; the inter-cluster matrix elements are unchanged. For a density wave,
        the operator is named ``<name>@<c>`` in the cluster model, ``c`` being the cluster label (from 1).

        Model instances created before the update are not modified: create new instances afterwards.

        :param str op_name: name of the operator
        :param [(int,int,complex)] elem: new matrix elements, in the same format as in :func:`~pyqcm.cluster_model.new_operator`
            (or as in :func:`~pyqcm.cluster_model.general_interaction_operator` if the operator is a general interaction)
        :param bool spin_dependent: for a general interaction operator only (see :func:`~pyqcm.cluster_model.general_interaction_operator`)
        :returns: None

        """

        op_type = qcm.matrix_elements(self.name, op_name)[0]

        if op_type == "general_interaction":
            n = self.n_sites + self.n_bath
            elem = general_interaction_matrix_elements(elem, n, spin_dependent=spin_dependent)
        elif op_type == "anomalous":
            for x in elem:
                if x[0] >= x[1]:
                    raise ValueError(
                        f"anomalous matrix elements of {op_name} must be such that row index < column index"
                    )
        if len(elem) == 0:
            raise ValueError(f"the new list of matrix elements of operator {op_name} is empty")

        qcm.update_operator(self.name, op_name, elem)
        is_complex = any(isinstance(x[2], complex) and x[2].imag != 0 for x in elem)
        for i, x in enumerate(self.operators):
            if x[0] == op_name:
                self.operators[i] = (op_name, x[1], elem, is_complex)

    # -----------------------------------------------------------------------------------------------
    def matrix_elements(self, op):
        """
        returns the type and matrix elements defining a Hermitian operator

        :param str op: name of the operator
        :returns: a tuple (typ, elem)

        """
        return qcm.matrix_elements(self.name, op)

    # -----------------------------------------------------------------------------------------------
    def Hilbert_space_dimension(self, sec, exact=False):
        """returns the dimension of the Hilbert space of the cluster model in a given sector

        :param str sec: sector string (e.g. 'R0:N4:S0'), in the same format as in :func:`~pyqcm.lattice_model.set_target_sectors`
        :param bool exact: if True, the basis of the sector is constructed, taking into account the symmetry group, and its exact dimension is returned (the basis is then kept in memory for later use by the solver). If False, the dimension of the sector without taking the symmetry group into account is divided by the order of the group (a rough estimate, cheap to compute).
        :returns int: the dimension of the Hilbert space sector

        """
        return qcm.Hilbert_space_dimension(self.name, sec, exact)

    # -----------------------------------------------------------------------------------------------
    def new_model_instance(self, values, sec, label=0):
        """Initiates a new instance of the cluster model

        :param {str,float} values: values of the operators
        :param str sec: target Hilbert space sectors
        :param int label: label of model_instance

        :returns: None

        """

        qcm.new_model_instanceC(self.name, values, sec, label)


####################################################################################################
class cluster:
    """
    Class describing a geometric cluster, part of the repeated unit (or super unit cell)

    :param cluster_model X: abstract cluster model (or sequence thereof) the current cluster is hosting OR another cluster object of which the current cluster is a replica. If X is a sequence, this sequences defines different *systems* associated to the same cluster. If X is a cluster object, then this cluster is just a replica of the original cluster and its Green function is simply copied from the original, without solving any new impurity problem.
    :param list[list[int]] sites: sequence of 3-component integer vectors, the geometric sites of the cluster. If the cluster is a replica, then the sites are different from the original cluster, but the Green function is simply remapped from the original cluster.
    :param [int] pos: base position of the cluster; all site vectors are added this position (for convenience)

    :ivar int index: index of the cluster within the set of clusters forming the repeated unit (starts at 1)
    """

    def __init__(self, X, sites, pos=(0, 0, 0)):

        if isinstance(X, cluster_model):
            self.sys = (X,)
            self.ref = None
        elif is_sequence(X):
            self.sys = X
            self.ref = None
        elif isinstance(X, cluster):
            self.ref = X
            self.sys = None
        else:
            raise ValueError(
                "first argument of cluster() must be a cluster model, or a sequence of cluster models, or another cluster"
            )
        self.pos = pos
        self.sites = sites
        self.index = 0
        self.conj = False  # if True, then the Green function must be complex conjugated from its reference
        self.nsites = len(sites)


####################################################################################################
class lattice_model:
    """
    Class containing the unique model studied by this library

    :param str name: a name given to the model, for reference in the output data
    :param [cluster] clus: a single object or a sequence of objects of the class cluster, forming the repeated unit
    :param list[list[int]] superlattice: the integer-component vectors defining the superlattice. Their number is the spatial dimension of the model.
    :param list[list[int]] lattice: the the integer-component vectors defining the lattice. Used to define bands.

    """

    defined = False
    is_closed = False

    def __init__(self, name, clus, superlattice, lattice=None, hybrid_file=""):
        if lattice_model.defined:
            raise ValueError("Only one lattice model can be defined at a time!")
        lattice_model.defined = True
        self.name = name
        if not is_sequence(clus):
            self.clus = (clus,)
        else:
            self.clus = clus
        self.nclus = len(self.clus)
        self.systems = []
        self.sys_clus = []  # index of the cluster associated with each system
        self.superlattice = superlattice
        self.lattice = lattice
        self.hybrid_file = hybrid_file
        self.hybrid_version = 0  # incremented each time the external hybridization is replaced
        self.dim = len(superlattice)
        self.nsites = 0
        self.descrpt = {}
        self.current_dir = None  # flag to define or not current operators. To be set manually. value: 'x', 'y', or 'z'
        self.hoppings = set()  # set of hopping terms
        self.currents = set()  # set of currents
        self.has_bath = False
        self.operator_calls = []  # list of (method_name, args, kwargs) for write_definition
        self.target_sectors = None
        for c, x in enumerate(self.clus):
            if not isinstance(x, cluster):
                raise ValueError(
                    "The argument 'clus' of 'model' should be of type 'cluster' or a sequence thereof"
                )
            x.index = c
            x.site0 = self.nsites  # index of first site of cluster
            self.nsites += x.nsites
            if x.ref != None:
                ref = x.ref.index
            else:
                ref = -1
            qcm.add_cluster(x.pos, x.sites, ref, x.conj)
            if x.sys is None: continue
            for s in x.sys:
                if s.n_bath > 0:
                    self.has_bath = True
                qcm.add_system(s.name, c)
                x.sys_start = len(self.systems)
                self.systems.append(s)
                self.sys_clus.append(c)
        self.nsys = len(self.systems)

        qcm.lattice_model(name, superlattice, lattice, hybrid_file)

    # -----------------------------------------------------------------------------------------------
    def update_extern_hybrid(self, filename):
        """Replaces the external hybridization function by that read from a new HDF5 file

        The file has the same format as the ``hybrid_file`` argument of the constructor (see
        :func:`~pyqcm.TRIQS_converter.write_hybrid_file`); its frequency and wavevector grids may differ
        from those of the previous file. This can also be used to add an external hybridization to a
        model defined without one.

        If the model is already in use, the file is read and checked immediately, and the existing model
        instances forget the quantities that depend on the hybridization (lattice averages, CDMFT host
        function, etc.), which are recomputed with the new hybridization when needed. The cluster
        solutions, which do not depend on it, are kept.

        :param str filename: name of the HDF5 file containing the external hybridization
        :returns: None

        """
        qcm.update_extern_hybrid(filename)
        self.hybrid_file = filename
        self.hybrid_version += 1

    # -----------------------------------------------------------------------------------------------
    def hopping_operator(self, name, link, amplitude, orbitals=None, **kwargs):
        """Defines a hopping term or, more generally, a one-body operator

        :param str name: name of operator
        :param [int] link: bond vector (3-component integer array)
        :param float amplitude: hopping amplitude multiplier
        :param (int,int) orbitals: lattice orbital labels (start at 1); if None, tries all possibilities.

        :keyword int tau: specifies the tau Pauli matrix (0,1,2,3)
        :keyword int sigma: specifies the sigma Pauli matrix (0,1,2,3)
        :returns: None

        """

        if "_" in name:
            raise ValueError(
                'names of operators must not include the character "_" (underline)'
            )

        if link == (0, 0, 0):
            if "tau" in kwargs:
                if kwargs["tau"] != 0:
                    kwargs["tau"] = 0
            else:
                kwargs["tau"] = 0

        orb1, orb2 = orbital_pair_manager(orbitals)

        for orb_no1 in orb1:
            for orb_no2 in orb2:
                qcm.hopping_operator(
                    name, link, amplitude, orb1=orb_no1, orb2=orb_no2, **kwargs
                )

        self.operator_calls.append(('hopping_operator', (name, link, amplitude), {'orbitals': orbitals, **kwargs}))

        dir = {"x": 0, "y": 1, "z": 2}
        if (
            "tau" in kwargs and (kwargs["tau"] == 1 or kwargs["tau"] == 2)
        ) or "tau" not in kwargs:
            if "sigma" in kwargs and kwargs["sigma"] != 0:
                return
            pau = True
            if "tau" in kwargs and kwargs["tau"] == 2:
                pau = False
            self.hoppings.add(name)
            if self.current_dir in dir:
                for orb_no1 in orb1:
                    for orb_no2 in orb2:
                        qcm.current_operator(
                            "I" + name,
                            link,
                            amplitude,
                            orb1=orb_no1,
                            orb2=orb_no2,
                            dir=dir[self.current_dir],
                            real=pau,
                        )
                self.currents.add("I" + name)

    # -----------------------------------------------------------------------------------------------
    def anomalous_operator(self, name, link, amplitude, orbitals=None, **kwargs):
        """Defines an anomalous operator

        :param str name: name of operator
        :param [int] link: bond vector (3-component integer array)
        :param complex amplitude: pairing multiplier
        :param (int,int) orbitals: lattice orbital labels (start at 1); if None, tries all possibilities.

        :keyword str type: one of 'singlet' (default), 'dz', 'dy', 'dx'
        :returns: None

        """

        if "_" in name:
            raise ValueError(
                'names of operators must not include the character "_" (underline)'
            )

        for illegal in ("tau", "sigma"):
            if illegal in kwargs:
                raise ValueError(
                    f'keyword "{illegal}" is not allowed in anomalous_operator(); '
                    'use the "type" keyword instead (one of "singlet", "dx", "dy", "dz")'
                )

        orb1, orb2 = orbital_pair_manager(orbitals)

        for orb_no1 in orb1:
            for orb_no2 in orb2:
                qcm.anomalous_operator(
                    name, link, amplitude, orb1=orb_no1, orb2=orb_no2, **kwargs
                )
        self.operator_calls.append(('anomalous_operator', (name, link, amplitude), {'orbitals': orbitals, **kwargs}))

    # -----------------------------------------------------------------------------------------------
    def explicit_operator(self, name, elem, **kwargs):
        """
        Defines an explicit operator

        :param str name: name of operator
        :param [(list, list, complex)] elem: List of tuples. Each tuple contains three elements (in order): a list representing position, a list representing link and a complex amplitude.

        :keyword int tau: specifies the tau Pauli matrix (0,1,2,3)
        :keyword int sigma: specifies the sigma Pauli matrix (0,1,2,3)
        :keyword str type: one of 'one-body' [default], 'singlet', 'dz', 'dy', 'dx', 'Hubbard', 'Hund', 'Heisenberg', 'X', 'Y', 'Z'
        :returns: None

        """
        if "_" in name:
            raise ValueError(
                'names of operators must not include the character "_" (underline)'
            )

        qcm.explicit_operator(name, elem, **kwargs)
        self.operator_calls.append(('explicit_operator', (name, elem), kwargs))

    # -----------------------------------------------------------------------------------------------
    def density_wave(self, name, t, Q, **kwargs):
        r"""
        Defines a density wave

        :param str name: name of operator
        :param str t: type of density-wave -- one of 'Z', 'X', 'Y', 'N'='cdw', 'singlet', 'dz', 'dy', 'dx'
        :param wavevector Q:  wavevector of the density wave (in multiple of :math:`pi`)

        :keyword list[int] link: bond vector, for bond density waves
        :keyword complex amplitude: amplitude multiplier. **Caution**: A factor of 2 must be used in some situations (see :ref:`density wave theory`)
        :keyword int orb: orbital label (0 by default = all orbitals)
        :keyword float phase: real phase (as a multiple of :math:`\pi`)

        :returns: None

        """
        if "_" in name:
            raise ValueError(
                'names of operators must not include the character "_" (underline)'
            )
        qcm.density_wave(name, t, Q, **kwargs)
        self.operator_calls.append(('density_wave', (name, t, Q), kwargs))

    # -----------------------------------------------------------------------------------------------
    def set_basis(self, B):
        """
        Define the working basis in terms of a physical basis, i.e., provides a transformation matrix between
        the two.

        :param B: the basis (a (D x 3) real matrix)
        :returns: None

        """

        qcm.set_basis(B)

    # -----------------------------------------------------------------------------------------------
    def interaction_operator(self, name, link=None, orbitals=None, **kwargs):
        """
        Defines an interaction operator of type Hubbard, Hund, Heisenberg or X, Y, Z

        :param str name: name of the operator
        :param (int,int) orbitals: lattice orbital labels (start at 1); if None, tries all possibilities.
        :param [int] link: link of the operator (None by default)

        :keyword float amplitude: amplitude multiplier
        :keyword str type: one of 'Hubbard', 'Heisenberg', 'Hund', 'X', 'Y', 'Z'
        :returns: None

        An interaction that is not of one of these forms can be defined on a cluster (but not on the
        lattice) with :func:`~pyqcm.cluster_model.general_interaction_operator`.

        """

        orb1, orb2 = orbital_pair_manager(orbitals)
        if "_" in name:
            raise ValueError(
                'names of operators must not include the character "_" (underline)'
            )
        for orb_no1 in orb1:
            for orb_no2 in orb2:
                qcm.interaction_operator(
                    name, orb1=orb_no1, orb2=orb_no2, link=link, **kwargs
                )
        self.operator_calls.append(('interaction_operator', (name,), {'link': link, 'orbitals': orbitals, **kwargs}))

    # -----------------------------------------------------------------------------------------------
    def set_target_sectors(self, sec):
        """
        Sets the Hilbert space sectors in which to look for the ground state. Each sector is specified by
        a string of the form 'Rx:Ny:Sz' where x is the irreducible representation label (starts at 0), y
        is the number of electrons and z is twice the total spin projection. For instance, 'R0:N7:S1' means
        7 electrons and total spin projection 1/2, in the trivial representation. If more than one sector
        must be explored, their corresponding strings are separated by '/', e.g. 'R0:N7:S1/R0:N7:S-1'.
        When neither the particle number nor the spin is conserved (i.e. when anomalous and spin-flip
        operators are both present), only the parity of the particle number is conserved: the sector
        string 'Rx' then denotes the even sector, and the prefix 'O' the odd one, e.g. 'R0/OR0' in
        order to explore both.

        :param (str) sec: the target sectors

        :returns: None

        """
        def is_integer(s):
            try:
                int(s)
                return True
            except ValueError:
                return False

        if not is_sequence(sec):
            sec = (sec,)

        # sanity check on the sector strings before sending it to qcm
        valid = True
        for i, s in enumerate(sec):
            if not isinstance(s, str):
                print(
                    "Target sector ",
                    i,
                    " has type ",
                    type(s),
                    ", which is not a string !",
                )
                raise ValueError("Target sector {:d} is is not a string".format(i))
            for x in s.split('/'):
                if len(x) == 0:
                    valid = False
                    break
                # a leading 'O' denotes the odd particle-number sector
                if x[0] == 'O':
                    x = x[1:]
                for y in x.split(':'):
                    if len(y) == 0 or y[0] not in 'RNS':
                        valid = False
                        break
                    if not is_integer(y[1:]):
                        valid = False
                        break
                if valid == False:
                    raise ValueError("String {:s} does not represent a valid sector".format(s))
            if valid == False:
                raise ValueError("String {:s} does not represent a valid set of sectors".format(s))

        qcm.set_target_sectors(sec)
        self.target_sectors = sec

    # -----------------------------------------------------------------------------------------------
    def set_parameters(self, params):
        """
        Defines a new set of parameters, including dependencies

        :param tuple/str params: the values/dependence of the parameters (array of 2- or 3-tuples), or string containing syntax (preferred method). See section in the documentation or examples for more details.
        """
        if self.is_closed:
            raise ValueError(
                "WARNING : The function set_parameters() can only be called once"
            )

        if isinstance(params, str):
            elems = []
            param_set = {}
            for p in re.split("[,;\n]", params):
                if len(p.strip()) == 0:
                    continue
                if p[0] == "#":
                    continue
                s = p.split("#")
                s = s[0].split("=")
                if len(s) != 2:
                    raise ParseError(p)
                s2 = s[1].split("*")
                param_name = s[0].strip()
                if param_name in param_set:
                    raise ParseError(
                        "parameter " + param_name + " has already been assigned!"
                    )

                if len(s2) == 1:  # no dependence
                    elem = (param_name, float(s[1].strip()))
                elif len(s2) == 2:
                    elem = (param_name, float(s2[0].strip()), s2[1].strip())
                else:
                    raise ParseError(p)
                elems.append(tuple(elem))
            try:
                qcm.set_parameters(elems)
            except Exception as e:
                raise ValueError("cannot set parameters in qcm") from e
        else:
            qcm.set_parameters(params)

        return params

    # -----------------------------------------------------------------------------------------------
    def set_parameter(self, name, value, pr=False):
        """
        sets the value of one or more parameter within a parameter_set

        :param str name: name of the parameter, or list of names
        :param float value: its value (or iterable of values)
        :returns: None

        """
        if pr:
            print("-----> ", name, " = ", value)
        if is_sequence(name):
            assert len(name) == len(value), (
                'The length of "name" and "value" must be the same in "set_parameter"'
            )
            try:
                for i, x in enumerate(name):
                    qcm.set_parameter(x, value[i])
            except Exception as e:
                raise ValueError("Error in set_parameter()") from e
        else:
            try:
                qcm.set_parameter(name, value)
            except Exception as e:
                raise ValueError("Error in set_parameter()") from e

    # -----------------------------------------------------------------------------------------------
    def set_multiplier(self, name, value, pr=False):
        """
        sets the multiplier value of a dependent parameter within a parameter_set. Also applied to a list.

        :param str name: name of the parameter of iterable of names
        :param float value: its value (or iterable of values)
        :returns: None

        """
        if pr:
            print("-----> ", name, "has new multiplier ", value)
        if is_sequence(name):
            assert len(name) == len(value), (
                'The length of "name" and "value" must be the same in "set_parameter"'
            )
            try:
                for i, x in enumerate(name):
                    qcm.set_multiplier(x, value[i])
            except Exception as e:
                raise ValueError("Error in set_multiplier()") from e
        else:
            try:
                qcm.set_multiplier(name, value)
            except Exception as e:
                raise ValueError("Error in set_multiplier()") from e

    # -----------------------------------------------------------------------------------------------
    def parameter_string(self, sys=None, CR=False, constr=False):
        """
        Returns a string with the model parameters. Used for including in plots.
        :param int sys: system label to print the parameters of (starts at 1). If 0, prints lattice parameters only. If None, prints all parameters.
        :param bool CR: if True, puts each parameter on a line.
        :param bool constr: if True, also includes constrained parameters
        """
        par = qcm.parameter_set()
        S = ""
        sep = ", "
        if CR:
            sep = "\n"
        for x in par:
            c = x.partition("_")[-1]
            if c == "":
                c = 0
            else:
                c = int(c)
            if sys != None and c != sys:
                continue
            if par[x][1] != None and constr:
                S += x + "= {:g}*{:s}".format(par[x][2], par[x][1]) + sep
            else:
                S += x + "={:g}".format(par[x][0]) + sep
        return S[:-1]

    # -----------------------------------------------------------------------------------------------
    def parameters(self, param=None):
        """
        returns the values of the parameters in the parameter set, in the form of a dict, if p is None.
        if p is a list of parameter names, then returns an array of values associated (in the same order) to this list.

        :param [str] param: a list of parameter names (optional)
        :returns: a dict {string,float} OR a numpy array of values

        """
        par = qcm.parameters()
        if param == None:
            return par
        else:
            V = [par[x] for x in param]
            return np.array(V)

    # -----------------------------------------------------------------------------------------------
    def parameter_set(self, opt="all"):
        """
        returns the content of the parameter set

        :param str opt: governs the action of the function
        :returns: depends on opt

        if opt = 'all', all parameters as a dictionary {str,(float, str, float)}. The three components are

        (1) the value of the parameter,
        (2) the name of its overlord (or None),
        (3) the multiplier by which its value is obtained from that of the overlord.

        if opt = 'independent', returns only the independent parameters, as a dictionary {str,float}
        if opt = 'report', returns a string with parameter values and dependencies.

        """
        P = qcm.parameter_set()
        if opt == "independent":
            P2 = {}
            for x in P:
                if P[x][1] is None:
                    P2[x] = P[x][0]
            return P2
        elif opt == "report":
            qcm.print_parameter_set()
            return
        else:
            return P

    # -----------------------------------------------------------------------------------------------
    def print_model(self, filename):
        """Prints a description of the model into a file

        :param str filename: name of the file

        :returns: None
        """
        qcm.print_model(filename)

    # -----------------------------------------------------------------------------------------------
    def display_irreps(self, s):
        """Prints the phases of the characters of each irrep of system *s* for each symmetry generator.

        The phases are given in multiples of pi: 0 means 1, 1 means -1, 1/2 means i, etc.
        Irreps are rows (R0 being the trivial irrep) and generators are columns.
        The numbering follows that of the C++ code: if generator j has order d_j, irrep R_r
        has the mixed-radix decomposition r = r_0 + d_0*(r_1 + d_1*(r_2 + ...)), and its
        character for generator j is exp(2*pi*i*r_j/d_j).

        :param int s: label of the system (0-based)
        :returns: None
        """
        from fractions import Fraction

        CM = self.systems[s]
        gens = CM.generators
        if gens is None or len(gens) == 0:
            print(f"system {s} ({CM.name}): no symmetry generators; single irrep R0")
            return

        # order of each generator (only the permuted orbitals count, not the bath phases)
        L = CM.n_sites if CM.bath_irrep else CM.n_sites + CM.n_bath
        dims = []
        for gen in gens:
            p = [x - 1 for x in gen[:L]]
            q = list(p)
            d = 1
            while q != list(range(L)):
                q = [p[i] for i in q]
                d += 1
            dims.append(d)
        g = int(np.prod(dims))

        def fmt(f):
            if f == 0:
                return "0"
            return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"

        header = ["irrep"] + [f"g{j+1}" for j in range(len(gens))]
        rows = []
        for r in range(g):
            row = [f"R{r}"]
            label = r
            for d in dims:
                row.append(fmt(Fraction(2 * (label % d), d)))
                label //= d
            rows.append(row)

        w = [max(len(x[j]) for x in [header] + rows) for j in range(len(header))]
        print(f"system {s} ({CM.name}): phases of the characters, in multiples of pi")
        print("  ".join(header[j].rjust(w[j]) for j in range(len(header))))
        for row in rows:
            print("  ".join(row[j].rjust(w[j]) for j in range(len(row))))

    # -----------------------------------------------------------------------------------------------
    def set_params_from_file(self, out_file, n=0, pr=False):
        """
        sets the parameters in the parameter_set object from a file

        :param str out_file: name of output file from which parameters are read
        :param int n: line number of data in output file (excluding titles); -1 means the last line
        :returns: a dict of the line read in out_file

        """
        par = qcm.parameter_set()
        try:
            D = np.genfromtxt(out_file, names=True, dtype=None, encoding="utf8")
        except Exception as e:
            raise ValueError(
                "The file containing the solutions could not be read!"
            ) from e
        data = {}
        if len(D.shape) == 0:
            D = np.expand_dims(D, axis=0)
        if n >= D.shape[0]:
            raise ValueError(
                "The data set has only {:d} solutions (<= {:d})".format(D.shape[0], n)
            )
        for x in par:
            if par[x][1] != None:
                continue
            if x in D.dtype.names:
                self.set_parameter(x, D[x][n], pr=pr)
            for x in D.dtype.names:
                data[x] = D[x][n]
        return data

    # -----------------------------------------------------------------------------------------------
    def fidelity(self, I1, I2, clus=0):
        """
        computes the fidelity between the two instances I1 and I2, i.e. the overlap squared of the ground states (or generalization thereof in case of a mixed state)

        :param model_instance I1: first model instance
        :param model_instance I2: second model instance
        :param int clus: label of the system (0-based; ED system index, which differs from the cluster index when clusters share a system)

        """

        return qcm.fidelity(I1.label * self.nsys + clus, I2.label * self.nsys + clus)

    # -----------------------------------------------------------------------------------------------
    def finalize(self):
        """
        Sets some data for the model following the first instance declaration
        e.g.  the mixing state of the system:

        * 0 -- normal.  GF matrix is n x n, n being the number of sites
        * 1 -- anomalous. GF matrix is 2n x 2n
        * 2 -- spin-flip.  GF matrix is 2n x 2n
        * 3 -- anomalous and spin-flip (full Nambu doubling).  GF matrix is 4n x 4n
        * 4 -- up and down spins different.  GF matrix is n x n, but computed twice, with spin_down = false and true

        """
        self.mixing = qcm.mixing()
        self.dimGF_red = qcm.reduced_Green_function_dimension()
        self.dimGF = qcm.Green_function_dimension()
        self.nmixed = self.dimGF // self.nsites
        self.dimGFC = np.zeros(self.nclus, dtype=int)
        self.nband = qcm.model_size()[1]
        for i in range(self.nclus):
            self.dimGFC[i] = self.clus[i].nsites * self.nmixed
        self.is_closed = True

    # -----------------------------------------------------------------------------------------------
    def compact_tiling(self, A, k):
        r"""
        Symmetrizes a ``dim_GF`` matrix with respect to cluster translations at wavevector **k**.

        For each element :math:`A[s(x), s(x')]` with link :math:`\mathbf{d} = x' - x`, the result is:

        .. math::
            A_{\rm ct}[s(x), s(x')] = \frac{1}{L_c} \sum_y A[s(y),\, s(f(y+d))]\, e^{i\mathbf{k}\cdot\boldsymbol{\delta}}

        where :math:`f(y+d)` folds :math:`y+d` back into the super unit cell and
        :math:`\boldsymbol{\delta}` is the wrapping superlattice vector.

        :param A: input matrix (ndarray of shape ``(d, d)``, complex, ``d`` = ``dim_GF``)
        :param k: wavevector (ndarray(3)) in the same convention as :py:func:`tk`: :math:`k_{\rm phys}\,a/(2\pi)`, where :math:`a` is the primitive lattice constant. The inter-cluster Bloch phase for wrapping vector :math:`\mathbf{R}` (in primitive lattice units) is :math:`e^{i\mathbf{k}\cdot\mathbf{R}\,2\pi}`.
        :returns: symmetrized matrix (ndarray of shape ``(d, d)``, complex)

        """
        return qcm.compact_tiling(A, k)

    # -----------------------------------------------------------------------------------------------
    def periodize_matrix(self, A, k):
        r"""
        Periodizes a ``dim_GF`` matrix (Green function, CPT Green function or
        self-energy) into the reduced band-space matrix of dimension
        ``dimGF_red`` (= nband * n_mixed), at wavevector **k**.

        :param A: input matrix (ndarray of shape ``(d, d)``, complex, ``d`` = ``dim_GF``)
        :param k: wavevector (ndarray(3)) in the superdual basis (same convention as :py:meth:`compact_tiling`)
        :returns: periodized matrix (ndarray of shape ``(dimGF_red, dimGF_red)``, complex)

        """
        return qcm.periodize_matrix(A, k)

    # -----------------------------------------------------------------------------------------------
    def periodize_vector(self, v, k):
        r"""
        Periodizes a ``dim_GF`` vector into the reduced band-space vector of
        dimension ``dimGF_red`` (= nband * n_mixed), at wavevector **k**.

        :param v: input vector (ndarray of shape ``(d,)``, complex, ``d`` = ``dim_GF``)
        :param k: wavevector (ndarray(3)) in the superdual basis (same convention as :py:meth:`compact_tiling`)
        :returns: periodized vector (ndarray of shape ``(dimGF_red,)``, complex)

        """
        return qcm.periodize_vector(v, k)

    # -----------------------------------------------------------------------------------------------
    def write_definition(self, filename=None, str=False):
        """Writes a Python file containing the code necessary to define this lattice_model.

        The generated file contains calls to cluster_model, cluster and lattice_model
        constructors and their operator-adding methods, reproducing the full model definition.

        :param str filename: path of the Python file to write. Required unless str=True.
        :param bool str: if True, return the content as a string instead of writing to a file.
        :returns: None, or the definition string if str=True
        """
        lines = ['import pyqcm', '']

        # --- cluster_model definitions (deduplicated, preserving order) ---
        seen = set()
        clus_models = []
        for c in self.clus:
            if c.sys is not None:
                for s in c.sys:
                    if s.name not in seen:
                        seen.add(s.name)
                        clus_models.append(s)

        for s in clus_models:
            args = [repr(s.n_sites)]
            if s.n_bath != 0:
                args.append(f'n_bath={s.n_bath}')
            args.append(f'name={repr(s.name)}')
            if s.generators is not None:
                args.append(f'generators={repr(s.generators)}')
            if s.bath_irrep:
                args.append(f'bath_irrep=True')
            lines.append(f'{s.name} = pyqcm.cluster_model({", ".join(args)})')
            for op_name, op_type, elem, is_complex in s.operators:
                method = 'new_operator_complex' if is_complex else 'new_operator'
                lines.append(f'{s.name}.{method}({repr(op_name)}, {repr(op_type)}, {repr(elem)})')
            lines.append('')

        # --- cluster definitions ---
        clus_varnames = []
        for i, c in enumerate(self.clus):
            varname = f'clus{i}'
            clus_varnames.append(varname)
            if c.ref is not None:
                ref_var = clus_varnames[c.ref.index]
                lines.append(f'{varname} = pyqcm.cluster({ref_var}, {repr(c.sites)}, pos={repr(c.pos)})')
            else:
                if len(c.sys) == 1:
                    sys_arg = c.sys[0].name
                else:
                    sys_arg = '[' + ', '.join(s.name for s in c.sys) + ']'
                lines.append(f'{varname} = pyqcm.cluster({sys_arg}, {repr(c.sites)}, pos={repr(c.pos)})')
        lines.append('')

        # --- lattice_model constructor ---
        clus_arg = clus_varnames[0] if len(clus_varnames) == 1 else '[' + ', '.join(clus_varnames) + ']'
        lm_args = [repr(self.name), clus_arg, repr(self.superlattice)]
        if self.lattice is not None:
            lm_args.append(f'lattice={repr(self.lattice)}')
        if self.hybrid_file:
            lm_args.append(f'hybrid_file={repr(self.hybrid_file)}')
        lines.append(f'model = pyqcm.lattice_model({", ".join(lm_args)})')
        lines.append('')

        # --- lattice-level operator calls ---
        if self.current_dir is not None:
            lines.append(f'model.current_dir = {repr(self.current_dir)}')
        for method, args, kwargs in self.operator_calls:
            parts = [repr(a) for a in args]
            for k, v in kwargs.items():
                if v is None and k == 'orbitals':
                    continue  # omit default None for orbitals
                if v is None and k == 'link':
                    continue  # omit default None for link
                parts.append(f'{k}={repr(v)}')
            lines.append(f'model.{method}({", ".join(parts)})')

        # --- target sectors ---
        if self.target_sectors is not None:
            lines.append(f'model.set_target_sectors({repr(list(self.target_sectors))})')
            lines.append('')

        # --- parameter set (structure + current values, if defined) ---
        try:
            P = self.parameter_set()
            lines.append('')
            lines.append('model.set_parameters("""')
            for name, (value, overlord, multiplier) in P.items():
                if overlord is None:
                    lines.append(f'    {name}={value!r}')
                else:
                    lines.append(f'    {name}={multiplier!r}*{overlord}')
            lines.append('""")')
        except Exception:
            pass  # parameter set not yet defined

        content = '\n'.join(lines) + '\n'
        if str:
            return content
        with open(filename, 'w') as f:
            f.write(content)

    # -----------------------------------------------------------------------------------------------
    # imports further functions from other source files

    from ._draw import draw_cluster_operator, draw_operator
    from ._loop import (  # ,flexible_loop
        Hartree_procedure,
        controlled_fade,
        controlled_loop,
        fade,
        linear_loop,
        loop_from_file,
        loop_from_table,
    )

    # -----------------------------------------------------------------------------------------------
    def model_instance(self):
        """Initiates a new instance of the lattice model
        :returns: A model_instance object

        """

        return model_instance(self)

####################################################################################################
class model_instance:
    """
    Describes a particular instance of the lattice model, i.e., for a given set of parameters

    :param lattice_model model: the (unique) lattice model
    :param int label: a unique label for the model instance. Most of the time the default is fine. Exception when two concurrent instances are needed.

    :ivar bool is_complex: True if the instance has a complex-valued state, as opposed to real

    """

    count = 0
    gen_props = {}
    print_dependent = False

    def __init__(self, model):
        if not isinstance(model, lattice_model): raise ValueError('The first argument of "model_instance()" should be a lattice_model object')
        self.label = model_instance.count
        model_instance.count += 1
        self.model = model
        qcm.new_model_instance(self.label)
        if not self.model.is_closed: self.model.finalize()
        self.is_complex = qcm.complex_HS(self.label)

        self.props = {}
        self.props["model"] = model.name
        P = model.parameters()
        Pset = model.parameter_set()
        if self.print_dependent:
            for x in P:
                self.props[x] = P[x]
        else:
            for x in P:
                if Pset[x][1] == None:
                    self.props[x] = P[x]
        self.props["script"] = script_file()

        # special solver (the function solver(...) must use I.read() at the end)
        if solver != None:
            solver(self)

        self._apply_surrogates()

        # bools to record tasks that risk being asked more than once
        self.averages_done = False
        self.hybrid_version = model.hybrid_version  # version of the external hybridization used by the props

    # -----------------------------------------------------------------------------------------------
    def __del__(self):
        qcm.erase_model_instance(self.label)

    # -----------------------------------------------------------------------------------------------
    def reset(self):
        """
        Resets the model instance to the current parameters, with the same label

        """
        qcm.new_model_instance(self.label)
        self.is_complex = qcm.complex_HS(self.label)
        self._apply_surrogates()

    # -----------------------------------------------------------------------------------------------
    def _apply_surrogates(self):
        """
        Sets the Green function of the systems whose cluster model has a surrogate (see set_surrogate()),
        before any ED is done. Records in self.surrogate_used, for each system, whether the surrogate was used.
        """
        self.surrogate_used = [False] * self.model.nsys
        if len(surrogates) == 0:
            return
        for s in range(self.model.nsys):
            S = surrogates.get(self.model.systems[s].name)
            if S is not None:
                self.surrogate_used[s] = bool(S.inject(self, s))
        if any(self.surrogate_used):
            self.props['surrogate'] = ''.join('1' if x else '0' for x in self.surrogate_used)

    # -----------------------------------------------------------------------------------------------
    def qmatrix_blocks(self, sys=0, spin_down=False):
        """
        Returns the Lehmann representation of the Green function in the basis of symmetric orbitals, i.e.,
        one block per irreducible representation of the cluster symmetry group.

        :param int sys: label of the system (0-based)
        :param bool spin_down: if True, the spin-down part (only when spin up and down are distinct)
        :returns: list, for each irreducible representation r, of (W, Q): the M_r poles and the M_r x L_r
            amplitudes, with G_r[a,b](z) = sum_n Q[n,a] conj(Q[n,b]) / (z - W[n]). The transformation to the
            site basis is given by :meth:`symmetry_basis`.
        """
        return qcm.qmatrix_blocks(self.label * self.model.nsys + sys, spin_down)

    # -----------------------------------------------------------------------------------------------
    def symmetry_basis(self, sys=0):
        """
        Returns the transformation between symmetric orbitals and cluster sites.

        :param int sys: label of the system (0-based)
        :returns: (S, dims, n_mixed): S[i,a] is the component on site a of symmetric orbital i (the symmetric
            orbitals of irrep r are i = sum(dims[:r]) ... sum(dims[:r+1])-1); dims[r] is the number of symmetric
            orbitals in irrep r; n_mixed is the number of Nambu/spin components (the Green function has dimension
            n_mixed x number of sites, the components being stacked as blocks of all sites)
        """
        return qcm.symmetry_basis(self.label * self.model.nsys + sys)

    # -----------------------------------------------------------------------------------------------
    def set_qmatrix(self, energy, Q, Q_down=None, sys=0, sector=''):
        """
        Sets the Green function of a system from an externally computed Lehmann representation (in the basis
        of symmetric orbitals, same format as :meth:`qmatrix_blocks`) and its ground state energy, instead of
        solving it by ED. Must be called before anything triggers the ED of that system. Afterwards, Green
        functions, self-energies, CDMFT, averages of one-body operators and the ground state energy are
        available, but not quantities that require the wavefunction (e.g. averages of interactions).

        :param float energy: ground state energy of the cluster
        :param Q: list, for each irrep, of (W, Q) (poles (M_r,), amplitudes (M_r, L_r))
        :param Q_down: same for the spin-down part (only when spin up and down are distinct)
        :param int sys: label of the system (0-based)
        :param str sector: sector of the ground state (for information only)
        :returns: None
        """
        f = lambda B: [(np.asarray(w, dtype=float).tolist(), np.asarray(q, dtype=complex).ravel().tolist()) for w, q in B]
        qcm.set_qmatrix(self.label * self.model.nsys + sys, float(energy), f(Q), f(Q_down) if Q_down is not None else [], sector)

    # -----------------------------------------------------------------------------------------------
    def susceptibility_poles(self, op_name, clus=0):
        """
        Computes the Lehmann representation of the dynamic susceptibility of an operator

        :param str name: name of the operator
        :param int clus: label of the system (0-based; ED system index, which differs from the cluster index when clusters share a system)
        :returns [(float,float)]: array of 2-tuple (pole, residue)

        """

        return qcm.susceptibility_poles(op_name, self.label * self.model.nsys + clus)

    # -----------------------------------------------------------------------------------------------
    def susceptibility(self, op_name, freqs, clus=0):
        """
        Computes the dynamic susceptibility of an operator point by point

        :param str op_name: name of the operator
        :param [complex] freqs: array of complex frequencies
        :param int clus: label of the system (0-based; ED system index, which differs from the cluster index when clusters share a system)
        :returns: array of complex susceptibilities

        """

        return qcm.susceptibility(op_name, freqs, self.label * self.model.nsys + clus)

    # -----------------------------------------------------------------------------------------------
    def qmatrix(self, sys=0):
        """
        Returns the Lehmann representation of the Green function

        :param int sys: label of the system (0-based)
        :returns: 2-tuple made of
            1. the array of M real eigenvalues, M being the number of poles in the representation
            2. a rectangular (L x M) matrix (real of complex), L being the dimension of the Green function

        """

        return qcm.qmatrix(self.label * self.model.nsys + sys)

    # -----------------------------------------------------------------------------------------------
    def hybridization_function_lehmann(self, sys=0, spin_down=False):
        """
        Returns the Lehmann representation of the hybridization function, i.e.
        the bath pole energies and the cluster-bath hopping amplitudes:

            Gamma(z) = sum_i Q[:,i] Q[:,i]^dagger / (z - W[i])

        :param int sys: label of the system (0-based)
        :param bool spin_down: if True, returns the spin-down representation
        :returns: a green_structure.lehmann_matrix built from the bath energies
            (W) and the cluster-bath hybridization amplitudes (Q)
        """
        from .green_structure import lehmann_matrix

        W, Q = qcm.hybridization(spin_down, self.label * self.model.nsys + sys)
        return lehmann_matrix(W, Q.T)

    # -----------------------------------------------------------------------------------------------
    def combined_mcf(self, sys=0, k=None, pr=False):
        """
        Returns the combined matrix continued fraction (MCF) for the cluster Green function.

        The combined MCF encodes G = G_e + G_h^T in a single object whose evaluate()
        gives the full Green function directly.

        Only available when ``GF_method`` has been set to ``'M'`` and the global
        parameter ``combine_mcf`` is ``True``.  Raises an exception otherwise.

        :param int sys: label of the system (0-based)
        :param k: wavevector (ndarray(3)). If None, cluster mfc is returned
        :param bool pr: if True, prints the MCF blocks in addition to returning them
        :returns: 3-tuple ``(W, A, B)`` where

            * ``W``  -- ``(L, L)`` complex ndarray, weight matrix
            * ``A``  -- list of M ``(L, L)`` complex ndarrays, diagonal blocks
            * ``B``  -- list of M ``(L, L)`` complex ndarrays, off-diagonal QR blocks

            L is the dimension of the Green function, M is the number of floors.
        """

        if pr is False:
            return qcm.combined_mcf(self.label * self.model.nsys + sys, k)
        else:
            W, A, B = qcm.combined_mcf(self.label * self.model.nsys + sys, k)
            print('W = \n' + str(W))
            for i,x in enumerate(A):
                print('A[' + str(i) + '] = \n' + str(x))
            for i,x in enumerate(B):
                print('B[' + str(i) + '] = \n' + str(x))
            return W, A, B

    # -----------------------------------------------------------------------------------------------
    def green_representation(self, sys=0, k=None):
        """
        Exports the ED Green function representation into the green_structure
        classes (lehmann_matrix / continued_fraction_matrix), choosing the
        mapping according to the current GF_method and combine_mcf global
        parameters:

        * ``GF_method == 'M'``, or ``GF_method == 'L'`` with ``combine_mcf ==
          True``: returns a ``green_structure.continued_fraction_matrix`` built
          from :meth:`combined_mcf`. The weight matrix becomes the block ``B[0]``
          and the unused trailing (truncation-residual) block is dropped, so
          that ``evaluate()`` reproduces the Green function exactly.

        * ``GF_method == 'L'`` with ``combine_mcf == False`` (the default):
          returns a ``green_structure.lehmann_matrix`` built from
          :meth:`qmatrix`. ``k`` is not supported in this case (``qmatrix`` is
          cluster-level only).

        * ``GF_method == 'M'`` with ``combine_mcf == False``: raises, since no
          binding exposes the individual (non-combined) per-sector MCF; set
          ``combine_mcf = True`` to use this method with ``GF_method = 'M'``.

        * ``GF_method == 'F'``: the per-orbital-pair Lanczos runs behind 'F'
          each truncate independently (see ``continued_fraction_set``), so
          there is no shared pole structure to place in ``lehmann_matrix`` or
          ``continued_fraction_matrix``. This returns a plain callable
          ``g(z) -> (L, L) complex ndarray`` instead, evaluating the exact
          Green function (the same combination formula used internally by
          ``continued_fraction_set::Green_function``).

        :param int sys: label of the system (0-based)
        :param k: wavevector (ndarray(3)), only meaningful when the combined
            MCF path is used (``GF_method='M'``, or ``'L'`` with
            ``combine_mcf=True``). Must be None otherwise.
        :returns: a ``lehmann_matrix``, a ``continued_fraction_matrix``, or
            (for ``GF_method='F'``) a callable ``z -> G(z)``.
        """
        from .green_structure import lehmann_matrix, continued_fraction_matrix

        gf_method = get_global_parameter('GF_method')
        combine_mcf = bool(get_global_parameter('combine_mcf'))

        if combine_mcf and gf_method in ('L', 'M'):
            W, A, B = self.combined_mcf(sys, k)
            L = W.shape[0]
            if len(A) == 0:
                A_arr = np.empty((0, L, L), dtype=complex)
                B_arr = np.empty((0, L, L), dtype=complex)
            else:
                A_arr = np.asarray(A, dtype=complex)
                B_arr = np.asarray([W] + list(B[:-1]), dtype=complex)
            return continued_fraction_matrix(A_arr, B_arr)

        if k is not None:
            raise ValueError(
                "green_representation: k is only supported when the combined MCF "
                "path is used (GF_method='M', or 'L' with combine_mcf=True)"
            )

        if gf_method == 'L':
            W, Q = self.qmatrix(sys)
            return lehmann_matrix(W, Q.T)

        if gf_method == 'M':
            raise RuntimeError(
                "green_representation: GF_method='M' requires the global parameter "
                "'combine_mcf' to be set to True (no individual, non-combined MCF "
                "is exposed to Python)."
            )

        if gf_method == 'F':
            label = self.label * self.model.nsys + sys
            return lambda z: qcm.Green_function(z, False, label, False)

        raise ValueError(f"green_representation: unrecognized GF_method '{gf_method}'")


    # -----------------------------------------------------------------------------------------------
    def write_hdf5(self, filename, sys=0):
        """
        Writes the solved cluster model instance to an HDF5 file.

        The data for system *sys* is stored inside an HDF5 group named
        ``"cluster_{sys}"`` within *filename*.  The file is created if it
        does not yet exist; if it does, the group is added to it.

        :param str filename: path to the HDF5 file
        :param int sys: label of the system (0-based)
        :returns: None
        """
        label  = self.label * self.model.nsys + sys
        group  = "cluster_{:d}".format(sys)
        qcm.write_instance_to_hdf5(filename, group, label)

    # -----------------------------------------------------------------------------------------------
    def read_hdf5(self, filename, sys=0, set_parameters=False):
        """
        Reads the solved cluster model instance from an HDF5 file previously
        written by :meth:`write_hdf5`.

        :param str filename: path to the HDF5 file
        :param int sys: label of the system (0-based)
        :param bool set_parameters: if True, update the model parameters to
            the values stored in the file before loading the solution.
        :returns: None
        """
        label  = self.label * self.model.nsys + sys
        group  = "cluster_{:d}".format(sys)
        if set_parameters:
            import h5py
            with h5py.File(filename, 'r') as f:
                params = {k: float(v) for k, v in f[group]['params'].attrs.items()}
            valid = set(self.model.parameter_set().keys())
            suffix = f'_{sys + 1}'
            for name, val in params.items():
                if name in valid:
                    self.model.set_parameter(name, val)
                elif name + suffix in valid:
                    self.model.set_parameter(name + suffix, val)
        qcm.read_instance_from_hdf5(filename, group, label)

    # -----------------------------------------------------------------------------------------------
    def write_all_hdf5(self, filename):
        """
        Writes the solved model instance (all clusters) to a **single** HDF5 file.

        Each cluster is stored in its own group ``"cluster_0"``,
        ``"cluster_1"``, ... within *filename*.  The full model definition (as
        executable Python code) is stored as the root attribute
        ``"model_definition"`` of the HDF5 file.

        :param str filename: path to the HDF5 file
        :returns: None
        """
        for s in range(self.model.nsys):
            self.write_hdf5(filename, sys=s)
        import h5py
        with h5py.File(filename, 'a') as f:
            f.attrs['model_definition'] = self.model.write_definition(str=True)

    # -----------------------------------------------------------------------------------------------
    def read_all_hdf5(self, filename, set_parameters=False):
        """
        Reads the solved model instance (all clusters) from a single HDF5 file
        previously written by :meth:`write_all_hdf5`.

        :param str filename: path to the HDF5 file
        :param bool set_parameters: if True, update the model parameters to
            the values stored in the file before loading the solution.
        :returns: None
        """
        for s in range(self.model.nsys):
            self.read_hdf5(filename, sys=s, set_parameters=set_parameters)

    # -----------------------------------------------------------------------------------------------
    def parameters(self, param=None):
        """
        Returns the values of the parameters of the instance (as opposed to the parameter_set object)

        :returns: a dict {string,float}

        """

        par = qcm.instance_parameters(self.label)
        if param == None:
            return par
        else:
            V = [par[x] for x in param]
            return np.array(V)

    # -----------------------------------------------------------------------------------------------
    def averages(self, ops=None, file="averages.tsv", pr=False):
        """
        Computes the lattice averages of the operators present in the model

        :param [str] ops: list of operators to compute the average of. If empty, then computes the averages of all one-body operators.
        :param str file: name of the file in which the information is appended
        :returns: a dict giving the values of the averages for each parameter
        :rtype: {str,float}

        """
        self.ground_state()
        if ops is None:
            ops = []
        ave = qcm.averages(ops, self.label)

        if self.hybrid_version != self.model.hybrid_version:  # the external hybridization was replaced
            self.averages_done = False
            self.hybrid_version = self.model.hybrid_version
        if not self.averages_done:
            self.props["E_kin"] = qcm.kinetic_energy(self.label)
            for x in ave:
                self.props[x + "_ave"] = ave[x]

            if pr:
                for x in ave:
                    print("<{:s}> = {:1.9g}".format(x, ave[x]))

            self.GS_consistency()
            self.write_summary(file)
            self.averages_done = True
        return ave

    # -----------------------------------------------------------------------------------------------
    def cluster_Green_function(self, z, clus=0, spin_down=False, blocks=False):
        """
        Computes the cluster Green function at a given complex frequency

        :param complex z: frequency
        :param int clus: label of the cluster (0 to the number of clusters-1)
        :param bool spin_down: true is the spin down sector is to be computed (applies if mixing = 	4)
        :param bool blocks: true if returned in the basis of irreducible representations
        :returns: a complex-valued matrix

        """

        return qcm.cluster_Green_function(clus, z, spin_down, self.label, blocks)

    # -----------------------------------------------------------------------------------------------
    def cluster_hopping_matrix(self, clus=0, spin_down=False):
        """
        Returns the one-body matrix of cluster no i

        :param clus: label of the cluster (0 to the number of clusters - 1)
        :param bool spin_down: True is the spin down sector is to be computed (applies if mixing = 4)
        :returns: a complex-valued matrix

        """
        if clus >= self.model.nclus:
            raise ValueError("cluster label out of range")
        return qcm.cluster_hopping_matrix(clus, spin_down, self.label)

    # -----------------------------------------------------------------------------------------------
    def write_impurity_problem(self, s=0, bath_diag=False, file="impurity.tsv"):
        """
        Writes to a file the data defining the impurity problem

        :param s: label of the system (starts at 0)
        :param file: name of the output file

        """

        lab = self.label * self.model.nsys + s
        clus = self.model.sys_clus[s]
        CM = self.model.systems[s]
        with open(file, "w") as f:
            f.writelines(
                "n_sites: {:d}\nn_bath: {:d}\nmixing: {:d}\n".format(
                    CM.n_sites, CM.n_bath, self.model.mixing
                )
            )
            if self.is_complex:
                f.writelines("complex\n")
            f.writelines("sites:\n")
            for x in self.model.clus[clus].sites:
                f.writelines("{:d}\t{:d}\t{:1.8g}\n".format(x[0], x[1], x[2]))
            f.writelines("tij:\n")
            T = qcm.hopping_matrix(False, bath_diag, lab, True)
            if not self.is_complex:
                T = np.real(T)
            np.savetxt(f, T, delimiter="\t", fmt="%1.8g")
            if self.model.mixing == 4:
                T = qcm.hopping_matrix(True, bath_diag, lab, True)
                if not self.is_complex:
                    T = np.real(T)
                f.writelines("tij_down:\n")
                np.savetxt(f, T, delimiter="\t", fmt="%1.8g")
            f.writelines("interactions:\n")
            U = self.interactions(clus)
            for x in U:
                f.writelines("{:d}\t{:d}\t{:1.8g}\n".format(x[0], x[1], x[2]))

    # -----------------------------------------------------------------------------------------------
    def write_Green_function(self, sys=0, file="GF.tsv"):
        """
        Writes the Lehmann representation of the Green function to a file

        :param clus: label of the cluster (0 to the number of clusters - 1)
        :param str S: long string containing the solution

        :param clus: label of the cluster (0 to the number of clusters - 1)
        :param file: name of the output file

        """

        W, Q = self.qmatrix(sys)
        if self.is_complex:
            Z = np.empty((W.shape[0], Q.shape[1] + 1), dtype=complex)
            Z[:, 1:] = np.round(Q, 8)
        else:
            Z = np.empty((W.shape[0], Q.shape[1] + 1), dtype=float)
            Z[:, 1:] = np.round(np.real(Q), 8)
        Z[:, 0] = W
        np.savetxt(file, Z, delimiter="\t", fmt="%1.8g")

    # -----------------------------------------------------------------------------------------------
    def cluster_self_energy(self, z, clus=0, spin_down=False):
        """
        Computes the cluster self-energy

        :param complex z: frequency
        :param int clus: label of the cluster (0 to the number of clusters -1)
        :param bool spin_down: true is the spin down sector is to be computed (applies if mixing = 	4)
        :returns: a complex-valued matrix

        """

        return qcm.cluster_self_energy(clus, z, spin_down, self.label)

    # -----------------------------------------------------------------------------------------------
    def Green_function_average(self, sys=0, spin_down=False):
        """
        Computes the cluster Green function average (integral over frequencies)

        :param int sys: label of the system (0-based)
        :param bool spin_down: true is the spin down sector is to be computed (applies if mixing = 	4)
        :returns: a complex-valued matrix

        """
        return qcm.Green_function_average(
            self.label * self.model.nsys + sys, spin_down
        )

    # -----------------------------------------------------------------------------------------------
    def interactions(self, sys=0):
        """
        returns the density-density interactions on a specific cluster

        :param int sys: label of the system (0-based)
        :returns: a list of matrix elements tuples (i,j,v)

        """

        return qcm.interactions(self.label * self.model.nsys + sys)

    # -----------------------------------------------------------------------------------------------
    def CPT_Green_function(self, z, k, spin_down=False):
        r"""
        Computes the CPT Green function at a given frequency

        :param z: complex frequency
        :param k: single wavevector (ndarray(3)) or array of wavevectors (ndarray(N,3)) in units of :math:`2\pi`
        :param bool spin_down: True is the spin down sector is to be computed (applies if mixing = 4)
        :returns: a single or an array of complex-valued matrices

        """

        return qcm.CPT_Green_function(z, k, spin_down, self.label)

    # -----------------------------------------------------------------------------------------------
    def CPT_Green_function_grid(self, iw, ik):
        r"""
        Computes the CPT Green function at a frequency and wavevector indexed in the external hybridization grids.
        Requires the model to have been created with a non-empty ``hybrid_file``.

        :param int iw: index of the frequency in the external hybridization frequency array
        :param int ik: index of the wavevector in the external hybridization wavevector array
        :returns: a complex-valued matrix

        """

        return qcm.CPT_Green_function_grid(iw, ik, self.label)

    # -----------------------------------------------------------------------------------------------
    def CPT_Green_function_inverse(self, z, k, spin_down=False):
        r"""
        Computes the inverse CPT Green function at a given frequency

        :param z: complex frequency
        :param k: single wavevector (ndarray(3)) or array of wavevectors (ndarray(N,3)) in units of :math:`2\pi`
        :param bool spin_down: True is the spin down sector is to be computed (applies if mixing = 4)
        :returns: a single or an array of complex-valued matrices

        """

        return qcm.CPT_Green_function_inverse(z, k, spin_down, self.label)

    # -----------------------------------------------------------------------------------------------
    def Green_integral(self, spin_down=False, clus=0):
        """
        Computes the frequency-integrated Green function

        :param bool spin_down: True is the spin down sector is to be computed (applies if mixing = 4)
        :param int clus: label of the cluster (starts at 1). If clus > 0, integrates the cluster Green function for cluster 'clus'. If clus = 0, then computes the integral over frequencies of the momentum-integrated CPT Green function. The momentum integration is done on the same regular grid as in CDMFT, as set by the global parameter "kgrid_side".
        :returns: a complex-valued matrix

        """

        return qcm.Green_integral(spin_down, clus, self.label)

    # -----------------------------------------------------------------------------------------------
    def dispersion(self, k, spin_down=False):
        r"""
        Computes the dispersion relation for a single or an array of wavevectors

        :param wavevector k: single wavevector (ndarray(3)) or array of wavevectors (ndarray(N,3)) in units of :math:`2\pi`
        :param bool spin_down: True is the spin down sector is to be computed (applies if mixing = 4)
        :returns: a single (ndarray(d)) or an array (ndarray(N,d)) of real values (energies). d is the reduced GF dimension.

        """
        return qcm.dispersion(k, spin_down, self.label)

    # -----------------------------------------------------------------------------------------------
    def epsilon(self, k, spin_down=False):
        r"""
        Computes the hopping matrix (orbital basis) for a single or an array of wavevectors

        :param wavevector k: single wavevector (ndarray(3)) or array of wavevectors (ndarray(N,3)) in units of :math:`2\pi`
        :param bool spin_down: True is the spin down sector is to be computed (applies if mixing = 4)
        :returns: a single (ndarray(d,d)) or an array (ndarray(N,d,d)) of complex values. d is the reduced GF dimension.

        """
        return qcm.epsilon(k, spin_down, self.label)

    # -----------------------------------------------------------------------------------------------
    def dos(self, z, use_grid=False):
        """
        computes the density of states at a given frequency.

        :param complex z: frequency
        :param bool use_grid: if True, the wavevector integral is done on a fixed regular grid whose size is set by the global parameter "kgrid_side"; otherwise adaptive cubature is used (default).
        :returns: ndarray(d) of real values, d being the reduced GF dimension

        """
        return qcm.dos(z, self.label, use_grid)

    # -----------------------------------------------------------------------------------------------
    def Green_function_solve(self):
        """
        Usually, the Green function representation is computed only when needed, in a just-in-time fashion (i.e. in a lazy way).
        This forces the computation of the Green function representation for the current instance (i.e. non lazy).

        :returns: None

        """
        self.ground_state()
        qcm.Green_function_solve(self.label)

    # -----------------------------------------------------------------------------------------------
    def ground_state(self, file=None, pr=False, var=False):
        """
        Computes the ground state of the cluster(s).

        :param str file: name of the file in which the cluster averages are printed (if not None)
        :param bool pr: if True, prints the result on the screen
        :param bool var: if True, prints the variances of the operators as well
        :returns: a list of pairs (float, str) of the ground state energy and sector string, for each cluster of the system

        """

        GS = qcm.ground_state(self.label)

        for s in range(self.model.nsys):
            self.cluster_averages(s, var=var)  # also stores the averages in self.props
            self.props["E0_{:d}".format(s + 1)] = GS[s][0]
            self.props["sector_{:d}".format(s + 1)] = GS[s][1]
            self.props["n_{:d}".format(s + 1)] = self.Green_function_density(s)
        if file is not None:
            self.write_summary(file)
        if pr:
            for s,x in enumerate(GS):
                print("system {:d} : E0 = {:f}\tsector =  {:s}".format(s, x[0], x[1]))
        return GS

    # -----------------------------------------------------------------------------------------------
    def cluster_averages(self, sys=0, pr=False, var=False):
        """
        Computes the average and variance of all operators of the cluster model in the cluster ground state.
        The averages are also stored in the instance's properties (hence written by write_summary())
        as '<op>_<sys>_ave' (and the variances as '<op>_<sys>_var' if var is True), sys starting at 1.

        :param int sys: label of the system
        :param bool pr: if True, prints the result on the screen
        :param bool var: if True, also stores the variances in the instance's properties
        :returns: a dict str : (float, float) with the averages and variances as a function of operator name

        """
        ave = qcm.cluster_averages(self.label * self.model.nsys + sys)
        s = "@" + str(sys + 1)

        res = [key for key, val in ave.items() if s in key]
        for x in res:
            ave[x[0 : -len(s)]] = ave[x]

        for x in ave:
            if "@" in x:
                continue
            self.props["{:s}_{:d}_ave".format(x, sys + 1)] = ave[x][0]
            if var:
                self.props["{:s}_{:d}_var".format(x, sys + 1)] = ave[x][1]

        if pr:
            print(
                "\nAverages and variances of operators on system {:d} of cluster {:d}".format(
                    sys + 1, self.model.sys_clus[sys]
                )
            )
            for x in ave:
                print(
                    "<{:s}> = {:1.9g}\tvar({:s}) = {:g}".format(
                        x, ave[x][0], x, ave[x][1]
                    )
                )

        return ave

    # -----------------------------------------------------------------------------------------------
    def Lehmann_Green_function(self, k, orb=1, spin_down=False):
        r"""
        Computes the Lehmann representation of the periodized Green function for a set of wavevectors

        :param k: single wavevector (ndarray(3)) or array of wavevectors (ndarray(N,3)) in units of :math:`2\pi`
        :param int orb: orbital index (starts at 1)
        :param bool spin_down: True is the spin down sector is to be computed (applies if mixing = 4)
        :returns: a pair {poles, residues}, each of poles and residues being itself a list.

        """

        if self.model.has_bath:
            raise ValueError(
                "The lattice model contains clusters with bath orbitals. The Lehmann representation of the lattice Green function cannot be obtained."
            )
        return qcm.Lehmann_Green_function(k, orb, spin_down, self.label)

    # -----------------------------------------------------------------------------------------------
    def hybridization_function(self, z, clus=0, spin_down=False):
        """
        Returns the hybridization function for cluster 'cluster' and instance 'label'

        :param int clus: label of the cluster (0 to the number of clusters-1)
        :param complex z: frequency
        :param bool spin_down: True is the spin down sector is to be computed (applies if mixing = 4)
        :returns: a complex-valued matrix

        """
        return qcm.hybridization_function(z, spin_down, clus, self.label)

    def hybridization_function_sys(self, z, sys=0, spin_down=False):
        """
        Returns the hybridization function for system 'sys', relative to the current instance

        :param int sys: label of the system, relative to the instance (0 to the number of systems-1)
        :param complex z: frequency
        :param bool spin_down: True is the spin down sector is to be computed (applies if mixing = 4)
        :returns: a complex-valued matrix

        """
        return qcm.hybridization_function_sys(z, spin_down, sys, self.label)

    # -----------------------------------------------------------------------------------------------
    def momentum_profile(self, name, k):
        r"""
        Computes the momentum-resolved average of an operator

        :param str name: name of the lattice operator
        :param k: array of wavevectors (ndarray(N,3)) in units of :math:`2\pi`
        :returns: an array of values

        """

        return qcm.momentum_profile(name, k, self.label)

    # -----------------------------------------------------------------------------------------------
    def instance_parameters(self):
        """
        Returns the values of the parameters in a given instance

        :returns: a dict {string,float}

        """
        return qcm.instance_parameters(self.label)

    # -----------------------------------------------------------------------------------------------
    def periodized_Green_function(self, z, k, spin_down=False):
        r"""
        Computes the periodized Green function at a given frequency and wavevectors

        :param complex z: frequency
        :param k: single wavevector (ndarray(3)) or array of wavevectors (ndarray(N,3)) in units of :math:`2\pi`
        :param bool spin_down: true is the spin down sector is to be computed (applies if mixing = 4)
        :returns: a single (d,d) or an array (N,d,d) of complex-valued matrices. d is the reduced GF dimension.

        """
        return qcm.periodized_Green_function(z, k, spin_down, self.label)

    # -----------------------------------------------------------------------------------------------
    def periodized_Green_function_element(self, r, c, z, k, spin_down=False):
        r"""
        Computes the element (r,c) of the periodized Green function at a given frequency and wavevectors (starts at 0)

        :param int r: a row index (starts at 0)
        :param int c: a column index (starts at 0)
        :param complex z: frequency
        :param k: array of wavevectors (ndarray(N,3)) in units of :math:`2\pi`
        :param bool spin_down: true is the spin down sector is to be computed (applies if mixing = 4)
        :returns: a vector of complex numbers

        """
        return qcm.periodized_Green_function_element(r, c, z, k, spin_down, self.label)

    # -----------------------------------------------------------------------------------------------
    def band_Green_function(self, z, k, spin_down=False):
        r"""
        Computes the periodized Green function at a given frequency and wavevectors, in the band basis (defined
        in the noninteracting model). It only differs from the periodized Green function in multi-band models.

        :param complex z: frequency
        :param k: single wavevector (ndarray(3)) or array of wavevectors (ndarray(N,3)) in units of :math:`2\pi`
        :param bool spin_down: true is the spin down sector is to be computed (applies if mixing = 4)
        :returns: a single (d,d) or an array (N,d,d) of complex-valued matrices. d is the reduced GF dimension.

        """
        return qcm.band_Green_function(z, k, spin_down, self.label)

    # -----------------------------------------------------------------------------------------------
    def self_energy(self, z, k, spin_down=False):
        r"""
        Computes the self-energy associated with the periodized Green function at a given frequency and wavevectors

        :param complex z: frequency
        :param k: single wavevector (ndarray(3)) or array of wavevectors (ndarray(N,3)) in units of :math:`2\pi`
        :param bool spin_down: True is the spin down sector is to be computed (applies if mixing = 4)
        :returns: a single (d,d) or an array (N,d,d) of complex-valued matrices. d is the reduced GF dimension.

        """
        return qcm.self_energy(z, k, spin_down, self.label)

    # -----------------------------------------------------------------------------------------------
    def potential_energy(self):
        """
        Computes the potential energy for a given instance, as the functional trace of Sigma x G

        :returns: the value of the potential energy (total for the unit cell, not per site)

        """
        Epot = qcm.potential_energy(self.label)
        self.props["Epot"] = Epot
        return Epot

    # -----------------------------------------------------------------------------------------------
    def spectral_average(self, name, z):
        """
        Returns the contribution of a frequency to the average of an operator

        :param str name: name of the operator
        :param complex z: complex frequency
        :return float: the contribution of frequency z to the average of the operator

        """
        return qcm.spectral_average(name, z, self.label)

    # -----------------------------------------------------------------------------------------------
    def Green_function_density(self, sys=0):
        """
        Computes the density from the Green function average

        :param int clus: label of the cluster (0 to the number of clusters-1)
        :returns: the density
        :rtype: float

        """

        return qcm.Green_function_density(self.label * self.model.nsys + sys)

    # -----------------------------------------------------------------------------------------------
    def density_matrix(self, sites, sys=0):
        """
        Computes the density matrix of subsystem A, defined by the array of site indices "sites"

        :param int sys: label of the system (starts at 0)
        :param [int] sites: list of sites defining subsystem A
        :returns: the density matrix, the left and right bases (spins up and down)
        :rtype:  [complex], [int32], [int32]

        """
        rho, basis = qcm.density_matrix(sites, self.label * self.model.nsys + sys)

        L = len(sites)
        rightmask = np.left_shift(1, L) - 1
        leftmask = np.left_shift(rightmask, 32)
        basis = np.int64(basis)
        basisL = np.bitwise_and(basis, leftmask)
        basisL = np.right_shift(basisL, 32 - L)
        basisL = np.uint(basisL)
        basisR = np.bitwise_and(basis, rightmask)
        basisR = np.uint(basisR)
        basis = np.bitwise_or(basisL, basisR)

        return rho, basis

    # -----------------------------------------------------------------------------------------------
    def Potthoff_functional(
        self,
        hartree=None,
        file="sef.tsv",
        symmetrized_operator=None,
        consistency_check=False,
    ):
        """
        Computes the Potthoff functional for a given instance

        :param [hartree] hartree: Hartree approximation couplings (see pyqcm/hartree.py)
        :param str file: name of the file to append with the result
        :param str symmetrized_operator: name of an operator wrt which the functional must be symmetrized
        :param bool consistency_check: checks the consistency of the Green function
        :returns: the value of the self-energy functional

        """
        OM = qcm.Potthoff_functional(self.label)
        if consistency_check:
            self.GS_consistency(True)

        if symmetrized_operator is not None:
            try:
                P = self.parameters()
                x = P[symmetrized_operator]
                self.model.set_parameter(symmetrized_operator, -x)
                I = model_instance(label=1)
                OMsym = qcm.Potthoff_functional(I.label)
                I = model_instance(label=1)  # effectively clears model instance 1
                OM = 0.5 * (OM + OMsym)
                self.model.set_parameter(symmetrized_operator, x)
            except Exception as e:
                raise ValueError(
                    "Error in symmetrizing the Poffhoff functional wrt an operator"
                ) from e

        if hartree != None:
            L = qcm.model_size()[0]
            for C in hartree:
                OM += C.omega_var() / L
        self.props["omega"] = OM
        self.write_summary(file)
        return OM

    # -----------------------------------------------------------------------------------------------
    def site_and_bond_profile(self):
        """
        Computes the site and bond profiles in all clusters of the repeated unit

        :returns: A pair of ndarrays

        site profile -- the components are
        x y z n Sx Sy Sz psi.real psi.imag

        bond profile -- the components are
        x1 y1 z1 x2 y2 z2 b0 bx by bz d0.real dx.real dy.real dz.real d0.imag dx.imag dy.imag dz.imag

        """
        return qcm.site_and_bond_profile(self.label)

    # -----------------------------------------------------------------------------------------------
    def print_wavefunction(self, clus=0, pr=True):
        """
        Prints the ground state wavefunction(s) on the screen

        :param int clus: label of the system (0-based; ED system index, which differs from the cluster index when clusters share a system)
        :param bool pr: prints wavefunction to screen if pr=True

        :returns: the wavefunction
        :rtype: str

        """
        wavefunction = qcm.print_wavefunction(self.label * self.model.nsys + clus)

        if pr:
            print(wavefunction)

        return wavefunction

    # -----------------------------------------------------------------------------------------------
    def QP_weight(self, k, eta=0.01, orb=1, spin_down=False):
        r"""
        Computes the k-dependent quasi-particle weight from the self-energy derived from the periodized Green function

        :param k: single wavevector (ndarray(3)) or array of wavevectors (ndarray(N,3)) in units of :math:`2\pi`
        :param float eta: increment in the imaginary axis direction used to computed the derivative of the self-energy
        :param int orb: orbital index (starts at 1)
        :param bool spin_down: True is the spin down sector is to be computed (applies if mixing = 4)
        :returns: a single float or an array of floats, depending on the shape of k

        """

        if np.shape(k) == (3,):
            k = np.array([k])  # this protects the case where k is an ndarray(3)

        sigma1 = qcm.self_energy(-eta * 1j, k, spin_down, self.label)
        sigma2 = qcm.self_energy(eta * 1j, k, spin_down, self.label)
        if len(sigma1.shape) == 3:
            Z = (
                sigma1[:, orb - 1, orb - 1].imag - sigma2[:, orb - 1, orb - 1].imag
            ) / (2 * eta) + np.ones(len(k))
        else:
            Z = (sigma1[orb - 1, orb - 1].imag - sigma2[orb - 1, orb - 1].imag) / (
                2 * eta
            ) + 1.0
        Z = 1.0 / Z
        return Z

    # -----------------------------------------------------------------------------------------------
    def projected_Green_function(self, z, spin_down=False):
        """
        Computes the projected Green function at a given frequency, as used in CDMFT.

        :param complex z: frequency
        :param bool spin_down: true is the spin down sector is to be computed (applies if mixing = 4)
        :returns: the projected Green function matrix (d x d), d being the dimension of the CPT Green function.

        """
        return qcm.projected_Green_function(z, spin_down, self.label)

    # -----------------------------------------------------------------------------------------------
    def V_matrix(self, z, k, spin_down=False):
        r"""
        Computes the matrix :math:`V=G_0^{-1}-G^{c-1}_0` at a given frequency and wavevector, where :math:`G_0` is the noninteracting Green function on the infinite lattice and :math:`G^c_0` is the noninteracting Green function on the cluster.

        If both `z` and `k` are integers, they are instead interpreted as the indices (iw, ik) of the frequency and wavevector within the external hybridization grids (requires the model to have been created with a non-empty ``hybrid_file``).

        :param z: complex frequency, or (if k is an int) the index iw of the frequency in the external hybridization frequency array
        :param k: wavevector (ndarray(3)) in units of :math:`2\pi`, or (if an int) the index ik of the wavevector in the external hybridization wavevector array
        :param bool spin_down: True is the spin down sector is to be computed (applies if mixing = 4). Ignored if k is an int.
        :returns: a single (d,d) complex-valued matrix

        """
        return qcm.V_matrix(z, k, spin_down, self.label)

    # -----------------------------------------------------------------------------------------------
    def tk(self, k, spin_down=False):
        r"""
        Computes the k-dependent one-body matrix of the lattice model

        :param k: single wavevector (ndarray(3)) or array of wavevectors (ndarray(N,3)) in units of :math:`2\pi`
        :param bool spin_down: True is the spin down sector is to be computed (applies if mixing = 4)
        :returns: a single or an array of complex-valued matrices

        """
        return qcm.tk(k, spin_down, self.label)

    # -----------------------------------------------------------------------------------------------
    def cluster_QP_weight(self, clus=0, eta=0.01, orb=1, spin_down=False):
        """
        Computes the cluster quasi-particle weight from the cluster self-energy

        :param int clus: cluster label (starts at 0)
        :param float eta: increment in the imaginary axis direction used to computed the derivative of the self-energy
        :param int orb: orbital index (starts at 1)
        :param bool spin_down: True is the spin down sector is to be computed (applies if mixing = 4)
        :returns: a float

        """
        sigma1 = self.cluster_self_energy(-eta * 1j, clus, spin_down)
        sigma2 = self.cluster_self_energy(eta * 1j, clus, spin_down)
        Z = (sigma1[orb - 1, orb - 1].imag - sigma2[orb - 1, orb - 1].imag) / (
            2 * eta
        ) + 1.0
        Z = 1.0 / Z
        return Z

    # -----------------------------------------------------------------------------------------------
    def spin_spectral_function(self, freq, k, orb=None):
        r"""
        Computes the k-dependent spin-resolved spectral function

        :param freq: complex freqency
        :param k: single wavevector (ndarray(3)) or array of wavevectors (ndarray(N,3)) in units of :math:`2\pi`
        :param int orb: if None, sums all the orbitals. Otherwise just shows the weight for that orbital (starts at 1)
        :returns: depending on the shape of k, a nd.array(3) of nd.array(N,3)

        """
        ds = qcm.reduced_Green_function_dimension()
        if self.model.mixing != 2 and self.model.mixing != 3:
            raise RuntimeError(
                'The function "spin_spectral_function()" makes sense only if spin-flip terms are present'
            )
        if self.model.mixing == 2:
            ds //= 2
        elif self.model.mixing == 3:
            ds //= 4

        if orb is None:
            orbs = list(range(ds))
        else:
            orbs = orbital_manager(orb, from_zero=True)

        G = self.periodized_Green_function(freq, k, False)

        if len(G.shape) == 3:
            nk = G.shape[0]
            S = np.zeros((nk, 4))
            for l in orbs:
                s1 = G[:, l, l + ds]
                s2 = G[:, l + ds, l]
                S[:, 1] += -(s1 + s2).imag
                S[:, 2] += (s1 - s2).real
                S[:, 3] += -(G[:, l, l] - G[:, l + ds, l + ds]).imag
                S[:, 0] += -(G[:, l, l] + G[:, l + ds, l + ds]).imag
        else:
            S = np.zeros(4)
            for l in orbs:
                s1 = G[l, l + ds]
                s2 = G[l + ds, l]
                S[1] += -(s1 + s2).imag
                S[2] += (s1 - s2).real
                S[3] += -(G[l, l] - G[l + ds, l + ds]).imag
                S[0] += -(G[l, l] + G[l + ds, l + ds]).imag

        return 0.5 * S

    # -----------------------------------------------------------------------------------------------
    def write_summary(self, f, commented=False):
        """
        Writes a summary of the properties of the model instance in a file

        :param str f: name of the output file
        :param boolean commented : if True, comments the line (#) it writes

        """

        self.props["commit_id"] = __commit_id__
        self.props["version"] = __version__
        self.props["time"] = time.strftime(
            "%Y-%m-%d@%H:%M", time.localtime()
        )  # adds the timestamp

        if f is None: return

        if commented:
            des = "#"
            val = "#"
        else:
            des = ""
            val = ""
        for x in sorted(self.props.keys()):
            des += x + "\t"
            if type(self.props[x]) == float:
                val += "{:1.10g}\t".format(self.props[x])
            else:
                val += str(self.props[x]) + "\t"

        for x in sorted(self.gen_props.keys()):
            des += x + "\t"
            if type(self.gen_props[x]) == float:
                val += "{:1.10g}\t".format(self.gen_props[x])
            else:
                val += str(self.gen_props[x]) + "\t"

        first = False
        if f not in self.model.descrpt:
            self.model.descrpt[f] = ""
        if des != self.model.descrpt[f]:
            first = True

        try:
            fin = open(f, "r")
            head = fin.readline()
            head = head.rstrip()
            fin.close()
        except OSError:
            head = ""
        fout = open(f, "a")
        if first and (head.strip() != des.strip()):
            fout.write(des + "\n")
        fout.write(val + "\n")
        fout.close()
        self.model.descrpt[f] = des

        # JSON Lines output: same data, self-describing, one object per line
        if json_output:
            import json
            record = {}
            for x in sorted(self.props.keys()):
                record[x] = self.props[x]
            for x in sorted(self.gen_props.keys()):
                record[x] = self.gen_props[x]
            base, _ = os.path.splitext(f)
            with open(base + ".jsonl", "a") as fjson:
                fjson.write(json.dumps(record) + "\n")

    # -----------------------------------------------------------------------------------------------
    def double_counting_correct(self, DC):
        """
        Modifies some kinetic parameters in view of the presence of interactions and averages values,
        in order to account minimally for double counting.

        :param [double_counting] DC: list of recipes for the correction. Each member is an object of the double_counting type.

        """

        if not is_sequence(DC):
            DC = [DC]
        corr = {}
        for x in DC:
            if x.e in corr:
                corr[x.e] += x.correction(self)
            else:
                corr[x.e] = x.e0 + x.correction(self)

        for x in corr:
            self.model.set_parameter(x, corr[x], pr=True)

    # -----------------------------------------------------------------------------------------------
    def GS_consistency(self, check_ground_state=False, threshold=0.0001):
        """
        compares the density from the wavefunction and from the Green function

        """

        self.Green_function_solve()
        for s in range(self.model.nsys):
            ave = self.cluster_averages(s)
            ng = self.Green_function_density(s)
            diffGS = ave["mu"][0] - ng
            if np.abs(diffGS) > threshold:
                if warnings:
                    banner(
                        "GROUND STATE INCONSISTENCY FOR SYSTEM {:d}: {:1.7g} (WF) vs {:1.7g} (GF) [diff = {:1.7g} > {:1.7g}]".format(
                            s + 1, ave["mu"][0], ng, diffGS, threshold
                        ),
                        "+",
                        skip=1,
                    )
                if check_ground_state:
                    raise ValueError(
                        "failed GS consistency for cluster {:d}".format(s + 1)
                    )
            self.props["ConsistencyCheck_{:d}".format(s + 1)] = np.round(diffGS, 8)

    # -----------------------------------------------------------------------------------------------
    # methods from _spectral.py

    from ._spectral import (
        Berry_curvature,
        Berry_field_map,
        Berry_flux,
        Berry_flux_map,
        Chern_number,
        Fermi_surface,
        G_dispersion,
        Luttinger_surface,
        cluster_spectral_function,
        compute_spectral_function_shared,
        gap,
        mdc,
        mdc_anomalous,
        monopole,
        monopole_map,
        plot_dispersion,
        plot_DoS,
        plot_host_hybrid,
        plot_hybridization_function,
        plot_momentum_profile,
        plot_profile,
        plot_spectral_function,
        segment_dispersion,
        segment_dispersion_fat,
        spectral_function,
        spectral_function_Lehmann,
        spin_mdc,
        wavevector_path_2_str,
        gap_from_DoS
    )


####################################################################################################
class double_counting:
    r"""
    Class used to correct the value of band energies and chemical potential as a function of interaction strength

    .. math::  e = e_0 + c V \langle n\rangle

    :param str e: name of the kinetic operator to shift (e.g. a band energy)
    :param str V: name of the interaction operator causing the shift
    :param str n: name of the operator whose average will cause the shift
    :param float coeff: coefficient c in the correction formula above
    :param float e0: bare value of the kinetic operator (before correction)

    """

    def __init__(self, e, V, n, coeff, e0):
        self.e = e
        self.V = V
        self.n = n
        self.coeff = coeff
        self.e0 = e0

    # -----------------------------------------------------------------------------------------------
    def correction(self, I):
        """
        Applies the double counting corretion to the model instance I. Changes the parameter_set taking into account the average values within the instance I

        :param I: instance of the lattice model

        """

        ave = I.averages(file=None)
        P = I.parameters()
        return P[self.V] * ave[self.n] * self.coeff


####################################################################################################
class hartree:
    r"""
    This class contains the elements needed to perform the Hartree approximation for the inter-cluster components of an
    extended interaction. The basic self-consistency relation is

    .. math:: v_m = ve\langle V_m\rangle

    where *v* is the coefficient of the operator *V* and :math:`v_m` that of the operator :math:`V_m`, and *e* is an eigenvalue specific to the cluster shape and the interaction. :math:`\langle V_m\rangle` is the average of the operator :math:`V_m`, taken
    as a lattice of as a cluster average.

    :param lattice_model model: the lattice model
    :param str Vm: name of the mean-field operator
    :param str V: name of the interaction operator
    :param float eig: eigenvalue
    :param float accur: required accuracy of the self-consistent procedure
    :param bool lattice: if True, the lattice average is used, otherwise the cluster average
    :param float alpha: damping factor (0 if no damping)

    :ivar str Vm: mean-field operator
    :ivar str V: extended interaction
    :ivar float eig: eigenvalue *e* of the mean-field operator in the self-consistency relation
    :ivar bool lattice: True if lattice averages are used
    :ivar float diff: difference between successive values of :math:`v_m`
    :ivar float ave: average of the operator :math:`V_m`
    :ivar float accur: desired accuracy

    """

    # -----------------------------------------------------------------------------------------------
    def __init__(self, model, Vm, V, eig, accur=1e-4, lattice=False, alpha=0.0):
        self.model = model
        self.Vm = Vm
        self.V = V
        self.eig = eig
        self.lattice = lattice
        self.diff = 1e6
        self.diff_rel = 1e6
        self.ave = 0
        self.accur = accur
        self.epsilon = False
        self.iter = 0
        self.alpha = alpha

        self.L = self.model.nsites
        if not lattice:
            assert model.nclus == 1, (
                "A Hartree coupling with lattice=False needs a single-cluster model"
            )

    # -----------------------------------------------------------------------------------------------
    def update(self, I, pr=False):
        """
        Updates the value of the mean-field operator based on its average

        :param model_instance I: instance of the lattice model
        :param bool pr: if True, progress is printed on the screen

        """

        par = I.parameters()
        v = par[self.V]
        vm0 = par[self.Vm]
        if not self.lattice:
            A = I.cluster_averages()
            self.ave = A[self.Vm][0] * self.L
        else:
            self.ave = I.averages(file=None)[self.Vm] * self.L
        if np.isnan(self.ave):
            raise ValueError("NaN produced in Hartree update")
        self.vm = self.eig * v * self.ave
        self.model.set_parameter(self.Vm, (1 - self.alpha) * self.vm + self.alpha * vm0)
        self.diff = self.vm - vm0
        self.diff_rel = np.abs(self.diff) / (np.abs(self.vm) + 1e-6)
        meta_pr = ""
        if self.epsilon:
            eps_length = 2 * self.epsilon + 1
            self.data[self.iter] = self.vm
            if self.iter >= 2 * eps_length and self.iter % (2 * eps_length) == 0:
                self.vm = epsilon(self.data[self.iter - eps_length : self.iter])
                meta_pr = " (epsilon algo)"
        self.iter += 1
        if pr:
            print(
                "delta {:s} = {:1.3g} ( {:1.3g}%)".format(
                    self.Vm, self.diff, 100 * self.diff_rel
                ),
                meta_pr,
            )

    # -----------------------------------------------------------------------------------------------
    def omega(self, I):
        """
        Returns the constant contribution, added to the Potthoff functional

        :param I model_instance: the current model_instance

        """

        par = self.model.parameters()
        v = par[self.V]
        vm0 = par[self.Vm]
        if not self.lattice:
            self.ave = I.cluster_averages()[self.Vm][0]
        else:
            self.ave = I.averages(file=None)[self.Vm]
        return -0.5 * self.eig * v * self.ave * self.ave

    # -----------------------------------------------------------------------------------------------
    def omega_var(self):
        """
        Returns the constant contribution, added to the Potthoff functional

        """

        par = self.model.parameters()
        v = par[self.V]
        vm0 = par[self.Vm]
        return -0.5 * vm0 * vm0 / (self.eig * v)

    # -----------------------------------------------------------------------------------------------
    def converged(self):
        """
        Tests whether the mean-field procedure has converged

        :returns: True if the mean-field procedure has converged

        """

        if np.abs(self.diff) < self.accur:
            return True
        else:
            return False

    # -----------------------------------------------------------------------------------------------
    def __str__(self):
        return (
            "extended interaction "
            + self.V
            + ", mean-field operator "
            + self.Vm
            + ", coupling = {:f}".format(self.eig)
        )

    # -----------------------------------------------------------------------------------------------
    def print(self):
        print(
            "<{:s}> = {:g}\t{:s} = {:g} (diff = {:g}, {:g}%)".format(
                self.Vm, self.ave, self.Vm, self.vm, self.diff, 100 * self.diff_rel
            )
        )


####################################################################################################
# FUNCTIONS RELATION TO OPTIONS


# ---------------------------------------------------------------------------------------------------
def set_global_parameter(name, value=None):
    """
    Sets the value of a global parameter.
    If the global parameter is Boolean, then value is True by default and should not be specified.

    :param str name: name of the global option
    :param value: value of that option (None, int, float or str)
    :returns: None

    """
    if value is None:
        return qcm.set_global_parameter(name)
    else:
        return qcm.set_global_parameter(name, value)


# ---------------------------------------------------------------------------------------------------
def Hilbert_space_dimension(L, N=None, S=None):
    """
    Dimension of a Hilbert space sector of L orbitals (each with spin up and down), without symmetry.

    :param int L: number of orbitals (cluster sites + bath orbitals)
    :param int N: number of particles; None if the particle number is not conserved
    :param int S: spin projection, as in sector strings, i.e. S = N_up - N_down = 2 S_z; None if not conserved
    :returns int: the dimension of the sector. If neither N nor S is conserved, only the parity of the particle number is, and the dimension of one parity sector (2^(2L-1)) is returned.

    """
    from math import comb as _comb

    def comb(n, k):
        return _comb(n, k) if 0 <= k <= n else 0

    if N is not None and S is not None:
        if (N + S) % 2:
            raise ValueError("N={:d} and S={:d} must have the same parity".format(N, S))
        return comb(L, (N + S) // 2) * comb(L, (N - S) // 2)
    elif N is not None:
        return comb(2 * L, N)
    elif S is not None:
        return comb(2 * L, L + S)  # = sum over N_up of C(L, N_up) C(L, N_up - S)
    else:
        return 2 ** (2 * L - 1)


# ---------------------------------------------------------------------------------------------------
def set_wavevector_grid(nkx, nky, nkz):
    """
    Sets the number of wavevectors along each direction of the fixed wavevector grid
    used by grid integration routines. If this function is never called, the grid
    defaults to (kgrid_side, kgrid_side, kgrid_side), where ``kgrid_side`` is a
    global parameter.

    :param int nkx: number of wavevectors along the kx direction
    :param int nky: number of wavevectors along the ky direction
    :param int nkz: number of wavevectors along the kz direction
    :returns: None
    """
    return qcm.set_wavevector_grid(int(nkx), int(nky), int(nkz))


# ---------------------------------------------------------------------------------------------------
def get_global_parameter(name):
    """
    Gets the value of a global parameter.

    :param str name: name of the global option
    :returns: the value, according to type

    """
    return qcm.get_global_parameter(name)


####################################################################################################
# FUNCTIONS RELATED TO SETS OF WAVEVECTORS for PLOTTING


# ---------------------------------------------------------------------------------------------------
def __wavevector_line(k1, k2, n=32):
    """
    Builds a wavevector path and associated tick marks for a straight path between k1 and k2 with n intervals (n+1 points)

    :param (float) k1: starting wavevector
    :param (float) k2: ending wavevector
    :param int n: number of wavevectors per segment
    :returns tuple: 1) a ndarray of wavevectors 2) a list of tick positions 3) a list of tick strings

    """
    ticks = np.array([0, n])
    tick_labels = [str(k1), str(k2)]
    k1 = np.array(k1)
    k2 = np.array(k2)
    k = np.zeros((n + 1, 3))
    n1 = 1.0 / n
    for i in range(n + 1):
        k[i, :] = n1 * ((n - i) * k1 + i * k2)
    return 0.5 * k, ticks, tick_labels


# ---------------------------------------------------------------------------------------------------
def wavevector_path(n=32, shape="triangle"):
    """
    Builds a wavevector path and associated tick marks

    :param int n: number of wavevectors per segment
    :param str shape: the geometry of the path, one of: line, halfline, triangle, diagonal, graphene, graphene2, tri, cubic, cubic2, tetragonal, tetragonal2  OR a tuple with two wavevectors for a straight path between the two OR a filename ending with ".tsv". In the latter case, the file contains a tab-separated list of wavevectors (in units of pi) and tick marks: the first three columns are the x,y,z components of the wavevectors, and the last columns the strings (possibly latex) for the tick marks (write - in that column if you do not want a tick mark for a specific wavevector).
    :returns tuple: 1) a ndarray of wavevectors 2) a list of tick positions 3) a list of tick strings

    """
    if isinstance(shape, tuple):
        return __wavevector_line(shape[0], shape[1], n)

    elif shape == "line":
        k = np.zeros((2 * n + 2, 3))
        for i in range(2 * n + 2):
            k[i, 0] = (i - n) / n
        ticks = np.array([0, n, 2 * n + 1])
        tick_labels = [r"$-\pi$", r"$0$", r"$\pi$"]
    elif shape == "halfline":
        k = np.zeros((n + 1, 3))
        for i in range(n + 1):
            k[i, 0] = i / n
        ticks = np.array([0, n / 2, n + 1])
        tick_labels = [r"$0$", r"$\pi/2$", r"$\pi$"]
    elif shape == "triangle":
        k = np.zeros((3 * n + 1, 3))
        for i in range(n):
            k[i, 0] = i / n
        for i in range(n):
            k[i + n, 0] = 1.0
            k[i + n, 1] = i / n
        for i in range(n):
            k[i + 2 * n, 0] = 1.0 - i / n
            k[i + 2 * n, 1] = 1.0 - i / n
        k[-1] = k[0]
        ticks = np.array([0, n, 2 * n, 3 * n + 1])
        tick_labels = [r"$(0,0)$", r"$(\pi,0)$", r"$(\pi,\pi)$", r"$(0,0)$"]
    elif shape == "diagonal":
        k = np.zeros((n + 1, 3))
        for i in range(n + 1):
            k[i, 0] = i / n
            k[i, 1] = i / n
        ticks = np.array([0, n / 2, n + 1])
        tick_labels = [r"$\Gamma$", r"$(\pi/2,\pi/2)$", r"$M$"]
    elif shape == "graphene":  # honeycomb lattice (2D) gamma-M-K'-gamma
        k = np.zeros((5 * n // 2 + 1, 3))
        for i in range(n):
            k[i, 0] = i * 0.6666667 / n
        for i in range(1 + n // 2):
            k[n + i, 0] = 0.66666667
            k[n + i, 1] = -4 * i * 0.19245 / n
        for i in range(n):
            k[-i - 1, 0] = i * 0.6666667 / n
            k[-i - 1, 1] = -2 * i * 0.19245 / n
        ticks = np.array([0, n, 3 * n // 2, 5 * n // 2])
        tick_labels = [r"$\Gamma$", r"$M$", r"$K^\prime$", r"$\Gamma$"]
    elif shape == "graphene2":  # honeycomb lattice (2D) M-gamma-K-K'
        k = np.zeros((3 * n + 1, 3))
        for i in range(n):
            k[i, 0] = (n - i) * 0.6666667 / n
            k[i, 1] = -2 * (n - i) * 0.19245 / n
        for i in range(n):
            k[i + n, 0] = i * 0.6666667 / n
        for i in range(n + 1):
            k[2 * n + i, 0] = 0.66666667
            k[2 * n + i, 1] = -2 * i * 0.19245 / n
        ticks = np.array([0, n, 2 * n, 3 * n])
        tick_labels = [r"$K$", r"$\Gamma$", r"$M$", r"$K^\prime$"]
    elif shape == "tri":  # triangular lattice (2D) gamma-M-X-gamma
        k = np.zeros((5 * n // 2 + 1, 3))
        sq3 = np.sqrt(3.0)
        for i in range(n):
            k[i, 1] = i * 0.6666667 * sq3 / n
        for i in range(1 + n // 2):
            k[n + i, 1] = 0.66666667 * sq3
            k[n + i, 0] = -4 * i * 0.19245 * sq3 / n
        for i in range(n):
            k[-i - 1, 1] = i * 0.6666667 * sq3 / n
            k[-i - 1, 0] = -2 * i * 0.19245 * sq3 / n
        ticks = np.array([0, n, 3 * n // 2, 5 * n // 2])
        tick_labels = [r"$\Gamma$", r"$M$", r"$X$", r"$\Gamma$"]
    elif shape == "cubic":  # cubic lattice (100)-(000)-(111)-(110)-(000)
        k = np.zeros((4 * n + 1, 3))
        for i in range(n):
            k[i, 0] = 1.0 - i / n
        for i in range(n):
            k[i + n, 0] = i / n
            k[i + n, 1] = i / n
            k[i + n, 2] = i / n
        for i in range(n):
            k[i + 2 * n, 0] = 1
            k[i + 2 * n, 1] = 1
            k[i + 2 * n, 2] = 1.0 - i / n
        for i in range(n):
            k[i + 3 * n, 0] = 1.0 - i / n
            k[i + 3 * n, 1] = 1.0 - i / n
        ticks = np.array([0, n, 2 * n, 3 * n, 4 * n + 1])
        tick_labels = [
            r"$(\pi,0,0)$",
            r"$(0,0,0)$",
            r"$(\pi,\pi,\pi)$",
            r"$(\pi,\pi,0)$",
            r"$(0,0,0)$",
        ]
    elif shape == "cubic2":  # cubic lattice (000)-(010)-(110)-(000)-(111)-(010)-(000)
        k = np.zeros((6 * n + 1, 3))
        for i in range(n):
            k[i, 1] = i / n
        for i in range(n):
            k[i + n, 0] = i / n
            k[i + n, 1] = 1.0
            k[i + n, 2] = 0
        for i in range(n):
            k[i + 2 * n, 0] = 1.0 - i / n
            k[i + 2 * n, 1] = 1.0 - i / n
            k[i + 2 * n, 2] = 0
        for i in range(n):
            k[i + 3 * n, 0] = i / n
            k[i + 3 * n, 1] = i / n
            k[i + 3 * n, 2] = i / n
        for i in range(n):
            k[i + 4 * n, 0] = 1.0 - i / n
            k[i + 4 * n, 1] = 1.0
            k[i + 4 * n, 2] = 1.0 - i / n
        for i in range(n):
            k[i + 5 * n, 0] = 0
            k[i + 5 * n, 1] = 1.0 - i / n
            k[i + 5 * n, 2] = 0
        k[-1, 0] = 0
        k[-1, 1] = 0
        k[-1, 2] = 0
        ticks = np.array([0, n, 2 * n, 3 * n, 4 * n, 5 * n, 6 * n + 1])
        tick_labels = [
            r"$(0,0,0)$",
            r"$(0,\pi,0)$",
            r"$(\pi,\pi,0)$",
            r"$(0,0,0)$",
            r"$(\pi,\pi,\pi)$",
            r"$(0,\pi,0)$",
            r"$(0,0,0)$",
        ]
    elif shape == "tetragonal":  # tetragonal lattice (000)-(200)-(101/2)-(111/2)-(110)
        k = np.zeros((4 * n + 1, 3))
        for i in range(n):
            k[i, 0] = 2 * i / n
            k[i, 1] = 0
            k[i, 2] = 0
        for i in range(n):
            k[i + n, 0] = 2 - i / (n)
            k[i + n, 1] = 0
            k[i + n, 2] = i / (2 * n)
        for i in range(n):
            k[i + 2 * n, 0] = 1
            k[i + 2 * n, 1] = i / n
            k[i + 2 * n, 2] = 1 / 2
        for i in range(n):
            k[i + 3 * n, 0] = 1
            k[i + 3 * n, 1] = 1
            k[i + 3 * n, 2] = 1 / 2 - i / (2 * n)
        k[-1, 0] = 1
        k[-1, 1] = 1
        k[-1, 2] = 0
        ticks = np.array([0, n, 2 * n, 3 * n, 4 * n + 1])
        tick_labels = [
            r"$(0,0,0)$",
            r"$(2\pi,0,0)$",
            r"$(\pi,0,\pi/2)$",
            r"$(\pi,\pi,\pi/2)$",
            r"$(\pi,\pi,0)$",
        ]
    elif (
        shape == "tetragonal2"
    ):  # tetragonal lattice (000)-(100)-(1/201/4)-(1/21/21/4)-(1/21/20)
        k = np.zeros((4 * n + 1, 3))
        for i in range(n):
            k[i, 0] = i / n
            k[i, 1] = 0
            k[i, 2] = 0
        for i in range(n):
            k[i + n, 0] = 1 - i / (2 * n)
            k[i + n, 1] = 0
            k[i + n, 2] = i / (4 * n)
        for i in range(n):
            k[i + 2 * n, 0] = 1 / 2
            k[i + 2 * n, 1] = i / (2 * n)
            k[i + 2 * n, 2] = 1 / 4
        for i in range(n):
            k[i + 3 * n, 0] = 1 / 2
            k[i + 3 * n, 1] = 1 / 2
            k[i + 3 * n, 2] = 1 / 4 - i / (4 * n)
        ticks = np.array([0, n, 2 * n, 3 * n, 4 * n + 1])
        tick_labels = [
            r"$(0,0,0)$",
            r"$(\pi,0,0)$",
            r"$(\pi/2,0,\pi/4)$",
            r"$(\pi/2,\pi/2,\pi/4)$",
            r"$(\pi/2,\pi/2,0)$",
        ]

    else:
        if ".tsv" in shape:
            try:
                k = np.genfromtxt(shape, usecols=(0, 1, 2))
                T = np.genfromtxt(shape, usecols=(3), dtype="str")
            except Exception as e:
                raise ValueError("cannot read file " + shape + " properly") from e
            ticks = []
            tick_labels = []
            for i in range(len(T)):
                if T[i] != "-":
                    ticks.append(i)
                    tick_labels.append(T[i])
            ticks = np.array(ticks)
        else:
            raise ValueError("wavevector path shape " + shape + " unknown")

    return 0.5 * k, ticks, tick_labels


# ---------------------------------------------------------------------------------------------------
def mdc_wavevector_grid(n=100, orig=[-1.0, -1.0], side=2, k_perp=0, plane="z"):
    """
    Produces a set of wavevectors for a MDC

    :param int n: number of wavevectors on the side
    :param [float] orig: origin (in multiples of pi)
    :param float side: length of the side (in multiples of pi)
    :param float k_perp: momentum component in the third direction (in multiples of pi)
    :param str plane: momentum plane, 'xy'='z', 'yz'='x'='zy' or 'xz'='zx'='y'
    :returns: ndarray of wavevectors (n*n x 3), in units of 2*pi

    """

    c = np.array([0, 1, 2])
    if plane in ["y", "xz", "zx"]:
        c[0] = 2
        c[1] = 0
        c[2] = 1
    elif plane in ["x", "yz", "zy"]:
        c[0] = 1
        c[1] = 2
        c[2] = 0
    orig0 = 0.5 * orig[0]
    orig1 = 0.5 * orig[1]
    sidep = 0.5 * side
    k = np.zeros((n * n, 3))
    step = 1.0 * sidep / (n - 1)
    for i in range(n):
        for j in range(n):
            k[i + n * j, c[0]] = orig0 + i * step
            k[i + n * j, c[1]] = orig1 + j * step
            k[i + n * j, c[2]] = 0.5 * k_perp
    return k


####################################################################################################
# GENERIC FUNCTIONS


# ---------------------------------------------------------------------------------------------------
def orbital_manager(orbitals, from_zero=False, spin_split=False):
    """
    Returns a list of orbital indices into the Green function / dispersion matrix.
    With mixing == 2 (spin flip), the matrix is 2*nband x 2*nband, with both
    spin sectors entangled. By default, when orbitals=None this returns indices
    over the full 2*nband range so that callers summing diagonal elements pick
    up both spin sectors.

    :param orbitals: list of orbitals
    :param bool from_zero: it True, returs 0-based indices, otherwise 1-based
    :param bool spin_split: Set spin_split=True to get only the up-block indices (range(1, nband+1)); the user is then responsible for adding the spin-down sector at offset nband.

    """

    if orbitals is None:
        nbands = qcm.model_size()[1]
        if qcm.mixing() == 2 and not spin_split:
            nbands *= 2
        orb_list = range(1, nbands + 1)

    elif isinstance(orbitals, int):
        orb_list = [orbitals]
    elif isinstance(orbitals, (list, tuple)):
        orb_list = orbitals
    else:
        raise ValueError(
            "The list of orbitals does not have the right format (None, int, tuple or list)"
        )
    if from_zero:
        orb_list = [x - 1 for x in orb_list]
    return orb_list


# ---------------------------------------------------------------------------------------------------
def orbital_pair_manager(orbitals):
    """ """

    if orbitals is not None:
        return [orbitals[0]], [orbitals[1]]

    else:
        nbands = qcm.model_size()[1]
        orb_list = [i for i in range(1, nbands + 1)]
        return orb_list, orb_list


# ---------------------------------------------------------------------------------------------------
def print_options(opt=0):
    """
    Prints the list of global parameters on the screen

    :param int opt: 0 -> prints to screen. 1 -> prints to latex. 2 -> prints to RST

    """

    return qcm.print_options(opt)


# ---------------------------------------------------------------------------------------------------
def frequency_array(wmax=6.0, eta=0.05, imaginary=False):
    """Returns an array of complex frequencies for plotting spectral quantities"""

    if isinstance(wmax, tuple):
        w = np.arange(
            wmax[0], wmax[1] + 1e-6, eta / 4.0
        )  # defines the array of frequencies
    elif isinstance(wmax, (float, int)):
        w = np.arange(-wmax, wmax + 1e-6, eta / 4.0)  # defines the array of frequencies
    elif isinstance(wmax, np.ndarray) and wmax.dtype == float:
        return wmax + eta * 1j
    elif isinstance(wmax, np.ndarray) and wmax.dtype == complex:
        return wmax
    else:
        raise TypeError('the type of argument "wmax" in frequency_array() is wrong')

    if imaginary:
        wc = w * 1j
    else:
        wc = np.array([x + eta * 1j for x in w], dtype=complex)

    return wc


# ---------------------------------------------------------------------------------------------------
def banner(s, c="-", skip=0):
    """
    Pretty-prints a banner (one line across) on the screen with a message

    :param str s: message
    :param char c: character used in the non-text part of the banner
    :param int skip: number of blank lines above and below the banner

    """
    if skip:
        print("\n" * (skip - 1))
    n = len(s)
    L = 100
    if n > L - 8:
        print(c[0] * L, flush=True)
        print(s, flush=True)
        print(c[0] * L, flush=True)
    else:
        m = (L - n - 2) // 2
        print(c[0] * m, s, c[0] * m, flush=True)
    if skip:
        print("\n" * (skip - 1))


# ---------------------------------------------------------------------------------------------------
def varia_table(var, val):
    """Pretty prints a list of variational parameters and values in a table form,
    grouped by cluster. For screen output in CDMFT and VCA.

    :param [str] var: list of parameter names
    :param [float] val: list of associated values

    """
    assert len(var) == len(val)
    S = ""
    nsys = 0
    # finds the number of systems
    for i, p in enumerate(var):
        if '_' not in p: continue
        s = int(p.partition("_")[-1])
        if s > nsys: nsys = s

    dic = [dict() for s in range(nsys+1)]

    for i, p in enumerate(var):
        if '_' not in p:
            dic[nsys][p] = val[i]
        else:
            X = p.partition("_")
            s = int(X[-1])
            dic[s-1][X[0]] = val[i]

    for s in range(nsys):
        S += "\nsystem {:d}:\n".format(s+1)
        i = 0
        sorted_dic = dict(sorted(dic[s].items()))
        for x in sorted_dic:
            S += "{:>8} = {: .5g}\t".format(x, sorted_dic[x])
            i += 1
            if i%5 == 0: S += '\n'

    if len(dic[nsys]):
        S += "\nlattice parameters:\n"
        i = 0
        sorted_dic = dict(sorted(dic[nsys].items()))
        for x in sorted_dic:
            S += "{:>8} = {: .5g}\t".format(x, sorted_dic[x])
            i += 1
            if i%5 == 0: S += '\n'

    return S+'\n'

# ---------------------------------------------------------------------------------------------------
def epsilon(y, pr=False):
    """
    Performs the epsilon algorithm for accelerated convergence (e.g. in CDMFT)

    :param [float] y: sequence to be extrapolated
    :param bool pr: if True, prints the resulting extrapolation
    :returns: the extrapolated values
    :rtype: [float]

    """

    if len(y) % 2 == 0:
        raise ValueError("the epsilon algorithm requires an odd-length sequence")
    M = np.zeros((len(y), len(y) + 1))
    M[:, 1] = y
    for i in range(len(y) - 2, -1, -1):
        for k in range(2, len(y) - i + 1):
            M[i, k] = M[i + 1, k - 2] + 1.0 / (M[i + 1, k - 1] - M[i, k - 1])

    np.set_printoptions(linewidth=1000)
    if pr:
        print(M)
    return M[0, -1]


# ---------------------------------------------------------------------------------------------------
def fixed_point_iteration(
    F,
    x0,
    xtol=1e-6,
    convergence_test=None,
    maxiter=32,
    miniter=0,
    damping=0.0,
    eps_algo=0,
):
    """
    Performs the fixed point iteration algorithm for a set of nonlinear equations with customized convergence tests

    :param function F: vector-valued nonlinear function whose roots are desired
    :param [float] x0: initial point
    :param float xtol: tolerance for convergence on the variables
    :param function convergence_test: function called to perform custom convergence tests. Returns True if converged
    :param int maxiter: maximum number of iterations
    :param int miniter: minimum number of iterations
    :param float/iterable damping: damping coefficient
    :param int eps_algo: number of elements in the epsilon algorithm convergence accelerator = 2*eps_algo + 1 (0 = no acceleration)
    :returns: the solution, the number of iterations
    :rtype: [float], int

    """
    n = len(x0)
    x = np.copy(x0)
    data = np.empty((n, maxiter + 2))
    if eps_algo > 0:
        pass

    if isinstance(damping, float):
        alpha = damping
    else:
        alpha = 0

    iter = 0
    while True:
        print("\n--> fixed_point iteration {:d}".format(iter + 1))
        if isinstance(damping, tuple) and iter >= damping[1] and alpha == 0:
            alpha = damping[0]
        x = (alpha - 1) * F(x0) + x0
        data[:, iter] = np.copy(x0)
        delta_x = x - x0
        dx = np.linalg.norm(delta_x)
        print("|delta x| = {:1.6g}".format(dx))
        # --------------------------- convergence acceleration ---------------------------
        eps_length = 2 * eps_algo + 1
        if eps_algo and iter >= 2 * eps_length and iter % (2 * eps_length) == 0:
            for i in range(n):
                z = epsilon(data[i, iter - eps_length : iter])
                data[i, iter] = z
                x[i] = z
            print("epsilon algorithm : ", x0, " --> ", x)
        # -------------------------------------------------------------------------------
        x0 = np.copy(x)

        iter += 1
        if convergence_test is None:
            if dx < xtol and iter >= miniter:
                break
        else:
            if convergence_test():
                break
        if iter > maxiter:
            raise TooManyIterationsError(maxiter)

    return x, iter


# ---------------------------------------------------------------------------------------------------
def broyden(F, x0, iJ0=0.0, xtol=1e-6, convergence_test=None, maxiter=32, miniter=0):
    """
    Performs the Broyden algorithm with customized convergence tests

    :param function F: vector-valued nonlinear function whose roots are desired
    :param [float] x0: initial point
    :param float iJ0: initial guess for the inverse jacobian ((1+iJ0)*unit matrix if float, otherwise a matrix being the actual initial inverse Jacobian)
    :param float xtol: tolerance for convergence on the variables
    :param function convergence_test: function called to perform custom convergence tests. Returns True if converged
    :param int maxiter: maximum number of iterations
    :param int miniter: minimum number of iterations
    :returns: the solution, the number of iterations needed, the concerged inverse Jacobian
    :rtype: [float], int, list[list[float]]

    """
    n = len(x0)
    if isinstance(iJ0, (float, int)):
        I = (1.0 + iJ0) * np.eye(n)  # inverse Jacobian (trial value)
    elif isinstance(iJ0, np.ndarray):
        if iJ0.shape[0] != n or iJ0.shape[1] != n:
            raise ValueError("the initial Jacobian has the wrong dimensions")
        I = np.copy(iJ0)
    elif isinstance(iJ0, tuple):
        raise TypeError("Parameter iJ0 must be of type int, float or Numpy ndarray")
    f0 = F(x0)
    f = np.copy(f0)
    x = np.copy(x0)
    iter = 0
    while True:
        delta_x = -I @ f
        if np.any(np.isnan(delta_x)):
            raise ValueError("NaN produced in Broyden method")
        x += delta_x
        dx = np.linalg.norm(delta_x)
        print("\n--> Broyden iteration {:d}".format(iter + 1))
        print("|delta x| = {:1.6g}".format(dx))
        if dx < xtol and iter >= miniter:
            banner(" Procedure converged on parameters ", "-")
            if convergence_test != None:
                convergence_test()
            break
        if convergence_test != None:
            if convergence_test() and iter >= miniter:
                break
        f = F(x)
        delta_f = f - f0
        f0 = np.copy(f)
        # updating the inverse Jaccobian
        T = np.kron((delta_x - I @ delta_f), delta_x).reshape((n, n))
        I += T @ I / (delta_x @ (I @ delta_f))
        iter += 1
        if iter > maxiter:
            raise TooManyIterationsError(maxiter)

    return x, iter, I


# ---------------------------------------------------------------------------------------------------
def canonical_interaction_element(key):
    r"""
    Returns the canonical form of the index quadruplet (i,j,k,l) of a two-body matrix element.

    The term :math:`c^\dagger_{i\sigma}c^\dagger_{j\sigma'}c_{k\sigma'}c_{l\sigma}`, once summed over
    the spins (or, for spin-dependent elements, once the anticommutation of the two creation and of the
    two annihilation operators is taken into account), is identical to the term (j,i,l,k). The canonical
    representative of the pair is the smaller of the two quadruplets.

    :param (int,int,int,int) key: index quadruplet (i,j,k,l)
    :returns: the canonical quadruplet

    """
    i, j, k, l = key
    return min((i, j, k, l), (j, i, l, k))


# ---------------------------------------------------------------------------------------------------
def general_interaction_matrix_elements(e, n, spin_dependent=False, hermitize=True):
    r"""
    Translates a list of matrix elements (i,j,k,l,v) of a general two-body interaction

    .. math::
        H = \sum_{ijkl}\sum_{\sigma\sigma'} v_{ijkl}\,
            c^\dagger_{i\sigma}c^\dagger_{j\sigma'}c_{k\sigma'}c_{l\sigma}

    into the list of compound elements (I,J,v) expected by the ED solver for an operator of type
    'general_interaction'. The compound indices are :math:`I = i_\sigma + 2n\,j_{\sigma'}` and
    :math:`J = l_\sigma + 2n\,k_{\sigma'}`, in terms of spin-orbital labels running from 0 to :math:`2n-1`
    (1 is added to I and J on output, since indices start at 1 in the pyqcm interface).
    The sum over the spins :math:`\sigma,\sigma'` is performed here, unless ``spin_dependent`` is True,
    in which case the indices (i,j,k,l) are spin-orbital labels (from 1 to 2n, the label of a spin-down
    orbital being that of the corresponding spin-up orbital plus n) and no sum over spins is performed.

    Terms that vanish identically because of the Pauli principle are discarded. Terms that are
    equivalent, i.e. (i,j,k,l) and (j,i,l,k), are merged into a single element (their values are added).

    The operator built by the solver is Hermitian by construction : the Hermitian conjugate of the term
    (i,j,k,l) is the term (l,k,j,i), with the complex conjugate value. Unless ``hermitize`` is False,
    the missing Hermitian conjugates are added to the list, and an error is raised if a term and its
    conjugate are both present but inconsistent with each other.

    :param [(int,int,int,int,complex)] e: list of matrix elements (indices start at 1)
    :param int n: number of orbitals in the impurity model (excluding spin; 2*n with spin), i.e. the
        number of sites plus the number of bath orbitals
    :param bool spin_dependent: if True, the indices are spin-orbital labels (1 to 2n) and no sum over spins is performed
    :param bool hermitize: if True, the Hermitian conjugate of each term is added to the list if absent
    :returns: the list of compound matrix elements (I,J,v)

    """

    nn = 2 * n
    max_index = nn if spin_dependent else n

    # checks the format, the range of the indices, and merges equivalent terms
    D = {}
    for x in e:
        if len(x) != 5:
            raise ValueError(
                "The general interaction matrix elements must be 5-tuples (i,j,k,l,v)"
            )
        key = tuple(int(y) for y in x[0:4])
        for y in key:
            if y < 1 or y > max_index:
                raise ValueError(
                    "index {:d} in the matrix elements of a general interaction is out of range [1, {:d}]".format(
                        y, max_index
                    )
                )
        key = canonical_interaction_element(key)
        D[key] = D.get(key, 0.0) + complex(x[4])

    # adds the missing Hermitian conjugates
    if hermitize:
        for key in list(D.keys()):
            i, j, k, l = key
            v = D[key]
            ckey = canonical_interaction_element((l, k, j, i))
            if ckey == key:
                if abs(v.imag) > 1e-12:
                    raise ValueError(
                        "the term {:s} of a general interaction is its own Hermitian conjugate : its value must be real".format(
                            str(key)
                        )
                    )
                D[key] = complex(v.real)
            elif ckey in D:
                if abs(D[ckey] - v.conjugate()) > 1e-12:
                    raise ValueError(
                        "the terms {:s} and {:s} of a general interaction are Hermitian conjugates of each other : their values must be complex conjugates".format(
                            str(key), str(ckey)
                        )
                    )
            else:
                D[ckey] = v.conjugate()

    # builds the compound elements. One is added to the indices because they start at 1 when
    # transmitted via pyqcm (1 is subtracted in the C++ code)
    E = []
    is_complex = False
    for (i, j, k, l), v in D.items():
        if abs(v) < 1e-12:
            continue
        if abs(v.imag) > 1e-12:
            is_complex = True
        if spin_dependent:
            spins = ((0, 0),)
        else:
            spins = ((s, sp) for s in (0, n) for sp in (0, n))
        for s, sp in spins:
            if s == sp and (i == j or k == l):
                continue  # vanishes because of the Pauli principle
            I = i + s - 1 + nn * (j + sp - 1)
            J = l + s - 1 + nn * (k + sp - 1)
            E.append((I + 1, J + 1, v))

    if not is_complex:
        E = [(I, J, v.real) for I, J, v in E]
    return E


# ---------------------------------------------------------------------------------------------------
def is_sequence(obj):
    """
    Tests whether an object is a sequence (list, tuple or ndarray)
    """
    if isinstance(obj, list) or isinstance(obj, tuple) or isinstance(obj, np.ndarray):
        return True
    else:
        return False


# ---------------------------------------------------------------------------------------------------
def read_model_instance(filename):
    """
    Reconstructs a model and its solved instance from an HDF5 file written by
    :meth:`model_instance.write_all_hdf5`.

    The model definition stored in the file is executed as Python code in the
    caller's global namespace (defining ``model``, ``clus0``, ... there).  The
    parameters collected from all cluster groups are then passed to
    ``model.set_parameters()``, a new :class:`model_instance` is created, and
    all cluster data are loaded from the file with their stored parameter values.

    :param str filename: path to the HDF5 file
    :returns: the reconstructed :class:`model_instance`

    """
    import h5py, sys as _sys
    caller_globals = _sys._getframe(1).f_globals
    with h5py.File(filename, 'r') as f:
        if 'model_definition' not in f.attrs:
            raise ValueError("The file does not contain a model definition.")
        exec(f.attrs['model_definition'], caller_globals)
        model = caller_globals['model']
        try:
            model.parameter_set()  # succeeds if set_parameters was part of the definition
        except Exception:
            # Fallback for files written before set_parameters was included in write_definition.
            # Operators defined via cluster_model.new_operator are system-specific (need _N suffix);
            # all other parameters are lattice-wide and keep their name as-is.
            cluster_op_names = {op_name for s in model.systems for op_name, *_ in s.operators}
            params = {}
            for key in sorted(f.keys()):
                if key.startswith('cluster_') and 'params' in f[key]:
                    sys_idx = int(key.split('_')[1])  # 0-based
                    for k, v in f[key]['params'].attrs.items():
                        if k in cluster_op_names:
                            params[f'{k}_{sys_idx + 1}'] = float(v)
                        else:
                            params[k] = float(v)
            model.set_parameters(list(params.items()))
    I = model_instance(model)
    I.read_all_hdf5(filename, set_parameters=True)
    return I


# ---------------------------------------------------------------------------------------------------
def reset_model():
    """
    Resets the lattice model. In other words, all cluster models, clusters and the content of the lattice_model object (including the parameter_set) are reset to void. Useful if one wants to conduct simulations with a new model without
    quitting Python.
    """
    global cluster_model_names
    banner("RESETTING THE MODEL", c="#", skip=1)
    lattice_model.defined = False
    cluster_model_names = set()
    qcm.great_reset()


# ---------------------------------------------------------------------------------------------------
def print_statistics():
    """
    Prints various internal statistics (number of evaluations of certains quantities, etc.)
    """
    banner("RUN STATISTICS", c="#", skip=1)
    qcm.print_statistics()


# ---------------------------------------------------------------------------------------------------
from scipy.optimize import linear_sum_assignment


def track_bands_with_overlaps(E, psi, diff_coeff=0.0):
    """
    Helper function used in plotting fat bands in order to identify band crossings

    :para E[k, n]    energies
    :param psi[k, n, :] eigenvectors (normalized)

    """
    Nk, Nb = E.shape
    bands = np.zeros_like(E)
    bands[0] = E[0]
    order = np.arange(Nb)

    for k in range(Nk - 1):
        # overlap matrix
        O = -(np.abs(psi[k].conj().T @ psi[k + 1]) ** 2)
        D = np.outer(E[k], np.ones(Nb))
        O += diff_coeff * (D - D.T) ** 2
        row, col = linear_sum_assignment(O)

        psi[k + 1] = ((psi[k + 1].T)[col]).T
        E[k + 1] = E[k + 1][col]

        bands[k + 1] = E[k + 1]

    return bands, psi


def legendre_frequency_grid(w1, w2, n1, n2, n3):
    """
    returns a frequency grid (along the positive imaginary axis) tailored for integration.
    It is a Gauss-Legendre grid of n1, n2 and n3 points in each of the intervals [0,w1], [w1,w2] and [w2,infinity]

    :param float w1 : low-frequency boundary
    :param float w2 : high-frequency boundary
    :param int n1: number of points from 0 to w1
    :param int n2: number of points from w1 to w2
    :param int n3: number of points from w2 to infinity
    """

    nodes, weights = np.polynomial.legendre.leggauss(n1)
    w = np.zeros(n1+n2+n3)
    p = np.zeros(n1+n2+n3)
    w[0:n1] = w1 * 0.5 * (nodes + 1)
    p[0:n1] = weights * w1 * 0.5
    nodes, weights = np.polynomial.legendre.leggauss(n2)
    w[n1 : n1+n2] = w1 + 0.5 * (w2 - w1) * (nodes + 1)
    p[n1 : n1+n2] = weights * (w2 - w1) * 0.5
    nodes, weights = np.polynomial.legendre.leggauss(n3)
    w[n1+n2 :] = 1.0 / ((1 / w2) * 0.5 * np.flip((nodes + 1)))
    p[n1+n2 :] = (
        np.flip(weights) * (1 / w2) * 0.5 * w[n1+n2 :] * w[n1+n2 :]
    )
    p = p / np.pi
    return w, p


def _clenshaw_curtis_nodes_weights(n):
    """
    Nodes and Clenshaw-Curtis (Fejer first-rule) weights for the integration
    of a plain function over the interval [-1,1].

    The nodes are the first-kind Chebyshev nodes x_k = cos((2k-1)*pi/(2n)),
    which are interior to (-1,1) (an open rule, so the semi-infinite tail
    mapping stays finite). Unlike the Gauss-Chebyshev weights, these weights
    carry no 1/sqrt(1-x^2) factor: they integrate a plain function and sum to 2
    (the length of [-1,1]).

    :param int n: number of points
    :returns: (nodes, weights), both ascending in the node coordinate
    """
    k = np.arange(1, n + 1)
    theta = (2 * k - 1) * np.pi / (2 * n)  # descending nodes = cos(theta)
    j = np.arange(1, n // 2 + 1)
    # Fejer first-rule weights (Waldvogel 2006)
    c = np.cos(2.0 * np.outer(theta, j)) / (4.0 * j * j - 1.0)
    weights = (2.0 / n) * (1.0 - 2.0 * c.sum(axis=1))
    nodes = np.cos(theta)
    # return ascending in the node coordinate
    return np.flip(nodes), np.flip(weights)


def chebyshev_frequency_grid(w1, w2, n1, n2, n3):
    """
    returns a frequency grid (along the positive imaginary axis) tailored for integration.
    It is a Clenshaw-Curtis (Chebyshev) grid of n1, n2 and n3 points in each of the intervals [0,w1], [w1,w2] and [w2,infinity]

    :param float w1 : low-frequency boundary
    :param float w2 : high-frequency boundary
    :param int n1: number of points from 0 to w1
    :param int n2: number of points from w1 to w2
    :param int n3: number of points from w2 to infinity
    """

    nodes, weights = _clenshaw_curtis_nodes_weights(n1)
    w = np.zeros(n1+n2+n3)
    p = np.zeros(n1+n2+n3)
    w[0:n1] = w1 * 0.5 * (nodes + 1)
    p[0:n1] = weights * w1 * 0.5
    nodes, weights = _clenshaw_curtis_nodes_weights(n2)
    w[n1 : n1+n2] = w1 + 0.5 * (w2 - w1) * (nodes + 1)
    p[n1 : n1+n2] = weights * (w2 - w1) * 0.5
    nodes, weights = _clenshaw_curtis_nodes_weights(n3)
    w[n1+n2 :] = 1.0 / ((1 / w2) * 0.5 * np.flip((nodes + 1)))
    p[n1+n2 :] = (
        np.flip(weights) * (1 / w2) * 0.5 * w[n1+n2 :] * w[n1+n2 :]
    )
    p = p / np.pi
    return w, p


def regular_frequency_grid(wc, n1, n2):
    """
    returns a frequency grid (along the positive imaginary axis) tailored for integration.
    It is a uniform grid of n1 points in the interval [0,wc] and n2 points in the inverse interval [0,1/wc] for 1/w
    Uses the trapezoidal rule.

    :param float wc : frequency boundary
    :param int n1 : number of points in the low-frequency interval
    :param int n2 : number of points in the high-frequency interval

    """

    w = np.zeros(n1 + n2)
    p = np.zeros(n1 + n2)
    dw = wc / n1
    w[0:n1] = np.linspace(0.5 * dw, wc - 0.5 * dw, n1)
    p[0:n1] = dw / np.pi
    dw = 1 / (n2 * wc)
    w[n1:] = np.flip(1.0 / np.linspace(0.5 * dw, 1 / wc - 0.5 * dw, n2))
    p[n1:] = w[n1:] * w[n1:] * dw / np.pi
    return w, p


def log_frequency_grid(w_min, w_max, n):
    """
    returns a frequency grid (along the positive imaginary axis) with logarithmic spacing.
    The interval [w_min, w_max] is divided into n cells of equal width in u = ln(w), and the
    midpoint rule is applied in u. Hence the frequencies form a geometric progression and the
    weights include the Jacobian dw = w du. The intervals [0, w_min] and [w_max, infinity] are
    not covered.

    :param float w_min : lower boundary of the grid (must be > 0)
    :param float w_max : upper boundary of the grid
    :param int n : number of points

    """

    if w_min <= 0 or w_max <= w_min:
        raise ValueError("log_frequency_grid requires 0 < w_min < w_max")
    if n < 1:
        raise ValueError("log_frequency_grid requires n >= 1")
    du = np.log(w_max / w_min) / n
    u = np.log(w_min) + (np.arange(n) + 0.5) * du
    w = np.exp(u)
    p = w * du / np.pi
    return w, p


def discrete_integration_grid(freqs, weights):
    """
    Defines a frequency grid and associated weights for fixed-grid integration instead of using cubature.

    When set (i.e. ``len(freqs) > 0``), the following frequency-momentum
    integrals are evaluated on this discrete grid (and on the k-grid set by
    ``set_wavevector_grid`` or the global ``kgrid_side``) instead of via
    adaptive cubature:

      - lattice averages (``averages()``)
      - the Potthoff functional (``Potthoff_functional()``)

    Pass empty arrays to clear the grid and revert to adaptive cubature.

    :param array freqs: array of frequencies along the Matsubara axis
    :param array weights: associated weights (typically include the ``1/pi``
        factor from the standard imaginary-frequency integral)
    """

    qcm.frequency_grid(freqs, weights)
