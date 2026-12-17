#ifndef qcm_ED_h
#define qcm_ED_h

/**
 * @file qcm_ED.hpp
 * @brief Public C++ API of the ED solver (namespace ED): models, instances, Green functions.
 */

#include <iostream>
#include <string>
#include <vector>
#include <map>
#include <complex>
#include <array>
#include <tuple>
#include <functional>

#include "matrix_element.hpp"
#include "matrix.hpp"

using namespace::std;

namespace ED{
  
  /**
   function that defines the groundwork for a system

   name : name of the system (=cluster)
   n_sites : number of sites for which the Green function will be computed
   n_bath : number of bath sites
   gen : array of the generators of the symmetry group of the system
   bath_irrep : if true, the labels in 'gen', for the bath section, are irrep labels for each bath instead of permutations of bath labels
   */
  void new_model(const string &name, const size_t n_sites, const size_t n_bath, const vector<vector<int>> &gen, bool bath_irrep);

  /**
   Dimension of the Hilbert space of a model in a given sector
   name : name of the model
   sec : sector string (e.g. "R0:N4:S0")
   exact : if true, builds the basis (with the symmetry group taken into account) and returns its exact dimension;
   otherwise, returns the dimension of the sector without symmetries, divided by the order of the group
   */
  uint64_t Hilbert_space_dimension(const string &name, const string &sec, bool exact);
  
  
  
  /**
   retrieves basic data for model from its name
   returns: n_sites, n_bath
   */
  tuple<size_t,size_t,size_t> model_size(const string &name);
  
  
  
  
  
  /**
   function that adds an operator to the Hamiltonian

   model_name : name of the model the operator belongs to
   name : name of the operator
   type : type of the operator (e.g. one-body, anomalous, interaction, etc.)
   elements : a vector of one-body matrix elements that defines the operator
   */
  void new_operator(const string &model_name, const string &name, const string &type, const vector<matrix_element<double>> &elements);
  void new_operator(const string &model_name, const string &name, const string &type, const vector<matrix_element<complex<double>>> &elements);

  /**
   redefines an existing operator of a model by providing a new list of matrix elements, even if the model is closed.
   The type of the operator is unchanged, and so must be its mixing state.
   The Hilbert space realizations of the operator are rebuilt on demand.

   model_name : name of the model the operator belongs to
   name : name of the operator
   elements : the new matrix elements (same format as in new_operator())
   returns the type of the operator (as accepted by new_operator())
   */
  string update_operator(const string &model_name, const string &name, const vector<matrix_element<double>> &elements);
  string update_operator(const string &model_name, const string &name, const vector<matrix_element<complex<double>>> &elements);

  
  
  /**
   checks whether operator named 'name' already exists within the model 'model_name'

   returns true is the operator exists already
   */
  bool exists(const string &model_name, const string &name);
  
  
  
  /**
  defines an instance of a model, i.e., with particular values of the coefficients of the operators in the Hamiltonian,
  and with a set of Hilbert space sectors.

  model_name : name of the model the Hamiltonian is based upon
  param : values of the coefficients of the operators making up the Hamiltonian
  opt : string of options, to be interpreted differently by each solver.
  sec : The sectors of Hilbert space to build the Hamiltonian(s) upon (in string format).
  label : label of the instance (globally, not only for the model in question)
   */
  void new_model_instance(const string &model_name, map<string, double> &param, const string &sec, size_t label);
  
  void erase_model_instance(size_t label);

  
  /**
   function that returns the mixing state of the instance
   0: normal, 1: anomalous, 2: spin-flip, 3:anomalous and spin-flip, 4: up and down spin separate
   */
  int mixing(size_t label);
  
  /**
   function that returns 1 if the Hilbert space is complex, 0 if it is real
   */
  bool complex_HS(size_t label);
  
  
  
  
  /**
   function that finds the ground state or density matrix, without computing the Green functions.
   label : label of the model instance to solve
   output : ground state energy and a string representing the sector information
   */
  pair<double, string> ground_state_solve(size_t label);
  
  
  
  /**
   function that returns the ground state averages of the operators for the model instance # label
   label : label of the model instance
   output : array of string/double pairs : name and ground state average of the operators of the model
   */
  vector<tuple<string,double,double>> cluster_averages(size_t label);
  
  
  
  
  /**
   function that solves for the re-usable representation of the one-body Green function.
   label : label of the model instance to solve (in case there are many)
   */
  void Green_function_solve(size_t label);
  
  
  
  /**
   function that evaluates the one-body Green function at a given complex frequency
   z : complex frequency
   spin_down : true if we want the spin-down sector (if the mixing=4)
   label : label of the model instance (in case there are many)
   blocks : true if in irreducible representations basis
   output : the Green function matrix
   */
  matrix<complex<double>> Green_function(const complex<double> &z, bool spin_down, const size_t label, bool blocks);
  
  
  /**
   function that evaluates the one-body Green function integrated around the negative real axis
   spin_down : true if we want the spin-down sector (if the mixing=4)
   label : label of the model instance (in case there are many)
   output : the integrated Green function matrix
   */
  matrix<complex<double>> Green_function_average(bool spin_down, const size_t label);
  
  
  
    /**
   function that evaluates the cluster density from the integrated Green function
   label : label of the model instance (in case there are many)
   output : the density
   */
  double Green_function_density(const size_t label);




  /**
   function that evaluates the self-energy at a given complex frequency
   z : complex frequency
   spin_down : true if we want the spin-down sector (if the mixing=4)
   label : label of the model instance (in case there are many)
   output : the self-energy matrix
   */
  matrix<complex<double>> self_energy(const complex<double> &z, bool spin_down, const size_t label);

  
  
  /**
   function that evaluates the hopping matrix
   spin_down : true if we want the spin-down sector (if the mixing=4)
   label : label of the model instance (in case there are many)
   output : the hopping matrix
   */
  matrix<complex<double>> hopping_matrix(bool spin_down, const size_t label);
  matrix<complex<double>> hopping_matrix_full(bool spin_down, bool diag, const size_t label);
  
  /**
   function that evaluates the matrix of density-density interactions
   */
  vector<tuple<int,int,double>> interactions(const size_t label);

  
  /**
   function that evaluates the hybridization function (in case there is a bath)
   w : a complex frequency
   spin_down : true if we want the spin-down sector (if the mixing=4)
   label : label of the model instance (in case there are many)
   output : the hybridization function matrix
   */
  matrix<complex<double>> hybridization_function(const complex<double> w, bool spin_down, const size_t label);
  
  
  
  
  /**
   function that evaluates the dynamic susceptibility of an operator
   op : the name of the operator
   w : the array of frequencies at which to compute the susceptibility
   label : label of the model instance (in case there are many)
   output : the corresponding values of the dynamic susceptibility
   */
  vector<complex<double>> susceptibility(const string &op, const vector<complex<double>> &w, const size_t label);
  
  
  
  
  /**
   function that evaluates the dynamic susceptibility of an operator and returns a Lehmann representation
   op : the name of the operator
   label : label of the model instance (in case there are many)
   output : array of pole/residue pairs
   */
  vector<pair<double,double>> susceptibility_poles(const string &op, const size_t label);
  
  
  
  
  /**
   function that evaluates the contribution of the cluster ground states and bath to the Potthoff functional
   label : label of the model instance (in case there are many)
   */
  double Potthoff_functional(const size_t label);
  
  
  
  
  
  /**
   function that returns the dimension of the Green function matrix
   label : label of the model instance (in case there are many)
   output : a size_t
   */
  size_t Green_function_dimension(size_t label);
  
  
  
  /**
   computes the overlap squared of the ground states of two instances of the same model: tr(rho_1 rho_2)
   model_name : name of the model
   param1 : first set of parameters
   param2 : second set of parameters
   sec : Hilbert space sector
   */
  double fidelity(const int label1, const int label2);
  
  
  
  /**
   computes the asymptotic values of the trace of the self-energy (taking into account Nambu signs)
   label : label of the model instance (in case there are many)
   */
  double tr_sigma_inf(const size_t label);
  
  
  /**
   writes the solved model instance to a group inside an HDF5 file.
   filename : path to the HDF5 file (created if absent, opened if present)
   label    : label of the model instance
   group    : name of the HDF5 group to write into (e.g. "cluster_0")
   */
  void write_instance_hdf5(const string& filename, int label, const string& group);

  /**
   reads the solved model instance from a group inside an HDF5 file.
   */
  void read_instance_hdf5(const string& filename, int label, const string& group);


  /**
   prints the global model on a file
   */
  void print_models(ostream& fout);
  

  /**
  initializes and defines the global parameters
  */
  void global_parameter_init();
  

  /**
   returns the Lehman representation of the Green function
   spin_down : true if we want the spin-down sector (if the mixing=4)
   label : label of the model instance (in case there are many)
   */
  pair<vector<double>, vector<complex<double>>> qmatrix(bool spin_down, const size_t label);


  /**
   returns the Lehmann representation of the Green function in the basis of symmetric orbitals:
   for each irreducible representation r, the poles and the amplitudes (column-ordered matrix
   of dimension n_mixed*site_irrep_dim[r] x number of poles)
   */
  vector<pair<vector<double>, vector<complex<double>>>> qmatrix_blocks(bool spin_down, const size_t label);

  /**
   sets the Lehmann representation of the Green function of an instance (in the basis of symmetric
   orbitals, same format as qmatrix_blocks()) and its ground state energy, instead of solving it by ED
   */
  void set_qmatrix(const size_t label, double energy, const vector<pair<vector<double>, vector<complex<double>>>>& Q,
    const vector<pair<vector<double>, vector<complex<double>>>>& Q_down, const string& sec);

  /**
   returns the matrix S (row-ordered n_sites x n_sites, rows = symmetric orbitals, columns = sites) that
   transforms symmetric orbitals into site orbitals, the number of symmetric orbitals in each irrep and n_mixed
   */
  tuple<vector<complex<double>>, vector<int>, int> symmetry_basis(const size_t label);


  /**
   returns the Lehman representation of the hybridization function
   spin_down : true if we want the spin-down sector (if the mixing=4)
   label : label of the model instance (in case there are many)
   */
  pair<vector<double>, vector<complex<double>>> hybridization(bool spin_down, const size_t label);



  /**
  writes a string (output) of the ground state wavefunction, is dimension is small enough
  */
  string print_wavefunction(const size_t label);

  /**
  gives the matrix elements of an operator
  model_name : name of model
  op_name : name of operator
  */
  pair<string, vector<matrix_element<Complex>>> matrix_elements(const string& model_name, const string& op_name);

  /**
  computes the density matrix of subsystem A by tracing over subsystem B
  sites : sites definin subsystem A
  label : label of instance
  */
  pair<matrix<Complex>, vector<uint64_t>> density_matrix(const vector<int> &sites, size_t label);


  /**
   Combined MCF data returned by get_combined_mcf().
   Holds the A, B and W matrices of the combined MCF (G⁺ + (G⁻)ᵀ) in the
   full cluster site-orbital basis.
  */
  struct CombinedMCF_data {
    vector<matrix<Complex>> A; //!< diagonal blocks in site basis [j]
    vector<matrix<Complex>> B; //!< off-diagonal QR blocks in site basis [j]
    matrix<Complex>         W; //!< weight matrix in site basis (may be non-square)
  };

  /**
   Returns the combined MCF (W, A[j], B[j]) for the first ground state, in
   the full cluster site-orbital basis.

   Only valid when GF_method = 'M' and combine_mcf = True.
   Throws if the instance does not use the MCF format or combine_mcf is false.

   spin_down : true to access the spin-down sector (mixing = 4)
   label     : label of the model instance
  */
  CombinedMCF_data get_combined_mcf(bool spin_down, size_t label);
};

#endif
