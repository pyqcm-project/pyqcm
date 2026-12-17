"""
Discrete Lehmann representation (DLR) of the cluster Green function of a pyqcm model instance.

The DLR [Kaye, Chen & Parcollet, PRB 105, 235115 (2022)] represents a Green function whose
spectrum lies in [-wmax, wmax] as

    G(z) = sum_x R_x / (z - w_x)

where the real poles w_x are fixed in advance by an interpolative decomposition of the
analytic-continuation kernel, depending only on Lambda = beta*wmax and on the target accuracy
eps (their number grows like log(Lambda) log(1/eps)). Because the poles are chosen so that the
kernel columns are numerically independent, the residue matrices R_x follow from a linear,
well-conditioned least-squares problem on the imaginary axis (here at the DLR Matsubara nodes).

pydlr (https://github.com/jasonkaye/libdlr, ``pip install pydlr``) is used only to construct
the DLR poles and Matsubara nodes; the fit itself is done here, directly in pyqcm's convention

    G[a,b](z) = sum_x R_x[a,b] / (z - w_x)

where G is the matrix returned by ``model_instance.cluster_Green_function()``.

Two kinds of fit are offered:
    * psd=False (plain DLR): the residues are obtained by interpolation at the DLR Matsubara nodes.
      G(iw) is then reproduced to about eps, but the linear system has a condition number of
      order 1/eps, so the individual residues are not well determined: they are Hermitian but
      oscillate in sign (eigenvalues of order -0.5 are common). This is a compression of G on the
      imaginary axis, not a physical Lehmann representation: the real-axis spectral function of
      the fit can be negative.
    * psd=True: the same least-squares problem under the constraint that every residue be positive
      semi-definite. The problem is convex (unique minimum, no local minima) and is solved by ADMM.
      The result is a genuine Lehmann representation. The error on the imaginary axis is larger
      than eps, since a pole of G lying between DLR poles must be represented by a positive
      combination of them; it decreases with eps (denser pole grid).
    * The DLR is designed to be accurate on the imaginary axis. On the real axis, the fit has
      poles at the DLR nodes instead of the true excitation energies: the spectral functions
      agree once the Lorentzian broadening eta exceeds the spacing of the DLR poles in the
      relevant frequency range. ``plot_spectral()`` shows this comparison.

Usage:

    from pyqcm.dlr_fit import DLR_fit
    F = DLR_fit(I, eps=1e-10, psd=True)  # I is a pyqcm.model_instance
    F.plot_spectral(w=6, eta=0.1)        # compares the real-frequency spectral functions
    W, V = F.lehmann()                   # G[a,b](z) = sum_n V[n,a] conj(V[n,b]) / (z - W[n])
"""

import numpy as np
import matplotlib.pyplot as plt
import pyqcm
from pydlr import dlr


class DLR_fit:
    """
    DLR fit of the Green function of a cluster in a pyqcm model instance.

    attributes:
        - poles : the DLR real poles w_x (array of size n)
        - psd : True if the residues are constrained to be positive semi-definite
        - R : the residue matrices (n x L x L array)
        - beta, wmax, eps : the parameters of the DLR basis
        - iw : the Matsubara nodes used in the fit
        - fit_error : maximum deviation |G - G_fit| at the fitting nodes
    """

    def __init__(self, I, clus=0, spin_down=False, beta=100.0, wmax=None, eps=1e-10, psd=False,
                 poles=None, admm_tol=1e-6, admm_maxiter=20000, verb=True):
        """
        :param model_instance I: the model instance
        :param int clus: label of the cluster within the super unit cell (starts at 0)
        :param bool spin_down: if True, fits the spin-down Green function (mixing = 4)
        :param float beta: fictitious inverse temperature defining the Matsubara grid. Larger beta
            gives a finer resolution of the poles near w = 0, at the cost of more poles
        :param float wmax: the spectrum of G must lie in [-wmax, wmax]. If None, it is taken from the
            exact Lehmann representation of the cluster (if available), or estimated from the
            high-frequency moments of G otherwise
        :param float eps: target accuracy of the DLR basis
        :param bool psd: if False, the residues are obtained by interpolation at the DLR Matsubara
            nodes (accurate to eps on the imaginary axis, but the residues are not positive and the
            real-axis spectral function can be negative). If True, they are obtained by least squares
            under the constraint that each residue is positive semi-definite (convex problem, solved
            by ADMM): the result is a genuine Lehmann representation, at the cost of a larger error
            on the imaginary axis (decreases as eps decreases, i.e., as the pole grid gets denser)
        :param poles: if None, the DLR poles are used. Otherwise, an explicit array of real poles
            (for instance a uniform grid, for a better real-frequency resolution than the DLR
            poles, which are spaced logarithmically). The fit is then done at the DLR Matsubara
            nodes, with the positivity constraint (psd is set to True: without it, the fit on a
            dense pole grid is ill-conditioned)
        :param float admm_tol: relative convergence criterion of ADMM (if psd)
        :param int admm_maxiter: maximum number of ADMM iterations (if psd)
        :param bool verb: if True, prints a summary of the fit
        """
        self.I = I
        self.clus = clus
        self.spin_down = spin_down
        self.beta = beta
        self.eps = eps
        self.wmax = self._spectral_range() if wmax is None else wmax

        self.basis = dlr(lamb=self.beta*self.wmax, eps=eps)
        self.iw = self.basis.get_matsubara_frequencies(self.beta)
        if poles is None:
            self.poles = self.basis.get_dlr_frequencies() / self.beta
        else:
            self.poles = np.sort(np.asarray(poles, dtype=float))
            if not psd and verb: print('DLR fit: explicit poles given; the positivity constraint is imposed (psd=True)')
            psd = True

        self.psd = psd
        G = self.Green_function_exact(self.iw)
        n, L = len(self.poles), G.shape[1]
        if psd:
            # nodes and their mirror images (G(-iw) = G(iw)^dagger), so that the unconstrained
            # least-squares problem has Hermitian solutions
            z = np.concatenate((self.iw, -self.iw))
            Gz = np.concatenate((G, np.conj(np.transpose(G, (0, 2, 1)))))
            self.R, self.admm_iter = self._psd_fit(z, Gz, admm_tol, admm_maxiter)
        else:
            K = 1.0 / (self.iw[:, None] - self.poles[None, :])
            self.R = np.linalg.lstsq(K, G.reshape(len(self.iw), L*L), rcond=None)[0].reshape(n, L, L)
        self.R = 0.5*(self.R + np.conj(np.transpose(self.R, (0, 2, 1))))
        self.fit_error = np.abs(self.Green_function(self.iw) - G).max()

        if verb:
            print(f'DLR fit: wmax = {self.wmax:.4g}, beta = {self.beta:g}, eps = {self.eps:.1e}: '
                  f'{n} poles, max error at the fitting nodes = {self.fit_error:.2e}'
                  + (f' (positive residues, {self.admm_iter} ADMM iterations)' if psd else ''))

    # -----------------------------------------------------------------------------------------------
    def _psd_fit(self, z, G, tol, maxiter):
        """
        Least-squares fit of the residues under the constraint R_x >= 0 (positive semi-definite):

            min_R  sum_q || G(z_q) - sum_x R_x/(z_q - w_x) ||^2,   R_x >= 0

        This is a convex problem, solved by ADMM (splitting R = Z, Z constrained to the PSD cone),
        with over-relaxation and residual balancing. The R-update is a linear solve with the fixed
        matrix K^dagger K + rho, and the Z-update is a projection of each residue onto the PSD cone
        (its negative eigenvalues are set to zero).

        :returns: the residues (n x L x L) and the number of iterations
        """
        n, L = len(self.poles), G.shape[1]
        K = 1.0 / (z[:, None] - self.poles[None, :])
        Y = G.reshape(len(z), L*L)
        KhK = K.conj().T @ K
        KhY = K.conj().T @ Y
        Id = np.eye(n)

        def project(X):
            X = X.reshape(n, L, L)
            X = 0.5*(X + np.conj(np.transpose(X, (0, 2, 1))))
            e, U = np.linalg.eigh(X)
            X = np.einsum('xak,xk,xbk->xab', U, np.maximum(e, 0), U.conj())
            return X.reshape(n, L*L)

        rho = np.trace(KhK).real / n
        alpha = 1.6  # over-relaxation
        Kinv = np.linalg.inv(KhK + rho*Id)
        Z = project(np.linalg.lstsq(K, Y, rcond=None)[0])
        U = np.zeros_like(Z)
        for it in range(maxiter):
            R = Kinv @ (KhY + rho*(Z - U))
            Rh = alpha*R + (1-alpha)*Z
            Z_old = Z
            Z = project(Rh + U)
            U += Rh - Z
            r = np.linalg.norm(R - Z)
            s = rho*np.linalg.norm(Z - Z_old)
            if r < tol*max(1.0, np.linalg.norm(Z)) and s < tol*max(1.0, rho*np.linalg.norm(U)):
                break
            if it % 10 == 9:
                if r > 10*s:
                    rho *= 2; U /= 2; Kinv = np.linalg.inv(KhK + rho*Id)
                elif s > 10*r:
                    rho /= 2; U *= 2; Kinv = np.linalg.inv(KhK + rho*Id)
        else:
            print(f'DLR fit: ADMM did not converge in {maxiter} iterations (primal residual {r:.1e}, dual residual {s:.1e})')
        return Z.reshape(n, L, L), it+1

    # -----------------------------------------------------------------------------------------------
    def _spectral_range(self):
        """
        Returns a frequency wmax such that the spectrum of the Green function lies in [-wmax, wmax].
        Uses the exact Lehmann representation if the Green function solver provides it.
        Otherwise, estimates it from the first two frequency moments of the diagonal elements
        (mean +/- 6 standard deviations), which can miss poles of very small weight: check the
        error returned by ``error()``.
        """
        try:
            W, Q = self.I.qmatrix(self.clus)
            return 1.05*np.max(np.abs(W)) + 1e-3
        except Exception:
            pass
        # high-frequency expansion G(z) = 1/z + M1/z^2 + M2/z^3 + ... at z = i*Omega
        Omega = 1e3
        z = 1j*Omega
        G = self.Green_function_exact(np.array([z]))[0]
        L = G.shape[0]
        X = z*(z*G - np.eye(L))
        M1 = np.real(X)
        M2 = np.real(z*(X - M1))
        mean = np.diag(M1)
        var = np.maximum(np.diag(M2) - mean**2, 0)
        wmax = np.max(np.abs(mean) + 6*np.sqrt(var))
        print(f'DLR fit: no exact Lehmann representation available; estimated wmax = {wmax:.4g} (from moments)')
        return wmax

    # -----------------------------------------------------------------------------------------------
    def Green_function_exact(self, z):
        """
        Green function of the model instance (from ED) at the complex frequencies z

        :param z: array of complex frequencies
        :returns: array of shape (len(z), L, L)
        """
        return np.array([self.I.cluster_Green_function(x, self.clus, self.spin_down) for x in np.atleast_1d(z)])

    # -----------------------------------------------------------------------------------------------
    def Green_function(self, z):
        """
        Green function of the DLR fit at the complex frequencies z

        :param z: array of complex frequencies
        :returns: array of shape (len(z), L, L)
        """
        z = np.atleast_1d(z)
        return np.einsum('xab,zx->zab', self.R, 1.0/(z[:, None] - self.poles[None, :]))

    # -----------------------------------------------------------------------------------------------
    def error(self, wc=None, n=400):
        """
        Maximum deviation between the Green function and its fit on a dense Matsubara grid.

        :param float wc: maximum Matsubara frequency (default 4*wmax)
        :param int n: maximum number of frequencies (the grid is subsampled if needed)
        :returns: max |G(iw_n) - G_fit(iw_n)|
        """
        if wc is None: wc = 4*self.wmax
        nmax = int(wc*self.beta/(2*np.pi)) + 1
        m = np.unique(np.linspace(0, nmax, n).astype(int))
        iw = 1j*np.pi*(2*m+1)/self.beta
        return np.abs(self.Green_function(iw) - self.Green_function_exact(iw)).max()

    # -----------------------------------------------------------------------------------------------
    def lehmann(self, psd=True, threshold=1e-12):
        """
        Lehmann form of the fit, obtained by diagonalizing each residue matrix:

            G[a,b](z) = sum_n V[n,a] conj(V[n,b]) / (z - W[n])

        (same convention as ``model_instance.qmatrix()``). A pole w_x of the DLR appears as many
        times in W as its residue has eigenvalues above the threshold (at most L times).

        :param bool psd: if True, negative eigenvalues of the residues are dropped, so that the
            result is a genuine Lehmann representation. If False, they are kept and V is
            multiplied by sqrt|lambda|; the sign of each term is returned as a third array
        :param float threshold: eigenvalues smaller than this (in absolute value) are dropped
        :returns: (W, V) if psd, (W, V, sign) otherwise. W has shape (M,), V has shape (M, L)
        """
        W, V, S = [], [], []
        neg = 0.0
        for w, R in zip(self.poles, self.R):
            e, U = np.linalg.eigh(R)
            for k in range(len(e)):
                if psd and e[k] < 0:
                    neg += -e[k]
                    continue
                if abs(e[k]) < threshold: continue
                W.append(w)
                V.append(np.sqrt(abs(e[k]))*U[:, k])
                S.append(np.sign(e[k]))
        if psd and neg > 0:
            print(f'DLR fit: total negative residue weight dropped = {neg:.2e}')
        W, V = np.array(W), np.array(V)
        if psd: return W, V
        return W, V, np.array(S)

    # -----------------------------------------------------------------------------------------------
    def plot_spectral(self, w=6, eta=0.05, orbs=None, trace=False, offset=None, show_poles=True,
                      file=None, plt_ax=None):
        """
        Compares the real-frequency spectral functions A(w) = -Im G(w + i eta)/pi of the model
        instance (solid) and of the DLR fit (dashed), for the diagonal elements of the Green function.

        :param w: the frequency range is from -w to w if w is a float, (w[0], w[1]) if w is a tuple,
            or an explicit array of real frequencies
        :param float eta: Lorentzian broadening
        :param [int] orbs: orbitals to plot (starting at 1); all of them if None
        :param bool trace: if True, plots the trace of the spectral function instead of the diagonal elements
        :param float offset: vertical offset between successive orbitals (default: from the data)
        :param bool show_poles: if True, marks the positions of the poles of the fit in the window
        :param str file: if not None, saves the plot in a file with that name
        :param matplotlib.axes.Axes plt_ax: optional matplotlib axis, for a subplot of a larger figure
        :returns: (w, A_exact, A_fit), the frequencies and the spectral functions (shape (len(w), norb))
        """
        z = pyqcm.frequency_array(w, eta)
        G = self.Green_function_exact(z)
        Gf = self.Green_function(z)
        L = G.shape[1]
        if trace:
            A = -np.trace(G, axis1=1, axis2=2).imag[:, None]/np.pi
            Af = -np.trace(Gf, axis1=1, axis2=2).imag[:, None]/np.pi
            labels = ['Tr']
        else:
            O = range(L) if orbs is None else [o-1 for o in orbs]
            A = np.array([-G[:, o, o].imag/np.pi for o in O]).T
            Af = np.array([-Gf[:, o, o].imag/np.pi for o in O]).T
            labels = [str(o+1) for o in O]
        if offset is None: offset = 1.1*np.max(A)

        if plt_ax is None:
            plt.figure()
            plt.gcf().set_size_inches(13.5/2.54, 9/2.54)
            ax = plt.gca()
        else:
            ax = plt_ax

        wr = z.real
        for j in range(A.shape[1]):
            ax.plot(wr, A[:, j] + offset*j, '-', lw=0.8, color='k', label='ED' if j == 0 else None)
            ax.plot(wr, Af[:, j] + offset*j, '--', lw=0.8, color='r', label='fit' if j == 0 else None)
        if show_poles:
            P = self.poles[(self.poles >= wr[0]) & (self.poles <= wr[-1])]
            ax.plot(P, np.zeros(len(P)), '|', color='b', ms=6, label='fit poles')
        ax.set_yticks(offset*np.arange(A.shape[1]), labels)
        ax.set_xlim(wr[0], wr[-1])
        ax.set_xlabel(r'$\omega$')
        ax.axvline(0, ls='solid', lw=0.5)
        ax.legend(fontsize=6)
        ax.set_title(r'$\Lambda$ = {:g}, $\epsilon$ = {:.0e}, {:d} poles{:s}, $\eta$ = {:g}'.format(
            self.beta*self.wmax, self.eps, len(self.poles), ' (positive)' if self.psd else '', eta), fontsize=8)

        if plt_ax is None:
            if file is not None:
                plt.savefig(file)
                plt.close()
            else:
                plt.show()

        return wr, A, Af
