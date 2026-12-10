'''Compute the effective spring constants for the supplied static CPA equations.'''
# CODEX EDIT START: import-safe API, shared probability bounds and convergence checks.
# The L, R, H and denominator equations below are the original CPA model.
# This program solves those equations; it does not establish their physical validity
# for a different disorder model or select a unique branch if multiple roots exist.
import warnings
import numpy as np
from scipy.optimize import root
from scipy.integrate import dblquad, IntegrationWarning
import parameters as params

CPA_RESIDUAL_TOL = 1e-8
CPA_MAXITER = 1000
CPA_METHOD = 'broyden1'


def disorder_bounds(bounds=None):
    """Use the same finite domain as disordered_honeycomb.py."""
    if bounds is None:
        if not hasattr(params, 'DISORDER_BOUNDS'):
            raise ValueError('Set DISORDER_BOUNDS=((kp_min,kp_max),(ka_min,ka_max)) in parameters.py.')
        bounds = params.DISORDER_BOUNDS
    bounds = np.asarray(bounds, dtype=float)
    if bounds.shape != (2, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 1] <= bounds[:, 0]):
        raise ValueError('DISORDER_BOUNDS must contain two finite, increasing intervals.')
    return bounds


def density(kp, ka):
    value = float(params.disorder_distribution([kp, ka]))
    if not np.isfinite(value) or value < 0:
        raise ValueError('disorder_distribution must return a finite nonnegative joint density.')
    return value


def D_mat(q, x):
    return params.D(q[0], q[1], x[0], x[1], params.k_nnn)


def L_mat(q):
    phase = np.exp(1j * np.dot(q, params.a2))
    return np.array([[1, 0, -phase, 0], [0, 1, 0, -phase]], dtype=complex)


def R_mat(q):
    phase = np.exp(-1j * np.dot(q, params.a2))
    return np.array([[-1, 0], [0, -1], [phase, 0], [0, phase]], dtype=complex)


def green_func_on_R(q, x):
    return np.linalg.solve(-D_mat(q, x), R_mat(q))


def brillouin_integrate(x, bz_n=None):
    n = int(params.N if bz_n is None else bz_n)
    if n < 2:
        raise ValueError('CPA BZ grid must have at least two points per direction.')
    q = np.array([(i + 0.5) * params.b1 / n + (j + 0.5) * params.b2 / n
                  for i in range(n) for j in range(n)])
    # Batch the small linear solves; the midpoint quadrature and equations are unchanged.
    matrices = np.array([D_mat(point, x) for point in q])
    left = np.array([L_mat(point) for point in q])
    right = np.array([R_mat(point) for point in q])
    projected = left @ np.linalg.solve(-matrices, right)
    area = abs(np.linalg.det(np.column_stack((params.b1, params.b2))))
    return projected.mean(axis=0) * area


def H_matrix(x, bz_n=None):
    return params.v0 / (4 * np.pi**2) * brillouin_integrate(x, bz_n)


def denom(x, k, H):
    delta = np.asarray(x) - k
    a_hat = params.a2 / np.linalg.norm(params.a2)
    phi_hat = np.array([-a_hat[1], a_hat[0]])
    delta_vector = delta[0] * a_hat + delta[1] * phi_hat
    return 1.0 + params.a2.T @ H @ delta_vector


def complex_dblquad(func, kp_min, kp_max, ka_min, ka_max):
    # dblquad calls func(inner=ka, outer=kp). Outer limits MUST be kp limits.
    kwargs = dict(epsabs=1e-10, epsrel=1e-9)
    with warnings.catch_warnings():
        warnings.simplefilter('error', IntegrationWarning)
        try:
            real = dblquad(lambda ka, kp: np.real(func(ka, kp)),
                           kp_min, kp_max, lambda kp: ka_min, lambda kp: ka_max, **kwargs)[0]
            imag = dblquad(lambda ka, kp: np.imag(func(ka, kp)),
                           kp_min, kp_max, lambda kp: ka_min, lambda kp: ka_max, **kwargs)[0]
        except IntegrationWarning as exc:
            raise RuntimeError('CPA quadrature failed; check bounds, density and possible denominator poles.') from exc
    return real + 1j * imag


def integrate_density_function(func, bounds):
    return complex_dblquad(func, *bounds[0], *bounds[1])


def unpack_effective_constants(y):
    return np.array([y[0] + 1j * y[2], y[1] + 1j * y[3]])


def pack_complex_residuals(F):
    return np.array([F[0].real, F[1].real, F[0].imag, F[1].imag])


def cpa_residuals(y, bounds=None, bz_n=None, density_mass=1.0):
    bounds = disorder_bounds(bounds)
    x = unpack_effective_constants(y)
    H = H_matrix(x, bz_n)
    F = np.zeros(2, dtype=complex)
    for index in range(2):
        def integrand(ka, kp):
            k = np.array([kp, ka])
            denominator = denom(x, k, H)
            if abs(denominator) < 1e-14:
                raise FloatingPointError('CPA denominator is singular within the disorder integration domain.')
            return (x[index] - k[index]) / denominator * density(kp, ka) / density_mass
        F[index] = integrate_density_function(integrand, bounds)
    residual = pack_complex_residuals(F)
    if not np.isfinite(residual).all():
        raise FloatingPointError('CPA residual contains non-finite values.')
    return residual


def solve_cpa(bz_n=None, bounds=None, initial=None, residual_tol=CPA_RESIDUAL_TOL,
              maxiter=CPA_MAXITER, method=CPA_METHOD, verbose=False):
    """Solve once and return constants/diagnostics; import never starts a solve.

    Both CPA and real-space sampling use the density conditioned on DISORDER_BOUNDS.
    ``initial`` optionally supplies two complex constants, allowing root-branch studies.
    A failed root or unacceptable freshly recomputed residual raises RuntimeError.
    """
    bounds = disorder_bounds(bounds)
    n = int(params.N if bz_n is None else bz_n)
    if residual_tol <= 0:
        raise ValueError('residual_tol must be positive.')
    mass_complex = integrate_density_function(lambda ka, kp: density(kp, ka), bounds)
    mass = float(mass_complex.real)
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError('No probability found inside DISORDER_BOUNDS.')
    if abs(mass - 1.0) > 1e-3:
        warnings.warn(f'Density integral over DISORDER_BOUNDS is {mass:.6g}; conditioning on these bounds. '
                      'Check that the bounds capture the intended distribution.', RuntimeWarning)
    if initial is None:
        # Correct integration order and normalized truncated-domain means.
        kp_mean = integrate_density_function(lambda ka, kp: kp * density(kp, ka), bounds).real / mass
        ka_mean = integrate_density_function(lambda ka, kp: ka * density(kp, ka), bounds).real / mass
        initial_constants = np.array([kp_mean, ka_mean], dtype=complex)
    else:
        initial_constants = np.asarray(initial, dtype=complex)
        if initial_constants.shape != (2,) or not np.isfinite(initial_constants).all():
            raise ValueError('initial must contain two finite complex spring constants.')
    y0 = pack_complex_residuals(initial_constants)
    if verbose:
        print('CPA initial constants:', initial_constants, flush=True)
    fun = lambda y: cpa_residuals(y, bounds=bounds, bz_n=n, density_mass=mass)
    if method == 'hybr':
        options = {'xtol': min(1e-10, residual_tol / 10), 'maxfev': int(maxiter)}
    else:
        options = {'fatol': residual_tol / 10, 'maxiter': int(maxiter), 'disp': verbose}
    result = root(fun, y0, method=method, options=options)
    fresh_residual = fun(result.x)
    norm = float(np.max(np.abs(fresh_residual)))
    if not result.success or not np.isfinite(norm) or norm > residual_tol:
        raise RuntimeError(f'CPA failed: {result.message}; residual infinity norm={norm:.6g}. '
                           'Do not use these trial constants for Chern numbers.')
    constants = unpack_effective_constants(result.x)
    answer = dict(kp_eff=complex(constants[0]), ka_eff=complex(constants[1]),
                  residual_norm=norm, residual=fresh_residual.tolist(), density_mass=mass,
                  bounds=bounds.tolist(), bz_n=n, method=method, success=True,
                  message=str(result.message), nfev=int(result.nfev),
                  initial_constants=initial_constants.tolist())
    if verbose:
        print('CPA effective constants:', constants, 'residual:', norm, flush=True)
    return answer


def main():
    answer = solve_cpa(verbose=True)
    print('kp_eff =', answer['kp_eff'])
    print('ka_eff =', answer['ka_eff'])
    print('Success:', answer['success'])
    print('Message:', answer['message'])


if __name__ == '__main__':
    main()
# CODEX EDIT END
