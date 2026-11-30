"""Original aggregate LP plus exact whole-observed-profile placement constraints.

Keep the original CPU/GPU/memory resource proportions for every aggregate option.
No future-window mixture equations, co-placement packets or greedy replacement.
"""
from time import perf_counter
import warnings
import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp, OptimizeWarning
from common import write_json


def retain_small_coefficients(matrix, rhs):
    """Positive row scaling, avoiding old SciPy's small_matrix_value option bug.

    No coefficient is deleted or rounded. Original unscaled rows remain the audit.
    """
    csr = matrix.tocsr(copy=True)
    csr.eliminate_zeros()
    row = np.repeat(np.arange(csr.shape[0]), np.diff(csr.indptr))
    smallest = np.full(csr.shape[0], np.inf)
    np.minimum.at(smallest, row, abs(csr.data))
    factors = np.maximum(1., np.divide(1e-6, smallest))
    csr.data *= factors[row]
    scaled_rhs = rhs * factors
    if np.max(abs(csr.data), initial=0.) > 1e12 or np.max(abs(scaled_rhs), initial=0.) > 1e15:
        raise ValueError('Numerical range too wide for safe row scaling; no coefficients were dropped.')
    return csr.tocsc(), scaled_rhs, float(factors.max(initial=1.))


def audit(result, source, capacity, out_gb, in_gb, full_capacity):
    errors = {}
    for key, limit, full in (
        ('reserved_resource_hours', capacity, full_capacity),
        ('reserved_out_gb', out_gb, out_gb), ('reserved_in_gb', in_gb, in_gb)):
        error = float(np.max((result[key] - limit) / np.maximum(full, 1.), initial=0.))
        errors[key] = error
        if error > 1e-9: raise RuntimeError(f'Physical capacity excess: {key}={error}')
    np.testing.assert_allclose(result['load'].sum(axis=(1, 3)), source.sum(axis=(1, 3)), rtol=1e-9, atol=1e-7)
    if result['time_error_h'] > 1e-7: raise RuntimeError('Input-readiness/execution-hour audit failed.')
    return errors


