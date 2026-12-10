"""Batched sparse resolvent integration for an interior projector block.

The full lattice is present in every linear solve.  Only requested coordinate
rows/columns of its spectral projector are stored.  No full dense projector,
identity, eigensystem, or Schur factorization is constructed.

``node_function(spec, count)`` supplies complex contour nodes and the weights
``dz / (2*pi*i)``.  Multiple oriented loops (including holes) are supported by
that interface.  A closed contour must avoid the actual sample's spectrum.
Quadrature and probe checks are numerical checks, not a proof of a spectral gap.
"""

import numpy as np
import time
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu
from scipy.special import roots_legendre


_PROBE_SEED = 130271


def _integer(value, name, minimum):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{name} must be an integer >= {minimum}.')
    try:
        integer = int(value)
        valid = np.isfinite(value) and integer == value and integer >= minimum
    except (TypeError, ValueError, OverflowError):
        valid = False
    if not valid:
        raise ValueError(f'{name} must be an integer >= {minimum}.')
    return integer


def _storage_bytes(matrix):
    return matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes


def _norm(value):
    result = float(np.linalg.norm(value))
    if not np.isfinite(result):
        raise RuntimeError('Nonfinite norm during sparse projector calculation.')
    return result


def _change(current, previous):
    """Absolute accuracy for small actions, relative accuracy for large ones."""
    absolute = _norm(current - previous)
    return absolute / max(_norm(current), 1.), absolute


def sparse_region_projector(matrix, indices, spec, node_function, *,
                            complement=False, tolerance=1e-7,
                            start_points=32, max_points=512, batch_size=16,
                            probe_count=2, max_workspace_mb=1024,
                            verbose=False, adaptive=False):
    """Return ``(P[indices, indices], diagnostics)`` using sparse LU solves.

    Coordinates retain the supplied order and must be a nonempty proper subset
    of the full lattice.  For each quadrature point, one sparse LU factorization
    is reused for all coordinate batches and full-space random probes, then
    released.  ``complement=True`` evaluates I minus the enclosed projector.

    At least two quadrature resolutions must agree for BOTH the retained block
    and full-space probe actions.  The accepted quadrature is then independently
    applied to P*v and D*v to check P(P*v)=P*v and P(D*v)=D(P*v).  The checks use
    seeded complex Rademacher probes; they do not claim a full operator-norm
    bound.  Every right-hand side is checked using ||A*x-b||_2/||b||_2.

    ``max_workspace_mb`` is a MiB budget for conservative working-array estimates
    (including the sparse input copy), NOT an operating-system memory limit.
    An initial check precedes dense workspace allocation.  LU fill is unknown
    until factorization, so a second check includes twice the exposed L/U array
    bytes as an allowance for SuperLU internal storage.  Native factorization
    scratch memory can still exceed this estimate.  The caller's input storage
    and other application memory are not included.  Run one pilot sample first.

    No full spectrum is computed: rank, boundary_clearance and trace_error are
    explicitly None.  The retained block's trace/norm are not full-projector
    rank/norm estimates.  Probe actions numerically indistinguishable from an
    empty or full selection are rejected; this is not an exact rank test.

    ``adaptive=True`` uses local 8/16-point (or higher) Gauss comparisons on
    contour panels, allocating an absolute error allowance by panel arclength.
    It accepts at most ``max_points`` final nodes; discarded coarse/refinement
    evaluations and the independent probe pass add to total factorizations.
    ``adaptive=False`` retains uniform doubling for a custom node callback.
    """
    start_points = _integer(start_points, 'start_points', 8)
    max_points = _integer(max_points, 'max_points', 2 * start_points)
    batch_size = _integer(batch_size, 'batch_size', 1)
    probe_count = _integer(probe_count, 'probe_count', 2)
    if not np.isscalar(tolerance) or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('tolerance must be finite and positive.')
    if (not np.isscalar(max_workspace_mb) or not np.isfinite(max_workspace_mb)
            or max_workspace_mb <= 0):
        raise ValueError('max_workspace_mb must be finite and positive.')
    if not isinstance(complement, (bool, np.bool_)):
        raise ValueError('complement must be Boolean.')
    if not callable(node_function):
        raise ValueError('node_function must be callable.')
    if not isinstance(adaptive, (bool, np.bool_)):
        raise ValueError('adaptive must be Boolean.')
    d = csc_matrix(matrix, dtype=np.complex128, copy=True)
    if d.ndim != 2 or d.shape[0] != d.shape[1] or d.shape[0] < 2:
        raise ValueError('Matrix must be square with dimension at least two.')
    if not np.isfinite(d.data).all():
        raise ValueError('Matrix entries must all be finite.')
    d.sum_duplicates()
    if not np.isfinite(d.data).all():
        raise ValueError('Combining duplicate sparse entries produced nonfinite values.')
    # Preserve explicit diagonal entries, including zeros, so every shifted
    # matrix has the same sparse structure without a dense identity allocation.
    d.setdiag(d.diagonal())
    d.sort_indices()
    n = d.shape[0]
    indices = np.asarray(indices)
    if (indices.ndim != 1 or indices.dtype.kind not in 'iu'
            or not 0 < len(indices) < n):
        raise ValueError('indices must be a nonempty proper integer subset of matrix coordinates.')
    if np.any(indices < 0) or np.any(indices >= n) or len(np.unique(indices)) != len(indices):
        raise ValueError('indices must be distinct valid matrix coordinates.')
    indices = indices.astype(np.intp, copy=False)
    m = len(indices)
    effective_batch = min(batch_size, max(m, 2 * probe_count))
    # Three region arrays cover current/previous/difference.  The conservative
    # batch/probe allowances cover solve, residual, indexing and check temporaries.
    dense_workspace_bytes = 16 * ((5 if adaptive else 3) * m * m + 6 * n * effective_batch
                                 + 16 * n * probe_count)
    sparse_workspace_bytes = 3 * _storage_bytes(d)
    base_workspace_bytes = dense_workspace_bytes + sparse_workspace_bytes
    budget_bytes = float(max_workspace_mb) * 1024 ** 2
    if base_workspace_bytes > budget_bytes:
        raise MemoryError(
            f'Sparse-contour workspace estimate {base_workspace_bytes / 1024**2:.1f} MiB '
            f'exceeds budget {max_workspace_mb:g} MiB before LU fill. '
            'Reduce the measurement region/batch size or increase max_workspace_mb.')

    info = dict(method='sparse_contour', dimension=n, region_dimension=m,
                rank=None, boundary_clearance=None, trace_error=None,
                probe_count=probe_count, probe_seed=_PROBE_SEED,
                diagnostics_scope='retained region and seeded full-space probe actions',
                batch_size=effective_batch,
                estimated_dense_workspace_bytes=int(dense_workspace_bytes),
                estimated_base_workspace_bytes=int(base_workspace_bytes),
                max_workspace_mb=float(max_workspace_mb),
                max_lu_nnz=0, measured_lu_bytes=0,
                estimated_peak_workspace_bytes=int(base_workspace_bytes),
                max_linear_solve_residual=0., total_factorizations=0,
                total_solved_rhs=0)
    rng = np.random.default_rng(_PROBE_SEED)
    last_progress = time.monotonic()
    probes = (2 * rng.integers(0, 2, size=(n, probe_count)) - 1
              + 1j * (2 * rng.integers(0, 2, size=(n, probe_count)) - 1))
    probes /= np.sqrt(2. * n)
    dprobes = d @ probes
    if not np.isfinite(dprobes).all():
        raise RuntimeError('Nonfinite matrix action on validation probes.')

    def solve_checked(lu, shifted, rhs):
        solution = lu.solve(rhs)
        if not np.isfinite(solution).all():
            raise RuntimeError('Sparse contour solve returned nonfinite entries.')
        residual = shifted @ solution
        residual -= rhs
        residual_norms = np.linalg.norm(residual, axis=0)
        rhs_norms = np.linalg.norm(rhs, axis=0)
        # An identically zero RHS must have an identically zero solution;
        # use unit scaling only for that case to avoid division by zero.
        residuals = residual_norms / np.where(rhs_norms > 0, rhs_norms, 1.)
        worst = float(np.max(residuals))
        info['max_linear_solve_residual'] = max(info['max_linear_solve_residual'], worst)
        info['total_solved_rhs'] += rhs.shape[1]
        if not np.isfinite(worst) or worst > tolerance:
            raise RuntimeError(
                f'Sparse contour linear-solve residual {worst:.3e} exceeds '
                f'tolerance {tolerance:.3e}; move the contour or improve the solve.')
        return solution

    def integrate(count, probe_inputs, include_region, rule=None, apply_complement=True):
        nonlocal last_progress
        nodes, weights = node_function(spec, count) if rule is None else rule
        nodes, weights = np.asarray(nodes, complex), np.asarray(weights, complex)
        if (nodes.ndim != 1 or weights.shape != nodes.shape or len(nodes) < 1
                or not np.isfinite(nodes).all() or not np.isfinite(weights).all()
                or not np.any(weights != 0)):
            raise ValueError('Contour nodes and weights must be nonempty finite 1-D arrays.')
        region = np.zeros((m, m), complex) if include_region else None
        actions = np.zeros_like(probe_inputs, dtype=complex)
        for point, weight in zip(nodes, weights):
            shifted = -d
            shifted.setdiag(shifted.diagonal() + point)
            try:
                lu = splu(shifted)
            except RuntimeError as exc:
                raise RuntimeError(
                    f'Sparse factorization failed at contour point {point!r}; '
                    'the contour may touch the sample spectrum.') from exc
            info['total_factorizations'] += 1
            lower, upper = lu.L, lu.U
            lu_bytes = _storage_bytes(lower) + _storage_bytes(upper)
            info['max_lu_nnz'] = max(info['max_lu_nnz'], lower.nnz + upper.nnz)
            info['measured_lu_bytes'] = max(info['measured_lu_bytes'], lu_bytes)
            if verbose and time.monotonic()-last_progress >= 30:
                print(f'Sparse contour progress: {info["total_factorizations"]} factorizations, '
                      f'{info["total_solved_rhs"]} right-hand sides; '
                      f'peak exposed LU={info["measured_lu_bytes"]/1024**2:.1f} MiB', flush=True)
                last_progress = time.monotonic()
            estimate = base_workspace_bytes + 2 * lu_bytes
            info['estimated_peak_workspace_bytes'] = max(
                info['estimated_peak_workspace_bytes'], estimate)
            del lower, upper
            if estimate > budget_bytes:
                raise MemoryError(
                    f'Sparse-contour workspace estimate including LU fill '
                    f'{estimate / 1024**2:.1f} MiB exceeds budget '
                    f'{max_workspace_mb:g} MiB; reduce batch/region size or '
                    'increase max_workspace_mb. Factorization scratch may require more.')
            if include_region:
                for first in range(0, m, effective_batch):
                    last = min(first + effective_batch, m)
                    rhs = np.zeros((n, last - first), complex, order='F')
                    rhs[indices[first:last], np.arange(last - first)] = 1.
                    solution = solve_checked(lu, shifted, rhs)
                    region[:, first:last] += weight * solution[indices, :]
                    del rhs, solution
            for first in range(0, probe_inputs.shape[1], effective_batch):
                last = min(first + effective_batch, probe_inputs.shape[1])
                rhs = np.asfortranarray(probe_inputs[:, first:last])
                solution = solve_checked(lu, shifted, rhs)
                actions[:, first:last] += weight * solution
                del rhs, solution
            # Release this point's factorization BEFORE forming/factoring the next.
            del lu, shifted
        if complement and apply_complement:
            actions *= -1.
            actions += probe_inputs
            if include_region:
                region *= -1.
                region[np.diag_indices(m)] += 1.
        if (not np.isfinite(actions).all()
                or (include_region and not np.isfinite(region).all())):
            raise RuntimeError('Nonfinite accumulated sparse contour projector.')
        return region, actions, len(nodes)

    if adaptive:
        # Local Gauss refinement prevents a pole near one part of a long edge
        # from forcing tens of thousands of nodes on every other edge.
        # Only scalar panel descriptors are retained while rejected panels split.
        kind, data, radius, phase = spec
        if kind == 'disk':
            edges = [(data, radius, .5*np.pi*k, .5*np.pi*(k+1)) for k in range(4)]
            lengths = np.full(4, .5*np.pi*radius)
        else:
            if kind == 'rectangle':
                x0, x1, y0, y1 = data
                loops = [phase*np.array([x0+1j*y0, x1+1j*y0, x1+1j*y1, x0+1j*y1])]
            elif kind == 'polygon':
                loops = data
            else:
                raise ValueError('Adaptive quadrature requires a disk, rectangle or polygon contour spec.')
            edges = [(a, b) for loop in loops for a, b in zip(loop, np.roll(loop, -1))]
            lengths = np.array([abs(b-a) for a, b in edges])
        if not len(edges) or not np.isfinite(lengths).all() or np.any(lengths <= 0):
            raise ValueError('Adaptive contour has degenerate edges.')
        lengths /= lengths.sum()
        coarse_order = max(8, start_points//4)
        fine_order = 2*coarse_order
        if len(edges)*fine_order > max_points:
            raise ValueError('Contour has too many edges for contour_max_points; increase the node budget.')
        rules = {order: roots_legendre(order) for order in (coarse_order, fine_order)}

        def panel_rule(edge, lower, upper, order):
            t, w = rules[order]
            parameter = lower + (upper-lower)*(t+1)/2
            dw = w*(upper-lower)/2
            if kind == 'disk':
                center, rad, first, last = edge
                radial = rad*np.exp(1j*(first+(last-first)*parameter))
                return center+radial, dw*(last-first)*radial/(2*np.pi)
            a, b = edge
            return a+(b-a)*parameter, dw*(b-a)/(2j*np.pi)

        region = np.zeros((m, m), complex)
        actions = np.zeros_like(probes)
        stack = [(i, 0., 1., 0) for i in reversed(range(len(edges)))]
        leaf_count = len(edges)
        accepted_rules = []
        region_error = probe_error = 0.
        # This is an absolute sum-of-panel error estimate; no cancellation
        # between panels is used to declare quadrature convergence.
        local_tolerance = tolerance*.1
        while stack:
            edge_id, lower, upper, depth = stack.pop()
            edge = edges[edge_id]
            coarse_rule = panel_rule(edge, lower, upper, coarse_order)
            fine_rule = panel_rule(edge, lower, upper, fine_order)
            rc, ac, _ = integrate(0, probes, True, rule=coarse_rule, apply_complement=False)
            rf, af, _ = integrate(0, probes, True, rule=fine_rule, apply_complement=False)
            re, pe = _norm(rf-rc), _norm(af-ac)
            allowance = local_tolerance*lengths[edge_id]*(upper-lower)
            if max(re, pe) <= allowance:
                region += rf; actions += af
                region_error += re; probe_error += pe
                accepted_rules.append(fine_rule)
            else:
                if (leaf_count+1)*fine_order > max_points or depth >= 40:
                    raise RuntimeError(
                        f'Adaptive contour failed convergence within {max_points} final nodes; '
                        f'panel error {max(re,pe):.3e} exceeds {allowance:.3e}. '
                        'Increase contour_max_points or move the separator. No Chern estimate was accepted.')
                middle = (lower+upper)/2
                stack.extend(((edge_id, middle, upper, depth+1), (edge_id, lower, middle, depth+1)))
                leaf_count += 1
            del rc, ac, rf, af
        nodes = np.concatenate([rule[0] for rule in accepted_rules])
        weights = np.concatenate([rule[1] for rule in accepted_rules])
        if complement:
            region *= -1.; region[np.diag_indices(m)] += 1.
            actions = probes-actions
        # Independent full-space checks reuse the accepted quadrature. This
        # repeats factorizations instead of retaining all factors in memory.
        check_inputs = np.concatenate((actions, dprobes), axis=1)
        _, check_actions, _ = integrate(0, check_inputs, False, rule=(nodes, weights))
        ppv, pdv = np.split(check_actions, 2, axis=1)
        dpv = d @ actions
        idempotency = _norm(ppv-actions)/max(_norm(actions), _norm(probes), 1.)
        commutator = _norm(dpv-pdv)/max(_norm(dpv), _norm(pdv), 1.)
        if max(idempotency, commutator) > tolerance:
            raise RuntimeError(f'Adaptive contour probe checks failed: idempotency={idempotency:.3e}, '
                               f'commutator={commutator:.3e}; move the contour or tighten tolerance.')
        action_norm, probe_norm = _norm(actions), _norm(probes)
        if min(action_norm, _norm(actions-probes)) <= tolerance*probe_norm:
            raise RuntimeError('Full-space probes indicate a numerically empty or full selection; '
                               'choose a nontrivial spectral group. Exact rank was not computed.')
        info.update(quadrature='adaptive_gauss_panels', contour_nodes=len(nodes),
                    contour_panels=len(accepted_rules),
                    contour_refinement_change=max(region_error, probe_error),
                    region_refinement_absolute_change=region_error,
                    probe_refinement_absolute_change=probe_error,
                    idempotency=idempotency, commutator=commutator,
                    region_projector_frobenius_norm=_norm(region),
                    probe_projector_amplification=action_norm/probe_norm)
        if verbose:
            print(f'Adaptive sparse contour nodes={len(nodes)}; estimated error={max(region_error,probe_error):.3e}; '
                  f'idempotency={idempotency:.3e}; LU storage={info["measured_lu_bytes"]/1024**2:.1f} MiB', flush=True)
        return region, info

    previous_region, previous_actions = None, None
    previous_node_count = None
    count = start_points
    last_check = 'quadrature has not converged'
    while count <= max_points:
        region, actions, actual_nodes = integrate(count, probes, True)
        if previous_node_count is not None and actual_nodes <= previous_node_count:
            raise ValueError('Increasing contour resolution must increase the number of nodes.')
        if previous_region is not None:
            region_change, region_absolute = _change(region, previous_region)
            probe_change, probe_absolute = _change(actions, previous_actions)
            change = max(region_change, probe_change)
            info.update(contour_nodes=actual_nodes, contour_resolution=count,
                        contour_refinement_change=change,
                        region_refinement_change=region_change,
                        probe_refinement_change=probe_change,
                        region_refinement_absolute_change=region_absolute,
                        probe_refinement_absolute_change=probe_absolute)
            if verbose:
                print(f'Sparse contour nodes={actual_nodes}; region change={region_change:.3e}; '
                      f'probe change={probe_change:.3e}; '
                      f'LU storage={info["measured_lu_bytes"] / 1024**2:.1f} MiB', flush=True)
            if change <= tolerance:
                # Free previous refinement buffers before allocating check actions.
                previous_region, previous_actions = None, None
                check_inputs = np.concatenate((actions, dprobes), axis=1)
                _, check_actions, _ = integrate(count, check_inputs, False)
                ppv, pdv = np.split(check_actions, 2, axis=1)
                dpv = d @ actions
                idempotency = _norm(ppv - actions) / max(_norm(actions), _norm(probes), 1.)
                commutator = _norm(dpv - pdv) / max(_norm(dpv), _norm(pdv), 1.)
                info.update(idempotency=idempotency, commutator=commutator)
                del check_inputs, check_actions, ppv, pdv, dpv
                if max(idempotency, commutator) <= tolerance:
                    action_norm = _norm(actions)
                    probe_norm = _norm(probes)
                    empty_change = action_norm / probe_norm
                    full_change = _norm(actions - probes) / probe_norm
                    if min(empty_change, full_change) <= tolerance:
                        kind = 'empty' if empty_change <= full_change else 'full'
                        raise RuntimeError(
                            f'Full-space probes indicate a numerically {kind} selection; '
                            'choose a nontrivial spectral group. Exact rank was not computed.')
                    info['region_projector_frobenius_norm'] = _norm(region)
                    info['probe_projector_amplification'] = action_norm / probe_norm
                    return region, info
                last_check = (f'probe idempotency={idempotency:.3e}, '
                              f'commutator={commutator:.3e}')
                if verbose:
                    print(f'Sparse contour validation: {last_check}; refining.', flush=True)
            else:
                last_check = f'quadrature refinement change={change:.3e}'
        previous_region, previous_actions = region, actions
        previous_node_count = actual_nodes
        count *= 2
    raise RuntimeError(
        f'Sparse contour failed convergence by resolution {max_points}: {last_check}; '
        'increase contour_max_points or move the separator. No Chern estimate was accepted.')
