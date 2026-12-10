"""Kitaev three-sector estimate for a non-Hermitian spectral projector.
Read CHERN_README.md before interpreting a finite sample as a bulk invariant.
Dependencies: numpy, scipy, matplotlib. Input: the previous program's outputs.
"""
from pathlib import Path
import argparse
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import schur, solve_sylvester, solve_triangular
# CODEX EDIT: reuse one Schur factorization for several spectral groups.
from scipy.linalg.lapack import get_lapack_funcs
import hashlib
from functools import lru_cache
from scipy.special import roots_legendre
from scipy.sparse import load_npz
from scipy.sparse import csc_matrix
from scipy.spatial import ConvexHull
from SpectralSeparators import validate_polygon_loops, polygon_membership

# ======================= USER SETTINGS =======================
INPUT_DIR = Path(__file__).resolve().parent / 'disordered_results'
OUTPUT_DIR = Path(__file__).resolve().parent / 'chern_results'
PROJECTOR_METHOD = 'sparse_contour'  # dense 'schur'/'contour' retained for reference
SEPARATOR = 'imag'             # 'real', 'imag', 'line', 'disk', 'rectangle'
SIDE = 'above'                 # line: 'above' or 'below'; closed: 'inside' or 'outside'
CUTOFF = -250.0                  # DEMONSTRATION ONLY: not a verified bulk gap!
ANGLE_DEG = 30.0               # line coordinate: Re(exp(-i*angle)*lambda)
DISK_CENTER = -200.0 + 180.0j
DISK_RADIUS = 120.0
RECTANGLE = (-330.0, -80.0, 50.0, 330.0)  # xmin,xmax,ymin,ymax
CENTER = None                 # None: mean site position; or (x,y)
RADIUS_FRACTIONS = (0.35, 0.50, 0.65, 0.80)
SECTOR_ROTATIONS_DEG = (0.0, 20.0, 40.0)
PROJECTOR_TOL = 1e-7
CONTOUR_START_POINTS = 32
CONTOUR_MAX_POINTS = 4096  # sparse: accepted adaptive nodes; dense: uniform resolution
SAVE_PROJECTOR = False         # complex dense array can be large
SPARSE_BATCH_SIZE = 16
SPARSE_PROBE_COUNT = 2
SPARSE_MAX_WORKSPACE_MB = 1024  # estimated working arrays and LU storage; native scratch can exceed it
DENSE_MAX_DIMENSION = 10000    # fail before accidentally densifying a large sample
# =============================================================


# CODEX EDIT BEGIN: explicit separator dictionaries for independent batch calls.
# Existing standalone settings remain available through the compatibility wrappers.
def normalize_separator(separator):
    """Validate and copy a separator; return a JSON-serializable configuration.

    Examples:
      {"kind": "imag", "cutoff": 50., "side": "above"}
      {"kind": "line", "angle_deg": 90., "cutoff": -50., "side": "below"}
      {"kind": "strip", "angle_deg": 90., "lower": -50., "upper": 50.}
      {"kind": "disk", "center": [-200., 180.], "radius": 120.}
      {"kind": "rectangle", "bounds": [-330., -80., 50., 330.]}

    A line uses Re(exp(-i*angle)*lambda). A strip bounds the same coordinate.
    Closed shapes and strips default to side='inside'; lines default to 'above'.
    """
    if not isinstance(separator, dict):
        raise ValueError('separator must be a dictionary.')
    kind = separator.get('kind')
    if kind not in ('real', 'imag', 'line', 'disk', 'rectangle', 'strip', 'polygon'):
        raise ValueError(f'Unknown separator kind: {kind!r}.')
    closed = kind in ('disk', 'rectangle', 'strip', 'polygon')
    side = separator.get('side', 'inside' if closed else 'above')
    if side not in (('inside', 'outside') if closed else ('above', 'below')):
        raise ValueError(f'Invalid side {side!r} for {kind!r}.')
    result = dict(kind=kind, side=side)

    def number(key):
        if key not in separator:
            raise ValueError(f'Separator {kind!r} requires {key!r}.')
        value = float(separator[key])
        if not np.isfinite(value):
            raise ValueError(f'Separator {key!r} must be finite.')
        return value

    if kind in ('real', 'imag', 'line', 'strip'):
        angle = 0. if kind == 'real' else 90. if kind == 'imag' else float(separator.get('angle_deg', 0.))
        if not np.isfinite(angle):
            raise ValueError('Separator angle_deg must be finite.')
        result['angle_deg'] = angle
        if kind == 'strip':
            result.update(lower=number('lower'), upper=number('upper'))
            if result['lower'] >= result['upper']:
                raise ValueError('Strip lower must be less than upper.')
        else:
            result['cutoff'] = number('cutoff')
    elif kind == 'disk':
        if 'center' not in separator:
            raise ValueError('Disk separator requires center.')
        raw_center = separator['center']
        if isinstance(raw_center, (list, tuple, np.ndarray)):
            if np.asarray(raw_center).shape != (2,):
                raise ValueError('Disk center must be complex or [real, imaginary].')
            center = complex(*raw_center)
        else:
            center = complex(raw_center)
        radius = number('radius')
        if not np.isfinite(center) or radius <= 0:
            raise ValueError('Disk center must be finite and radius positive.')
        result.update(center=[center.real, center.imag], radius=radius)
    elif kind == 'polygon':
        result['loops'] = validate_polygon_loops(separator.get('loops'))
    else:
        bounds = np.asarray(separator.get('bounds'), dtype=float)
        if (bounds.shape != (4,) or not np.isfinite(bounds).all()
                or bounds[0] >= bounds[1] or bounds[2] >= bounds[3]):
            raise ValueError('Rectangle bounds must be finite [xmin,xmax,ymin,ymax] with increasing pairs.')
        result['bounds'] = bounds.tolist()
    return result


def _legacy_separator(kind, side, cutoff):
    """Read standalone settings only for the original positional API."""
    config = dict(kind=kind, side=side)
    if kind in ('real', 'imag', 'line'):
        config.update(cutoff=cutoff, angle_deg=ANGLE_DEG)
    elif kind == 'disk':
        config.update(center=DISK_CENTER, radius=DISK_RADIUS)
    elif kind == 'rectangle':
        config['bounds'] = RECTANGLE
    else:
        raise ValueError('Use an explicit separator dictionary for strip selection.')
    return normalize_separator(config)


def select_eigenvalues(values, separator):
    """Select eigenvalues using only the supplied configuration (no globals)."""
    config = normalize_separator(separator)
    z = np.asarray(values, dtype=complex)
    if not np.isfinite(z).all():
        raise ValueError('Eigenvalues must all be finite.')
    kind, side = config['kind'], config['side']
    if kind in ('real', 'imag', 'line', 'strip'):
        coordinate = (z*np.exp(-1j*np.deg2rad(config['angle_deg']))).real
        if kind != 'strip':
            return coordinate > config['cutoff'] if side == 'above' else coordinate < config['cutoff']
        inside = (coordinate > config['lower']) & (coordinate < config['upper'])
    elif kind == 'disk':
        inside = abs(z-complex(*config['center'])) < config['radius']
    elif kind == 'polygon':
        inside = polygon_membership(z, config['loops'])
    else:
        x0, x1, y0, y1 = config['bounds']
        inside = (z.real > x0) & (z.real < x1) & (z.imag > y0) & (z.imag < y1)
    return inside if side == 'inside' else ~inside


def selection(z, kind, side, cutoff):
    """Compatibility wrapper for the existing standalone program."""
    return select_eigenvalues(z, _legacy_separator(kind, side, cutoff))


def contour_for_separator(values, separator):
    """CCW contour enclosing the above/inside set; callers take complements."""
    config = normalize_separator(separator)
    kind = config['kind']
    if kind == 'disk':
        return ('disk', complex(*config['center']), config['radius'], 1.+0j)
    if kind == 'rectangle':
        return ('rectangle', tuple(config['bounds']), None, 1.+0j)
    if kind == 'polygon':
        return ('polygon', [np.asarray(loop)[:, 0]+1j*np.asarray(loop)[:, 1]
                            for loop in config['loops']], None, 1.+0j)
    phase = np.exp(1j*np.deg2rad(config['angle_deg']))
    w = np.asarray(values)/phase
    margin = max(np.ptp(w.real), np.ptp(w.imag), 1.)*.15
    lower = config['lower'] if kind == 'strip' else config['cutoff']
    upper = config['upper'] if kind == 'strip' else float(w.real.max()+margin)
    bounds = (lower, upper, float(w.imag.min()-margin), float(w.imag.max()+margin))
    return ('rectangle', bounds, None, phase)


def contour_spec(values, kind, cutoff):
    """Compatibility wrapper for the previous positional contour API."""
    side = 'inside' if kind in ('disk', 'rectangle') else 'above'
    return contour_for_separator(values, _legacy_separator(kind, side, cutoff))
# CODEX EDIT END.


@lru_cache(maxsize=32)
def _gauss_rule(n):
    # Avoid NumPy's dense companion-matrix construction at large refinements.
    return roots_legendre(n)


def contour_nodes(spec, n):
    kind, data, radius, phase = spec
    if kind == 'disk':
        theta = 2*np.pi*(np.arange(n)+.5)/n
        radial = radius*np.exp(1j*theta)
        return data+radial, radial/n  # dz/(2*pi*i)
    if kind == 'polygon':
        # Allocate Gauss nodes by arclength. A floor per edge preserves corners;
        # the actual count can exceed n for geometrically complicated contours.
        perimeter = sum(np.sum(abs(np.roll(loop, -1)-loop)) for loop in data)
        nodes, weights = [], []
        for loop in data:
            for a, b in zip(loop, np.roll(loop, -1)):
                count = max(2, int(np.ceil(n/16)))*max(1, int(np.ceil(16*abs(b-a)/perimeter)))
                t, w = _gauss_rule(count)
                nodes.extend(a+(b-a)*(t+1)/2)
                weights.extend((b-a)*w/(4j*np.pi))
        return np.asarray(nodes), np.asarray(weights)
    x0,x1,y0,y1 = data
    corners = np.array([x0+1j*y0,x1+1j*y0,x1+1j*y1,x0+1j*y1])
    # Gauss-Legendre integration on each straight edge, CCW.
    t,w = _gauss_rule(max(2,n//4))
    nodes, weights = [], []
    for a,b in zip(corners,np.roll(corners,-1)):
        nodes.extend(phase*(a+(b-a)*(t+1)/2))
        weights.extend(phase*(b-a)*w/(4j*np.pi))
    return np.array(nodes), np.array(weights)


def contour_clearance(values, spec):
    kind,data,radius,phase = spec
    if kind == 'disk':
        return float(np.min(abs(abs(values-data)-radius)))
    if kind == 'polygon':
        minimum = np.inf
        for loop in data:
            for a, b in zip(loop, np.roll(loop, -1)):
                t = np.clip(((values-a)*np.conj(b-a)).real/abs(b-a)**2, 0, 1)
                minimum = min(minimum, float(np.min(abs(values-a-t*(b-a)))))
        return minimum
    x0,x1,y0,y1 = data
    corners = np.array([x0+1j*y0,x1+1j*y0,x1+1j*y1,x0+1j*y1])
    z = values/phase
    distances = []
    for a,b in zip(corners,np.roll(corners,-1)):
        t = np.clip(((z-a)*np.conj(b-a)).real/abs(b-a)**2,0,1)
        distances.append(abs(z-a-t*(b-a)))
    return float(np.min(distances))


def sparse_contour_spec(matrix, separator):
    """Close half-plane/strip selections using Gershgorin bounds, without eigenvalues.

    The disks enclose every eigenvalue of this actual realization, including
    complex/nonnormal matrices. This bounds the outer contour edges only; it
    does not certify a gap at the selected separator.
    """
    config = normalize_separator(separator)
    if config['kind'] in ('disk', 'rectangle', 'polygon'):
        return contour_for_separator(np.array([0j]), config)
    matrix = csc_matrix(matrix, dtype=complex)
    diagonal = matrix.diagonal()
    radius = np.asarray(abs(matrix).sum(axis=1)).ravel()-abs(diagonal)
    phase = np.exp(1j*np.deg2rad(config['angle_deg']))
    centers = diagonal/phase
    x0, x1 = float(np.min(centers.real-radius)), float(np.max(centers.real+radius))
    y0, y1 = float(np.min(centers.imag-radius)), float(np.max(centers.imag+radius))
    margin = .05*max(x1-x0, y1-y0, 1.)
    lower = config['lower'] if config['kind'] == 'strip' else config['cutoff']
    upper = config['upper'] if config['kind'] == 'strip' else x1+margin
    if lower >= x1 or upper <= x0 or (lower < x0 and upper > x1):
        raise ValueError('Separator is empty or full according to the realization spectral bounds.')
    return ('rectangle', (lower, upper, y0-margin, y1+margin), None, phase)


def diagnostics(t, p, rank):
    normp = max(np.linalg.norm(p),1.)
    return dict(idempotency=float(np.linalg.norm(p@p-p)/normp),
                commutator=float(np.linalg.norm(t@p-p@t)/
                                 max(np.linalg.norm(t)*normp,1.)),
                trace_error=float(abs(np.trace(p)-rank)/max(rank,1)))


# CODEX EDIT BEGIN: cached Schur API and explicit numerical controls.
def _dense_matrix(matrix):
    shape = np.shape(matrix)
    if len(shape) == 2 and shape[0] > DENSE_MAX_DIMENSION:
        raise MemoryError('Dense reference backend is limited to '
                          f'{DENSE_MAX_DIMENSION} modes; use sparse_contour.')
    dense = np.asarray(matrix.toarray() if hasattr(matrix, 'toarray') else matrix,
                       dtype=complex)
    if dense.ndim != 2 or dense.shape[0] != dense.shape[1] or len(dense) < 2:
        raise ValueError('Matrix must be square with dimension at least two.')
    if not np.isfinite(dense).all():
        raise ValueError('Matrix entries must all be finite.')
    return dense


def _matrix_digest(matrix):
    # O(n^2) validation prevents accidentally reusing a previous realization's cache.
    return hashlib.sha256(np.ascontiguousarray(matrix).view(np.uint8)).hexdigest()


def prepare_schur(matrix):
    """Factor a realization once and reuse this cache for all its band projectors.

    Do not edit the returned arrays. Cache matching is checked against the matrix.
    Reordering copies the factors, so one band's selection cannot affect another.
    """
    dense = _dense_matrix(matrix)
    t, z = schur(dense, output='complex', check_finite=False)
    return dict(t=t, z=z, values=np.diag(t).copy(), shape=dense.shape,
                matrix_digest=_matrix_digest(dense))


def _checked_cache(matrix, schur_cache):
    dense = _dense_matrix(matrix)
    if schur_cache is None:
        return prepare_schur(dense)
    if (schur_cache.get('shape') != dense.shape
            or schur_cache.get('matrix_digest') != _matrix_digest(dense)):
        raise ValueError('Schur cache belongs to a different matrix/realization.')
    if (np.shape(schur_cache.get('t')) != dense.shape
            or np.shape(schur_cache.get('z')) != dense.shape):
        raise ValueError('Invalid Schur cache dimensions.')
    return schur_cache


def spectral_projector(matrix, kind=None, side=None, cutoff=None, method='schur', *,
                       separator=None, schur_cache=None, tolerance=1e-7,
                       contour_start_points=32, contour_max_points=512,
                       verbose=False):
    """Return (oblique_projector, eigenvalues, diagnostics, contour_spec).

    The original five-positional-argument call remains supported. Batch callers
    should pass separator={...}, schur_cache=prepare_schur(matrix), and explicit
    numerical controls. No mutable standalone settings affect that interface.
    """
    if separator is None:
        config = _legacy_separator(kind, side, cutoff)
    else:
        if any(value is not None for value in (kind, side, cutoff)):
            raise ValueError('Use either separator or kind/side/cutoff, not both.')
        config = normalize_separator(separator)
    if method not in ('schur', 'contour'):
        raise ValueError('Projector method must be schur or contour.')
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('Projector tolerance must be finite and positive.')
    cache = _checked_cache(matrix, schur_cache)
    values = np.asarray(cache['values'])
    mask = select_eigenvalues(values, config)
    rank, n = int(np.count_nonzero(mask)), len(values)
    if rank == 0 or rank == n:
        raise ValueError(f'Separator selects {rank}/{n} modes; choose a nontrivial group.')
    spec = contour_for_separator(values, config)
    clearance = contour_clearance(values, spec)
    if clearance <= 1e-10*max(np.max(abs(values)), 1.):
        raise ValueError('Separator touches the spectrum at numerical precision.')
    info = dict(rank=rank, dimension=n, boundary_clearance=clearance,
                method=method, separator=config)
    if method == 'schur':
        # Reorder a saved complex Schur form rather than diagonalizing again.
        # JOB=N avoids expensive condition estimation; diagnostics are below.
        reorder = get_lapack_funcs('trsen', (cache['t'],))
        t, z, values, reordered_rank, _, _, lapack_info = reorder(
            mask.astype(np.int32), cache['t'], cache['z'], job='N', wantq=1,
            lwork=max(1, n), overwrite_t=0, overwrite_q=0)
        if lapack_info != 0 or reordered_rank != rank:
            raise RuntimeError(f'Schur reordering failed (LAPACK info={lapack_info}).')
        # T=[[A,B],[0,C]]; P=[[I,X],[0,0]], where A X-X C=B.
        # Selected Schur columns alone give an orthogonal, generally wrong projector.
        x = solve_sylvester(t[:rank,:rank], -t[rank:,rank:], t[:rank,rank:])
        p = np.zeros_like(t)
        p[:rank,:rank] = np.eye(rank)
        p[:rank,rank:] = x
    else:
        t, z = cache['t'], cache['z']
        eye = np.eye(n, dtype=complex)
        previous = None
        if (int(contour_start_points) != contour_start_points or contour_start_points < 8
                or int(contour_max_points) != contour_max_points
                or contour_max_points < 2*contour_start_points):
            raise ValueError('Contour limits must be integers with start>=8 and max>=2*start.')
        count = int(contour_start_points)
        while count <= contour_max_points:
            p = np.zeros_like(t)
            nodes, weights = contour_nodes(spec, count)
            for point, weight in zip(nodes, weights):
                p += weight*solve_triangular(point*eye-t, eye, lower=False,
                                           check_finite=False)
            if config['side'] in ('below', 'outside'):
                p = eye-p
            d = diagnostics(t, p, rank)
            change = (np.inf if previous is None else
                      np.linalg.norm(p-previous)/max(np.linalg.norm(p), 1.))
            if verbose:
                print(f'Contour nodes={len(nodes)}; change={change:.3e}; '
                      f'idempotency={d["idempotency"]:.3e}', flush=True)
            if change < tolerance and max(d.values()) < tolerance:
                info['contour_nodes'] = len(nodes)
                info['contour_refinement_change'] = float(change)
                break
            previous = p
            count *= 2
        else:
            raise RuntimeError('Contour failed convergence; refine quadrature or move separator.')
    info.update(diagnostics(t, p, rank))
    if (not np.isfinite(p).all()
            or not all(np.isfinite(info[k]) and info[k] <= tolerance
                       for k in ('idempotency', 'commutator', 'trace_error'))):
        raise RuntimeError(f'Projector checks failed: {info}')
    info['projector_frobenius_norm'] = float(np.linalg.norm(p))
    return z@p@z.conj().T, np.asarray(values), info, spec


def region_geometry(positions, center=None):
    """Return an explicit center and its maximum inscribed circular radius."""
    positions = np.asarray(positions, dtype=float)
    if positions.ndim != 2 or positions.shape[1] != 2 or len(positions) < 3:
        raise ValueError('positions must have shape (number_of_sites, 2), with at least three sites.')
    if not np.isfinite(positions).all():
        raise ValueError('Site positions must be finite.')
    center = positions.mean(axis=0) if center is None else np.asarray(center, float)
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError('Region center must be a finite (x,y) pair.')
    if np.linalg.matrix_rank(positions-positions.mean(axis=0)) != 2:
        raise ValueError('Site positions must span a two-dimensional region.')
    hull = ConvexHull(positions)
    distance = -(hull.equations[:,:2]@center+hull.equations[:,2])
    distance /= np.linalg.norm(hull.equations[:,:2], axis=1)
    safe_radius = float(distance.min())
    if safe_radius <= 0:
        raise ValueError('Region center must lie strictly inside the sample hull.')
    return center, safe_radius
# CODEX EDIT END.


def sector_ids(positions,center,radius,rotation):
    r = positions-center
    inside = np.linalg.norm(r,axis=1) < radius
    angle = (np.arctan2(r[:,1],r[:,0])-np.deg2rad(rotation))%(2*np.pi)
    labels = np.floor(angle/(2*np.pi/3)).astype(int)
    groups = []
    for label in range(3):
        sites = np.flatnonzero(inside & (labels == label))
        groups.append(np.column_stack([2*sites,2*sites+1]).ravel())
    if any(len(g)==0 for g in groups):
        raise ValueError('Empty sector; enlarge region or sample.')
    return groups


def kitaev_sum(p, groups):
    a,b,c = groups
    pab,pbc,pca = p[np.ix_(a,b)],p[np.ix_(b,c)],p[np.ix_(c,a)]
    pac,pcb,pba = p[np.ix_(a,c)],p[np.ix_(c,b)],p[np.ix_(b,a)]
    forward = np.einsum('ij,ji->',pab@pbc,pca)
    reverse = np.einsum('ij,ji->',pac@pcb,pba)
    return 12j*np.pi*(forward-reverse)


# CODEX EDIT BEGIN: callable real-space estimate for realization loops.
def compute_real_space_chern(matrix, positions, separator, method='sparse_contour',
                             radius_fractions=(0.5, 0.65, 0.8),
                             rotations=(0., 20., 40.), *, schur_cache=None,
                             center=None, tolerance=1e-7,
                             contour_start_points=32, contour_max_points=4096,
                             return_projector=False, verbose=False,
                             sparse_batch_size=SPARSE_BATCH_SIZE,
                             sparse_probe_count=SPARSE_PROBE_COUNT,
                             sparse_max_workspace_mb=SPARSE_MAX_WORKSPACE_MB,
                             return_region_projector=False):
    """Compute unrounded complex interior estimates for one spectral group.

    Each row is a radius/orientation diagnostic, not an independent realization.
    A narrow spread is useful evidence, but does not certify a thermodynamic
    Chern invariant. Reuse prepare_schur(matrix) across bands of the same sample.
    Positions must use site order; matrix DOFs must be x0,y0,x1,y1,... .
    """
    positions = np.asarray(positions, dtype=float)
    center, safe = region_geometry(positions, center=center)
    if np.shape(matrix) != (2*len(positions), 2*len(positions)):
        raise ValueError('Expected exactly two x,y degrees of freedom per site.')
    fractions = np.asarray(tuple(radius_fractions), dtype=float)
    rotation_values = np.asarray(tuple(rotations), dtype=float)
    if (fractions.ndim != 1 or fractions.size == 0 or not np.isfinite(fractions).all()
            or np.any(fractions <= 0) or np.any(fractions >= 1)):
        raise ValueError('Radius fractions must be nonempty, finite and strictly between 0 and 1.')
    if (rotation_values.ndim != 1 or rotation_values.size == 0
            or not np.isfinite(rotation_values).all()):
        raise ValueError('Rotations must be a nonempty sequence of finite degree angles.')
    # Validate all geometric regions before the expensive projector calculation.
    regions = [(float(fraction), float(rotation),
                sector_ids(positions, center, fraction*safe, rotation))
               for rotation in rotation_values for fraction in fractions]
    if method == 'sparse_contour':
        if return_projector:
            raise ValueError('sparse_contour does not form a full projector; use return_region_projector=True.')
        from SparseContour import sparse_region_projector
        config = normalize_separator(separator)
        spec = sparse_contour_spec(matrix, config)
        region_dofs = np.unique(np.concatenate([group for _, _, groups in regions for group in groups]))
        p, info = sparse_region_projector(
            matrix, region_dofs, spec, contour_nodes,
            complement=config['side'] in ('below', 'outside'), tolerance=tolerance,
            start_points=contour_start_points, max_points=contour_max_points,
            batch_size=sparse_batch_size, probe_count=sparse_probe_count,
            max_workspace_mb=sparse_max_workspace_mb, verbose=verbose, adaptive=True)
        info.update(separator=config, method=method)
        values = None
        regions = [(f, r, [np.searchsorted(region_dofs, group) for group in groups])
                   for f, r, groups in regions]
    else:
        p, values, info, spec = spectral_projector(
            matrix, method=method, separator=separator, schur_cache=schur_cache,
            tolerance=tolerance, contour_start_points=contour_start_points,
            contour_max_points=contour_max_points, verbose=verbose)
    estimates = []
    for fraction, rotation, groups in regions:
        estimate = kitaev_sum(p, groups)
        if not np.isfinite(estimate):
            raise RuntimeError('Real-space Chern estimate is nonfinite.')
        estimates.append(dict(radius_fraction=fraction, radius=fraction*safe,
                              rotation_deg=rotation, sites_A=len(groups[0])//2,
                              sites_B=len(groups[1])//2, sites_C=len(groups[2])//2,
                              chern_real=float(estimate.real), chern_imag=float(estimate.imag)))
    info.update(center=center.tolist(), inscribed_radius=safe,
                radius_fractions=fractions.tolist(), sector_rotations_deg=rotation_values.tolist(),
                convention='12*pi*i*(Tr(P_AB P_BC P_CA)-Tr(P_AC P_CB P_BA)); A,B,C counterclockwise',
                interpretation='Finite-region complex estimates; no integer rounding or automatic topological certification.')
    result = dict(estimates=estimates, diagnostics=info, eigenvalues=values,
                  selected=None if values is None else select_eigenvalues(values, separator), center=center,
                  inscribed_radius=safe, contour=spec)
    if method == 'sparse_contour':
        result['region_dofs'] = region_dofs
        if return_region_projector:
            result['region_projector'] = p
    if return_projector:
        result['projector'] = p
    return result
# CODEX EDIT END.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=INPUT_DIR)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    parser.add_argument('--method', choices=['schur', 'contour', 'sparse_contour'], default=PROJECTOR_METHOD)
    parser.add_argument('--separator', choices=['real', 'imag', 'line', 'disk', 'rectangle'], default=SEPARATOR)
    parser.add_argument('--side', default=SIDE)
    parser.add_argument('--cutoff', type=float, default=CUTOFF)
    parser.add_argument('--separator-json', type=Path, help='Explicit separator dictionary, including graph polygon loops')
    parser.add_argument('--batch-size', type=int, default=SPARSE_BATCH_SIZE)
    parser.add_argument('--workspace-mb', type=float, default=SPARSE_MAX_WORKSPACE_MB)
    parser.add_argument('--contour-max-points', type=int, default=CONTOUR_MAX_POINTS)
    parser.add_argument('--no-show', action='store_true')
    args = parser.parse_args()
    if args.no_show:
        plt.switch_backend('Agg')
    matrix = load_npz(args.input_dir/'dynamical_matrix.npz')
    sites = np.atleast_1d(np.genfromtxt(args.input_dir/'sites.csv', delimiter=',', names=True,
                                      dtype=None, encoding='utf-8'))
    positions = np.column_stack([sites['x'], sites['y']])
    if not (np.array_equal(sites['site_id'], np.arange(len(sites))) and
            np.array_equal(sites['dof_x'], 2*np.arange(len(sites))) and
            np.array_equal(sites['dof_y'], 2*np.arange(len(sites))+1)):
        raise ValueError('sites.csv must use the original site and x,y ordering.')
    separator = (normalize_separator(json.loads(args.separator_json.read_text()))
                 if args.separator_json else _legacy_separator(args.separator, args.side, args.cutoff))
    print('Constructing projector. Validate the separator before interpreting the estimate.', flush=True)
    sparse = args.method == 'sparse_contour'
    result = compute_real_space_chern(
        matrix, positions, separator, method=args.method, radius_fractions=RADIUS_FRACTIONS,
        rotations=SECTOR_ROTATIONS_DEG, center=CENTER, tolerance=PROJECTOR_TOL,
        contour_start_points=CONTOUR_START_POINTS, contour_max_points=args.contour_max_points,
        sparse_batch_size=args.batch_size, sparse_max_workspace_mb=args.workspace_mb,
        return_projector=SAVE_PROJECTOR and not sparse,
        return_region_projector=SAVE_PROJECTOR and sparse, verbose=True)
    rows, info = result['estimates'], result['diagnostics']
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    with (out/'chern_estimates.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    info['input_directory'] = str(args.input_dir.resolve())
    (out/'diagnostics.json').write_text(json.dumps(info, indent=2, allow_nan=False))
    if result['eigenvalues'] is not None:
        np.savez_compressed(out/'spectral_selection.npz', eigenvalues=result['eigenvalues'], selected=result['selected'])
    if SAVE_PROJECTOR:
        if sparse:
            np.savez_compressed(out/'region_projector.npz', projector=result['region_projector'],
                                dofs=result['region_dofs'])
        else:
            np.save(out/'projector.npy', result['projector'])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    values, spec = result['eigenvalues'], result['contour']
    if values is not None:
        selected = result['selected']
        for mask, label, color in [(~selected, 'Excluded', '0.7'), (selected, 'Selected', 'tab:blue')]:
            axes[0].scatter(values[mask].real, values[mask].imag, s=5, label=label, color=color)
        axes[0].legend(fontsize=8)
    else:
        axes[0].text(.02, .98, 'Sparse contour: full spectrum not computed', transform=axes[0].transAxes, va='top')
    if spec[0] == 'polygon':
        for loop in spec[1]:
            curve = np.r_[loop, loop[0]]
            axes[0].plot(curve.real, curve.imag, 'k-', lw=.8)
    else:
        nodes, _ = contour_nodes(spec, 128)
        curve = np.r_[nodes, nodes[0]]
        axes[0].plot(curve.real, curve.imag, 'k-', lw=.8)
    axes[0].set(xlabel='Re lambda', ylabel='Im lambda', title='Integration contour')
    groups = sector_ids(positions, result['center'], max(RADIUS_FRACTIONS)*result['inscribed_radius'],
                        SECTOR_ROTATIONS_DEG[0])
    axes[1].scatter(*positions.T, s=4, color='0.85')
    for ids, label in zip(groups, ['A', 'B', 'C']):
        axes[1].scatter(*positions[ids[::2]//2].T, s=7, label=label)
    axes[1].set_aspect('equal'); axes[1].legend(fontsize=8)
    axes[1].set(title='Largest interior region', xlabel='x', ylabel='y')
    for rotation in SECTOR_ROTATIONS_DEG:
        group = [r for r in rows if r['rotation_deg'] == rotation]
        line, = axes[2].plot([r['radius'] for r in group], [r['chern_real'] for r in group], 'o-', label=f'Re C, {rotation:g} deg')
        axes[2].plot([r['radius'] for r in group], [r['chern_imag'] for r in group], 'x--', color=line.get_color())
    axes[2].set(xlabel='Interior radius', ylabel='Chern estimate', title='Region / rotation sensitivity')
    axes[2].legend(fontsize=7)
    fig.savefig(out/'chern_summary.png', dpi=180)
    print(f'Saved results to {out.resolve()}. Inspect convergence before assigning an integer.')
    if not args.no_show:
        plt.show()
    plt.close('all')


if __name__ == '__main__':
    main()
