"""Graph-assisted contours for sampled, individually labelled complex bands.

``graph_separator(values, band, gap_floor, validation_values=None)`` returns a
JSON-compatible ``({'kind': 'polygon', 'side': 'inside', 'loops': [...]}, info)``.
Each loop contains [real, imaginary] vertices with implicit closure. Exteriors
are counterclockwise and holes clockwise. Only NumPy and SciPy are required.

The two supplied momentum meshes are combined. A bounded nearest-label Voronoi
mask is sampled on an adaptive grid; four-neighbour graph components and their
oriented boundaries define the contour. This is deliberately a fallback to
cheap line/strip selection, not a forced clustering into a prescribed number
of bands. It rejects point islands, unresolved gaps, and ambiguous boundaries.

Acceptance means correct membership and clearance for the supplied samples.
It does NOT certify a gap between momentum samples, or a gap/conditioning for a
disordered real-space matrix. Independent finer-mesh/contour-shift checks remain
necessary. Max grid size is 512 by 512; very thin or multiscale gaps may require
a manual contour. Contours have at most 256 total vertices, to bound the number
of sparse factorizations required by edge quadrature. No touching-group
invariant is inferred or calculated.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

MAX_POLYGON_VERTICES = 256


def _xy(vertices):
    points = np.asarray(vertices, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 3
            or not np.isfinite(points).all()):
        raise ValueError('Polygon loops require at least three finite [x,y] vertices.')
    if np.array_equal(points[0], points[-1]):
        points = points[:-1]
    if len(points) < 3 or np.any(np.all(points == np.roll(points, -1, axis=0), axis=1)):
        raise ValueError('Polygon loops must have at least three distinct consecutive vertices.')
    return points


def polygon_membership(values, loops):
    """Nonzero-winding membership; boundary points require a clearance check."""
    z = np.asarray(values, dtype=complex)
    if not np.isfinite(z).all() or not len(loops):
        raise ValueError('Finite eigenvalues and at least one polygon loop are required.')
    x, y = z.real.ravel(), z.imag.ravel()
    winding = np.zeros(x.shape, dtype=np.int32)
    for raw in loops:
        vertices = _xy(raw)
        for a, b in zip(vertices, np.roll(vertices, -1, axis=0)):
            cross = (b[0]-a[0])*(y-a[1]) - (b[1]-a[1])*(x-a[0])
            winding += ((a[1] <= y) & (y < b[1]) & (cross > 0))
            winding -= ((b[1] <= y) & (y < a[1]) & (cross < 0))
    return (winding != 0).reshape(z.shape)


def polygon_clearance(values, loops):
    """Minimum Euclidean distance from sampled eigenvalues to all segments."""
    z = np.asarray(values, dtype=complex).ravel()
    if not z.size or not np.isfinite(z).all() or not len(loops):
        raise ValueError('Finite, nonempty eigenvalues and polygon loops are required.')
    minimum = np.inf
    for raw in loops:
        xy = _xy(raw)
        v = xy[:, 0] + 1j*xy[:, 1]
        for a, b in zip(v, np.roll(v, -1)):
            t = np.clip(((z-a)*np.conj(b-a)).real / abs(b-a)**2, 0., 1.)
            minimum = min(minimum, float(np.min(abs(z-a-t*(b-a)))))
    return minimum


def _graph_components(mask):
    """Connected components of the four-neighbour occupied-cell graph."""
    indices = np.full(mask.shape, -1, dtype=np.int64)
    indices[mask] = np.arange(int(mask.sum()))
    sources, targets = [], []
    for left, right in ((indices[:-1, :], indices[1:, :]),
                        (indices[:, :-1], indices[:, 1:])):
        adjacent = (left >= 0) & (right >= 0)
        sources.append(left[adjacent])
        targets.append(right[adjacent])
    source, target = np.concatenate(sources), np.concatenate(targets)
    graph = coo_matrix((np.ones(len(source), dtype=np.int8), (source, target)),
                       shape=(int(mask.sum()), int(mask.sum()))).tocsr()
    return connected_components(graph, directed=False, return_labels=True)


def _boundary_loops(mask, xedges, yedges):
    """Follow cell edges with occupied cells on the left; reject corner pinches."""
    # At a checkerboard vertex, two boundaries touch. Refinement is preferable
    # to arbitrarily deciding whether a narrow channel is open or closed.
    a, b, c, d = mask[:-1, :-1], mask[:-1, 1:], mask[1:, :-1], mask[1:, 1:]
    if np.any((a & d & ~b & ~c) | (b & c & ~a & ~d)):
        raise ValueError('Grid has an unresolved diagonal boundary contact.')
    successor = {}
    ny, nx = mask.shape
    for row, col in np.argwhere(mask):
        if row == 0 or not mask[row-1, col]:
            successor[(col, row)] = (col+1, row)
        if col == nx-1 or not mask[row, col+1]:
            successor[(col+1, row)] = (col+1, row+1)
        if row == ny-1 or not mask[row+1, col]:
            successor[(col+1, row+1)] = (col, row+1)
        if col == 0 or not mask[row, col-1]:
            successor[(col, row+1)] = (col, row)
    loops = []
    while successor:
        start = next(iter(successor))
        vertex, loop = start, []
        while True:
            loop.append(vertex)
            if vertex not in successor:
                raise ValueError('Grid boundary is not a closed simple loop.')
            vertex = successor.pop(vertex)
            if vertex == start:
                break
        points = np.array([(xedges[x], yedges[y]) for x, y in loop])
        incoming = points - np.roll(points, 1, axis=0)
        outgoing = np.roll(points, -1, axis=0) - points
        turns = incoming[:, 0]*outgoing[:, 1] - incoming[:, 1]*outgoing[:, 0]
        loops.append(points[turns != 0])
    return loops


def _rdp(points, tolerance):
    """Iterative Ramer-Douglas-Peucker simplification of an open polyline."""
    keep = np.zeros(len(points), dtype=bool)
    keep[[0, -1]] = True
    todo = [(0, len(points)-1)]
    while todo:
        first, last = todo.pop()
        if last <= first+1:
            continue
        delta = points[last]-points[first]
        middle = points[first+1:last]-points[first]
        t = np.clip(middle @ delta / (delta @ delta), 0., 1.)
        distances = np.linalg.norm(middle-t[:, None]*delta, axis=1)
        index = int(np.argmax(distances))
        if distances[index] > tolerance:
            index += first+1
            keep[index] = True
            todo.extend(((first, index), (index, last)))
    return points[keep]


def _simplify_loop(points, tolerance):
    # Split a closed loop at well-separated vertices so RDP has nonzero chords.
    split = int(np.argmax(np.linalg.norm(points-points[0], axis=1)))
    first = _rdp(points[:split+1], tolerance)
    second = _rdp(np.vstack((points[split:], points[:1])), tolerance)
    return np.vstack((first[:-1], second[:-1]))


def _simple_disjoint_loops(loops):
    """Reject intersections/touches introduced by polygon simplification."""
    starts, ends, ids, local = [], [], [], []
    lengths = []
    for loop_id, loop in enumerate(loops):
        if len(loop) < 3:
            return False
        starts.extend(loop)
        ends.extend(np.roll(loop, -1, axis=0))
        ids.extend([loop_id]*len(loop))
        local.extend(range(len(loop)))
        lengths.append(len(loop))
    starts, ends = np.asarray(starts), np.asarray(ends)
    ids, local, lengths = np.asarray(ids), np.asarray(local), np.asarray(lengths)
    scale = max(float(np.ptp(starts, axis=0).max()), 1.)
    eps = np.finfo(float).eps*scale*scale*64
    def cross(a, b):
        return a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]
    for i in range(len(starts)):
        candidates = np.arange(i+1, len(starts))
        if not len(candidates):
            continue
        same_loop = ids[candidates] == ids[i]
        delta_index = np.abs(local[candidates]-local[i])
        adjacent = same_loop & ((delta_index == 1) | (delta_index == lengths[ids[i]]-1))
        candidates = candidates[~adjacent]
        c, d = starts[candidates], ends[candidates]
        a, b = starts[i], ends[i]
        overlap = np.all(np.maximum(np.minimum(a,b), np.minimum(c,d)) <=
                         np.minimum(np.maximum(a,b), np.maximum(c,d)), axis=1)
        ab_c, ab_d = cross(b-a,c-a), cross(b-a,d-a)
        cd_a, cd_b = cross(d-c,a-c), cross(d-c,b-c)
        hit = overlap & ((ab_c <= eps) & (ab_d >= -eps) | (ab_d <= eps) & (ab_c >= -eps))
        hit &= ((cd_a <= eps) & (cd_b >= -eps) | (cd_b <= eps) & (cd_a >= -eps))
        if np.any(hit):
            return False
    return True


def _signed_area(vertices):
    # Translate first to avoid cancellation for spectra far from the origin.
    v = vertices-vertices[0]
    return float(.5*np.sum(v[:,0]*np.roll(v[:,1],-1)-v[:,1]*np.roll(v[:,0],-1)))


def validate_polygon_loops(loops):
    """Validate simple disjoint boundaries with alternating exterior/hole winding.

    Return plain vertex lists suitable for JSON. Nested islands are allowed;
    overlapping, touching, self-intersecting or reversed boundaries are rejected.
    """
    if not isinstance(loops, (tuple, list)) or not loops:
        raise ValueError('Polygon requires at least one oriented loop.')
    vertices = [_xy(loop) for loop in loops]
    if not _simple_disjoint_loops(vertices):
        raise ValueError('Polygon loops must be simple and must not intersect or touch.')
    for i, loop in enumerate(vertices):
        area = _signed_area(loop)
        if area == 0:
            raise ValueError('Polygon loop has zero area.')
        point = np.array([complex(*loop[0])])
        depth = sum(bool(polygon_membership(point, [other])[0])
                    for j, other in enumerate(vertices) if j != i)
        if (area > 0) != (depth % 2 == 0):
            raise ValueError('Polygon requires CCW exterior/island loops and CW holes.')
    return [loop.tolist() for loop in vertices]


def graph_separator(values, band, gap_floor, validation_values=None):
    """Return a sampled-band polygon separator and numerical diagnostics.

    ``values`` and optional ``validation_values`` have shape (..., nbands).
    They must use the same band labels. ``gap_floor`` is the minimum allowed
    target/rest sample separation; actual contour clearance must exceed half
    this floor (and a floating-point scale floor). At most eight occupied graph
    components, 32 total boundary loops, and 256 vertices are allowed. Unresolved inputs raise
    ValueError; callers should save the reason rather than silently force a band.
    """
    arrays = [np.asarray(values, dtype=complex)]
    if validation_values is not None:
        arrays.append(np.asarray(validation_values, dtype=complex))
    if (arrays[0].ndim < 2 or arrays[0].shape[-1] < 2
            or not isinstance(band, (int, np.integer))
            or not 0 <= band < arrays[0].shape[-1]):
        raise ValueError('Band must index values shaped (..., at least two bands).')
    if any(v.ndim < 2 or v.shape[-1] != arrays[0].shape[-1]
           or not v.size or not np.isfinite(v).all() for v in arrays):
        raise ValueError('Both spectral grids must be finite with matching band counts.')
    gap_floor = float(gap_floor)
    if not np.isfinite(gap_floor) or gap_floor < 0:
        raise ValueError('gap_floor must be finite and nonnegative.')
    target = np.unique(np.concatenate([v[..., band].ravel() for v in arrays]))
    rest = np.unique(np.concatenate([np.delete(v, band, axis=-1).ravel() for v in arrays]))
    target_xy = np.column_stack((target.real, target.imag))
    rest_xy = np.column_stack((rest.real, rest.imag))
    target_tree, rest_tree = cKDTree(target_xy), cKDTree(rest_xy)
    opposite_distances = rest_tree.query(target_xy)[0]
    sample_gap = float(opposite_distances.min())
    scale = max(float(np.max(abs(np.concatenate((target, rest))))), 1.)
    clearance_floor = max(gap_floor/2., scale*1e-10)
    if sample_gap <= max(gap_floor, 2*clearance_floor):
        raise ValueError('Target and other sampled bands touch or have insufficient polygon clearance: '
                         f'sample gap {sample_gap:.6g}, required > {max(gap_floor, 2*clearance_floor):.6g}.')
    spacing = target_tree.query(target_xy, k=2)[0][:, 1] if len(target) > 1 else np.zeros(1)
    if np.any(spacing > 2*opposite_distances):
        raise ValueError('Target sampling is too sparse relative to the inter-band gap; '
                         'refine the momentum mesh before constructing a polygon.')
    support_radius = max(sample_gap, float(np.quantile(spacing, .95))*2.,
                         float(np.median(opposite_distances))*.75)
    padding = support_radius*1.25 + sample_gap*.25
    lower, upper = target_xy.min(axis=0)-padding, target_xy.max(axis=0)+padding
    extent = upper-lower
    last_reason = 'No resolvable contour.'
    for resolution in (128, 256, 512):
        shape = np.maximum(16, np.ceil(resolution*extent/extent.max()).astype(int))
        xedges = np.linspace(lower[0], upper[0], shape[0]+1)
        yedges = np.linspace(lower[1], upper[1], shape[1]+1)
        x, y = np.meshgrid((xedges[:-1]+xedges[1:])/2,
                           (yedges[:-1]+yedges[1:])/2)
        cells = np.column_stack((x.ravel(), y.ravel()))
        dt, dr = target_tree.query(cells)[0], rest_tree.query(cells)[0]
        mask = ((dt < dr) & (dt < support_radius)).reshape(x.shape)
        if not np.any(mask):
            last_reason = 'No target cells are resolved on the contour grid.'
            continue
        count, labels = _graph_components(mask)
        if count > 8:
            last_reason = f'Target forms {count} graph components; refine momentum sampling instead of enclosing point islands.'
            continue
        if np.any(mask[[0,-1], :]) or np.any(mask[:, [0,-1]]):
            last_reason = 'Target support reaches the bounded contour domain.'
            continue
        try:
            loops = _boundary_loops(mask, xedges, yedges)
        except ValueError as exc:
            last_reason = str(exc)
            continue
        if len(loops) > 32:
            last_reason = 'Too many polygon loops; spectrum is unresolved by the bounded contour grid.'
            continue
        step = float(np.max(extent/shape))
        all_values = np.concatenate((target, rest))
        expected = np.arange(len(all_values)) < len(target)
        for tolerance in (sample_gap*.08, sample_gap*.04, sample_gap*.02, 0.):
            simplify = tolerance > 0
            candidate = [_simplify_loop(loop, tolerance) for loop in loops] if simplify else loops
            if sum(len(v) for v in candidate) > MAX_POLYGON_VERTICES:
                last_reason = ('Contour exceeds the 256-vertex quadrature budget; '
                               'use a simpler manual contour or refine spectral sampling.')
                continue
            if any(_signed_area(old)*_signed_area(new) <= 0
                   for old, new in zip(loops, candidate)):
                last_reason = 'Polygon simplification collapsed a loop or reversed its orientation.'
                continue
            if not _simple_disjoint_loops(candidate):
                last_reason = 'Polygon boundary self-intersects or touches another loop.'
                continue
            if not np.array_equal(polygon_membership(all_values, candidate), expected):
                last_reason = 'Contour grid does not preserve the supplied band memberships.'
                continue
            clearance = polygon_clearance(all_values, candidate)
            if clearance <= clearance_floor:
                last_reason = f'Polygon clearance {clearance:.6g} does not exceed {clearance_floor:.6g}.'
                continue
            component_sizes = np.bincount(labels).tolist()
            areas = [_signed_area(v) for v in candidate]
            separator = dict(kind='polygon', side='inside', loops=[v.tolist() for v in candidate])
            diagnostics = dict(algorithm='nearest_label_grid_graph', sample_gap=sample_gap,
                               sampled_clearance=float(clearance), gap_certified=False,
                               graph_components=int(count), component_cells=component_sizes,
                               grid_shape=[int(shape[1]), int(shape[0])], grid_step=step,
                               loop_count=len(candidate), hole_count=sum(a < 0 for a in areas),
                               vertex_count=sum(len(v) for v in candidate), simplified=simplify,
                               target_samples=len(target), other_samples=len(rest),
                               input_meshes=len(arrays), max_target_sample_spacing=float(spacing.max()),
                               support_radius=float(support_radius))
            return separator, diagnostics
    raise ValueError('No resolved graph separator: '+last_reason)
