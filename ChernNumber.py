"""Chern numbers of isolated CPA Bloch bands; imports are safe for batch runs.

Right-eigenspace determinant links compute its Chern class, not the oblique
spectral projector used by RealSpaceChern.py. References:
https://arxiv.org/abs/cond-mat/0503172 (Fukui-Hatsugai-Suzuki links)
https://arxiv.org/abs/1706.07435 (non-Hermitian band topology)
"""
# CODEX EDIT START: editable numerical controls; effective constants come from CPA.
import json
from pathlib import Path
import numpy as np
from scipy.linalg import schur
from scipy.optimize import linear_sum_assignment
import parameters as params
from CPASolver import solve_cpa

CHERN_GRID_N = int(params.N)
VERIFY_MESH = True  # Compare N and 2N; returned data use the finer grid.
TOUCH_TOL = float(params.touch_threshold)
LINK_TOL = 1e-10
MAX_PLAQUETTE_PHASE = 0.85 * np.pi  # Conservative warning near the branch cut.
OUTPUT_DIR = Path(__file__).resolve().parent / 'cpa_results'
# CODEX EDIT END


# CODEX EDIT START: periodic Bloch basis and consistent band/subspace tracking.
def periodic_matrix(q, kp, ka):
    """The supplied D uses intracell positions; U makes reciprocal seams periodic."""
    matrix = params.D(q[0], q[1], kp, ka, params.k_nnn)
    phases = np.array([1, 1, np.exp(1j * np.dot(q, params.a3)),
                       np.exp(1j * np.dot(q, params.a3))])
    return phases[:, None] * matrix * phases.conj()[None, :]


def check_periodic_basis(kp, ka):
    error = 0.0
    for coefficients in ((0.13, 0.27), (0.41, 0.67)):
        q = coefficients[0] * params.b1 + coefficients[1] * params.b2
        matrix = periodic_matrix(q, kp, ka)
        for shift in (params.b1, params.b2):
            error = max(error, float(np.linalg.norm(periodic_matrix(q + shift, kp, ka) - matrix)
                                     / max(1.0, np.linalg.norm(matrix))))
    if error > 1e-9:
        raise ValueError('D(q) is not reciprocal-periodic in the expected a3 basis. '
                         'Recheck the intracell convention before using wrapped links.')
    return error


def match_bands(old_vectors, new_values, new_vectors):
    overlap = np.abs(old_vectors.conj().T @ new_vectors)
    _, columns = linear_sum_assignment(-overlap)
    return new_values[columns], new_vectors[:, columns]


def get_grid(kp, ka, n):
    values = np.zeros((n, n, 4), dtype=complex)
    vectors = np.zeros((n, n, 4, 4), dtype=complex)
    matrices = np.zeros_like(vectors)
    for i in range(n):
        for j in range(n):
            q = i * params.b1 / n + j * params.b2 / n
            matrices[i, j] = periodic_matrix(q, kp, ka)
            vals, vecs = np.linalg.eig(matrices[i, j])
            if i == 0 and j == 0:
                # Stable labels start at Gamma: decreasing imaginary part.
                # Degenerate labels inside a touching group have no individual meaning.
                order = np.lexsort((vals.real, -np.round(vals.imag, decimals=10)))
                vals, vecs = vals[order], vecs[:, order]
            else:
                previous = vectors[i, j - 1] if j else vectors[i - 1, 0]
                vals, vecs = match_bands(previous, vals, vecs)
            values[i, j], vectors[i, j] = vals, vecs
    return values, vectors, matrices


def touching_components(values, touch_tol):
    gaps = np.full((4, 4), np.inf)
    pairs = []
    parent = list(range(4))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a in range(4):
        for b in range(a + 1, 4):
            gap = float(np.min(np.abs(values[..., a] - values[..., b])))
            gaps[a, b] = gaps[b, a] = gap
            if gap <= touch_tol:
                pairs.append([a, b])
                parent[find(b)] = find(a)
    groups = {}
    for a in range(4):
        groups.setdefault(find(a), []).append(a)
    return list(groups.values()), gaps, pairs


def tracking_diagnostics(vectors, groups):
    """Check every nearest-neighbour link, INCLUDING the two BZ seams."""
    n = len(vectors)
    group_for = {band: tuple(group) for group in groups for band in group}
    inconsistent = np.zeros(4, dtype=int)
    min_overlap = np.ones(4)
    min_location = [None] * 4
    for i in range(n):
        for j in range(n):
            for direction, neighbour in (('b1', ((i + 1) % n, j)),
                                         ('b2', (i, (j + 1) % n))):
                overlap = np.abs(vectors[i, j].conj().T @ vectors[neighbour])
                _, assignment = linear_sum_assignment(-overlap)
                for band in range(4):
                    if group_for[band] != group_for[int(assignment[band])]:
                        inconsistent[band] += 1
                    if overlap[band, band] < min_overlap[band]:
                        min_overlap[band] = overlap[band, band]
                        min_location[band] = [i, j, direction]
    return inconsistent, min_overlap, min_location


def subspace_frames(values, vectors, matrices, bands):
    """Schur subspaces keep grouped calculations meaningful at internal degeneracy.

    Singleton frames are normalized right eigenvectors. For a touching group,
    reorder the complex Schur form by the nearest local tracked eigenvalue; no
    eigenvector inversion is involved, even at an exceptional point inside it.
    """
    n = len(values)
    rank = len(bands)
    if rank == 1:
        return vectors[..., bands].copy()
    if rank == 4:
        return np.broadcast_to(np.eye(4, dtype=complex), (n, n, 4, 4)).copy()
    frames = np.empty((n, n, 4, rank), dtype=complex)
    for i in range(n):
        for j in range(n):
            local_values = values[i, j]
            def select(z):
                return int(np.argmin(np.abs(local_values - z))) in bands
            _, z, count = schur(matrices[i, j], output='complex', sort=select)
            if count != rank:
                raise RuntimeError('Schur subspace rank changed; spectral grouping is unresolved.')
            frames[i, j] = z[:, :rank]
    return frames


def subspace_chern(frames):
    """Positive-angle FHS loop, b1 then b2, matching our real-space sign."""
    n = len(frames)
    links = np.empty((n, n, 2), dtype=complex)
    minimum = 1.0
    for i in range(n):
        for j in range(n):
            for axis, neighbour in enumerate((((i + 1) % n, j), (i, (j + 1) % n))):
                overlap = frames[i, j].conj().T @ frames[neighbour]
                singular = np.linalg.svd(overlap, compute_uv=False)
                minimum = min(minimum, float(singular[-1]))
                sign, _ = np.linalg.slogdet(overlap)
                if singular[-1] < LINK_TOL or abs(sign) == 0:
                    return dict(raw_chern=float('nan'), min_subspace_overlap=minimum,
                                max_plaquette_phase=float('nan'), status='singular_link')
                links[i, j, axis] = sign
    loop = (links[:, :, 0] * np.roll(links[:, :, 1], -1, axis=0)
            * np.conj(np.roll(links[:, :, 0], -1, axis=1)) * np.conj(links[:, :, 1]))
    phases = np.angle(loop)
    # det(b1,b2)>0 here. Include its sign for changes of reciprocal coordinate orientation.
    orientation = np.sign(np.linalg.det(np.column_stack((params.b1, params.b2))))
    raw = float(orientation * phases.sum() / (2 * np.pi))
    maximum = float(np.max(np.abs(phases)))
    return dict(raw_chern=raw, min_subspace_overlap=minimum,
                max_plaquette_phase=maximum,
                status='ok' if maximum < MAX_PLAQUETTE_PHASE else 'phase_near_branch_cut')
# CODEX EDIT END


# CODEX EDIT START: isolated-band reporting, exclusions and independent mesh checks.
def _analyze_grid(kp, ka, n, touch_tol):
    values, vectors, matrices = get_grid(kp, ka, n)
    components, gaps, pairs = touching_components(values, touch_tol)
    inconsistent, min_overlap, locations = tracking_diagnostics(vectors, components)
    group_results = []
    for bands in components:
        result = dict(bands=bands)
        try:
            result.update(subspace_chern(subspace_frames(values, vectors, matrices, bands)))
        except RuntimeError as exc:
            result.update(status='unresolved_subspace', raw_chern=float('nan'),
                          min_subspace_overlap=float('nan'), max_plaquette_phase=float('nan'),
                          reason=str(exc))
        result['tracking_inconsistencies'] = int(np.sum(inconsistent[bands]))
        if result['tracking_inconsistencies']:
            result['status'] = 'tracking_inconsistent'
        result['chern'] = result['raw_chern'] if result['status'] == 'ok' else float('nan')
        group_results.append(result)
    records = []
    for band in range(4):
        group = next(g for g in group_results if band in g['bands'])
        z = values[..., band]
        status = 'touching' if len(group['bands']) > 1 else group['status']
        label = f'Band {band}'
        if z.imag.min() > touch_tol:
            label += ' (upper)'
        elif z.imag.max() < -touch_tol:
            label += ' (lower)'
        else:
            label += ' (central/mixed)'
        records.append(dict(band_id=band, label=label, status=status,
                            chern=group['chern'] if status == 'ok' else float('nan'),
                            raw_chern=group['raw_chern'] if len(group['bands']) == 1 else float('nan'),
                            touching_group=group['bands'] if len(group['bands']) > 1 else [],
                            min_gap=float(gaps[band].min()), min_overlap=float(min_overlap[band]),
                            min_overlap_location=locations[band],
                            tracking_inconsistencies=int(inconsistent[band]),
                            max_plaquette_phase=group['max_plaquette_phase'],
                            real_min=float(z.real.min()), real_max=float(z.real.max()),
                            imag_min=float(z.imag.min()), imag_max=float(z.imag.max())))
    return dict(n=n, eigenvalues=values, records=records, groups=group_results,
                touching_pairs=pairs, minimum_gap=float(gaps.min()))


def analyze_bands(kp, ka, n=None, verify_mesh=VERIFY_MESH, touch_tol=None):
    """Return spectra and guarded band Chern estimates; no plotting or file writes.

    ``records`` contains all four labels. Only status='ok' records may be used
    as individual-band comparison references. Touching/ambiguous bands are NaN.
    ``coarse_eigenvalues`` permits validating one separator on both grids.
    Mesh agreement is a numerical check, not proof of a continuous bulk gap.
    """
    n = int(CHERN_GRID_N if n is None else n)
    touch_tol = float(TOUCH_TOL if touch_tol is None else touch_tol)
    if n < 4 or not np.isfinite(touch_tol) or touch_tol <= 0:
        raise ValueError('Use n >= 4 and a positive finite touch_tol.')
    periodic_error = check_periodic_basis(kp, ka)
    coarse = _analyze_grid(kp, ka, n, touch_tol)
    answer = _analyze_grid(kp, ka, 2 * n, touch_tol) if verify_mesh else coarse
    convergence = []
    for record, previous in zip(answer['records'], coarse['records']):
        stable = (record['status'] == 'ok' and previous['status'] == 'ok'
                  and abs(record['raw_chern'] - previous['raw_chern']) < 1e-6)
        row = dict(band_id=record['band_id'], coarse_status=previous['status'],
                   fine_status=record['status'], coarse_chern=previous['chern'],
                   fine_chern=record['chern'], passed=bool(stable))
        if verify_mesh and record['status'] == 'ok' and not stable:
            record['status'] = 'mesh_not_converged'
            record['chern'] = float('nan')
        record['mesh_verified'] = bool(verify_mesh and stable)
        convergence.append(row)
    for group in answer['groups']:
        previous = next((g for g in coarse['groups'] if g['bands'] == group['bands']), None)
        stable = (previous is not None and group['status'] == 'ok' and previous['status'] == 'ok'
                  and abs(group['raw_chern'] - previous['raw_chern']) < 1e-6)
        group['mesh_verified'] = bool(verify_mesh and stable)
        if verify_mesh and group['status'] == 'ok' and not stable:
            group['status'] = 'mesh_not_converged'
            group['chern'] = float('nan')
    answer.update(kp_eff=complex(kp), ka_eff=complex(ka), coarse_n=n,
                  coarse_eigenvalues=coarse['eigenvalues'], coarse_records=coarse['records'],
                  convergence=convergence, mesh_verified=bool(verify_mesh),
                  periodic_basis_error=periodic_error, touch_tol=touch_tol)
    return answer


def json_safe(value):
    """Strict JSON avoids nonstandard NaN tokens and encodes complex constants."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (complex, np.complexfloating)):
        return dict(real=float(value.real), imag=float(value.imag))
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def main():
    cpa = solve_cpa(verbose=True)
    analysis = analyze_bands(cpa['kp_eff'], cpa['ka_eff'])
    print(f"\nChern meshes: {analysis['coarse_n']} and {analysis['n']}")
    for record in analysis['records']:
        print(record['label'], ':', record['chern'], '; status:', record['status'],
              '; minimum sampled gap:', record['min_gap'])
    print('Touching pairs:', analysis['touching_pairs'])
    print('Combined touching subspaces (diagnostic only):')
    for group in analysis['groups']:
        if len(group['bands']) > 1:
            print(group['bands'], ':', group['chern'], '; status:', group['status'])
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUT_DIR / 'cpa_bands.npz', eigenvalues=analysis['eigenvalues'],
                        coarse_eigenvalues=analysis['coarse_eigenvalues'],
                        kp_eff=cpa['kp_eff'], ka_eff=cpa['ka_eff'])
    report = {key: value for key, value in analysis.items()
              if key not in ('eigenvalues', 'coarse_eigenvalues')}
    report['cpa'] = cpa
    (OUTPUT_DIR / 'cpa_chern_report.json').write_text(
        json.dumps(json_safe(report), indent=2, allow_nan=False), encoding='utf-8')
    print('Saved:', OUTPUT_DIR)


if __name__ == '__main__':
    main()
# CODEX EDIT END
