"""Finite honeycomb with free open boundaries; see DISORDER_README.md.

Place beside parameters.py. Dependencies: numpy, scipy, matplotlib.
Defaults: 20 x 20 cells, independent NN bond disorder, fixed NNN.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eig
from scipy.sparse import lil_matrix, save_npz
import matplotlib.pyplot as plt
from parameters import a1, a2, a3, A1, A2, k_nnn, D, disorder_distribution

# User-selected finite model. Command-line arguments can override these.
NX = 20
NY = 20
DISORDER = "bond"  # "bond" or "site"
SEED = 12345
J = np.array([[0., -1.], [1., 0.]])


# CODEX EDIT BEGIN: prepare the density once per ensemble; never modify parameters.py.
def prepare_disorder_sampler():
    """
    Prepare a reusable sampler for a bilinear grid approximation to the joint
    density in parameters.py, restricted to DISORDER_BOUNDS.

    Supports correlated kp and ka. The density is normalized numerically.
    """
    import parameters as params
    import warnings

    bounds = np.asarray(params.DISORDER_BOUNDS, dtype=float)
    raw_n = params.DISORDER_GRID_SIZE
    if not np.isfinite(raw_n) or int(raw_n) != raw_n or raw_n < 3:
        raise ValueError('DISORDER_GRID_SIZE must be an integer >= 3.')
    n = int(raw_n)

    if (
        bounds.shape != (2, 2)
        or not np.isfinite(bounds).all()
        or np.any(bounds[:, 1] <= bounds[:, 0])
        or n < 3
    ):
        raise ValueError("Invalid DISORDER_BOUNDS or DISORDER_GRID_SIZE.")

    kp = np.linspace(*bounds[0], n)
    ka = np.linspace(*bounds[1], n)
    dx, dy = kp[1] - kp[0], ka[1] - ka[0]

    # Scalar evaluations also work with your math.exp-based density.
    density = np.array([
        [params.disorder_distribution([x, y]) for y in ka]
        for x in kp
    ], dtype=float)

    if not np.isfinite(density).all() or np.any(density < 0):
        raise ValueError("Disorder density must be finite and nonnegative.")

    # Corner densities for each cell: lower/lower, upper/lower,
    # lower/upper, upper/upper.
    weights = np.stack([
        density[:-1, :-1],
        density[1:, :-1],
        density[:-1, 1:],
        density[1:, 1:],
    ], axis=-1).reshape(-1, 4)

    cell_weights = weights.sum(axis=1)
    total = cell_weights.sum()

    if not np.isfinite(total) or total <= 0:
        raise ValueError(
            "No usable probability inside DISORDER_BOUNDS. "
            "Check the bounds and grid resolution."
        )

    integral = total * dx * dy / 4
    if abs(integral - 1.0) > 1e-3:
        warnings.warn(
            f"Integrated density within bounds is {integral:.6g}, "
            "rather than 1. Check bounds, resolution and normalization. "
            "Sampling will normalize the density within these bounds.",
            RuntimeWarning,
        )

    def draw(count, rng):
        # Independent cells, corners and positions for each draw.
        # Select cells according to their integrated probability.
        cells = rng.choice(
            len(cell_weights), size=count, p=cell_weights / total
        )

        # A bilinear density is a mixture of four corner basis functions.
        local_weights = weights[cells]
        thresholds = rng.random(count) * local_weights.sum(axis=1)
        corners = (
            thresholds[:, None] > np.cumsum(local_weights, axis=1)
        ).sum(axis=1)

        i, j = np.unravel_index(cells, (n - 1, n - 1))

        # Sample continuously within each cell, rather than snapping
        # couplings to grid points.
        u = np.sqrt(rng.random((count, 2)))
        upper = np.column_stack([
            (corners & 1) != 0,
            (corners & 2) != 0,
        ])
        fractions = np.where(upper, u, 1.0 - u)

        return (
            np.column_stack([kp[i], ka[j]])
            + fractions * np.array([dx, dy])
        )

    draw.metadata = dict(bounds=bounds.tolist(), grid_size=n, density_mass=float(integral),
                         approximation="normalized bilinear joint density")
    return draw


def sample_couplings(count, rng):
    return prepare_disorder_sampler()(count, rng)
# CODEX EDIT END


def nn_block(direction, kp, ka):
    n = np.asarray(direction, float)
    n = n/np.linalg.norm(n)
    return (kp*np.eye(2)+ka*J) @ np.outer(n, n)


def check_clean_model():
    """Fourier transform the real-space rule and compare with the supplied D."""
    for q in [np.zeros(2), np.array([.31, -.47]), np.array([1.17, .62])]:
        result = np.zeros((4, 4), complex)
        for delta in [a1, a2, a3]:
            t = nn_block(delta, 97.3, 102.1)
            result[:2, :2] -= t
            result[2:, 2:] -= t
            result[:2, 2:] += t*np.exp(1j*np.dot(q, delta))
            result[2:, :2] += t*np.exp(-1j*np.dot(q, delta))
        for delta in [A1, A2, np.asarray(A2)-A1]:
            n = delta/np.linalg.norm(delta)
            t = -4*k_nnn*np.sin(np.dot(q, delta)/2)**2*np.outer(n, n)
            result[:2, :2] += t
            result[2:, 2:] += t
        if not np.allclose(result, D(*q, 97.3, 102.1, k_nnn),
                           rtol=1e-11, atol=1e-10):
            raise ValueError("Real-space bond rule does not reproduce parameters.D.")


def geometry(nx, ny):
    """A(m,n)=m*A1+n*A2; B(m,n)=A(m,n)+a3.

    NN from A(m,n) goes to B(m,n), B(m+1,n), B(m,n+1).
    Only existing endpoints are retained; no wrapping or external springs.
    """
    sites, lookup = [], {}
    for m in range(nx):
        for n in range(ny):
            for sub in range(2):
                lookup[m, n, sub] = len(sites)
                r = m*np.asarray(A1)+n*np.asarray(A2)+sub*np.asarray(a3)
                sites.append((m, n, sub, *r))
    bonds = []
    for (m, n, sub), i in lookup.items():
        if sub == 0:
            for dm, dn in [(0, 0), (1, 0), (0, 1)]:
                j = lookup.get((m+dm, n+dn, 1))
                if j is not None:
                    bonds.append((i, j, "NN"))
        for dm, dn in [(1, 0), (0, 1), (-1, 1)]:
            j = lookup.get((m+dm, n+dn, sub))
            if j is not None:
                bonds.append((i, j, "NNN"))
    return np.array(sites), bonds


# CODEX EDIT: optional prepared sampler avoids rebuilding its grid each realization.
def assemble(sites, bonds, disorder, rng, sampler=None):
    if disorder not in ("bond", "site"):
        raise ValueError("disorder must be bond or site")
    nsites = len(sites)
    n_nn = sum(kind == "NN" for _, _, kind in bonds)
    samples = (sample_couplings if sampler is None else sampler)(
        n_nn if disorder == "bond" else nsites, rng)
    # CODEX EDIT: validate the reusable sampler contract before assembling forces.
    samples = np.asarray(samples, dtype=float)
    expected_count = n_nn if disorder == "bond" else nsites
    if samples.shape != (expected_count, 2) or not np.isfinite(samples).all():
        raise ValueError("Sampler must return finite (number_of_draws, 2) couplings.")
    matrix = lil_matrix((2*nsites, 2*nsites), dtype=float)
    records, index = [], 0
    for i, j, kind in bonds:
        delta = sites[j, 3:5]-sites[i, 3:5]
        if kind == "NN":
            ci = samples[index] if disorder == "bond" else samples[i]
            cj = ci if disorder == "bond" else samples[j]
            ti, tj = nn_block(delta, *ci), nn_block(delta, *cj)
            index += 1
        else:
            ci = cj = np.array([k_nnn, 0.])
            ti = tj = nn_block(delta, *ci)
        si, sj = slice(2*i, 2*i+2), slice(2*j, 2*j+2)
        # Force on i: ti @ (u_j-u_i); on j: tj @ (u_i-u_j).
        # Diagonal blocks contain only bonds that actually exist at the edge.
        matrix[si, si] -= ti
        matrix[si, sj] += ti
        matrix[sj, sj] -= tj
        matrix[sj, si] += tj
        records.append((len(records), i, j, kind, *ci, *cj))
    return matrix.tocsr(), records, samples


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


# CODEX EDIT BEGIN: batch API generates matrices without redundant eigenvector exports.
def generate_realization(nx=NX, ny=NY, seed=SEED, disorder=DISORDER,
                         sampler=None, output_dir=None, check_model=True):
    if any(not np.isfinite(v) or int(v) != v or v < 1 for v in (nx, ny)):
        raise ValueError("nx and ny must be positive integers")
    nx, ny = int(nx), int(ny)
    if check_model:
        check_clean_model()
    if sampler is None:
        sampler = prepare_disorder_sampler()
    sites, bonds = geometry(nx, ny)
    matrix, records, samples = assemble(sites, bonds, disorder,
                                        np.random.default_rng(seed), sampler=sampler)
    translations = np.tile(np.eye(2), (len(sites), 1))
    residual = float(np.max(np.abs(matrix @ translations)))
    if residual > 1e-9 * max(float(abs(matrix).sum(axis=1).max()), 1.):
        raise RuntimeError("Free-translation matrix check failed")
    metadata = dict(nx=int(nx), ny=int(ny), seed=int(seed), disorder=disorder,
                    number_sites=len(sites), number_modes=2*len(sites),
                    k_nnn=float(k_nnn), boundary="free open, no pinning",
                    density=getattr(sampler, "metadata", {}),
                    dof_order="site 0 x,y; site 1 x,y; ...",
                    translation_residual=residual)
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        save_npz(out/"dynamical_matrix.npz", matrix)
        write_csv(out/"sites.csv", ["site_id", "cell_m", "cell_n", "sublattice",
                                   "x", "y", "dof_x", "dof_y"],
                  [(i, int(m), int(n), "A" if sub == 0 else "B", x, y, 2*i, 2*i+1)
                   for i, (m, n, sub, x, y) in enumerate(sites)])
        write_csv(out/"bonds.csv", ["bond_id", "site_i", "site_j", "kind",
                                   "kp_force_on_i", "ka_force_on_i",
                                   "kp_force_on_j", "ka_force_on_j"], records)
        (out/"metadata.json").write_text(json.dumps(metadata, indent=2))
    return dict(matrix=matrix, positions=sites[:, 3:5], sites=sites,
                records=records, samples=samples, metadata=metadata)
# CODEX EDIT END


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=NX)
    parser.add_argument("--ny", type=int, default=NY)
    parser.add_argument("--disorder", choices=["bond", "site"], default=DISORDER)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parent/"disordered_results")
    parser.add_argument("--no-show", action="store_true")
    # CODEX EDIT: optional matrix-only run for subsequent projector programs.
    parser.add_argument("--matrix-only", action="store_true")
    args = parser.parse_args()
    if args.matrix_only:
        generate_realization(args.nx, args.ny, args.seed, args.disorder,
                             output_dir=args.output_dir)
        print(f"Saved matrix and geometry to {args.output_dir.resolve()}")
        return
    if args.nx is None or args.ny is None or args.disorder is None:
        parser.error("Specify nx, ny and disorder, in the script or command line.")
    if args.nx < 1 or args.ny < 1:
        parser.error("nx and ny must be positive.")
    check_clean_model()
    sites, bonds = geometry(args.nx, args.ny)
    sparse, records, samples = assemble(sites, bonds, args.disorder,
                                        np.random.default_rng(args.seed))
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    save_npz(out/"dynamical_matrix.npz", sparse)
    write_csv(out/"sites.csv", ["site_id", "cell_m", "cell_n", "sublattice",
                               "x", "y", "dof_x", "dof_y"],
              [(i, int(m), int(n), "A" if sub == 0 else "B", x, y, 2*i, 2*i+1)
               for i, (m, n, sub, x, y) in enumerate(sites)])
    write_csv(out/"bonds.csv", ["bond_id", "site_i", "site_j", "kind",
                               "kp_force_on_i", "ka_force_on_i",
                               "kp_force_on_j", "ka_force_on_j"], records)
    matrix = sparse.toarray()
    ndof = len(matrix)
    print(f"Diagonalizing {ndof} x {ndof} matrix ({len(sites)} sites).", flush=True)
    values, left, right = eig(matrix, left=True, right=True)
    order = np.lexsort((values.imag, values.real))
    values, left, right = values[order], left[:, order], right[:, order]
    scale = max(np.linalg.norm(matrix, ord=np.inf), 1.)
    residual_r = np.linalg.norm(matrix@right-right*values, axis=0)/scale
    residual_l = np.linalg.norm(matrix.T@left-left*values.conj(), axis=0)/scale
    overlap = np.sum(left.conj()*right, axis=0)
    # Check translations without treating tiny numerical eigenvalues as exact zero.
    translations = np.tile(np.eye(2), (len(sites), 1))
    translation_residual = float(np.max(np.abs(matrix@translations))/scale)
    if max(residual_r.max(), residual_l.max(), translation_residual) > 1e-8:
        raise RuntimeError("Matrix/eigenvector validation failed.")
    np.savez_compressed(out/"eigensystem.npz", eigenvalues=values,
                        left_eigenvectors=left, right_eigenvectors=right,
                        positions=sites[:, 3:5], sampled_couplings=samples,
                        left_right_overlap=overlap)
    write_csv(out/"eigenvalues.csv", ["mode_id", "lambda_real", "lambda_imag",
                                     "right_residual", "left_residual",
                                     "left_right_overlap_abs"],
              [(j, values[j].real, values[j].imag, residual_r[j], residual_l[j],
                abs(overlap[j])) for j in range(ndof)])
    # Complete CSV-only exchange format for a subsequent projector program.
    # Rows are streamed, avoiding an additional O(ndof^2) Python object list.
    write_csv(out/"eigenvectors.csv", ["mode_id", "dof_id", "right_real",
                                      "right_imag", "left_real", "left_imag"],
              ((j, i, right[i, j].real, right[i, j].imag,
                left[i, j].real, left[i, j].imag)
               for j in range(ndof) for i in range(ndof)))
    metadata = dict(nx=args.nx, ny=args.ny, disorder=args.disorder, seed=args.seed,
                    number_sites=len(sites), number_modes=ndof,
                    nn_bonds=sum(r[3] == "NN" for r in records),
                    nnn_bonds=sum(r[3] == "NNN" for r in records),
                    k_nnn=float(k_nnn), boundary="free open, no pinning",
                    density=(
                        "Joint density from parameters.disorder_distribution; "
                        "bilinear grid approximation within parameters.DISORDER_BOUNDS"
                    ),
                    dof_order="site 0 x,y; site 1 x,y; ...",
                    eigenvector_convention="D R=lambda R; L^H D=lambda L^H; "
                    "columns have Euclidean norm 1; NOT biorthonormalized",
                    mode_order="lexicographic real then imaginary; not band labels",
                    wavevector="not a quantum number for this finite disordered system",
                    max_right_residual=float(residual_r.max()),
                    max_left_residual=float(residual_l.max()),
                    translation_residual=translation_residual,
                    min_abs_left_right_overlap=float(np.min(np.abs(overlap))))
    (out/"metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    axes[0].scatter(values.real, values.imag, s=9)
    axes[0].set(xlabel=r"Re $\lambda$", ylabel=r"Im $\lambda$",
                title="Complex spectrum")
    axes[0].set_aspect("equal", adjustable="datalim")
    axes[1].plot(np.arange(ndof), values.real, ".", ms=3)
    axes[1].set(xlabel="Mode index (sorted)", ylabel=r"Re $\lambda$")
    axes[2].plot(np.arange(ndof), values.imag, ".", ms=3)
    axes[2].set(xlabel="Mode index (sorted)", ylabel=r"Im $\lambda$")
    for ax in axes:
        ax.grid(alpha=.2)
    fig.suptitle(f"Open {args.nx} x {args.ny} honeycomb | {args.disorder} disorder | seed {args.seed}")
    fig.savefig(out/"eigenvalues.png", dpi=180)
    print(f"Saved matrix, geometry, full eigensystem and CSV files to {out.resolve()}")
    print(f"Max scaled eigenvector residual: {max(residual_r.max(), residual_l.max()):.3e}")
    if not args.no_show:
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()
