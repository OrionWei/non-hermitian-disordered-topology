"""Homogeneous non-Hermitian honeycomb spectrum; run beside parameters.py.

Requires Python 3.9+, numpy and matplotlib. No SciPy required.
Plots eigenvalues lambda of D directly, not inferred frequencies.
Each q has FOUR eigenvalues; this is not a finite disordered calculation.
"""
from itertools import permutations
from pathlib import Path
import argparse
import numpy as np
import matplotlib.pyplot as plt
from parameters import D, b1, b2, k_nnn

# Explicit example couplings, NOT scalars imported from parameters.py.
# Change these here, or supply --kp and --ka on the command line.
KP = 100.0
KA = 100.0
PATH_POINTS_PER_SEGMENT = 240
GRID_SIZE = 181  # Cartesian bounding-box resolution before hexagon masking
OUTPUT_DIR = Path(__file__).resolve().parent / "band_results"
PERMUTATIONS = np.array(list(permutations(range(4))))


def geometry():
    """Check the supplied 120-degree reciprocal basis and construct the BZ."""
    u, v = np.asarray(b1, float), np.asarray(b2, float)
    expected_u = np.array([4*np.pi/3, 0.0])
    expected_v = np.array([-2*np.pi/3, 2*np.pi/np.sqrt(3)])
    if not (np.allclose(u, expected_u) and np.allclose(v, expected_v)):
        raise ValueError("Reciprocal vectors differ from the supplied lattice; "
                         "rederive its symmetry points before using this path.")
    gamma = np.zeros(2)
    m = u/2
    k = (2*u+v)/3
    # K is equidistant from the reciprocal sites 0, b1 and b1+b2.
    assert np.allclose([np.linalg.norm(k), np.linalg.norm(k-u),
                        np.linalg.norm(k-u-v)], np.linalg.norm(k))
    assert np.isclose(np.linalg.norm(m), np.linalg.norm(m-u))
    vertices = np.array([k, (u+2*v)/3, (v-u)/3,
                         -k, -(u+2*v)/3, (u-v)/3])
    normals = np.array([u, v, u+v, -u, -v, -u-v])
    return np.array([gamma, m, k, gamma]), vertices, normals


def eigenvalues(q, kp, ka):
    # D already includes D_NNN. Never add it again here.
    matrix = np.asarray(D(float(q[0]), float(q[1]), kp, ka, k_nnn),
                        dtype=complex)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(f"D must be a finite 4-by-4 matrix; failed at q={q}")
    return np.linalg.eigvals(matrix)  # General non-Hermitian eigensolver


def sample_path(points, n):
    q = np.concatenate([np.linspace(a, b, n, endpoint=False)
                        for a, b in zip(points[:-1], points[1:])]
                       + [points[-1:]], axis=0)
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    return q, distance, distance[np.arange(4)*n]


def track(raw):
    """Minimize sum_j |previous_j - current_permutation(j)| over all 24 choices.

    This is a local plotting convention, not a physical band identification.
    Degeneracies, exceptional points, coarse sampling and branch permutations
    can make continuation ambiguous. Increase path resolution and inspect dots.
    """
    tracked = np.empty_like(raw)
    tracked[0] = raw[0, np.lexsort((raw[0].imag, raw[0].real))]
    for i in range(1, len(raw)):
        candidates = raw[i][PERMUTATIONS]
        cost = np.abs(candidates-tracked[i-1]).sum(axis=1)
        tracked[i] = candidates[np.argmin(cost)]
    return tracked


def sample_bz(vertices, normals, n):
    x = np.linspace(vertices[:, 0].min(), vertices[:, 0].max(), n)
    y = np.linspace(vertices[:, 1].min(), vertices[:, 1].max(), n)
    xx, yy = np.meshgrid(x, y, indexing="xy")
    candidates = np.column_stack([xx.ravel(), yy.ravel()])
    # Wigner-Seitz inequalities q.G <= |G|^2/2 for the six nearest sites.
    bounds = np.sum(normals**2, axis=1)/2
    inside = np.all(candidates @ normals.T <= bounds+1e-12, axis=1)
    # Explicitly include corners, edge midpoints and Gamma for any resolution.
    return np.unique(np.vstack([candidates[inside], vertices, normals/2,
                                np.zeros((1, 2))]), axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kp", type=float, default=KP)
    parser.add_argument("--ka", type=float, default=KA)
    parser.add_argument("--path-points", type=int, default=PATH_POINTS_PER_SEGMENT)
    parser.add_argument("--grid-size", type=int, default=GRID_SIZE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    if args.path_points < 2 or args.grid_size < 3:
        parser.error("Use path-points >= 2 and grid-size >= 3.")
    if not np.isfinite([args.kp, args.ka]).all():
        parser.error("Couplings must be finite.")

    points, vertices, normals = geometry()
    for name, q in zip(["Gamma", "M", "K"], points):
        print(f"{name:5s}: ({q[0]:.10f}, {q[1]:.10f})")
    print(f"kp={args.kp:g}, ka={args.ka:g}, k_nnn={k_nnn:g}")
    q_path, distance, ticks = sample_path(points, args.path_points)
    raw = np.array([eigenvalues(q, args.kp, args.ka) for q in q_path])
    values = track(raw)
    q_grid = sample_bz(vertices, normals, args.grid_size)
    grid_values = np.array([eigenvalues(q, args.kp, args.ka) for q in q_grid])
    print(f"Computed four eigenvalues at each of {len(q_path)} path points "
          f"and {len(q_grid)} BZ points.")

    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True,
                             constrained_layout=True)
    for ax, component, label in zip(axes, [values.real, values.imag],
                                     [r"Re $\lambda$", r"Im $\lambda$"]):
        for j in range(4):
            ax.plot(distance, component[:, j], lw=1, marker=".", ms=2,
                    label=f"Tracked branch {j+1}")
        for tick in ticks:
            ax.axvline(tick, color="0.75", lw=0.7)
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
        ax.set_xlim(ticks[0], ticks[-1])
    axes[0].legend(fontsize=8, ncol=2)
    axes[1].set_xticks(ticks, [r"$\Gamma$", "M", "K", r"$\Gamma$"])
    axes[1].set_xlabel("Cumulative wave-vector distance")
    title = f"kp={args.kp:g}, ka={args.ka:g}, k_nnn={k_nnn:g}"
    fig.suptitle("Homogeneous Bloch eigenvalues | " + title)

    fig2, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    flat = grid_values.ravel()
    ax.scatter(flat.real, flat.imag, s=3, alpha=0.3, color="tab:blue",
               linewidths=0, rasterized=True)
    ax.set(xlabel=r"Re $\lambda$", ylabel=r"Im $\lambda$",
           title="Complex spectrum over the full first BZ\n" + title)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.2)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_dir / "band_path.png", dpi=200)
    fig2.savefig(args.output_dir / "complex_spectrum.png", dpi=200)
    np.savez_compressed(args.output_dir / "spectrum_data.npz",
                        q_path=q_path, path_distance=distance, ticks=ticks,
                        eigenvalues_path=values, eigenvalues_path_raw=raw,
                        q_grid=q_grid, eigenvalues_grid=grid_values,
                        bz_vertices=vertices, kp=args.kp, ka=args.ka,
                        k_nnn=k_nnn)
    print(f"Plots and numerical data saved in: {args.output_dir.resolve()}")
    print("Colors only indicate locally tracked branches. The BZ scatter is unlabeled.")
    print("Refine the grid before interpreting apparent empty regions as gaps.")
    if not args.no_show:
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()
