"""Compare static-CPA band Chern numbers with repeated disordered samples.
Run directly in PyCharm. Read COMPARISON_README.md for interpretation and controls.
"""
# CODEX EDIT BEGIN: new ensemble driver; all code in this file was added by Codex.
from pathlib import Path
from datetime import datetime
import argparse
import csv
import hashlib
import json
import traceback
import numpy as np
import matplotlib.pyplot as plt
import parameters
from CPASolver import solve_cpa
from ChernNumber import analyze_bands
from disordered_honeycomb import prepare_disorder_sampler, generate_realization, check_clean_model
from RealSpaceChern import (prepare_schur, compute_real_space_chern,
                            normalize_separator, select_eigenvalues,
                            contour_for_separator, contour_clearance)
from SpectralSeparators import graph_separator

# ========================= USER SETTINGS =========================
NX, NY = 40, 40
REALIZATIONS = 20
FIRST_SEED = 12345
CPA_GRID = parameters.N
CHERN_GRID = parameters.N       # also verified at twice this resolution
PROJECTOR_METHOD = 'sparse_contour'  # dense methods remain small-system references
RADIUS_FRACTIONS = (0.10, 0.65, 0.80)
ROTATIONS_DEG = (0.0, 20.0, 40.0)
PLOT_RADIUS_FRACTION = 0.1
PLOT_ROTATION_DEG = 0.0
SAVE_MATRICES = True
# None: derive line/strip selectors from the CPA spectrum. You may specify
# e.g. {0: {'kind':'imag','side':'above','cutoff':50.0}}.
# Any supplied selector must select precisely that single CPA band on BOTH grids.
MANUAL_SELECTORS = None
SPARSE_BATCH_SIZE = 16
SPARSE_PROBE_COUNT = 2
SPARSE_MAX_WORKSPACE_MB = 8192  # estimated working arrays and LU storage; native scratch can exceed it
CONTOUR_START_POINTS = 32
CONTOUR_MAX_POINTS = 4096  # maximum accepted nodes for local contour refinement
PROJECTOR_TOL = 1e-7
# =================================================================


def json_safe(obj):
    if isinstance(obj, dict):
        return {str(k):json_safe(v) for k,v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, (complex, np.complexfloating)):
        return dict(real=float(obj.real), imag=float(obj.imag))
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def save_json(path, obj):
    path.write_text(json.dumps(json_safe(obj), indent=2, allow_nan=False))


def selector_mask(values, separator):
    # Use the same selector implementation as the real-space projector.
    return select_eigenvalues(values, normalize_separator(separator))


def verify_selector(values, band, separator):
    separator = normalize_separator(separator)
    expected = np.zeros(values.shape, bool)
    expected[...,band] = True
    if not np.array_equal(selector_mask(values,separator), expected):
        raise ValueError('Selector does not isolate this same single CPA band at every sampled q')
    clearance = contour_clearance(values.ravel(), contour_for_separator(values.ravel(),separator))
    minimum = max(1e-10*max(float(np.max(abs(values))),1.), float(parameters.touch_threshold)/2)
    if clearance <= minimum:
        raise ValueError(f'Selector approaches the CPA spectrum too closely: {clearance:.6g} <= {minimum:.6g}')
    return float(clearance)


def automatic_separator(values, band, gap_floor, validation_values=None):
    """Find a projected interval separating a band globally on the sampled BZ.
    This tests spectral images across DIFFERENT q as well as at the same q.
    """
    original = np.asarray(values)
    if validation_values is not None:
        values = np.concatenate((original.reshape(-1, original.shape[-1]),
                                 np.asarray(validation_values).reshape(-1, original.shape[-1])))
    best = None
    for angle in [90., 0.] + list(np.arange(5.,180.,5.)):
        coordinate = (values*np.exp(-1j*np.deg2rad(angle))).real
        target = coordinate[...,band].ravel()
        rest = np.delete(coordinate,band,axis=-1).ravel()
        lo,hi = float(target.min()),float(target.max())
        if np.any((rest>=lo)&(rest<=hi)):
            continue
        below,above = rest[rest<lo],rest[rest>hi]
        lower_gap = lo-below.max() if len(below) else np.inf
        upper_gap = above.min()-hi if len(above) else np.inf
        gap = float(min(lower_gap,upper_gap))
        if gap <= gap_floor:
            continue
        if len(below) and len(above):
            sep = dict(kind='strip', side='inside', angle_deg=angle,
                       lower=float((lo+below.max())/2),upper=float((hi+above.min())/2))
        elif len(below):
            sep = dict(kind='line', side='above', angle_deg=angle,cutoff=float((lo+below.max())/2))
        else:
            sep = dict(kind='line', side='below', angle_deg=angle,cutoff=float((hi+above.min())/2))
        if best is None or gap>best[0]+1e-8:
            best = (gap,sep)
    if best is not None:
        verify_selector(values, band, best[1])
        return best[1], best[0]
    separator, diagnostics = graph_separator(original, band, gap_floor,
                                             validation_values=validation_values)
    verify_selector(original, band, separator)
    if validation_values is not None:
        verify_selector(validation_values, band, separator)
    # Same units as the old interval gap, but measured in the complex plane.
    return separator, 2*diagnostics['sampled_clearance']


def solver_options(args):
    return dict(sparse_batch_size=getattr(args, 'batch_size', SPARSE_BATCH_SIZE),
                sparse_probe_count=SPARSE_PROBE_COUNT,
                sparse_max_workspace_mb=getattr(args, 'workspace_mb', SPARSE_MAX_WORKSPACE_MB),
                contour_start_points=CONTOUR_START_POINTS,
                contour_max_points=getattr(args, 'contour_max_points', CONTOUR_MAX_POINTS),
                tolerance=PROJECTOR_TOL, verbose=True)


def diagnostic_columns(d):
    """Unknown full-spectrum quantities remain blank, never invented as zero."""
    keys = ('rank', 'boundary_clearance', 'idempotency', 'commutator', 'trace_error',
            'contour_refinement_change', 'max_linear_solve_residual', 'contour_nodes',
            'max_lu_nnz', 'measured_lu_bytes')
    values = {key: d.get(key) for key in keys}
    errors = [values[key] for key in ('idempotency', 'commutator', 'trace_error',
                                    'contour_refinement_change', 'max_linear_solve_residual')
              if values[key] is not None and np.isfinite(values[key])]
    values['max_projector_error'] = max(errors) if errors else None
    return values


def save_table(path, rows, fields):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def comparison_plot(records, comparisons, selected_bands, out, realization_count):
    fig, axes = plt.subplots(2,len(selected_bands),figsize=(6*len(selected_bands),7),
                             squeeze=False,constrained_layout=True)
    for col,band in enumerate(selected_bands):
        cpa = next(r for r in records if r['band_id']==band)
        subset = [r for r in comparisons if r['band_id']==band and r['status']=='ok']
        x=np.array([r['realization'] for r in subset])
        re=np.array([r['chern_real'] for r in subset]); im=np.array([r['chern_imag'] for r in subset])
        axes[0,col].plot(x,re,'o',label='Disordered: selected interior region')
        if subset:
            # Spread over chosen radii/rotations is geometric sensitivity, NOT a statistical CI.
            low=np.array([r['region_real_min'] for r in subset]); high=np.array([r['region_real_max'] for r in subset])
            axes[0,col].vlines(x,low,high,color='tab:blue',alpha=.35,label='Range over radii/rotations')
        axes[0,col].axhline(cpa['chern'],ls='--',color='tab:red',label=f"CPA: {cpa['chern']:.6g}")
        axes[1,col].plot(x,im,'o',color='tab:purple',label='Im of disordered estimate')
        axes[1,col].axhline(0,color='0.5',ls='--',lw=.8)
        failures=[r['realization'] for r in comparisons if r['band_id']==band and r['status']!='ok']
        for ax in axes[:,col]:
            for k in failures: ax.axvline(k,color='tab:orange',ls=':',alpha=.6)
            ax.set_xlim(.5,realization_count+.5)
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
        axes[0,col].set(title=f"{cpa['label']} | failed samples: {len(failures)}",ylabel='Re C')
        axes[1,col].set(xlabel='Realization',ylabel='Im C')
    fig.suptitle('Static CPA vs finite open samples — no integer rounding\n'
                 'Vertical ranges show region sensitivity, not confidence intervals')
    fig.savefig(out/'chern_comparison.png',dpi=180)
    return fig


# CODEX EDIT BEGIN 2026-10-16: minimal-output worker for the broad variance sweep.
COMPACT_FIELDS = ['band_id','band_label','status','reason','realization','seed',
                  'cpa_chern','chern_real','chern_imag','region_real_min','region_real_max',
                  'region_imag_max_abs','rank','boundary_clearance','max_projector_error',
                  'idempotency','commutator','trace_error','contour_refinement_change',
                  'max_linear_solve_residual','contour_nodes','max_lu_nnz','measured_lu_bytes']


def run_compact_case(args):
    """Same CPA/projector algorithms as main; no matrices, figures, or eigenvector exports.

    Called only in the sweep's temporary worker process. The outer driver keeps
    the points and configuration CSVs and removes these intermediate files.
    """
    out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    rows=[]; cpa={}; selected={}; analysis={}; stage='CPA'
    # Sweep intentionally uses only the plotting radius from this file.
    radius_fractions = (PLOT_RADIUS_FRACTION,)
    def finish():
        temporary=out/'compact_points.csv.tmp'
        save_table(temporary,rows,COMPACT_FIELDS)
        temporary.replace(out/'compact_points.csv')
        save_json(out/'compact_case_meta.json',dict(cpa=cpa,
            radius_fractions=radius_fractions,rotations_deg=ROTATIONS_DEG,
            plot_radius_fraction=PLOT_RADIUS_FRACTION,plot_rotation_deg=PLOT_ROTATION_DEG,
            selectors={band: sep for band, (_, sep) in selected.items()},
            cpa_records=analysis.get('records', []), stage=stage,
            solver_options=solver_options(args)))
    try:
        cpa=solve_cpa(bz_n=args.cpa_grid,verbose=False)
        stage='CPA band analysis'
        analysis=analyze_bands(cpa['kp_eff'],cpa['ka_eff'],n=args.chern_grid,verify_mesh=True)
        selected={}
        for record in analysis['records']:
            band=record['band_id']
            base=dict(band_id=band,band_label=record['label'],cpa_chern=record['chern'])
            if record['status']!='ok':
                rows.append(dict(**base,status='skipped',reason=record['status']))
                continue
            try:
                if MANUAL_SELECTORS is None:
                    sep,_=automatic_separator(analysis['eigenvalues'],band,float(parameters.touch_threshold),
                                              validation_values=analysis['coarse_eigenvalues'])
                elif band in MANUAL_SELECTORS:
                    sep=MANUAL_SELECTORS[band]
                else:
                    raise ValueError('Not requested by MANUAL_SELECTORS')
                sep=normalize_separator(sep)
                verify_selector(analysis['eigenvalues'],band,sep)
                verify_selector(analysis['coarse_eigenvalues'],band,sep)
                selected[band]=(base,sep)
            except ValueError as exc:
                rows.append(dict(**base,status='skipped',reason=str(exc)))
        if not selected:
            finish(); return
        stage='sampling preparation'; finish()
        sampler=prepare_disorder_sampler();check_clean_model()
        for i in range(args.realizations):
            seed=args.first_seed+i
            try:
                stage=f'realization {i+1}: assembly'; finish()
                sample=generate_realization(args.nx,args.ny,seed,'bond',sampler=sampler,check_model=False)
                matrix=sample['matrix']
                stage=f'realization {i+1}: projector preparation'; finish()
                cache=None if args.method == 'sparse_contour' else prepare_schur(matrix)
            except Exception as exc:
                for base,_ in selected.values():
                    rows.append(dict(**base,status='failed',reason=f'{type(exc).__name__}: {exc}',realization=i+1,seed=seed))
                finish(); continue
            for base,sep in selected.values():
                try:
                    stage=f'realization {i+1}: band {base["band_id"]}'; finish()
                    result=compute_real_space_chern(matrix,sample['positions'],sep,
                        method=args.method,radius_fractions=radius_fractions,
                        rotations=ROTATIONS_DEG,schur_cache=cache,**solver_options(args))
                    estimates=result['estimates']; d=result['diagnostics']
                    point=next(r for r in estimates if np.isclose(r['radius_fraction'],PLOT_RADIUS_FRACTION)
                               and np.isclose(r['rotation_deg'],PLOT_ROTATION_DEG))
                    rows.append(dict(**base,status='ok',reason='',realization=i+1,seed=seed,
                        chern_real=point['chern_real'],chern_imag=point['chern_imag'],
                        region_real_min=min(r['chern_real'] for r in estimates),
                        region_real_max=max(r['chern_real'] for r in estimates),
                        region_imag_max_abs=max(abs(r['chern_imag']) for r in estimates),
                        **diagnostic_columns(d)))
                except Exception as exc:
                    rows.append(dict(**base,status='failed',reason=f'{type(exc).__name__}: {exc}',realization=i+1,seed=seed))
                finish()
            finish()  # Preserve completed points if the case later times out.
            print(f'  Realization {i+1}/{args.realizations} completed',flush=True)
    except Exception as exc:
        rows.append(dict(status='case_failed',reason=f'{type(exc).__name__}: {exc}'))
    stage='finished'; finish()
# CODEX EDIT END 2026-10-16


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nx',type=int,default=NX)
    parser.add_argument('--ny',type=int,default=NY)
    parser.add_argument('--realizations',type=int,default=REALIZATIONS)
    parser.add_argument('--first-seed',type=int,default=FIRST_SEED)
    parser.add_argument('--cpa-grid',type=int,default=CPA_GRID)
    parser.add_argument('--chern-grid',type=int,default=CHERN_GRID)
    parser.add_argument('--method',choices=['schur','contour','sparse_contour'],default=PROJECTOR_METHOD)
    parser.add_argument('--batch-size',type=int,default=SPARSE_BATCH_SIZE)
    parser.add_argument('--workspace-mb',type=float,default=SPARSE_MAX_WORKSPACE_MB)
    parser.add_argument('--contour-max-points',type=int,default=CONTOUR_MAX_POINTS)
    parser.add_argument('--output-dir',type=Path,default=None)
    # CODEX EDIT 2026-10-16: optional named distribution for the sweep worker.
    parser.add_argument('--distribution-case',default=None)
    # CODEX EDIT: temporary minimal-output worker used by SweepChern.
    parser.add_argument('--compact',action='store_true')
    parser.add_argument('--no-show',action='store_true')
    args=parser.parse_args()
    if args.no_show:
        plt.switch_backend('Agg')
    if (args.batch_size < 1 or not np.isfinite(args.workspace_mb) or args.workspace_mb <= 0
            or args.contour_max_points < 2*CONTOUR_START_POINTS):
        parser.error('Need batch-size>=1, finite positive workspace-mb, and contour-max-points>=64')
    # CODEX EDIT BEGIN 2026-10-16: runtime-only density override, shared by both routes.
    # parameters.py on disk is NEVER edited. Each sweep case has its own process.
    # CODEX EDIT 2026-10-17: provenance also for the central default law.
    distribution_metadata = parameters.DISORDER_METADATA
    if args.distribution_case is not None:
        from DisorderSweepConfig import resolve_distribution
        pdf,bounds,grid_size,distribution_metadata = resolve_distribution(args.distribution_case)
        parameters.disorder_distribution = pdf
        parameters.DISORDER_BOUNDS = bounds
        parameters.DISORDER_GRID_SIZE = grid_size
        parameters.DISORDER_METADATA = distribution_metadata
    # CODEX EDIT END 2026-10-16
    if min(args.nx,args.ny)<3 or args.realizations<1 or min(args.cpa_grid,args.chern_grid)<4:
        parser.error('Need nx,ny>=3, at least one realization, and momentum grids>=4')
    if (not 0 < PLOT_RADIUS_FRACTION < 1 or PLOT_ROTATION_DEG not in ROTATIONS_DEG
            or (not args.compact and PLOT_RADIUS_FRACTION not in RADIUS_FRACTIONS)):
        raise ValueError('Plotted radius/rotation must be included in the region settings')
    # CODEX EDIT: existing detailed single-distribution output remains available.
    if args.compact:
        if args.output_dir is None: parser.error('--compact requires --output-dir')
        run_compact_case(args)
        return
    out=args.output_dir or Path(__file__).resolve().parent/'comparison_results'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=True)
    # Record source and settings so a later density edit cannot silently relabel this run.
    source=Path(parameters.__file__).read_bytes()
    (out/'parameters_used.py').write_bytes(source)
    # CODEX EDIT BEGIN 2026-10-16: record the actual override, not just base parameters.
    if distribution_metadata is not None:
        save_json(out/'distribution_case.json',distribution_metadata)
        config_source=Path(__file__).resolve().parent/'DisorderSweepConfig.py'
        (out/'DisorderSweepConfig_used.py').write_bytes(config_source.read_bytes())
    # CODEX EDIT END 2026-10-16
    settings=dict(nx=args.nx,ny=args.ny,realizations=args.realizations,first_seed=args.first_seed,
                  cpa_grid=args.cpa_grid,chern_grid=args.chern_grid,projector_method=args.method,
                  radius_fractions=RADIUS_FRACTIONS,rotations_deg=ROTATIONS_DEG,
                  plot_radius_fraction=PLOT_RADIUS_FRACTION,plot_rotation_deg=PLOT_ROTATION_DEG,
                  distribution_case=distribution_metadata,solver_options=solver_options(args),
                  parameters_sha256=hashlib.sha256(source).hexdigest(),
                  interpretation='Static z=0 effective-medium approximation vs finite open-region estimates; agreement is tested, not enforced.')
    save_json(out/'settings.json',settings)
    print('Solving CPA once for the current probability distribution...',flush=True)
    cpa=solve_cpa(bz_n=args.cpa_grid,verbose=True)
    save_json(out/'cpa_solution.json',cpa)
    print('Computing CPA bands and checking a finer momentum mesh...',flush=True)
    analysis=analyze_bands(cpa['kp_eff'],cpa['ka_eff'],n=args.chern_grid,verify_mesh=True)
    records=analysis['records']
    save_json(out/'cpa_bands.json',{k:v for k,v in analysis.items() if 'eigen' not in k})
    np.savez_compressed(out/'cpa_spectrum.npz',eigenvalues=analysis['eigenvalues'])
    selected={}; skipped=[]
    gap_floor=float(parameters.touch_threshold)
    for record in records:
        band=record['band_id']
        if record['status']!='ok':
            skipped.append(dict(band_id=band,reason=record['status']))
            continue
        try:
            if MANUAL_SELECTORS is None:
                sep,gap=automatic_separator(analysis['eigenvalues'],band,gap_floor,
                                            validation_values=analysis.get('coarse_eigenvalues'))
            else:
                if band not in MANUAL_SELECTORS:
                    skipped.append(dict(band_id=band,reason='Not requested by MANUAL_SELECTORS'))
                    continue
                sep,gap=MANUAL_SELECTORS[band],None
            sep=normalize_separator(sep)
            clearance=verify_selector(analysis['eigenvalues'],band,sep)
            if analysis.get('coarse_eigenvalues') is not None:
                clearance=min(clearance,verify_selector(analysis['coarse_eigenvalues'],band,sep))
            selected[band]=dict(separator=sep,sampled_separation_gap=gap,
                                sampled_cpa_boundary_clearance=clearance)
        except ValueError as exc:
            skipped.append(dict(band_id=band,reason=str(exc)))
    save_json(out/'selectors.json',dict(selected=selected,skipped=skipped))
    for entry in skipped: print('Skipping band',entry['band_id'],':',entry['reason'],flush=True)
    if not selected:
        raise RuntimeError(f'No valid isolated CPA bands available. See {out}/selectors.json')
    sampler=prepare_disorder_sampler()
    save_json(out/'sampling.json',sampler.metadata)
    check_clean_model()
    comparisons=[]; region_rows=[]
    fields=['realization','seed','band_id','status','cpa_chern','chern_real','chern_imag',
            'difference_real','region_real_min','region_real_max','region_imag_max_abs',
            'rank','boundary_clearance','idempotency','commutator','trace_error',
            'max_projector_error','contour_refinement_change','max_linear_solve_residual',
            'contour_nodes','max_lu_nnz','measured_lu_bytes','error']
    region_fields=['realization','seed','band_id','radius_fraction','radius','rotation_deg',
                   'sites_A','sites_B','sites_C','chern_real','chern_imag']
    for index in range(args.realizations):
        seed=args.first_seed+index
        realization=index+1
        print(f'Realization {realization}/{args.realizations}, seed={seed}',flush=True)
        sample_dir=out/f'realization_{realization:04d}_seed_{seed}'
        sample_dir.mkdir(exist_ok=True)
        try:
            sample=generate_realization(args.nx,args.ny,seed,'bond',sampler=sampler,
                                        output_dir=sample_dir if SAVE_MATRICES else None,
                                        check_model=False)
            matrix=sample['matrix']
            cache=None if args.method == 'sparse_contour' else prepare_schur(matrix)
        except Exception as exc:
            for band in selected:
                comparisons.append(dict(realization=realization,seed=seed,band_id=band,status='failed',error=str(exc)))
            (sample_dir/'error.txt').write_text(traceback.format_exc())
            save_table(out/'comparison.csv',comparisons,fields)
            continue
        for band,config in selected.items():
            cpa_value=next(r['chern'] for r in records if r['band_id']==band)
            base=dict(realization=realization,seed=seed,band_id=band,cpa_chern=cpa_value)
            try:
                result=compute_real_space_chern(matrix,sample['positions'],config['separator'],
                          method=args.method,radius_fractions=RADIUS_FRACTIONS,rotations=ROTATIONS_DEG,
                          schur_cache=cache,**solver_options(args))
                estimates=result['estimates']
                chosen=next(r for r in estimates if np.isclose(r['radius_fraction'],PLOT_RADIUS_FRACTION)
                            and np.isclose(r['rotation_deg'],PLOT_ROTATION_DEG))
                d=result['diagnostics']
                row=dict(**base,status='ok',chern_real=chosen['chern_real'],chern_imag=chosen['chern_imag'],
                         difference_real=chosen['chern_real']-cpa_value,
                         region_real_min=min(r['chern_real'] for r in estimates),
                         region_real_max=max(r['chern_real'] for r in estimates),
                         region_imag_max_abs=max(abs(r['chern_imag']) for r in estimates),
                         **diagnostic_columns(d))
                save_json(sample_dir/f'band_{band}_diagnostics.json',d)
                if result['eigenvalues'] is not None:
                    np.savez_compressed(sample_dir/f'band_{band}_selection.npz',
                                        eigenvalues=result['eigenvalues'],selected=result['selected'])
                comparisons.append(row)
                for r in estimates: region_rows.append(dict(**base,**r))
                print(f"  {band}: C={chosen['chern_real']:.6f}{chosen['chern_imag']:+.3e}j; CPA={cpa_value:.6g}",flush=True)
            except Exception as exc:
                comparisons.append(dict(**base,status='failed',error=str(exc)))
                (sample_dir/f'band_{band}_error.txt').write_text(traceback.format_exc())
                print(f'  Band {band} failed: {exc}',flush=True)
        save_table(out/'comparison.csv',comparisons,fields)
        save_table(out/'region_estimates.csv',region_rows,region_fields)
    comparison_plot(records,comparisons,list(selected),out,args.realizations)
    successful=[r for r in comparisons if r['status']=='ok']
    summary={}
    for band in selected:
        rows=[r for r in successful if r['band_id']==band]
        summary[band]=dict(successes=len(rows),failures=args.realizations-len(rows),
                          mean_real=np.mean([r['chern_real'] for r in rows]) if rows else None,
                          std_real=np.std([r['chern_real'] for r in rows],ddof=1) if len(rows)>1 else None,
                          mean_imag=np.mean([r['chern_imag'] for r in rows]) if rows else None)
    save_json(out/'ensemble_summary.json',summary)
    print(f'Comparison plot and numerical results: {out.resolve()}',flush=True)
    if not args.no_show: plt.show()
    plt.close('all')
    if not successful:
        raise RuntimeError('All real-space calculations failed; no comparison values are valid')


if __name__=='__main__':
    main()
# CODEX EDIT END
