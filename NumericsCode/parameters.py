import numpy as np
import math

N = 20
'''number of grids along an axis, so the total number of grids for numerical integration
is N*N'''

a1 = np.array([1.0, 0.0])
a2 = np.array([-0.5, np.sqrt(3) / 2])
a3 = np.array([-0.5, -np.sqrt(3) / 2])
"""bond vectors"""

touch_threshold=0.01
"""how small does the difference in 
eigenvalues at the same location 
but in different bands
have to be for the program
to consider the bands to touch?"""

A1 = a1 - a3
A2 = a2 - a3
"""lattice vectors"""

A = np.column_stack((A1, A2))

B = 2 * np.pi * np.linalg.inv(A).T

b1 = B[:, 0]
b2 = B[:, 1]
"""reciprocal lattice vectors"""

v0=(2*np.pi)**2/(abs(b1[0] * b2[1] - b1[1] * b2[0]))

k_nnn=3

# CODEX EDIT BEGIN 2026-10-17: central disorder registry and transformations.
import re
from types import SimpleNamespace
def make_disorder_density(mean_p, variance_p, mean_a, variance_a,
                          kp_floor=1.0, tail_sigma=6.0):
    """
    Independent couplings:
        kp = kp_floor + exp(Z),  Z Gaussian
        ka = Gaussian(mean_a, variance_a)

    mean_p and variance_p are the desired moments of kp itself,
    NOT of its logarithm. Moments refer to the untruncated density.
    """
    values = [mean_p, variance_p, mean_a, variance_a,
              kp_floor, tail_sigma]
    if not np.isfinite(values).all():
        raise ValueError("All distribution settings must be finite.")
    if kp_floor <= 0 or mean_p <= kp_floor:
        raise ValueError("Require mean_p > kp_floor > 0.")
    if variance_p <= 0 or variance_a <= 0 or tail_sigma <= 0:
        raise ValueError("Variances and tail_sigma must be positive.")

    shifted_mean = mean_p - kp_floor
    log_variance = math.log1p(variance_p / shifted_mean**2)
    log_std = math.sqrt(log_variance)
    log_mean = math.log(shifted_mean) - 0.5 * log_variance
    active_std = math.sqrt(variance_a)

    def density(k):
        kp, ka = float(k[0]), float(k[1])
        if not math.isfinite(kp) or not math.isfinite(ka):
            return 0.0
        if kp <= kp_floor:
            return 0.0

        y = kp - kp_floor
        zp = (math.log(y) - log_mean) / log_std
        za = (ka - mean_a) / active_std

        # Evaluate the product in log form.
        log_pdf = (
            -math.log(2.0 * math.pi)
            -math.log(log_std)
            -math.log(active_std)
            -math.log(y)
            -0.5 * (zp*zp + za*za)
        )
        return math.exp(log_pdf)

    # Numerical integration/sampling bounds; do not clamp active values at zero.
    bounds = (
        (
            kp_floor + math.exp(log_mean - tail_sigma * log_std),
            kp_floor + math.exp(log_mean + tail_sigma * log_std),
        ),
        (
            mean_a - tail_sigma * active_std,
            mean_a + tail_sigma * active_std,
        ),
    )
    return density, bounds


SETTINGS = [
    (100., 100., 0.25),
    (100.,  30., 4.),
    (100.,   5., 25.),
    (100.,   0., 100.),
    ( 50., 100., 400.),
    ( 20.,  60., 900.),
    (100.,-100., 2500.),
]
FAMILIES = [
    'independent_gaussian', 'gaussian_corr_positive', 'gaussian_corr_negative',
    'bimodal_correlated', 'bimodal_anticorrelated',
    'independent_bimodal_marginals', 'uniform',
]
FAMILY_LABELS = {
    'independent_gaussian': 'Independent Gaussian',
    'gaussian_corr_positive': 'Gaussian: input correlation +0.75',
    'gaussian_corr_negative': 'Gaussian: input correlation -0.75',
    'bimodal_correlated': 'Bimodal: input correlation +0.75',
    'bimodal_anticorrelated': 'Bimodal: input correlation -0.75',
    'independent_bimodal_marginals': 'Independent bimodal marginals',
    'uniform': 'Independent uniform',
}


def make_case(distribution_type, index, mean_p, mean_a, variance):
    """Reuse existing PDF factories; match marginal variance across all families.

    Mixture: component variance v/4 + squared offset 3v/4 = total variance v.
    Gaussian and mixture cutoffs cover eight relevant standard deviations.
    Reported means/variances refer to the analytic density before tiny tail truncation.
    """
    if not np.isfinite([mean_p,mean_a,variance]).all() or variance <= 0:
        raise ValueError('Means must be finite and variance positive.')
    sigma=math.sqrt(variance); means=[mean_p,mean_a]
    rho=0.75 if distribution_type in ('gaussian_corr_positive','bimodal_correlated') else (
        -0.75 if distribution_type in ('gaussian_corr_negative','bimodal_anticorrelated') else 0.)
    case=dict(name=f'{distribution_type}_s{index:02d}', distribution_type=distribution_type,
              setting_id=index, mean=means, variance_kp=variance, variance_ka=variance,
              correlation=rho, grid_size=401)
    if distribution_type.startswith('gaussian') or distribution_type=='independent_gaussian':
        case.update(family='gaussian',std=[sigma,sigma],rho=rho,
                    bounds=[[mu-8*sigma,mu+8*sigma] for mu in means])
    elif distribution_type.startswith('bimodal') or distribution_type=='independent_bimodal_marginals':
        width=sigma/2; offset=math.sqrt(3)*sigma/2
        signs=([(-1,-1),(1,1)] if distribution_type=='bimodal_correlated' else
               [(-1,1),(1,-1)] if distribution_type=='bimodal_anticorrelated' else
               [(-1,-1),(-1,1),(1,-1),(1,1)])
        case.update(family='mixture',
                    components=[dict(weight=1/len(signs),mean=[mean_p+i*offset,mean_a+j*offset],
                                     std=[width,width],rho=0.) for i,j in signs],
                    bounds=[[mu-offset-8*width,mu+offset+8*width] for mu in means])
    elif distribution_type=='uniform':
        halfwidth=math.sqrt(3)*sigma
        case.update(family='uniform',bounds=[[mu-halfwidth,mu+halfwidth] for mu in means])
    else:
        raise ValueError(f'Unknown distribution type {distribution_type}')
    return case


DISTRIBUTION_CANDIDATES = [make_case(family,i,*setting)
                 for family in FAMILIES for i,setting in enumerate(SETTINGS,1)]
# CODEX EDIT END: broad sweep; existing density implementations below are retained.

CUSTOM_DENSITIES = {}


def case_names():
    names = [case.get('name') for case in DISTRIBUTION_CANDIDATES]
    if (not names or any(not isinstance(n,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*',n)
                         for n in names) or len(set(names)) != len(names)):
        raise ValueError('Case names must be unique safe names containing letters, digits, _ or -.')
    return names


def gaussian_density(mean, std, rho=0.):
    """Joint Gaussian; rho controls correlation between passive/active springs."""
    mean,std = np.asarray(mean,float),np.asarray(std,float)
    rho = float(rho)
    if (mean.shape != (2,) or std.shape != (2,) or not np.isfinite(mean).all()
            or not np.isfinite(std).all() or np.any(std<=0) or not -1<rho<1):
        raise ValueError('Need two finite means, positive standard deviations and -1<rho<1.')
    normalizer = 2*math.pi*std[0]*std[1]*math.sqrt(1-rho*rho)
    def pdf(k):
        x,y = (np.asarray(k)-mean)/std
        return math.exp(-(x*x-2*rho*x*y+y*y)/(2*(1-rho*rho)))/normalizer
    return pdf


# USER SETTINGS. All strengths/scales are in the same units as kp.
PASSIVE_TRANSFORM = 'auto'  # 'auto', 'always', or 'none'
KP_FLOOR = 1.0
SOFTPLUS_SCALE = 50.0
MOMENT_TOLERANCE = 2e-5
# Named sweep case or 'default'. The default retains the previous lognormal law.
ACTIVE_DISTRIBUTION = 'default'
DEFAULT_DISTRIBUTION = dict(
    name='default', family='shifted_lognormal', mean=[100.,100.],
    variance_kp=1., variance_ka=1., kp_floor=1., grid_size=401,
    distribution_type='shifted_lognormal', setting_id=0,
)
FAMILY_LABELS['shifted_lognormal'] = 'Shifted-lognormal passive / Gaussian active'
# Custom density entries require density_name, finite numerical bounds, and
# passive_support=[lower,upper] for the FULL law (infinities are allowed).
# Put functions in CUSTOM_DENSITIES. No sampling-based support guessing is used.


def _candidate(spec):
    family = spec['family']
    if family == 'shifted_lognormal':
        floor = spec.get('kp_floor', KP_FLOOR)
        pdf, bounds = make_disorder_density(*(
            spec['mean'][0], spec['variance_kp'], spec['mean'][1],
            spec['variance_ka']), kp_floor=floor)
        return pdf, np.asarray(bounds,float), (floor, np.inf)
    bounds = np.asarray(spec['bounds'],float)
    if family == 'gaussian':
        pdf = gaussian_density(spec['mean'],spec['std'],spec.get('rho',0.))
        support = (-np.inf,np.inf)
    elif family == 'mixture':
        weights=np.asarray([c['weight'] for c in spec['components']],float)
        if not len(weights) or not np.isfinite(weights).all() or (weights<0).any() or weights.sum()<=0:
            raise ValueError('Invalid mixture weights.')
        weights=weights/weights.sum()
        components=[gaussian_density(c['mean'],c['std'],c.get('rho',0.))
                    for c in spec['components']]
        def pdf(k):
            return sum(w*f(k) for w,f in zip(weights,components))
        support=(-np.inf,np.inf)
    elif family == 'uniform':
        def pdf(k):
            return (1./np.prod(bounds[:,1]-bounds[:,0])
                    if np.all((np.asarray(k)>=bounds[:,0]) & (np.asarray(k)<=bounds[:,1])) else 0.)
        support=tuple(bounds[0])
    elif family == 'custom':
        pdf=CUSTOM_DENSITIES[spec['density_name']]
        support=tuple(spec['passive_support'])
    else:
        raise ValueError(f'Unknown family: {family}')
    return pdf,bounds,support


def get_disorder_distribution(family=None, settings=None, passive_transform=None):
    """Return density/bounds/mean/covariance/metadata for the SAME numerical law.

    Pass a named case, or a base family plus a complete specification dictionary.
    Moments use quadrature in original coordinates, including conditioning on
    the numerical bounds. The CPA still integrates the full transformed density.
    Gaussian laws have negative support regardless of their finite cutoff.
    """
    import copy
    if settings is not None:
        spec=copy.deepcopy(settings)
        if family is not None: spec['family']=family
    else:
        name=ACTIVE_DISTRIBUTION if family is None else family
        choices=[DEFAULT_DISTRIBUTION]+DISTRIBUTION_CANDIDATES
        matches=[s for s in choices if s['name']==name]
        if not matches: raise ValueError(f'Unknown disorder case: {name}')
        spec=copy.deepcopy(matches[0])
    pdf,bounds,support=_candidate(spec)
    if bounds.shape!=(2,2) or not np.isfinite(bounds).all() or (bounds[:,1]<=bounds[:,0]).any():
        raise ValueError('Need two finite increasing numerical intervals.')
    if len(support)!=2 or np.isnan(support).any() or support[1]<=support[0]:
        raise ValueError('Declare valid passive support of the full candidate law.')
    mode=PASSIVE_TRANSFORM if passive_transform is None else passive_transform
    if mode not in ('auto','always','none'): raise ValueError('Unknown transform mode.')
    transform=mode=='always' or (mode=='auto' and support[0]<0)
    if KP_FLOOR<=0 or SOFTPLUS_SCALE<=0 or not np.isfinite([KP_FLOOR,SOFTPLUS_SCALE]).all():
        raise ValueError('Floor and softplus scale must be finite and positive.')
    floor,scale=KP_FLOOR,SOFTPLUS_SCALE
    def forward(x):
        return floor+scale*np.logaddexp(0.,np.asarray(x)/scale) if transform else np.asarray(x)
    output_bounds=bounds.copy()
    output_bounds[0]=forward(bounds[0])
    if transform and (output_bounds[0,0]<=floor or output_bounds[0,1]<=output_bounds[0,0]):
        raise ValueError('Softplus bounds collapse at floating-point precision; increase its scale.')

    def moments(order):
        nodes,weights=np.polynomial.legendre.leggauss(order)
        axes=[(lo+hi)/2+(hi-lo)*nodes/2 for lo,hi in bounds]
        w=np.outer(weights,weights)*np.prod(bounds[:,1]-bounds[:,0])/4
        d=np.array([[pdf([x,a]) for a in axes[1]] for x in axes[0]])
        if not np.isfinite(d).all() or (d<0).any(): raise ValueError('Invalid density values.')
        w=w*d; mass=w.sum()
        if not np.isfinite(mass) or mass<=0: raise ValueError('No resolved probability in bounds.')
        w=w/mass; x=forward(axes[0])[:,None]; a=axes[1][None,:]
        mean=np.array([(w*x).sum(),(w*a).sum()])
        dx=x-mean[0]; da=a-mean[1]
        covariance=np.array([[(w*dx*dx).sum(),(w*dx*da).sum()],
                             [(w*dx*da).sum(),(w*da*da).sum()]])
        return mass,mean,covariance
    low=moments(80); mass,mean,covariance=moments(160)
    error=max(abs(mass-low[0])/max(mass,1e-300),
              np.max(abs(mean-low[1])/(1+abs(mean))),
              np.max(abs(covariance-low[2])/(1+abs(covariance))))
    if error>MOMENT_TOLERANCE:
        raise ValueError(f'Distribution moment quadrature unresolved (relative change {error:g}); refine quadrature/bounds.')

    def density(k):
        kp,ka=map(float,k)
        if not np.isfinite([kp,ka]).all(): return 0.
        if transform:
            if kp<=floor: return 0.
            y=(kp-floor)/scale
            # log(expm1(y)) = y + log(1-exp(-y)); stable for small/large y.
            factor=-math.expm1(-y)
            x=scale*(y+math.log(factor))
            # Round-trip error at bounded uniform endpoints must not erase density.
            if output_bounds[0,0] <= kp <= output_bounds[0,1]:
                x=min(max(x,bounds[0,0]),bounds[0,1])
            return float(pdf([x,ka])/factor/mass)
        return float(pdf([kp,ka])/mass)
    # Density callable is smooth when the candidate is smooth; bounds specify
    # numerical conditioning. Uniform candidates retain their original edges.
    meta=copy.deepcopy(spec)
    meta.update(input_definition=copy.deepcopy(spec), mean=mean.tolist(),
        variance_kp=float(covariance[0,0]),variance_ka=float(covariance[1,1]),
        covariance=covariance.tolist(),
        correlation=float(covariance[0,1]/np.sqrt(covariance[0,0]*covariance[1,1])),
        bounds=output_bounds.tolist(),input_bounds=bounds.tolist(),
        passive_support=[str(v) if not np.isfinite(v) else float(v) for v in support],
        transform_mode=mode,transform_applied='softplus' if transform else 'none',
        kp_floor=floor,softplus_scale=scale,conditioning_mass=float(mass),
        moment_quadrature_error=float(error),
        interpretation='Moments of transformed density conditioned on numerical bounds.')
    grid=spec.get('grid_size',401)
    if int(grid)!=grid or grid<3: raise ValueError('grid_size must be an integer >=3.')
    return SimpleNamespace(density=density,bounds=output_bounds,mean=mean,
                           covariance=covariance,metadata=meta,grid_size=int(grid))


_default_disorder=get_disorder_distribution()
disorder_distribution=_default_disorder.density
DISORDER_BOUNDS=_default_disorder.bounds
DISORDER_GRID_SIZE=_default_disorder.grid_size
DISORDER_METADATA=_default_disorder.metadata

# CODEX EDIT END 2026-10-17

def D_NNN(qx, qy, k_nnn):
    q = np.array([qx, qy])
    block = np.zeros((2, 2), dtype=float)

    for delta in (A1, A2, A2 - A1):
        direction = delta / np.linalg.norm(delta)
        phase = np.dot(q, delta)

        block -= (
            4 * k_nnn * np.sin(phase / 2)**2
            * np.outer(direction, direction)
        )

    result = np.zeros((4, 4), dtype=complex)
    result[:2, :2] = block
    result[2:, 2:] = block
    return result

def D(qx, qy, kp, ka, k_nnn):
    sqrt3 = np.sqrt(3)

    c = np.cos(sqrt3 * qy / 2)
    s = np.sin(sqrt3 * qy / 2)

    e_y = np.exp(1j * sqrt3 * qy)
    e_mix = np.exp(0.5j * (3 * qx + sqrt3 * qy))
    e_minus = np.exp(-0.5j * (qx + sqrt3 * qy))

    return D_NNN(qx,qy,k_nnn)+np.array([

        # Row 1
        [
            -3 * kp / 2,

            3 * ka / 2,

            (1 / 4) * e_minus * (
                    sqrt3 * (-1 + e_y) * ka
                    + (1 + e_y + 4 * e_mix) * kp
            ),

            -(1 / 2) * np.exp(-0.5j * qx) * (
                    3 * ka * c
                    + 1j * sqrt3 * kp * s
            )
        ],

        # Row 2
        [
            -3 * ka / 2,

            -3 * kp / 2,

            (1 / 4) * e_minus * (
                    (1 + e_y + 4 * e_mix) * ka
                    - sqrt3 * (-1 + e_y) * kp
            ),

            (1 / 4) * e_minus * (
                    sqrt3 * ka
                    + 3 * kp
                    + e_y * (-sqrt3 * ka + 3 * kp)
            )
        ],

        # Row 3
        [
            np.exp(-1j * qx) * kp
            + (1 / 2) * np.exp(0.5j * qx) * (
                    kp * c
                    - 1j * sqrt3 * ka * s
            ),

            (1 / 2) * np.exp(0.5j * qx) * (
                    -3 * ka * c
                    + 1j * sqrt3 * kp * s
            ),

            -3 * kp / 2,

            3 * ka / 2
        ],

        # Row 4
        [
            np.exp(-1j * qx) * ka
            + (1 / 2) * np.exp(0.5j * qx) * (
                    ka * c
                    + 1j * sqrt3 * kp * s
            ),

            (1 / 2) * np.exp(0.5j * qx) * (
                    3 * kp * c
                    + 1j * sqrt3 * ka * s
            ),

            -3 * ka / 2,

            -3 * kp / 2
        ]

    ], dtype=complex)
