"""Conservative finite-sample arithmetic for the independent continuous cell."""
from math import ceil, comb, exp, log, log1p, pi, sqrt

from scipy.stats import chi

from dpsqr.privacy import mu_from_eps_delta, rho_from_eps_delta


def rounded_chi_quantile(s, alpha):
    return ceil(1000 * chi.isf(alpha, df=s)) / 1000


def continuous_bounds(cfg):
    n, p = cfg["n"], cfg["p"]
    tau, epsilon, alpha = cfg["tau"], cfg["epsilon"], cfg["event_alpha"]
    beta = cfg["beta"]
    if tau != .5 or len(beta) != 3 or not all(coef > 0 for coef in beta):
        raise ValueError("The calibration arithmetic requires three positive median slopes.")
    r, eta, ridge = cfg["local_radius"], .4, .2
    h = (log(n * p) / n)**.25
    v = 1 + h**2
    steps = ceil(3 * log(n))
    phi0 = 1 / sqrt(2 * pi)
    phi1 = phi0 * exp(-.5)
    if cfg.get("delta_exponent", 1.1) != 1.1:
        raise ValueError("v1.2 calibration requires delta=n**(-1.1)")
    delta_stage = n**(-1.1) / 3
    mu = mu_from_eps_delta(epsilon / 6, delta_stage)
    rho_screen = rho_from_eps_delta(3 * epsilon / 4, delta_stage)
    rho_init = rho_from_eps_delta(epsilon / 16, delta_stage)
    norm_sq = sum(coef**2 for coef in beta)
    margin = min(phi0 * coef * sqrt(3) / 4 * exp(-(norm_sq - coef**2 / 2) / 2)
                 for coef in beta)

    def bernstein(var, bound, x):
        return sqrt(2 * var * x / n) + 2 * bound * x / (3 * n)

    result = []
    for s in cfg["s"]:
        candidates = comb(p - 3, s - 3)
        gamma = sqrt(s)
        bi = sqrt(s) / 6
        gap = sqrt(2e-8 / ridge)
        init_sd = (bi / (n * ridge) + 2 * gap) / sqrt(2 * rho_init)
        pilot_score = phi0 * sqrt(norm_sq) / 6
        pilot_z = log(2 * candidates * 9**s * 4951 / alpha)
        pilot_error = 4 / 3 * bernstein(1 / 144, bi, pilot_z) + 40 * bi * phi1 * .001
        initial_bound = (sqrt(norm_sq) + (pilot_score + pilot_error) / ridge + gap
                         + init_sd * rounded_chi_quantile(s, alpha))
        peel_scale = sqrt(2 * s / rho_screen) / n
        threshold = 2 * (2.5 / sqrt(n) + 1 / n + sqrt(log(4 * p / alpha) / (2 * n))
                         + peel_scale * log(2 * s * p / alpha))
        pop_l = phi0 / sqrt(v)
        kappa = 1 - 4 / 27 * (1 + .8 / s)
        curvature = kappa * pop_l * exp(-3 * r**2 / (2 * v * kappa))
        sample_z = log(2 * candidates * s * s / alpha)
        emp_l = phi0 / h * (1 + 6 * s * sqrt(sample_z / (2 * n)))
        mesh = .0002
        refit_z = log(2 * candidates * 9**s / alpha) + s * log1p(2 * initial_bound / mesh)
        sample_error = (4 / 3 * bernstein(1/4, gamma, refit_z) + (emp_l + pop_l) * mesh)
        refit_sd = gamma * sqrt(steps) / (n * mu)
        noise = refit_sd * rounded_chi_quantile(s, alpha / steps)
        disturbance = sample_error + noise

        def radial(distance):
            return kappa * phi0 * distance / sqrt(v + 3 * distance**2 / kappa)

        valid = (margin > threshold and eta * pop_l <= 1 and initial_bound >= r
                 and disturbance < curvature * r
                 and disturbance < (1 - eta * pop_l / 2) * radial(r))
        if not valid:
            raise ValueError(f"Configured continuous design fails a sufficient condition for s={s}.")
        distance = initial_bound
        first = 0 if distance <= r else None
        for step in range(1, steps + 1):
            inside = (1 - eta * curvature) * min(distance, r) + eta * disturbance
            outside = (distance - eta * ((1 - eta * pop_l / 2) * radial(distance) - disturbance)
                       if distance > r else 0.)
            distance = max(inside, outside)
            if first is None and distance <= r:
                first = step
        if first is None or first > cfg["entry_bounds"][str(s)]:
            raise ValueError(f"Configured entry step is too small for s={s}: {first}.")
        if distance > cfg["error_bounds"][str(s)]:
            raise ValueError(f"Configured error limit is too small for s={s}: {distance}.")
        result.append(dict(s=s, n=n, p=p, tau=tau, epsilon=epsilon, delta=n**(-1.1),
                           h=h, steps=steps, alpha=alpha, eta=eta, gamma=gamma,
                           pilot_score_bound=pilot_score, pilot_empirical_bound=pilot_error,
                           initial_gaussian_sd_upper=init_sd, refit_gaussian_sd=refit_sd,
                           screen_laplace_scale=peel_scale, rho_screen=rho_screen, rho_init=rho_init, mu_refit=mu,
                           empirical_lipschitz_upper=emp_l, population_lipschitz_upper=pop_l,
                           disturbance=disturbance, local_limit=curvature*r,
                           radial_limit=(1-eta*pop_l/2)*radial(r), initial_optimization_error=gap,
                            local_radius=r, support_count=candidates,
                           screening_gap_lower=margin, screening_threshold=threshold,
                           initial_distance_upper=initial_bound, weighted_cov_lower=kappa,
                           curvature_lower=curvature, empirical_score_bound=sample_error,
                           refit_noise_bound=noise, entry_upper=first,
                           error_upper=distance,
                           joint_probability_lower=1 - 6 * alpha))
    return result
