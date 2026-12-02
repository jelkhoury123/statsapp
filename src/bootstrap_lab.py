"""Simulation engine for the Why Bootstrapping / Bootstrap / Confidence pages.

A *scenario* rebuilds the exam scores of the fixed 100k-student population
around its own OLS line:

    y_i = alpha + beta * x_i + noise * sqrt(h(x_i)) * r_i

where r_i is student i's population residual (so noise = 1 and a flat
profile reproduce the real exam scores exactly) and h(x) is a variance
profile normalised to average 1 over the population. Changing the
heteroscedasticity level therefore moves *where* the error variance sits
along X without changing its average size.

Every sample is a simple random sample of population rows (without
replacement). The "true" slope of a scenario is the OLS slope of its whole
population, so the simulator never hardcodes a statistical result.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from src.regression import fit_ols, fit_ols_many

PATTERNS: tuple[tuple[str, str], ...] = (
    ("edges", "Larger at extreme X"),
    ("middle", "Larger near mean X"),
    ("fan", "Grows with X"),
)
PATTERN_LABELS = dict(PATTERNS)


@dataclass(frozen=True)
class Scenario:
    noise: float
    level: float
    pattern: str


@dataclass(frozen=True)
class ScenarioPopulation:
    x: np.ndarray
    y: np.ndarray
    variance_weight: np.ndarray  # h(x_i), mean 1 over the population
    residual_sd: float  # SD of population residuals before scaling
    true_alpha: float
    true_beta: float
    noise: float = 1.0

    def error_sd(self, x_values: np.ndarray) -> np.ndarray:
        """Theoretical conditional error SD σ(x) = noise · σ_r · √h(x).

        The source residuals are homoscedastic (σ_r is constant across X),
        so σ(x) is the simulator's true error SD at x. h is interpolated
        from the population's own profile, so it uses the same normalisation.
        """
        order = np.argsort(self.x)
        h = np.interp(np.asarray(x_values, dtype=np.float64), self.x[order], self.variance_weight[order])
        return self.noise * self.residual_sd * np.sqrt(h)


def variance_profile(x: np.ndarray, pattern: str, level: float) -> np.ndarray:
    """Relative error variance h(x), normalised to mean 1 over ``x``."""
    values = np.asarray(x, dtype=np.float64)
    level = float(level)
    if level <= 0:
        return np.ones_like(values)
    sd = float(values.std()) or 1.0
    z = (values - float(values.mean())) / sd
    if pattern == "edges":
        raw = 1.0 + level * z * z
    elif pattern == "middle":
        raw = 1.0 / (1.0 + level * z * z)
    elif pattern == "fan":
        raw = np.exp(0.8 * level * z)
    else:
        raise ValueError(f"unknown heteroscedasticity pattern: {pattern}")
    return raw / float(raw.mean())


def build_scenario(
    hours: np.ndarray,
    scores: np.ndarray,
    scenario: Scenario,
) -> ScenarioPopulation:
    x = np.asarray(hours, dtype=np.float64)
    observed = np.asarray(scores, dtype=np.float64)
    base = fit_ols(x, observed)
    residual = observed - (base.alpha + base.beta * x)
    weight = variance_profile(x, scenario.pattern, scenario.level)
    y = base.alpha + base.beta * x + float(scenario.noise) * np.sqrt(weight) * residual
    truth = fit_ols(x, y)
    return ScenarioPopulation(
        x=x,
        y=y,
        variance_weight=weight,
        residual_sd=float(residual.std()),
        true_alpha=float(truth.alpha),
        true_beta=float(truth.beta),
        noise=float(scenario.noise),
    )


# ── vectorised OLS with classical standard errors ─────────────────────────


def ols_rows(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row-wise OLS: (alpha, beta, classical SE of beta). Degenerate rows are NaN."""
    x2 = np.atleast_2d(np.asarray(x, dtype=np.float64))
    y2 = np.atleast_2d(np.asarray(y, dtype=np.float64))
    alpha, beta = fit_ols_many(x2, y2)
    n = x2.shape[1]
    se = np.full(alpha.shape, np.nan)
    if n < 3:
        return alpha, beta, se
    xc = x2 - x2.mean(axis=1, keepdims=True)
    sxx = np.einsum("ij,ij->i", xc, xc)
    resid = y2 - (alpha[:, None] + beta[:, None] * x2)
    sse = np.einsum("ij,ij->i", resid, resid)
    ok = np.isfinite(beta) & (sxx > 0)
    se[ok] = np.sqrt(sse[ok] / (n - 2) / sxx[ok])
    return alpha, beta, se


def classical_ci(beta: np.ndarray, se: np.ndarray, n: int, level: float) -> tuple[np.ndarray, np.ndarray]:
    t = float(stats.t.ppf(0.5 + level / 2.0, df=max(int(n) - 2, 1)))
    return beta - t * se, beta + t * se


def conditional_slope_sd(x: np.ndarray, sigma2: np.ndarray) -> float:
    """sqrt( Σ (x_i − x̄)² σ_i² ) / S_xx — exact SD of β̂₁ given these x."""
    xc = np.asarray(x, dtype=np.float64) - float(np.mean(x))
    sxx = float(xc @ xc)
    if sxx <= 0:
        return float("nan")
    return float(np.sqrt(float((xc * xc) @ np.asarray(sigma2, dtype=np.float64))) / sxx)


# ── repeated population sampling ───────────────────────────────────────────


@dataclass(frozen=True)
class RepeatedSampling:
    betas: np.ndarray
    classical_ses: np.ndarray

    @property
    def observed_se(self) -> float:
        b = self.betas[np.isfinite(self.betas)]
        return float(np.std(b, ddof=1)) if b.size > 1 else float("nan")

    @property
    def typical_classical_se(self) -> float:
        """Root-mean-square classical SE across samples (what the formula reports on average)."""
        s = self.classical_ses[np.isfinite(self.classical_ses)]
        return float(np.sqrt(np.mean(s * s))) if s.size else float("nan")


def sample_indices(population_size: int, n: int, count: int, rng: np.random.Generator) -> np.ndarray:
    out = np.empty((int(count), int(n)), dtype=np.int64)
    for row in range(int(count)):
        out[row] = rng.choice(int(population_size), size=int(n), replace=False)
    return out


def repeated_sampling(pop: ScenarioPopulation, n: int, repetitions: int, seed: int) -> RepeatedSampling:
    rng = np.random.default_rng(int(seed))
    betas, ses = [], []
    for start in range(0, int(repetitions), 500):
        count = min(500, int(repetitions) - start)
        idx = sample_indices(pop.x.size, n, count, rng)
        _, b, s = ols_rows(pop.x[idx], pop.y[idx])
        betas.append(b)
        ses.append(s)
    return RepeatedSampling(np.concatenate(betas), np.concatenate(ses))


# ── pairs bootstrap ────────────────────────────────────────────────────────


def bootstrap_draws(
    x: np.ndarray,
    y: np.ndarray,
    count: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pairs bootstrap: resample whole (x_i, y_i) rows with replacement.

    Returns (alphas, betas, last_indices). Each replicate has the original
    sample size. Degenerate replicates (no spread in x) come back as NaN.
    """
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    n = int(xv.size)
    idx = rng.integers(0, n, size=(int(count), n))
    alphas, betas = fit_ols_many(xv[idx], yv[idx])
    return alphas, betas, idx[-1]


def bootstrap_slopes(x: np.ndarray, y: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    out = []
    for start in range(0, int(count), 1000):
        _, b, _ = bootstrap_draws(x, y, min(1000, int(count) - start), rng)
        out.append(b)
    return np.concatenate(out) if out else np.empty(0)


def bootstrap_se(slopes: np.ndarray) -> float:
    s = np.asarray(slopes, dtype=np.float64)
    s = s[np.isfinite(s)]
    return float(np.std(s, ddof=1)) if s.size > 1 else float("nan")


def percentile_ci(slopes: np.ndarray, level: float) -> tuple[float, float]:
    s = np.asarray(slopes, dtype=np.float64)
    s = s[np.isfinite(s)]
    if s.size < 2:
        return float("nan"), float("nan")
    tail = (1.0 - float(level)) / 2.0
    low, high = np.quantile(s, [tail, 1.0 - tail])
    return float(low), float(high)


def selection_counts(indices: np.ndarray, n: int) -> np.ndarray:
    return np.bincount(np.asarray(indices, dtype=np.int64), minlength=int(n))


# ── coverage experiment ────────────────────────────────────────────────────


@dataclass(frozen=True)
class CoverageResult:
    true_beta: float
    beta_hat: np.ndarray
    classical: np.ndarray  # shape (R, 2)
    bootstrap: np.ndarray  # shape (R, 2)

    @staticmethod
    def _rate(intervals: np.ndarray, truth: float) -> float:
        ok = np.isfinite(intervals).all(axis=1)
        if not ok.any():
            return float("nan")
        hit = (intervals[ok, 0] <= truth) & (truth <= intervals[ok, 1])
        return float(hit.mean())

    @property
    def classical_rate(self) -> float:
        return self._rate(self.classical, self.true_beta)

    @property
    def bootstrap_rate(self) -> float:
        return self._rate(self.bootstrap, self.true_beta)


def coverage_experiment(
    pop: ScenarioPopulation,
    n: int,
    samples: int,
    resamples: int,
    level: float,
    seed: int,
) -> CoverageResult:
    rng = np.random.default_rng(int(seed))
    idx = sample_indices(pop.x.size, n, samples, rng)
    xs, ys = pop.x[idx], pop.y[idx]
    _, beta, se = ols_rows(xs, ys)
    low, high = classical_ci(beta, se, n, level)
    boot = np.full((int(samples), 2), np.nan)
    for row in range(int(samples)):
        boot[row] = percentile_ci(bootstrap_slopes(xs[row], ys[row], resamples, rng), level)
    return CoverageResult(
        true_beta=pop.true_beta,
        beta_hat=beta,
        classical=np.column_stack([low, high]),
        bootstrap=boot,
    )
