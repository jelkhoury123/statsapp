import numpy as np
import pytest

from src.bootstrap_lab import (
    Scenario,
    bootstrap_draws,
    bootstrap_se,
    bootstrap_slopes,
    build_scenario,
    coverage_experiment,
    ols_rows,
    percentile_ci,
    repeated_sampling,
    selection_counts,
    variance_profile,
)
from src.sampling_distributions import one_sample_standard_errors


@pytest.fixture(scope="module")
def population_arrays():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 10, 20_000)
    y = 40 + 5 * x + rng.normal(0, 8, x.size)
    return x, y


@pytest.mark.parametrize("pattern", ["edges", "middle", "fan"])
def test_variance_profile_is_normalised(population_arrays, pattern):
    x, _ = population_arrays
    h = variance_profile(x, pattern, 3.0)
    assert h.mean() == pytest.approx(1.0)
    assert (h > 0).all()
    assert np.allclose(variance_profile(x, pattern, 0.0), 1.0)


def test_flat_scenario_reproduces_observed_scores(population_arrays):
    x, y = population_arrays
    pop = build_scenario(x, y, Scenario(1.0, 0.0, "edges"))
    assert np.allclose(pop.y, y)


def test_heteroscedasticity_keeps_average_variance_and_slope(population_arrays):
    x, y = population_arrays
    flat = build_scenario(x, y, Scenario(1.0, 0.0, "edges"))
    het = build_scenario(x, y, Scenario(1.0, 3.0, "edges"))
    flat_res = flat.y - (flat.true_alpha + flat.true_beta * x)
    het_res = het.y - (het.true_alpha + het.true_beta * x)
    assert het_res.var() == pytest.approx(flat_res.var(), rel=0.05)
    assert het.true_beta == pytest.approx(flat.true_beta, abs=0.05)


def test_ols_rows_matches_one_sample_formula(population_arrays):
    x, y = population_arrays
    a, b, se = ols_rows(x[:60], y[:60])
    ref = one_sample_standard_errors(x[:60], y[:60])
    assert b[0] == pytest.approx(ref.beta)
    assert se[0] == pytest.approx(ref.se_beta)


def test_classical_se_misses_in_both_directions(population_arrays):
    x, y = population_arrays
    edges = repeated_sampling(build_scenario(x, y, Scenario(1.0, 3.0, "edges")), 50, 3000, 1)
    middle = repeated_sampling(build_scenario(x, y, Scenario(1.0, 3.0, "middle")), 50, 3000, 1)
    flat = repeated_sampling(build_scenario(x, y, Scenario(1.0, 0.0, "edges")), 50, 3000, 1)
    assert edges.typical_classical_se < 0.9 * edges.observed_se
    assert middle.typical_classical_se > 1.1 * middle.observed_se
    assert flat.typical_classical_se == pytest.approx(flat.observed_se, rel=0.08)


def test_pairs_bootstrap_keeps_rows_and_size():
    x = np.arange(10, dtype=float)
    y = 3 * x + 1  # exact line: every non-degenerate resample has slope 3
    rng = np.random.default_rng(1)
    _, betas, last = bootstrap_draws(x, y, 200, rng)
    assert last.size == x.size
    assert selection_counts(last, x.size).sum() == x.size
    finite = betas[np.isfinite(betas)]
    assert np.allclose(finite, 3.0)


def test_degenerate_resamples_are_dropped_safely():
    x = np.array([0.0, 0.0, 0.0, 1.0])
    y = np.array([1.0, 2.0, 3.0, 4.0])
    slopes = bootstrap_slopes(x, y, 500, np.random.default_rng(2))
    assert np.isnan(slopes).any()
    assert np.isfinite(bootstrap_se(slopes))
    low, high = percentile_ci(slopes, 0.95)
    assert low <= high


def test_bootstrap_se_tracks_repeated_sampling_under_heteroscedasticity(population_arrays):
    x, y = population_arrays
    pop = build_scenario(x, y, Scenario(1.0, 3.0, "edges"))
    truth = repeated_sampling(pop, 200, 3000, 3).observed_se
    rng = np.random.default_rng(4)
    boot = []
    for _ in range(30):
        idx = rng.choice(x.size, 200, replace=False)
        boot.append(bootstrap_se(bootstrap_slopes(pop.x[idx], pop.y[idx], 1000, rng)))
    assert np.mean(boot) == pytest.approx(truth, rel=0.12)


def test_coverage_rates_are_sensible(population_arrays):
    x, y = population_arrays
    flat = coverage_experiment(build_scenario(x, y, Scenario(1.0, 0.0, "edges")), 100, 200, 400, 0.95, 5)
    assert 0.88 <= flat.classical_rate <= 1.0
    assert 0.86 <= flat.bootstrap_rate <= 1.0
    het = coverage_experiment(build_scenario(x, y, Scenario(1.0, 5.0, "edges")), 100, 300, 400, 0.95, 6)
    assert het.bootstrap_rate > het.classical_rate


def test_theoretical_error_sd_shapes(population_arrays):
    x, y = population_arrays
    grid = np.array([0.5, 5.0, 9.5])
    flat = build_scenario(x, y, Scenario(1.0, 0.0, "edges")).error_sd(grid)
    edges = build_scenario(x, y, Scenario(1.0, 3.0, "edges")).error_sd(grid)
    middle = build_scenario(x, y, Scenario(1.0, 3.0, "middle")).error_sd(grid)
    assert np.allclose(flat, flat[0])
    assert edges[0] > edges[1] < edges[2]
    assert middle[0] < middle[1] > middle[2]
