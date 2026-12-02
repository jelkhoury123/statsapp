"""Sampling & Uncertainty pages 4–6: Why Bootstrapping? · Bootstrap Sampling ·
Confidence Intervals. Statistics live in ``src.bootstrap_lab``; this module is
only Streamlit/Plotly presentation and session state.

Shared state (``st.session_state``):
- ``bs_cfg``     scenario settings shared by the three pages (n, noise, level, pattern)
- ``bs_sample``  the fixed original sample, stored as population row indices
- ``bs_boot``    the progressive bootstrap experiment (keyed by a token)
- ``bs_ci_*``    cached CI-page bootstrap and coverage results (keyed by token)
Any result whose token no longer matches the current sample/scenario is stale
and is discarded.
"""

from __future__ import annotations

import time
import zlib

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.bootstrap_lab import (
    PATTERN_LABELS,
    PATTERNS,
    Scenario,
    bootstrap_draws,
    bootstrap_se,
    bootstrap_slopes,
    build_scenario,
    classical_ci,
    conditional_slope_sd,
    coverage_experiment,
    ols_rows,
    percentile_ci,
    repeated_sampling,
    selection_counts,
)
from src.charts import BLUE, BLUE_POINT, FONT, GREY, INK, MUTED, ORANGE, GRID

PLOTLY_CONFIG = {"displaylogo": False, "responsive": True, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}
GREEN = "#16A34A"
RED = "#DC2626"
BS_SAMPLE_SIZES = [20, 30, 50, 100, 200, 500]
REPEATED_R = 2000
REPEATED_SEED = 20261202
CHART_H = 430
B_HAT = "β̂₁"


# ── shared state ───────────────────────────────────────────────────────────


def _cfg() -> dict:
    if "bs_cfg" not in st.session_state:
        st.session_state.bs_cfg = {"n": 50, "noise": 1.0, "level": 0.0, "pattern": "edges"}
    return st.session_state.bs_cfg


def _rng() -> np.random.Generator:
    if "bs_rng" not in st.session_state:
        st.session_state.bs_rng = np.random.default_rng(REPEATED_SEED + 1)
    return st.session_state.bs_rng


def _copy_to_cfg(widget_key: str, cfg_key: str) -> None:
    _cfg()[cfg_key] = st.session_state[widget_key]


def _cfg_widget(widget, label: str, cfg_key: str, page: str, **kwargs):
    """A widget bound to ``bs_cfg[cfg_key]`` so all three pages share one value."""
    key = f"bs_{page}_{cfg_key}"
    st.session_state[key] = _cfg()[cfg_key]
    return widget(label, key=key, on_change=_copy_to_cfg, args=(key, cfg_key), **kwargs)


def _scenario() -> Scenario:
    cfg = _cfg()
    return Scenario(float(cfg["noise"]), float(cfg["level"]), str(cfg["pattern"]))


@st.cache_resource(max_entries=16, show_spinner=False)
def _scenario_population(_population, sha: str, scenario: Scenario):
    del sha
    return build_scenario(_population.hours_studied, _population.exam_score, scenario)


@st.cache_resource(max_entries=32, show_spinner=False)
def _repeated(_pop, sha: str, scenario: Scenario, n: int):
    del sha, scenario
    return repeated_sampling(_pop, int(n), REPEATED_R, REPEATED_SEED + int(n))


def _pop(population):
    return _scenario_population(population, population.sha256, _scenario())


def _draw_original(population) -> None:
    n = int(_cfg()["n"])
    idx = _rng().choice(int(population.n), size=n, replace=False)
    st.session_state.bs_sample = {"n": n, "idx": np.asarray(idx, dtype=np.int64)}


def _sample_idx(population) -> np.ndarray:
    sample = st.session_state.get("bs_sample")
    if sample is None or sample["n"] != int(_cfg()["n"]):
        _draw_original(population)
        sample = st.session_state.bs_sample
    return sample["idx"]


def _token(population, idx: np.ndarray) -> tuple:
    s = _scenario()
    return (population.sha256, s.noise, s.level, s.pattern, int(idx.size), zlib.crc32(idx.tobytes()))


def _scenario_controls(page: str, population, *, draw_label: str = "Draw another sample") -> bool:
    row = st.container(horizontal=True, vertical_alignment="bottom", gap="small", wrap=True)
    with row:
        _cfg_widget(st.select_slider, "Sample size (n)", "n", page, options=BS_SAMPLE_SIZES, width=200)
        _cfg_widget(
            st.select_slider,
            "Residual noise",
            "noise",
            page,
            options=[0.5, 0.75, 1.0, 1.25, 1.5, 2.0],
            format_func=lambda v: f"×{v:g}",
            width=180,
        )
        _cfg_widget(
            st.select_slider,
            "Heteroscedasticity level",
            "level",
            page,
            options=[0.0, 0.5, 1.0, 2.0, 3.0, 5.0],
            format_func=lambda v: "0 (constant)" if v == 0 else f"{v:g}",
            width=200,
        )
        _cfg_widget(
            st.selectbox,
            "Where is the extra variance?",
            "pattern",
            page,
            options=[k for k, _ in PATTERNS],
            format_func=lambda k: PATTERN_LABELS[k],
            disabled=float(_cfg()["level"]) == 0.0,
            width=200,
        )
        redraw = st.button(draw_label, key=f"bs_{page}_draw", width="content")
    if redraw:
        _draw_original(population)
    return redraw


def _num(v, d: int = 3) -> str:
    return "—" if v is None or not np.isfinite(v) else f"{v:.{d}f}"


def _layout(fig: go.Figure, *, title: str, x_title: str, y_title: str, height: int = CHART_H) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        title=dict(text=title, x=0, xanchor="left", font=dict(size=15, color=INK)),
        margin=dict(l=52, r=14, t=48, b=44),
        font=dict(family=FONT, color=INK, size=12),
        paper_bgcolor="white",
        plot_bgcolor="white",
        hoverlabel=dict(bgcolor="white", font_size=12, font_family=FONT),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=1, xanchor="right", font=dict(size=11)),
    )
    fig.update_xaxes(title_text=x_title, gridcolor=GRID, zeroline=False)
    fig.update_yaxes(title_text=y_title, gridcolor=GRID, zeroline=False)
    return fig


def _common_edges(arrays, centers, se_ref: float, bins: int = 50) -> np.ndarray:
    """Shared bins (same width for every series) spanning ±4.5 SE around each centre and all data."""
    se_ref = se_ref if np.isfinite(se_ref) and se_ref > 0 else 1.0
    width = 9.0 * se_ref / bins
    lows = [c - 4.5 * se_ref for c in centers]
    highs = [c + 4.5 * se_ref for c in centers]
    for a in arrays:
        a = a[np.isfinite(a)]
        if a.size:
            lows.append(float(a.min()))
            highs.append(float(a.max()))
    left = np.floor(min(lows) / width) * width
    right = np.ceil(max(highs) / width) * width
    count = max(int(round((right - left) / width)), 1)
    return left + width * np.arange(count + 1)


def _hist_bars(values, edges, *, density: bool, name: str, color: str, opacity: float = 1.0) -> go.Bar:
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    counts, _ = np.histogram(v, bins=edges)
    width = float(edges[1] - edges[0])
    y = counts / (max(v.size, 1) * width) if density else counts
    return go.Bar(
        x=(edges[:-1] + edges[1:]) / 2,
        y=y,
        width=width * 0.92,
        name=name,
        marker=dict(color=color, line=dict(width=0)),
        opacity=opacity,
        hovertemplate=f"{name}<br>%{{x:.3f}}<br>{'Density' if density else 'Count'} %{{y:.2f}}<extra></extra>",
    )


def _md(html: str) -> None:
    st.markdown(html, unsafe_allow_html=True)


def _sample_scatter(x, y, alpha, beta, *, title: str, residuals: bool = True) -> go.Figure:
    fig = go.Figure()
    if residuals and np.isfinite(beta):
        fitted = alpha + beta * x
        ys = np.column_stack([y, fitted, np.full_like(y, np.nan)]).ravel()
        xs = np.column_stack([x, x, np.full_like(x, np.nan)]).ravel()
        fig.add_trace(
            go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#94A3B8", width=1), hoverinfo="skip", name="Residuals")
        )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="markers",
            marker=dict(color=BLUE_POINT, size=7, line=dict(color="white", width=0.6)),
            name="Sample",
            hovertemplate="Hours %{x:.2f}<br>Score %{y:.1f}<extra></extra>",
        )
    )
    if np.isfinite(beta):
        gx = np.array([0.0, 10.0])
        fig.add_trace(go.Scatter(x=gx, y=alpha + beta * gx, mode="lines", line=dict(color=BLUE, width=2.6), name="Fitted line"))
    _layout(fig, title=title, x_title="Hours studied (x)", y_title="Exam score (y)")
    fig.update_xaxes(range=[0, 10])
    return fig


# ── Page 4: Why Bootstrapping? ─────────────────────────────────────────────


@st.fragment
def render_why_bootstrapping(population) -> None:
    _md(
        '<p class="dist-intro">When can the classical standard-error formula be trusted?</p>'
        '<p class="dist-note-line">The formula SE(β̂₁) = s / √S<sub>xx</sub> uses one number, s, for the '
        "residual scatter of <i>every</i> observation. That is only justified if the errors have the same "
        "variance at every value of X — <b>homoscedasticity</b>:</p>"
    )
    c1, c2 = st.columns(2)
    with c1:
        st.latex(r"\text{Homoscedasticity:}\quad \operatorname{Var}(\varepsilon_i\mid X_i)=\sigma^2")
    with c2:
        st.latex(r"\text{Heteroscedasticity:}\quad \operatorname{Var}(\varepsilon_i\mid X_i)=\sigma_i^2")
    _md(
        '<p class="dist-hint">The simulator keeps the Students population\'s regression line and its residuals, '
        "then redistributes the residual variance along X. The <b>average</b> error variance stays the same at "
        "every level, so only <b>where</b> the noise sits changes.</p>"
    )
    _scenario_controls("why", population)
    pop = _pop(population)
    idx = _sample_idx(population)
    x, y = pop.x[idx], pop.y[idx]
    n = int(idx.size)
    a, b, se = ols_rows(x, y)
    alpha, beta, se_classical = float(a[0]), float(b[0]), float(se[0])
    rep = _repeated(pop, population.sha256, _scenario(), n)

    left, mid = st.columns(2, gap="medium")
    with left:
        st.plotly_chart(
            _sample_scatter(x, y, alpha, beta, title="One sample with its fitted line and residuals"),
            width="stretch", config=PLOTLY_CONFIG, key="bs_why_scatter",
        )
    with mid:
        fitted = alpha + beta * x
        resid = y - fitted
        fig = go.Figure(
            go.Scatter(
                x=fitted, y=resid, mode="markers",
                marker=dict(color=BLUE_POINT, size=7, line=dict(color="white", width=0.6)),
                hovertemplate="Fitted %{x:.1f}<br>Residual %{y:.1f}<extra></extra>", name="Residuals",
            )
        )
        fig.add_hline(y=0, line_color=GREY, line_dash="dash")
        lim = 4.0 * float(_cfg()["noise"]) * pop.residual_sd * float(np.sqrt(pop.variance_weight.max()))
        _layout(fig, title="Residuals versus fitted values", x_title="Fitted value ŷ", y_title="Residual e = y − ŷ")
        fig.update_yaxes(range=[-lim, lim])
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, key="bs_why_resid")

    hist_col, read_col = st.columns([1.15, 1], gap="medium")
    with hist_col:
        betas = rep.betas
        observed = rep.observed_se
        edges = _common_edges([betas], [pop.true_beta], max(observed, rep.typical_classical_se))
        fig = go.Figure(_hist_bars(betas, edges, density=False, name="Repeated samples", color=GREY))
        fig.add_vline(x=pop.true_beta, line_color=ORANGE, line_width=2.4)
        fig.add_vline(x=beta, line_color=BLUE, line_width=2, line_dash="dash")
        _layout(fig, title=f"Sampling distribution of {B_HAT} ({REPEATED_R:,} population samples, n = {n})",
                x_title=f"Estimated slope {B_HAT}", y_title="Frequency", height=360)
        fig.update_layout(showlegend=False, bargap=0)
        st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, key="bs_why_hist")
        _md(
            '<p class="dist-stat"><span class="pop">True β₁ (population) '
            f"{pop.true_beta:.3f}</span><span>Mean {B_HAT} {_num(float(np.nanmean(betas)))}</span>"
            f'<span class="est">This sample {_num(beta)}</span></p>'
        )
    with read_col:
        m = st.columns(2)
        m[0].metric("Observed SE (simulation benchmark)", _num(observed),
                    help=f"SD of {B_HAT} over {REPEATED_R:,} samples drawn from the population. Not available in real research.")
        m[1].metric("Classical OLS SE (this sample)", _num(se_classical),
                    help="s / √Sxx computed from the one sample on the left — what software reports.")
        typical = rep.typical_classical_se
        gap = 100.0 * (typical - observed) / observed if observed > 0 else float("nan")
        m2 = st.columns(2)
        m2[0].metric("Typical classical SE", _num(typical),
                     help="Root-mean-square of the classical SE over the same repeated samples: what the formula reports on average.")
        m2[1].metric("Formula vs truth", "—" if not np.isfinite(gap) else f"{gap:+.0f}%")
        if not np.isfinite(gap):
            verdict = ""
        elif abs(gap) < 6:
            verdict = "Here the classical formula is close to the true sampling variability."
        elif gap < 0:
            verdict = ("Here the classical formula <b>underestimates</b> the true sampling variability: "
                       "intervals would be too narrow and p-values too small.")
        else:
            verdict = ("Here the classical formula <b>overestimates</b> the true sampling variability: "
                       "intervals would be too wide and tests too conservative.")
        _md(f'<p class="dist-note-line">{verdict}</p>')
        _md(
            '<p class="dist-note-line">Notice the histogram stays centred on the true slope at every '
            "heteroscedasticity level: when E(ε | X) = 0, heteroscedasticity does <b>not</b> bias the OLS "
            "coefficients. What breaks is the <b>standard error</b> — and with it the t-tests, p-values and "
            "confidence intervals built on it.</p>"
            '<p class="dist-note-line">Try “Larger at extreme X” and then “Larger near mean X”: the same '
            "average noise makes the formula too optimistic in one case and too pessimistic in the other.</p>"
        )

    with st.expander("How this works"):
        st.latex(r"\operatorname{Var}(\hat\beta_1\mid X)=\frac{\sum_i (x_i-\bar x)^2\,\sigma_i^2}{S_{xx}^2},\qquad S_{xx}=\sum_i (x_i-\bar x)^2")
        _md(
            '<p class="dist-note-line">Each observation\'s error variance σᵢ² is weighted by (xᵢ − x̄)². '
            "Observations far from the mean of X have more leverage on the slope, so noise located there "
            "moves the slope more than the same noise near the centre.</p>"
            '<p class="dist-note-line">If every σᵢ² equals σ², the numerator becomes σ²·S<sub>xx</sub> and the '
            "formula collapses to the classical σ² / S<sub>xx</sub>. The classical formula effectively replaces "
            "every σᵢ² by their <i>average</i> — fine when variance is constant, wrong when large variances "
            "sit at high-leverage points (underestimate) or at low-leverage points (overestimate).</p>"
        )
        sigma2 = (float(_cfg()["noise"]) * pop.residual_sd) ** 2 * pop.variance_weight[idx]
        exact = conditional_slope_sd(x, sigma2)
        xc = x - x.mean()
        naive = float(np.sqrt(sigma2.mean() / (xc @ xc)))
        _md(
            '<p class="dist-note-line">For the x-values of <i>this</i> sample (simulator knows each σᵢ²): '
            f"exact SD(β̂₁ | X) = <b>{_num(exact)}</b>, while the constant-variance formula with the same "
            f"average σ² gives <b>{_num(naive)}</b>.</p>"
        )
    _md(
        '<p class="dist-transition">In reality, we cannot repeatedly sample from the population. We only have '
        "our original sample. Can we reconstruct the sampling distribution using this sample alone?</p>"
    )


# ── Page 5: Bootstrap Sampling ─────────────────────────────────────────────


def _boot_state(token) -> dict:
    state = st.session_state.get("bs_boot")
    if state is None or state["token"] != token:
        state = {"token": token, "slopes": np.empty(0), "last_idx": None, "last_ab": None,
                 "rng": np.random.default_rng(zlib.crc32(repr(token).encode()))}
        st.session_state.bs_boot = state
    return state


def _boot_plan(added: int) -> tuple[list[int], float]:
    if added <= 1:
        return ([1] if added == 1 else []), 0.0
    if added <= 10:
        return [1] * added, 0.18
    frames = 20
    base, extra = divmod(added, frames)
    return [base + (1 if i < extra else 0) for i in range(frames)], 0.06


def _bootstrap_scatter(x, y, counts, alpha0, beta0, ab_star) -> go.Figure:
    fig = go.Figure()
    order = np.arange(x.size)
    fig.add_trace(
        go.Scatter(
            x=x, y=y, mode="markers", name="Original sample",
            marker=dict(color="rgba(148,163,184,0.55)", size=7),
            customdata=np.column_stack([order + 1, counts]),
            hovertemplate="Observation #%{customdata[0]}<br>x %{x:.2f}, y %{y:.1f}<br>Selected %{customdata[1]}×<extra></extra>",
        )
    )
    chosen = counts > 0
    if chosen.any():
        fig.add_trace(
            go.Scatter(
                x=x[chosen], y=y[chosen], mode="markers", name="In bootstrap sample",
                marker=dict(color=BLUE, size=5 + 5 * counts[chosen], opacity=0.8, line=dict(color="white", width=0.8)),
                customdata=np.column_stack([order[chosen] + 1, counts[chosen]]),
                hovertemplate="Observation #%{customdata[0]}<br>Selected %{customdata[1]}×<extra></extra>",
            )
        )
    gx = np.array([0.0, 10.0])
    fig.add_trace(go.Scatter(x=gx, y=alpha0 + beta0 * gx, mode="lines", name="Original fit",
                             line=dict(color=INK, width=2, dash="dash")))
    if ab_star is not None and np.isfinite(ab_star[1]):
        fig.add_trace(go.Scatter(x=gx, y=ab_star[0] + ab_star[1] * gx, mode="lines", name="Latest bootstrap fit",
                                 line=dict(color=BLUE, width=2.6)))
    _layout(fig, title="Bootstrap resampling: rows drawn from the original sample",
            x_title="Hours studied (x)", y_title="Exam score (y)")
    fig.update_xaxes(range=[0, 10])
    fig.update_layout(uirevision="bs-boot-scatter")
    return fig


def _bootstrap_hist(slopes, *, beta0, rep, true_beta, show_pop: bool, centred: bool, se_ref: float) -> go.Figure:
    boot = np.asarray(slopes)
    pop_vals = rep.betas
    if centred:
        boot = boot - beta0
        pop_vals = pop_vals - true_beta
        centers = [0.0]
    else:
        centers = [beta0] + ([true_beta] if show_pop else [])
    arrays = [boot] + ([pop_vals] if show_pop else [])
    edges = _common_edges(arrays, centers, se_ref)
    fig = go.Figure()
    if show_pop:
        fig.add_trace(_hist_bars(pop_vals, edges, density=True, name="Population sampling distribution",
                                 color=GREY, opacity=0.45))
    fig.add_trace(_hist_bars(boot, edges, density=show_pop, name="Bootstrap distribution", color=BLUE,
                             opacity=0.65 if show_pop else 1.0))
    if centred:
        fig.add_vline(x=0, line_color=INK, line_width=1.6)
        x_title = f"{B_HAT}* − {B_HAT} (bootstrap)   ·   {B_HAT} − β₁ (population)"
    else:
        fig.add_vline(x=beta0, line_color=INK, line_width=2, line_dash="dash")
        if boot.size:
            fig.add_vline(x=float(np.nanmean(boot)), line_color=BLUE, line_width=2)
        if show_pop:
            fig.add_vline(x=true_beta, line_color=ORANGE, line_width=2.4)
        x_title = f"Bootstrap slope {B_HAT}*"
    _layout(fig, title="Bootstrap distribution of the slope", x_title=x_title,
            y_title="Density" if show_pop else "Bootstrap samples")
    fig.update_layout(barmode="overlay", bargap=0, showlegend=show_pop, uirevision="bs-boot-hist")
    return fig


@st.fragment
def render_bootstrap_sampling(population) -> None:
    _md(
        '<p class="dist-intro">Can one sample imitate drawing new samples?</p>'
        '<div class="dist-note-line" style="display:grid;grid-template-columns:1fr 1fr;gap:0.6rem 1.4rem;">'
        "<div><b>Repeated sampling</b> draws <i>new</i> observations from the population — impossible "
        "in real research.</div>"
        "<div><b>Bootstrap sampling</b> draws n rows from the <i>original sample</i>, <b>with replacement</b>. "
        "Whole (xᵢ, yᵢ) pairs are copied, so the relationship between X and Y is preserved (pairs bootstrap).</div>"
        "</div>"
    )
    redraw = _scenario_controls("boot", population, draw_label="Draw another original sample")
    buttons = st.container(horizontal=True, vertical_alignment="bottom", gap="small")
    with buttons:
        r1 = st.button("Resample 1", key="bs_boot_1", type="primary")
        r10 = st.button("Resample 10", key="bs_boot_10")
        r100 = st.button("Resample 100", key="bs_boot_100")
        r1000 = st.button("Resample 1,000", key="bs_boot_1000")
        reset = st.button("Reset", key="bs_boot_reset")
        show_pop = st.toggle("Show population sampling distribution", key="bs_boot_show_pop")
        centred = st.toggle("Centre both distributions", key="bs_boot_centred", disabled=not show_pop)

    pop = _pop(population)
    idx = _sample_idx(population)
    x, y = pop.x[idx], pop.y[idx]
    n = int(idx.size)
    token = _token(population, idx)
    if reset or redraw:
        st.session_state.pop("bs_boot", None)
    state = _boot_state(token)
    a0, b0, se0 = ols_rows(x, y)
    alpha0, beta0, se_classical = float(a0[0]), float(b0[0]), float(se0[0])
    rep = _repeated(pop, population.sha256, _scenario(), n)
    se_ref = max(rep.observed_se, se_classical) if np.isfinite(se_classical) else rep.observed_se

    added = 1000 if r1000 else 100 if r100 else 10 if r10 else 1 if r1 else 0
    left, right = st.columns(2, gap="medium")
    with left:
        scatter_slot = st.empty()
        info_slot = st.empty()
    with right:
        hist_slot = st.empty()
        stat_slot = st.empty()

    def paint() -> None:
        last = state["last_idx"]
        counts = selection_counts(last, n) if last is not None else np.zeros(n, dtype=np.int64)
        scatter_slot.plotly_chart(
            _bootstrap_scatter(x, y, counts, alpha0, beta0, state["last_ab"]),
            width="stretch", config=PLOTLY_CONFIG,
        )
        unique = int((counts > 0).sum())
        latest = state["last_ab"][1] if state["last_ab"] is not None else float("nan")
        info_slot.markdown(
            '<p class="dist-stat">'
            f"<span>Original n = {n}</span>"
            f"<span>Bootstrap sample size = {n if last is not None else 0}</span>"
            f"<span>Unique rows selected = {unique if last is not None else '—'}</span>"
            f"<span>Not selected = {n - unique if last is not None else '—'}</span>"
            f'<span class="est">Latest {B_HAT}* = {_num(latest)}</span></p>',
            unsafe_allow_html=True,
        )
        slopes = state["slopes"]
        hist_slot.plotly_chart(
            _bootstrap_hist(slopes, beta0=beta0, rep=rep, true_beta=pop.true_beta,
                            show_pop=bool(show_pop), centred=bool(show_pop and centred), se_ref=se_ref),
            width="stretch", config=PLOTLY_CONFIG,
        )
        finite = slopes[np.isfinite(slopes)]
        stat_slot.markdown(
            '<p class="dist-stat">'
            f"<span>Original {B_HAT} = {_num(beta0)}</span>"
            f'<span class="est">Mean {B_HAT}* = {_num(float(finite.mean()) if finite.size else float("nan"))}</span>'
            f"<span>B = {slopes.size:,}</span>"
            f"<span>Bootstrap SE = {_num(bootstrap_se(slopes))}</span></p>",
            unsafe_allow_html=True,
        )

    plan, pause = _boot_plan(added)
    if not plan:
        paint()
    for i, batch in enumerate(plan):
        alphas, betas, last_idx = bootstrap_draws(x, y, batch, state["rng"])
        state["slopes"] = np.concatenate([state["slopes"], betas])
        state["last_idx"] = last_idx
        state["last_ab"] = (float(alphas[-1]), float(betas[-1]))
        paint()
        if i < len(plan) - 1:
            time.sleep(pause)

    slopes = state["slopes"]
    degenerate = int((~np.isfinite(slopes)).sum())
    if degenerate:
        st.caption(f"{degenerate} bootstrap sample(s) had no spread in x and were left out.")
    with st.expander("Inspect selection counts of the latest bootstrap sample"):
        if state["last_idx"] is None:
            st.caption("Press “Resample 1” to draw a bootstrap sample.")
        else:
            counts = selection_counts(state["last_idx"], n)
            table = pd.DataFrame({"Observation": np.arange(1, n + 1), "Hours studied": x.round(2),
                                  "Exam score": y.round(1), "Times selected": counts})
            st.dataframe(table.sort_values("Times selected", ascending=False), hide_index=True, height=260)

    st.latex(r"\widehat{SE}_{bootstrap}=\sqrt{\frac{1}{B-1}\sum_{b=1}^{B}\left(\hat\beta_{1,b}^{*}-\bar\beta_1^{*}\right)^2}")
    m = st.columns(3)
    m[0].metric("Observed repeated-sampling SE", _num(rep.observed_se),
                help=f"Simulation benchmark: SD of {B_HAT} over {REPEATED_R:,} new population samples. Unavailable in real research.")
    m[1].metric("Classical OLS SE", _num(se_classical), help="s / √Sxx from the original sample.")
    m[2].metric("Bootstrap SE", _num(bootstrap_se(slopes)),
                help="SD of the bootstrap slopes. Needs only the original sample.")
    _md(
        '<p class="dist-note-heading">Reading the bootstrap</p><ul class="dist-learned-list">'
        "<li><b>Why with replacement?</b> Drawing n rows <i>without</i> replacement from n rows just returns "
        "the original sample in a different order — the slope would be identical every time and there would be "
        "no variability to measure.</li>"
        "<li><b>n versus B:</b> n is the number of real observations; B is the number of bootstrap replications. "
        "Increasing B makes the bootstrap SE numerically more precise, but it creates no new information about "
        "the population.</li>"
        "<li><b>Different centres:</b> the population sampling distribution is centred near the true slope β₁; "
        f"the bootstrap distribution is centred near this sample's {B_HAT}. The bootstrap aims to reproduce the "
        "<i>spread and shape</i>, not the centre — use “Centre both distributions” to compare them.</li>"
        "<li><b>Heteroscedasticity:</b> each resampled row carries its own error with it, so under independent "
        "random sampling the pairs bootstrap estimates the slope's variability consistently even when the error "
        "variance changes with X. It is an approximation, not a guarantee: for any single small sample it can "
        "miss in either direction.</li></ul>"
    )
    _md(
        '<p class="dist-transition">We now have an estimate of the slope\'s sampling distribution from one sample. '
        "How do we turn it into a range of plausible values for β₁?</p>"
    )


# ── Page 6: Confidence Intervals ───────────────────────────────────────────


def _ci_slopes(x, y, token, B: int) -> np.ndarray:
    key = (token, B)
    cache = st.session_state.get("bs_ci_slopes")
    if cache is None or cache[0] != key:
        rng = np.random.default_rng(zlib.crc32(repr(key).encode()))
        cache = (key, bootstrap_slopes(x, y, B, rng))
        st.session_state.bs_ci_slopes = cache
    return cache[1]


def _intervals_figure(rows, *, beta0, true_beta) -> go.Figure:
    fig = go.Figure()
    for i, (label, low, high, color) in enumerate(rows):
        fig.add_trace(go.Scatter(x=[low, high], y=[i, i], mode="lines+markers", name=label,
                                 line=dict(color=color, width=6), marker=dict(symbol="line-ns", size=16, color=color,
                                 line=dict(width=2, color=color)),
                                 hovertemplate=f"{label}<br>[{low:.3f}, {high:.3f}]<extra></extra>"))
    fig.add_trace(go.Scatter(x=[beta0] * len(rows), y=list(range(len(rows))), mode="markers", name=f"Sample {B_HAT}",
                             marker=dict(color=INK, size=9), hovertemplate=f"{B_HAT} %{{x:.3f}}<extra></extra>"))
    if true_beta is not None:
        fig.add_vline(x=true_beta, line_color=ORANGE, line_width=2.4)
    _layout(fig, title="The two intervals on a common axis", x_title="Slope", y_title="", height=220)
    fig.update_yaxes(tickvals=list(range(len(rows))), ticktext=[r[0] for r in rows], range=[-0.7, len(rows) - 0.3])
    fig.update_layout(showlegend=False, margin=dict(l=150, r=14, t=44, b=40))
    return fig


def _coverage_figure(result, shown: int) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.04,
                        subplot_titles=("Classical t interval", "Bootstrap percentile interval"))
    truth = result.true_beta
    for col, intervals in ((1, result.classical[:shown]), (2, result.bootstrap[:shown])):
        for colour, hit in ((GREEN, True), (RED, False)):
            ok = np.isfinite(intervals).all(axis=1)
            inside = (intervals[:, 0] <= truth) & (truth <= intervals[:, 1])
            mask = ok & (inside if hit else ~inside)
            rows = np.flatnonzero(mask)
            xs = np.column_stack([intervals[rows, 0], intervals[rows, 1], np.full(rows.size, np.nan)]).ravel()
            ys = np.column_stack([rows + 1, rows + 1, np.full(rows.size, np.nan)]).ravel()
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=colour, width=2.2),
                                     hoverinfo="skip", showlegend=False), row=1, col=col)
        fig.add_vline(x=truth, line_color=ORANGE, line_width=2, row=1, col=col)
    fig.update_layout(template="plotly_white", height=max(320, 8 * shown + 80), font=dict(family=FONT, color=INK, size=12),
                      margin=dict(l=52, r=14, t=40, b=40), paper_bgcolor="white", plot_bgcolor="white")
    fig.update_yaxes(title_text="Sample number", row=1, col=1, autorange="reversed", gridcolor=GRID)
    fig.update_xaxes(title_text="Slope", gridcolor=GRID)
    return fig


@st.fragment
def render_confidence_intervals(population) -> None:
    _md(
        '<p class="dist-intro">From a bootstrap distribution to a range of plausible slopes</p>'
        '<p class="dist-note-line">The bootstrap distribution tells us how much the slope would vary from sample to '
        "sample. A <b>percentile confidence interval</b> keeps its central part:</p>"
    )
    st.latex(r"CI^{bootstrap}_{95\%}=\left[\,Q_{0.025},\;Q_{0.975}\,\right]\qquad\text{vs.}\qquad "
             r"CI^{classical}_{95\%}=\hat\beta_1\pm t_{0.975,\,n-2}\,\widehat{SE}(\hat\beta_1)")
    _scenario_controls("ci", population, draw_label="Draw another original sample")
    opts = st.container(horizontal=True, vertical_alignment="bottom", gap="small")
    with opts:
        level = st.segmented_control("Confidence level", options=[0.90, 0.95, 0.99], default=0.95,
                                     format_func=lambda v: f"{v:.0%}", key="bs_ci_conf") or 0.95
        B = st.select_slider("Bootstrap resamples (B)", options=[1000, 2000, 5000], value=2000, key="bs_ci_B", width=220)
        reveal = st.toggle("Reveal true population slope", key="bs_ci_reveal")

    pop = _pop(population)
    idx = _sample_idx(population)
    x, y = pop.x[idx], pop.y[idx]
    n = int(idx.size)
    token = _token(population, idx)
    slopes = _ci_slopes(x, y, token, int(B))
    a0, b0, se0 = ols_rows(x, y)
    beta0, se_classical = float(b0[0]), float(se0[0])
    low_b, high_b = percentile_ci(slopes, float(level))
    low_c, high_c = (float(v[0]) for v in classical_ci(b0, se0, n, float(level)))
    pct = f"{level:.0%}"
    tail = round((1 - float(level)) / 2, 4)

    left, right = st.columns([1.2, 1], gap="medium")
    with left:
        edges = _common_edges([slopes], [beta0], max(bootstrap_se(slopes), se_classical))
        fig = go.Figure(_hist_bars(slopes, edges, density=False, name="Bootstrap slopes", color=BLUE))
        if np.isfinite(low_b):
            fig.add_vrect(x0=low_b, x1=high_b, fillcolor="rgba(29,78,216,0.10)", line_width=0)
            for v, lab in ((low_b, f"Q{tail:g}"), (high_b, f"Q{1 - tail:g}")):
                fig.add_vline(x=v, line_color=MUTED, line_dash="dot", line_width=1.8,
                              annotation_text=lab, annotation_position="top")
        fig.add_vline(x=beta0, line_color=INK, line_dash="dash", line_width=2)
        if reveal:
            fig.add_vline(x=pop.true_beta, line_color=ORANGE, line_width=2.4)
        _layout(fig, title=f"Bootstrap distribution with its central {pct}", x_title=f"Bootstrap slope {B_HAT}*",
                y_title="Bootstrap samples", height=400)
        fig.update_layout(showlegend=False, bargap=0)
        st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, key="bs_ci_hist")
        _md(
            '<p class="dist-stat">'
            f"<span>Sample {B_HAT} = {_num(beta0)}</span>"
            f'<span class="est">Bootstrap {pct} CI [{_num(low_b)}, {_num(high_b)}]</span>'
            + (f'<span class="pop">True β₁ = {pop.true_beta:.3f}</span>' if reveal else "")
            + "</p>"
        )
    with right:
        rows = [
            (f"Classical t {pct}", low_c, high_c, MUTED),
            (f"Bootstrap percentile {pct}", low_b, high_b, BLUE),
        ]
        st.plotly_chart(_intervals_figure(rows, beta0=beta0, true_beta=pop.true_beta if reveal else None),
                        width="stretch", config=PLOTLY_CONFIG, key="bs_ci_compare")
        m = st.columns(2)
        m[0].metric(f"Classical {pct} CI", f"[{_num(low_c)}, {_num(high_c)}]", help=f"Width {_num(high_c - low_c)}")
        m[1].metric(f"Bootstrap {pct} CI", f"[{_num(low_b)}, {_num(high_b)}]", help=f"Width {_num(high_b - low_b)}")
        _md(
            '<p class="dist-note-line">The classical interval assumes constant error variance (and roughly normal '
            "errors); the percentile interval reads the limits directly off the bootstrap distribution. With "
            "constant variance they are usually close; under heteroscedasticity they can differ noticeably.</p>"
        )

    st.divider()
    _md(
        '<p class="dist-intro">What does “95% confidence” actually mean?</p>'
        '<p class="dist-note-line">A confidence level describes the <b>procedure</b>, not one interval. Repeat '
        "the whole study many times — new original sample, new intervals — and count how often the intervals "
        "capture the true slope. Change the sample size or heteroscedasticity above and run it again.</p>"
    )
    run_row = st.container(horizontal=True, vertical_alignment="bottom", gap="small")
    with run_row:
        samples = st.select_slider("Independent original samples", options=[50, 100, 200], value=100,
                                   key="bs_ci_cov_samples", width=240)
        run = st.button("Run coverage experiment", key="bs_ci_cov_run", type="primary")
    cov_key = (_scenario(), n, float(level), int(samples), population.sha256)
    cached = st.session_state.get("bs_ci_cov")
    if run:
        with st.spinner("Drawing samples and bootstrapping each one…"):
            result = coverage_experiment(pop, n, int(samples), 500, float(level),
                                         seed=zlib.crc32(repr((cov_key, time.time_ns())).encode()))
        cached = (cov_key, result)
        st.session_state.bs_ci_cov = cached
    if cached is None or cached[0] != cov_key:
        st.caption("Press “Run coverage experiment” (each original sample is bootstrapped with B = 500).")
    else:
        result = cached[1]
        c = st.columns(3)
        c[0].metric("Nominal confidence level", pct)
        c[1].metric("Classical t coverage", f"{result.classical_rate:.0%}")
        c[2].metric("Bootstrap percentile coverage", f"{result.bootstrap_rate:.0%}")
        shown = min(int(samples), 100)
        st.plotly_chart(_coverage_figure(result, shown), width="stretch", config=PLOTLY_CONFIG, key="bs_ci_cov_fig")
        _md(
            f'<p class="dist-hint">Showing the first {shown} of {int(samples)} samples. Green intervals contain the '
            "true slope (orange line); red ones miss it. Coverage is estimated from a finite number of samples, so "
            "it fluctuates by a few percentage points from run to run.</p>"
        )
    _md(
        '<p class="dist-takeaway">A 95% confidence level is the long-run success rate of the method. Once an '
        "interval is computed, the fixed true slope is either inside it or not — the 95% is not the probability "
        "that this particular interval contains β₁.</p>"
        '<p class="dist-note-line">Both methods are approximations: with small n, or with strong '
        "heteroscedasticity, their coverage can fall below the nominal level, and the classical interval "
        "suffers most when its constant-variance assumption is violated.</p>"
    )
