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
COVERAGE_B = 500  # bootstrap replications within each coverage sample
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
        # Legend sits under the x-axis so it never collides with the title.
        legend=dict(orientation="h", yanchor="top", y=-0.2, x=0, xanchor="left", font=dict(size=11)),
    )
    if sum(1 for trace in fig.data if trace.showlegend is not False) >= 2:
        fig.update_layout(margin=dict(b=92), height=height + 40)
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


def _sample_scatter(x, y, alpha, beta, *, title: str, residuals: bool = True, band=None) -> go.Figure:
    """Sample scatter + fitted line. ``band`` = (grid, centre, sd) draws centre ± sd as a shaded envelope."""
    fig = go.Figure()
    if band is not None:
        _add_band(fig, *band, name="Theoretical error SD band: true line ± σ(x)")
    if residuals and np.isfinite(beta):
        fitted = alpha + beta * x
        ys = np.column_stack([y, fitted, np.full_like(y, np.nan)]).ravel()
        xs = np.column_stack([x, x, np.full_like(x, np.nan)]).ravel()
        fig.add_trace(
            go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#94A3B8", width=1), hoverinfo="skip",
                       name="Residuals", showlegend=False)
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


def _add_band(fig: go.Figure, grid, centre, sd, *, name: str) -> None:
    fig.add_trace(go.Scatter(x=grid, y=centre + sd, mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False))
    fig.add_trace(
        go.Scatter(
            x=grid, y=centre - sd, mode="lines", line=dict(width=0), fill="tonexty",
            fillcolor="rgba(234,88,12,0.13)", name=name,
            customdata=sd, hovertemplate="σ(x) = %{customdata:.2f}<extra></extra>",
        )
    )


def _normal_pdf(grid, mean, sd):
    return np.exp(-0.5 * ((grid - mean) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))


def _why_hist(rep, *, true_beta, sample_beta, observed, typical, half) -> go.Figure:
    width = 2.0 * half / 50
    edges = true_beta - half + width * np.arange(51)
    edges = _common_edges([rep.betas], [true_beta], half / 4.5) if (
        np.nanmin(rep.betas) < edges[0] or np.nanmax(rep.betas) > edges[-1]
    ) else edges
    fig = go.Figure(_hist_bars(rep.betas, edges, density=True, name="Empirical sampling distribution",
                               color="#CBD5E1"))
    grid = np.linspace(edges[0], edges[-1], 300)
    if np.isfinite(observed) and observed > 0:
        fig.add_trace(go.Scatter(x=grid, y=_normal_pdf(grid, true_beta, observed), mode="lines",
                                 line=dict(color=ORANGE, width=3), name="Normal approximation using observed SE",
                                 hovertemplate="Observed-SE normal<extra></extra>"))
    if np.isfinite(typical) and typical > 0:
        fig.add_trace(go.Scatter(x=grid, y=_normal_pdf(grid, true_beta, typical), mode="lines",
                                 line=dict(color=BLUE, width=3, dash="dash"),
                                 name="Normal approximation using classical SE",
                                 hovertemplate="Classical-SE normal<extra></extra>"))
    fig.add_vline(x=true_beta, line_color=ORANGE, line_width=1.6, line_dash="dot",
                  annotation_text="true β₁", annotation_position="top left", annotation_font_size=11)
    if np.isfinite(sample_beta):
        fig.add_vline(x=sample_beta, line_color=INK, line_width=1.6, line_dash="dash",
                      annotation_text="this sample", annotation_position="top right", annotation_font_size=11)
    _layout(fig, title=f"Sampling distribution of {B_HAT} — {REPEATED_R:,} samples from this population",
            x_title=f"Estimated slope {B_HAT}", y_title="Density", height=420)
    fig.update_xaxes(range=[float(edges[0]), float(edges[-1])], autorange=False)
    fig.update_layout(bargap=0, legend=dict(orientation="h", yanchor="top", y=-0.18, x=0, xanchor="left"),
                      margin=dict(l=52, r=14, t=48, b=96))
    return fig


_CARD = (
    '<div style="border:1px solid #E2E8F0;border-radius:10px;padding:0.55rem 0.75rem;background:#fff;">'
    '<div style="font-size:0.78rem;color:#52606D;line-height:1.15rem;">{label}</div>'
    '<div style="font-size:1.45rem;font-weight:720;color:{color};line-height:1.9rem;">{value}</div>'
    '<div style="font-size:0.74rem;color:#64748B;line-height:1.05rem;">{note}</div></div>'
)


def _cards(items) -> str:
    body = "".join(_CARD.format(label=l, value=v, color=c, note=n) for l, v, c, n in items)
    return f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:0.5rem;margin:0.2rem 0 0.4rem 0;">{body}</div>'


def _goto_bootstrap() -> None:
    st.session_state.sampling_inference_sub = "bootstrap"


SYSTEMATIC_TOLERANCE = 0.05  # |typical − observed| / observed below this counts as agreement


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
        "then redistributes the residual variance along X. For a given noise multiplier the <b>average</b> error "
        "variance is the same at every heteroscedasticity setting, so only <b>where</b> the noise sits changes.</p>"
    )
    _scenario_controls("why", population)
    show_band = st.toggle("Show theoretical error SD", key="bs_why_band")
    scenario = _scenario()
    pop = _pop(population)
    idx = _sample_idx(population)
    x, y = pop.x[idx], pop.y[idx]
    n = int(idx.size)
    a, b, se = ols_rows(x, y)
    alpha, beta, se_classical = float(a[0]), float(b[0]), float(se[0])
    # Repeated sampling from *this* (possibly heteroscedastic) scenario population.
    rep = _repeated(pop, population.sha256, scenario, n)
    grid = np.linspace(0.0, 10.0, 121)
    sigma_grid = pop.error_sd(grid)

    left, mid = st.columns(2, gap="medium")
    with left:
        band = (grid, pop.true_alpha + pop.true_beta * grid, sigma_grid) if show_band else None
        st.plotly_chart(
            _sample_scatter(x, y, alpha, beta, title="One sample with its fitted line and residuals", band=band),
            width="stretch", config=PLOTLY_CONFIG, key="bs_why_scatter",
        )
    with mid:
        fitted = alpha + beta * x
        resid = y - fitted
        fig = go.Figure()
        if show_band:
            _add_band(fig, alpha + beta * grid, np.zeros_like(grid), sigma_grid,
                      name="Theoretical error SD band: ± σ(x)")
        fig.add_trace(
            go.Scatter(
                x=fitted, y=resid, mode="markers",
                marker=dict(color=BLUE_POINT, size=7, line=dict(color="white", width=0.6)),
                hovertemplate="Fitted %{x:.1f}<br>Residual %{y:.1f}<extra></extra>", name="Residuals",
            )
        )
        fig.add_hline(y=0, line_color=GREY, line_dash="dash")
        lim = 4.0 * pop.noise * pop.residual_sd * float(np.sqrt(pop.variance_weight.max()))
        _layout(fig, title="Residuals versus fitted values", x_title="Fitted value ŷ", y_title="Residual e = y − ŷ")
        fig.update_yaxes(range=[-lim, lim])
        fig.update_layout(showlegend=show_band)
        st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, key="bs_why_resid")
    if show_band:
        _md(
            '<p class="dist-hint">Shaded: the simulator\'s <b>theoretical error SD band</b>, ± σ(x) around the true '
            "population line (left) and around zero (right). It shows how the error variance is spread along X — it "
            "is not a confidence interval, nor the exact SD of the fitted residuals.</p>"
        )

    _md(
        '<p class="dist-takeaway">Residual noise far from the mean of X has a greater impact on slope uncertainty '
        "than residual noise near the mean of X. Two populations can have the same average error variance but very "
        "different sampling variability of their estimated slopes.</p>"
    )
    f1, f2 = st.columns(2)
    with f1:
        _md('<p class="dist-note-heading">Under homoscedasticity</p>')
        st.latex(r"\operatorname{Var}(\hat\beta_1\mid X)=\frac{\sigma^2}{S_{xx}}")
        _md('<p class="dist-note-line">One common error variance σ² for every observation.</p>')
    with f2:
        _md('<p class="dist-note-heading">Under heteroscedasticity</p>')
        st.latex(r"\operatorname{Var}(\hat\beta_1\mid X)=\frac{\sum_i \color{#EA580C}{(x_i-\bar x)^2}\,\sigma_i^2}{S_{xx}^2}")
        _md(
            '<p class="dist-note-line">Each σᵢ² is weighted by <b style="color:#EA580C">(xᵢ − x̄)²</b>: both the '
            "<i>size</i> and the <i>location</i> of each observation's error variance matter.</p>"
        )
    _md(
        '<p class="dist-hint">Both formulas assume conditionally uncorrelated errors; S<sub>xx</sub> = Σ(xᵢ − x̄)². '
        "If every σᵢ² equals σ², the right-hand formula reduces to the left-hand one.</p>"
    )

    observed = rep.observed_se
    typical = rep.typical_classical_se
    homo = _repeated(_scenario_population(population, population.sha256, Scenario(scenario.noise, 0.0, "edges")),
                     population.sha256, Scenario(scenario.noise, 0.0, "edges"), n)
    half = max(5.0 * homo.observed_se, 4.0 * observed, 4.0 * typical)
    hist_col, read_col = st.columns([1.2, 1], gap="medium")
    with hist_col:
        st.plotly_chart(
            _why_hist(rep, true_beta=pop.true_beta, sample_beta=beta, observed=observed, typical=typical, half=half),
            width="stretch", config=PLOTLY_CONFIG, key="bs_why_hist",
        )
        _md(
            '<p class="dist-stat"><span class="pop">True β₁ (population) '
            f"{pop.true_beta:.3f}</span><span>Mean {B_HAT} {_num(float(np.nanmean(rep.betas)))}</span>"
            f"<span>This sample {_num(beta)}</span></p>"
        )
    with read_col:
        gap = (typical - observed) / observed if observed > 0 else float("nan")
        ses = rep.classical_ses[np.isfinite(rep.classical_ses)]
        lo, hi = (np.quantile(ses, [0.05, 0.95]) if ses.size else (np.nan, np.nan))
        _md(
            _cards([
                ("Observed SE<br>(simulation benchmark)", _num(observed), ORANGE,
                 f"SD of {B_HAT} over {REPEATED_R:,} population samples"),
                ("Classical OLS SE<br>(this sample)", _num(se_classical), INK, "s / √S<sub>xx</sub> from one sample"),
                ("Typical classical SE<br>(across samples)", _num(typical), BLUE,
                 "root-mean-square over the same samples"),
                ("Formula vs benchmark<br>(typical vs observed)", "—" if not np.isfinite(gap) else f"{gap:+.0%}",
                 RED if np.isfinite(gap) and abs(gap) >= SYSTEMATIC_TOLERANCE else GREEN,
                 "systematic discrepancy" if np.isfinite(gap) and abs(gap) >= SYSTEMATIC_TOLERANCE else "close agreement"),
            ])
        )
        if not np.isfinite(gap):
            verdict = ""
        elif abs(gap) < SYSTEMATIC_TOLERANCE:
            verdict = ("<b>Close agreement:</b> on average the classical formula approximates the observed sampling "
                       "variability well — the blue and orange curves nearly coincide.")
        elif gap < 0:
            verdict = ("<b>Underestimation:</b> the classical formula is systematically too small, so classical "
                       "confidence intervals tend to be <b>too narrow</b> and p-values too small.")
        else:
            verdict = ("<b>Overestimation:</b> the classical formula is systematically too large, so classical "
                       "confidence intervals tend to be <b>too wide</b> and tests too conservative.")
        _md(
            f'<p class="dist-note-line">{verdict}</p>'
            '<p class="dist-note-line"><b>Systematic vs random:</b> the classical SE of a single sample also varies '
            f"by chance — across these samples, 90% of them fall between {_num(lo)} and {_num(hi)}. One sample can "
            "land above or below the benchmark by luck; the <i>typical</i> value reveals whether the formula itself "
            "is biased.</p>"
            '<p class="dist-note-line">The histogram stays centred on the true slope at every setting: when '
            "E(ε | X) = 0, heteroscedasticity does <b>not</b> bias the OLS slope. It can invalidate the "
            "<b>classical estimate of its uncertainty</b> — and with it t-tests, p-values and confidence intervals.</p>"
        )

    with st.expander("How this works — the numbers for this sample"):
        sigma2 = pop.error_sd(x) ** 2
        exact = conditional_slope_sd(x, sigma2)
        xc = x - x.mean()
        naive = float(np.sqrt(sigma2.mean() / (xc @ xc)))
        _md(
            '<p class="dist-note-line">The simulator knows each observation\'s true error variance σᵢ² = σ(xᵢ)². '
            f"For the x-values of this sample, the general formula gives SD(β̂₁ | X) = <b>{_num(exact)}</b>, while "
            f"the classical formula with the same <i>average</i> σ² gives <b>{_num(naive)}</b>. The difference comes "
            "entirely from where the variance sits relative to x̄.</p>"
        )

    _md(
        '<table style="width:100%;border-collapse:collapse;font-size:0.88rem;margin-top:0.6rem;">'
        '<tr style="border-bottom:1px solid #CBD5E1;text-align:left;color:#12263a;">'
        "<th>Method</th><th>Estimated SE</th><th>Available in real research?</th></tr>"
        f'<tr style="border-bottom:1px solid #E2E8F0;"><td>Repeated population sampling</td><td><b>{_num(observed)}</b></td><td>Generally no</td></tr>'
        f'<tr style="border-bottom:1px solid #E2E8F0;"><td>Classical formula from one sample</td><td><b>{_num(se_classical)}</b></td><td>Yes, but assumptions matter</td></tr>'
        '<tr><td>Bootstrap from one sample</td><td><b>?</b></td><td>Yes</td></tr></table>'
    )
    _md(
        '<p class="dist-transition">In real research, we usually cannot observe the sampling distribution. We only '
        "have one sample, and the classical standard-error formula may be unreliable. Can we estimate sampling "
        "variability directly from this sample without assuming constant error variance?</p>"
    )
    if st.button("Discover Bootstrap Sampling →", key="bs_why_next", type="primary", on_click=_goto_bootstrap):
        st.rerun(scope="app")


# ── Page 5: Bootstrap Sampling ─────────────────────────────────────────────


def _boot_state(token) -> dict:
    """The progressive bootstrap experiment. A new token (new sample or scenario) starts it afresh."""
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


_TOY_COLOURS = {"A": "#2563EB", "C": "#9333EA", "E": "#0891B2", "F": "#16A34A", "H": "#DB2777"}


def _toy_chip(letter: str, *, faded: bool = False) -> str:
    colour = _TOY_COLOURS.get(letter, "#94A3B8")
    style = (f"background:#F1F5F9;color:#94A3B8;border:1px dashed #CBD5E1;text-decoration:line-through;"
             if faded else f"background:{colour};color:white;border:1px solid {colour};")
    return (f'<span style="display:inline-block;width:1.55rem;height:1.55rem;line-height:1.45rem;'
            f'text-align:center;border-radius:6px;font-weight:700;font-size:0.82rem;margin:0 0.12rem;{style}">'
            f"{letter}</span>")


def _toy_example_html() -> str:
    original = "ABCDEFGH"
    boot = "CACFHACE"
    chosen = set(boot)
    orig_row = "".join(_toy_chip(c, faded=c not in chosen) for c in original)
    boot_row = "".join(_toy_chip(c) for c in boot)
    label = "display:inline-block;width:8.2rem;font-size:0.8rem;color:#52606D;"
    return (
        '<div style="border:1px solid #E2E8F0;border-radius:10px;padding:0.5rem 0.8rem;background:#fff;'
        'margin:0.3rem 0 0.4rem 0;">'
        f'<div><span style="{label}">Original sample</span>{orig_row}</div>'
        f'<div style="margin:0.15rem 0 0.15rem 8.2rem;font-size:0.76rem;color:#1D4ED8;font-weight:600;">'
        "↓ Resample with replacement</div>"
        f'<div style="margin-bottom:0.25rem;"><span style="{label}">Bootstrap sample</span>{boot_row}</div>'
        '<div style="font-size:0.8rem;color:#374151;">Same sample size. Some observations are repeated, '
        "others are left out.</div></div>"
    )


_ALGORITHM_HTML = (
    '<div style="display:flex;flex-wrap:wrap;align-items:center;gap:0.4rem;margin:0.35rem 0 0.2rem 0;'
    'font-size:0.86rem;color:#1E3A8A;">'
    + '<span style="color:#94A3B8;">→</span>'.join(
        f'<span style="border:1px solid #BFDBFE;background:#EFF6FF;border-radius:8px;padding:0.2rem 0.6rem;">'
        f"<b>{text}</b></span>"
        for text in ["Resample n rows", "Fit regression", "Record slope", "Repeat B times"]
    )
    + "</div>"
)


def _bootstrap_scatter(x, y, ids, counts, alpha0, beta0, ab_star) -> go.Figure:
    fig = go.Figure()
    chosen = counts > 0
    hover = ("Student #%{customdata[0]}<br>X = %{x:.2f} h<br>Y = %{y:.1f}<br>"
             "Selected %{customdata[1]}× in latest resample<extra></extra>")
    rest = ~chosen
    fig.add_trace(
        go.Scatter(
            x=x[rest], y=y[rest], mode="markers", name="Not selected in latest resample",
            marker=dict(color="rgba(148,163,184,0.7)", size=7),
            customdata=np.column_stack([ids[rest], counts[rest]]), hovertemplate=hover,
        )
    )
    if chosen.any():
        fig.add_trace(
            go.Scatter(
                x=x[chosen], y=y[chosen], mode="markers", name="Selected (size = times selected)",
                marker=dict(color=BLUE, size=5 + 5 * counts[chosen], opacity=0.8, line=dict(color="white", width=0.8)),
                customdata=np.column_stack([ids[chosen], counts[chosen]]), hovertemplate=hover,
            )
        )
    gx = np.array([0.0, 10.0])
    fig.add_trace(go.Scatter(x=gx, y=alpha0 + beta0 * gx, mode="lines", name="Original regression",
                             line=dict(color=INK, width=2, dash="dash"), hoverinfo="skip"))
    if ab_star is not None and np.isfinite(ab_star[1]):
        fig.add_trace(go.Scatter(x=gx, y=ab_star[0] + ab_star[1] * gx, mode="lines", name="Latest bootstrap regression",
                                 line=dict(color=BLUE, width=2.6), hoverinfo="skip"))
    _layout(fig, title="Bootstrap resampling",
            x_title="Hours studied (x)", y_title="Exam score (y)")
    fig.update_xaxes(range=[0, 10])
    fig.update_layout(uirevision="bs-boot-scatter")
    return fig


def _bootstrap_hist(slopes, *, beta0, latest, rep, true_beta, show_pop: bool, centred: bool, se_ref: float) -> go.Figure:
    boot = np.asarray(slopes)
    pop_vals = rep.betas
    shift_boot = beta0 if centred else 0.0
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
                                 color=ORANGE, opacity=0.35))
    fig.add_trace(_hist_bars(boot, edges, density=show_pop, name="Bootstrap slopes", color=BLUE,
                             opacity=0.6 if show_pop else 0.85))
    top = max((float(np.max(t.y)) for t in fig.data if len(t.y)), default=1.0) * 1.08 or 1.0

    def vline(x0: float, name: str, **line) -> None:
        fig.add_trace(go.Scatter(x=[x0, x0], y=[0, top], mode="lines", name=name, line=line,
                                 hovertemplate=f"{name}: %{{x:.3f}}<extra></extra>"))

    # Reference lines are legend entries (not in-chart labels) so nothing overlaps.
    if centred:
        vline(0.0, "Own centre (0)", color=INK, width=2, dash="dash")
        x_title = f"Deviation: {B_HAT}* − {B_HAT} (bootstrap) and {B_HAT} − β₁ (population)"
    else:
        vline(beta0, f"Original sample slope {B_HAT}", color=INK, width=2, dash="dash")
        if show_pop:
            vline(true_beta, "True slope β₁", color=ORANGE, width=2.4)
        x_title = f"Bootstrap slope {B_HAT}*"
    if latest is not None and np.isfinite(latest):
        vline(latest - shift_boot, f"Latest bootstrap {B_HAT}*", color=BLUE, width=3)
    _layout(fig, title="Bootstrap distribution of slopes", x_title=x_title,
            y_title="Density" if show_pop else "Number of bootstrap regressions")
    fig.update_layout(barmode="overlay", bargap=0, uirevision="bs-boot-hist")
    fig.update_yaxes(range=[0, top])
    return fig


def _pct(value: float, ref: float) -> str:
    if not (np.isfinite(value) and np.isfinite(ref) and ref > 0):
        return "—"
    pct = round(100.0 * (value - ref) / ref, 1)
    return "0.0%" if pct == 0 else f"{pct:+.1f}%"


def _se_table_html(rows) -> str:
    head = ("<tr style=\"border-bottom:1px solid #CBD5E1;text-align:left;color:#12263a;\">"
            "<th>Method</th><th>Standard error</th><th>Difference vs benchmark</th></tr>")
    body = "".join(
        f'<tr style="border-bottom:1px solid #E2E8F0;"><td><span style="color:{c};font-weight:700;">●</span> {m}</td>'
        f"<td><b>{v}</b></td><td>{d}</td></tr>"
        for m, v, d, c in rows
    )
    return f'<table style="width:100%;border-collapse:collapse;font-size:0.88rem;margin:0.3rem 0;">{head}{body}</table>'


# Practical tolerance (not a significance test): an SE within 5% of the benchmark counts as
# "close", and two methods whose errors differ by less than 5% of the benchmark are a tie.
SE_TOLERANCE = 0.05


def _se_verdict(observed: float, classical: float, boot: float, typical: float, level: float) -> str:
    """Short guidance under the SE table.

    The *systematic* shortcoming of the classical formula is judged from the repeated-sampling run
    (its typical SE vs the benchmark), not from this one sample; this sample's gaps also contain
    random estimation error, which affects both methods.
    """
    if level == 0:
        return ("Under homoscedasticity, both methods generally provide similar estimates of slope uncertainty. "
                "Now increase heteroscedasticity to its maximum level and select ‘Larger at extreme X’. Compare "
                "both estimates against the population benchmark. Repeat with different original samples.")
    if not np.isfinite(boot):
        return "Resample to obtain a bootstrap SE and complete the table."
    tol = SE_TOLERANCE * observed
    gap = (typical - observed) / observed
    if abs(gap) < SE_TOLERANCE:
        head = ("With this pattern, the classical formula shows little systematic error on average, so the "
                "differences here mostly reflect random sampling variability.")
    else:
        head = (f"Across repeated samples, the classical formula systematically "
                f"{'underestimates' if gap < 0 else 'overestimates'} uncertainty here (by about {abs(gap):.0%}).")
    err_c, err_b = abs(classical - observed), abs(boot - observed)
    if abs(err_c - err_b) <= tol:
        tail = "For this sample, both estimates are about equally close to the benchmark."
    elif err_b < err_c:
        tail = "For this sample, bootstrap is closer, though its estimate also varies from one original sample to another."
    else:
        tail = ("For this sample, the classical estimate happens to be closer: bootstrap estimates vary randomly "
                "across original samples.")
    return f"{head} {tail}"


def _goto_confidence() -> None:
    st.session_state.sampling_inference_sub = "confidence"


_STAT_WRAP = ('<p class="dist-stat" style="height:auto;overflow:visible;flex-wrap:wrap;white-space:normal;'
              'row-gap:0.15rem;column-gap:1rem;">')


@st.fragment
def render_bootstrap_sampling(population) -> None:
    _md(
        '<p class="dist-intro">Can one sample imitate drawing new samples?</p>'
        '<p class="dist-note-line">We only have one sample. Can we recreate sampling variability by resampling '
        "its observations?</p>"
    )
    with st.expander("Repeated sampling vs bootstrap sampling"):
        _md(
            '<p class="dist-note-line"><b>Repeated sampling</b> draws <i>new</i> observations from the population. '
            "It gives the benchmark SE in this simulator, but is generally impractical or unavailable in real "
            "research, where we only observe one sample.</p>"
            '<p class="dist-note-line"><b>Bootstrap sampling</b> draws n rows from the <i>original sample</i>, '
            "<b>with replacement</b>. Entire (xᵢ, yᵢ) pairs are resampled, preserving the empirical relationship "
            "between X and Y.</p>"
            '<p class="dist-note-line">Unlike the classical SE formula, pairs bootstrap does not assume constant '
            "error variance.</p>"
        )
    _md(_toy_example_html())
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
    _md(_ALGORITHM_HTML)

    pop = _pop(population)
    idx = _sample_idx(population)
    x, y = pop.x[idx], pop.y[idx]
    ids = np.asarray(population.student_id)[idx]
    n = int(idx.size)
    token = _token(population, idx)
    if reset or redraw:
        st.session_state.pop("bs_boot", None)
    state = _boot_state(token)
    a0, b0, se0 = ols_rows(x, y)
    alpha0, beta0, se_classical = float(a0[0]), float(b0[0]), float(se0[0])
    # Same cached repeated-sampling run as Why Bootstrapping? (same scenario, same n).
    rep = _repeated(pop, population.sha256, _scenario(), n)
    se_ref = max(rep.observed_se, se_classical) if np.isfinite(se_classical) else rep.observed_se
    centred_on = bool(show_pop and centred)

    added = 1000 if r1000 else 100 if r100 else 10 if r10 else 1 if r1 else 0
    left, right = st.columns(2, gap="medium")
    with left:
        scatter_slot = st.empty()
        info_slot = st.empty()
    with right:
        hist_slot = st.empty()
        stat_slot = st.empty()
        st.caption("Each histogram entry is the slope of one bootstrap regression.")

    def paint() -> None:
        last = state["last_idx"]
        counts = selection_counts(last, n) if last is not None else np.zeros(n, dtype=np.int64)
        scatter_slot.plotly_chart(
            _bootstrap_scatter(x, y, ids, counts, alpha0, beta0, state["last_ab"]),
            width="stretch", config=PLOTLY_CONFIG,
        )
        latest = state["last_ab"][1] if state["last_ab"] is not None else float("nan")
        unique = f"{int((counts > 0).sum())} of {n}" if last is not None else "—"
        info_slot.markdown(
            _STAT_WRAP
            + f"<span>Original {B_HAT} = <b>{_num(beta0)}</b></span>"
            + f'<span class="est">Latest bootstrap {B_HAT}* = <b>{_num(latest)}</b></span>'
            + f"<span>Unique observations selected = {unique}</span></p>",
            unsafe_allow_html=True,
        )
        # Histogram, mean and SE all use the same valid (finite) replications.
        finite = state["slopes"][np.isfinite(state["slopes"])]
        hist_slot.plotly_chart(
            _bootstrap_hist(finite, beta0=beta0, latest=latest, rep=rep, true_beta=pop.true_beta,
                            show_pop=bool(show_pop), centred=centred_on, se_ref=se_ref),
            width="stretch", config=PLOTLY_CONFIG,
        )
        stat_slot.markdown(
            _STAT_WRAP
            + f"<span>B = <b>{finite.size:,}</b></span>"
            + f'<span class="est">Mean {B_HAT}* = {_num(float(finite.mean()) if finite.size else float("nan"))}</span>'
            + f"<span>Bootstrap SE = <b>{_num(bootstrap_se(finite))}</b></span></p>",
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
    if show_pop:
        st.caption("By removing the difference in centres, we can compare sampling variability directly."
                   if centred_on else "Different centres, potentially similar spread.")
    with st.expander("Inspect selection counts of the latest bootstrap sample"):
        if state["last_idx"] is None:
            st.caption("Press “Resample 1” to draw a bootstrap sample.")
        else:
            counts = selection_counts(state["last_idx"], n)
            unique = int((counts > 0).sum())
            st.caption(f"Original sample size n = {n} · bootstrap sample size = {n} · unique observations "
                       f"selected = {unique} · not selected = {n - unique}"
                       + (f" · {degenerate} degenerate resample(s) with no spread in x were left out."
                          if degenerate else ""))
            table = pd.DataFrame({"Student ID": ids, "Hours studied (X)": x.round(2),
                                  "Exam score (Y)": y.round(1), "Times selected": counts})
            st.dataframe(table.sort_values("Times selected", ascending=False), hide_index=True, height=260)

    observed = rep.observed_se
    boot_se = bootstrap_se(slopes)
    _md('<p class="dist-note-heading">Completing the comparison from Why Bootstrapping?</p>')
    _md(
        _se_table_html([
            ("Population sampling", _num(observed, 4), "Reference", ORANGE),
            ("Classical OLS", _num(se_classical, 4), _pct(se_classical, observed), "#64748B"),
            ("Bootstrap", _num(boot_se, 4), _pct(boot_se, observed), BLUE),
        ])
    )
    _md(f'<p class="dist-note-line">{_se_verdict(observed, se_classical, boot_se, rep.typical_classical_se, float(_cfg()["level"]))}</p>')

    with st.expander("How is the bootstrap SE calculated?"):
        st.latex(r"\widehat{SE}_{boot}=\sqrt{\frac{1}{B-1}\sum_{b=1}^{B}\left(\hat\beta_{1,b}^{*}-\bar\beta_1^{*}\right)^2}")
        st.caption("The standard deviation of the B bootstrap slopes; β̄₁* is their mean. Resamples with no "
                   "spread in x (slope undefined) are excluded.")
    with st.expander("Why sample with replacement?"):
        _md('<p class="dist-note-line">Drawing n rows <i>without</i> replacement from n rows just returns the '
            "original sample in a different order — every slope would be identical. With replacement, each "
            "resample mimics a new draw of n independent observations, using the sample as a stand-in for the "
            "population.</p>")
    with st.expander("Why does bootstrap handle heteroscedasticity?"):
        _md('<p class="dist-note-line">The classical SE formula uses one common estimate of the error variance. '
            "The pairs bootstrap resamples entire (X, Y) observations, so it keeps the empirical link between X "
            "and the dispersion of Y: each resampled row brings its own residual at its own X, so wherever the "
            "errors are larger in the sample, they stay larger in every bootstrap sample. Provided the observations are independent draws from the population "
            "(independent random sampling), it estimates the slope's sampling variability consistently without "
            "assuming constant error variance.</p>"
            f'<p class="dist-note-line">It does <b>not</b> remove heteroscedasticity or change {B_HAT}; it only '
            "estimates its uncertainty differently.</p>")
    with st.expander("What is the difference between n and B?"):
        _md('<p class="dist-note-line"><b>n</b> is the size of the original sample: the real information about '
            "the population. A small or unusual sample gives an unreliable bootstrap.</p>"
            '<p class="dist-note-line"><b>B</b> is the number of bootstrap resamples. Increasing B reduces Monte '
            "Carlo noise in the bootstrap SE, but does not add any information about the population.</p>")
    with st.expander("Why do the two distributions have different centres?"):
        _md('<p class="dist-note-line">The population sampling distribution is centred near the <b>true '
            f"population slope</b> β₁ = {_num(pop.true_beta)}. The bootstrap distribution is centred near the "
            f"<b>original sample estimate</b> {B_HAT} = {_num(beta0)}, because every resample comes from that "
            "sample. The bootstrap reproduces the <i>spread</i> of the sampling distribution, not its centre. "
            f"Both are shown as densities on common bins because {REPEATED_R:,} population samples and B "
            "bootstrap regressions give counts on different scales.</p>")

    _md(
        '<p class="dist-transition">We can now estimate uncertainty from one sample. Can we construct a confidence '
        "interval for the true slope?</p>"
    )
    if st.button("Discover Confidence Intervals →", key="bs_boot_next", type="primary", on_click=_goto_confidence):
        st.rerun(scope="app")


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
    fig.update_xaxes(title_text="Slope", gridcolor=GRID, matches="x")  # identical horizontal scales
    return fig


def _ci_hist(slopes, *, low, high, level, beta0, true_beta, se_ref) -> go.Figure:
    """Bootstrap histogram: central `level` region in blue, excluded tails in light grey."""
    s = np.asarray(slopes, dtype=np.float64)
    s = s[np.isfinite(s)]
    edges = _common_edges([s], [beta0], se_ref)
    counts, _ = np.histogram(s, bins=edges)
    mids = (edges[:-1] + edges[1:]) / 2
    width = float(edges[1] - edges[0])
    inside = (mids >= low) & (mids <= high)
    fig = go.Figure()
    for mask, colour, name in ((~inside, "#CBD5E1", "Excluded tails"), (inside, BLUE, f"Central {level:.0%}")):
        fig.add_trace(go.Bar(x=mids[mask], y=counts[mask], width=width * 0.92, name=name,
                             marker=dict(color=colour, line=dict(width=0)),
                             hovertemplate=f"{name}<br>%{{x:.3f}}<br>Count %{{y}}<extra></extra>"))
    tail = f"{(1 - level) / 2 * 100:g}%"
    if np.isfinite(low):
        for v, pos in ((low, "top left"), (high, "top right")):
            fig.add_vline(x=v, line_color=MUTED, line_dash="dot", line_width=1.8, annotation_text=f"{v:.3f}",
                          annotation_position=pos, annotation_font=dict(size=11, color=MUTED))
        for x0, text, anchor in ((low, f"{tail} ◂", "right"), ((low + high) / 2, f"{level:.0%}", "center"),
                                 (high, f"▸ {tail}", "left")):
            fig.add_annotation(x=x0, y=1.0, xref="x", yref="paper", yanchor="bottom", xanchor=anchor, text=f"<b>{text}</b>",
                               showarrow=False, font=dict(size=12, color=BLUE if anchor == "center" else MUTED))
    fig.add_vline(x=beta0, line_color=INK, line_dash="dash", line_width=2)
    if true_beta is not None:
        fig.add_vline(x=true_beta, line_color=ORANGE, line_width=2.4)
    _layout(fig, title=f"Bootstrap distribution with its central {level:.0%}", x_title=f"Bootstrap slope {B_HAT}*",
            y_title="Bootstrap samples", height=400)
    fig.update_layout(showlegend=False, bargap=0, barmode="overlay", margin=dict(t=72))
    return fig


def _goto_ttest() -> None:
    st.session_state.main_lab_tab = "ttest"
    st.session_state.main_lab_lesson_tab = "ttest"


_CI_B_OPTIONS = [1000, 2000, 5000]


def _sync_ci_B(token, shared_n: int | None) -> list[int]:
    """Options for the B slider; on entry (new sample or new shared slopes) snap it to the shared count."""
    options = sorted(set(_CI_B_OPTIONS + ([shared_n] if shared_n else [])))
    sync = (token, shared_n)
    if st.session_state.get("bs_ci_B_sync") != sync:
        st.session_state.bs_ci_B_sync = sync
        st.session_state.bs_ci_B = shared_n or 2000
    elif st.session_state.get("bs_ci_B") not in options:
        st.session_state.bs_ci_B = 2000
    return options


_COVERAGE_STEPS = (
    '<div style="display:flex;flex-wrap:wrap;align-items:center;gap:0.4rem;margin:0.2rem 0 0.4rem 0;'
    'font-size:0.86rem;color:#1E3A8A;">'
    + '<span style="color:#94A3B8;">→</span>'.join(
        f'<span style="border:1px solid #BFDBFE;background:#EFF6FF;border-radius:8px;padding:0.2rem 0.6rem;">'
        f"<b>{text}</b></span>"
        for text in ["Draw a new population sample", "Calculate both confidence intervals",
                     "Check whether they contain the true slope", "Repeat"]
    )
    + "</div>"
)


@st.fragment
def render_confidence_intervals(population) -> None:
    _md(
        '<p class="dist-intro">How can we turn sampling uncertainty into a confidence interval?</p>'
        '<p class="dist-note-line">We have estimated the variability of the slope using one sample. We can now use '
        "this information to construct a range of plausible values for the true population slope.</p>"
        '<ul class="dist-learned-list">'
        "<li><b>Classical method:</b> start from the estimated slope and extend in both directions using its "
        "estimated standard error and a Student's t critical value.</li>"
        "<li><b>Bootstrap percentile method:</b> retain the central portion of the bootstrap distribution.</li></ul>"
    )
    with st.expander("How are the two intervals calculated?"):
        st.latex(r"CI^{classical}=\hat\beta_1\pm t_{1-\alpha/2,\,n-2}\,\widehat{SE}(\hat\beta_1)"
                 r"\qquad\qquad CI^{bootstrap}=\left[\,Q_{\alpha/2},\;Q_{1-\alpha/2}\,\right]")
        st.caption("α = 1 − confidence level. Q are empirical quantiles of the B bootstrap slopes (no normal "
                   "approximation).")
    _scenario_controls("ci", population, draw_label="Draw another original sample")

    pop = _pop(population)
    idx = _sample_idx(population)
    x, y = pop.x[idx], pop.y[idx]
    n = int(idx.size)
    token = _token(population, idx)
    shared = st.session_state.get("bs_boot")
    shared_slopes = None
    if shared is not None and shared["token"] == token:
        finite = shared["slopes"][np.isfinite(shared["slopes"])]
        if finite.size >= 1000:
            shared_slopes = finite
    options = _sync_ci_B(token, None if shared_slopes is None else int(shared_slopes.size))

    opts = st.container(horizontal=True, vertical_alignment="bottom", gap="small")
    with opts:
        level = st.segmented_control("Confidence level", options=[0.90, 0.95, 0.99], default=0.95,
                                     format_func=lambda v: f"{v:.0%}", key="bs_ci_conf") or 0.95
        B = st.select_slider("Bootstrap resamples (B)", options=options, key="bs_ci_B",
                             format_func=lambda v: f"{v:,}", width=240)
        reveal = st.toggle("Reveal true population slope", key="bs_ci_reveal")

    if shared_slopes is not None and int(B) == shared_slopes.size:
        # Continue the Bootstrap Sampling experiment: same sample, same bootstrap slopes.
        slopes = shared_slopes
        st.caption(f"Using the {slopes.size:,} bootstrap slopes you generated in Bootstrap Sampling for this sample.")
    else:
        slopes = _ci_slopes(x, y, token, int(B))
        slopes = slopes[np.isfinite(slopes)]
    a0, b0, se0 = ols_rows(x, y)
    beta0, se_classical = float(b0[0]), float(se0[0])
    level = float(level)
    low_b, high_b = percentile_ci(slopes, level)
    low_c, high_c = (float(v[0]) for v in classical_ci(b0, se0, n, level))
    pct = f"{level:.0%}"
    tail = f"{(1 - level) / 2 * 100:g}%"

    left, right = st.columns([1.2, 1], gap="medium")
    with left:
        st.plotly_chart(
            _ci_hist(slopes, low=low_b, high=high_b, level=level, beta0=beta0,
                     true_beta=pop.true_beta if reveal else None, se_ref=max(bootstrap_se(slopes), se_classical)),
            width="stretch", config=PLOTLY_CONFIG, key="bs_ci_hist",
        )
        st.caption(f"We sort the {slopes.size:,} bootstrap slopes, exclude the lowest {tail} and highest {tail}, "
                   "and use the resulting percentile boundaries as our confidence interval.")
        _md(
            _STAT_WRAP
            + f"<span>Sample {B_HAT} = {_num(beta0)} (dashed)</span>"
            + f'<span class="est">Bootstrap {pct} CI [{_num(low_b)}, {_num(high_b)}]</span>'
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
            '<ul class="dist-learned-list">'
            f"<li><b>Classical:</b> {B_HAT} ± critical value × estimated SE.</li>"
            "<li><b>Bootstrap:</b> lower and upper empirical percentiles.</li></ul>"
        )
        if float(_cfg()["level"]) == 0:
            note = "Under constant error variance, the two methods generally produce similar intervals."
        else:
            w_c, w_b = high_c - low_c, high_b - low_b
            rel = (w_c - w_b) / w_b if np.isfinite(w_b) and w_b > 0 else float("nan")
            here = ("" if not np.isfinite(rel) else
                    f" Here it is {abs(rel):.0%} {'narrower' if rel < 0 else 'wider'} than the bootstrap interval.")
            note = ("Under heteroscedasticity, the classical interval may be too narrow or too wide, because its SE "
                    f"formula assumes constant error variance.{here} The bootstrap interval also varies from sample "
                    "to sample.")
        _md(f'<p class="dist-note-line">{note}</p>')
        with st.expander("Assumptions behind each interval"):
            _md('<p class="dist-note-line"><b>Classical t interval:</b> independent observations, errors with '
                "constant variance, and approximately normal errors (or a large n).</p>"
                '<p class="dist-note-line"><b>Bootstrap percentile interval:</b> independent random sampling of '
                "(X, Y) pairs and a sample large enough to represent the population. It does not assume constant "
                "variance, but its coverage is only approximate, especially for small n.</p>")

    st.divider()
    _md(f'<p class="dist-intro">What does “{pct} confidence” actually mean?</p>')
    _md(_COVERAGE_STEPS)
    run_row = st.container(horizontal=True, vertical_alignment="bottom", gap="small")
    with run_row:
        samples = st.select_slider("Independent population samples", options=[50, 100, 200], value=100,
                                   key="bs_ci_cov_samples", width=240)
        run = st.button("Run coverage experiment", key="bs_ci_cov_run", type="primary")
    _md(
        '<ul class="dist-learned-list" style="font-size:0.86rem;">'
        "<li><b>Homoscedasticity:</b> compare both methods under constant error variance.</li>"
        "<li><b>Heteroscedasticity at extreme X:</b> do classical intervals become too narrow?</li>"
        "<li><b>Heteroscedasticity near mean X:</b> do classical intervals become too wide?</li></ul>"
    )
    cov_key = (_scenario(), n, level, int(samples), population.sha256)
    cached = st.session_state.get("bs_ci_cov")
    if run:
        with st.spinner("Drawing samples and bootstrapping each one…"):
            result = coverage_experiment(pop, n, int(samples), COVERAGE_B, level,
                                         seed=zlib.crc32(repr((cov_key, time.time_ns())).encode()))
        cached = (cov_key, result)
        st.session_state.bs_ci_cov = cached
    if cached is None or cached[0] != cov_key:
        st.caption(f"Each of the {int(samples)} independent population samples gets its own classical interval and "
                   f"its own bootstrap interval (B = {COVERAGE_B} replications within that sample).")
    else:
        result = cached[1]
        c = st.columns(3)
        c[0].metric("Nominal confidence level", pct)
        c[1].metric("Classical t coverage", f"{result.classical_rate:.0%}")
        c[2].metric("Bootstrap percentile coverage", f"{result.bootstrap_rate:.0%}")
        shown = min(int(samples), 100)
        st.plotly_chart(_coverage_figure(result, shown), width="stretch", config=PLOTLY_CONFIG, key="bs_ci_cov_fig")
        moe = 1.96 * np.sqrt(level * (1 - level) / int(samples))
        _md(
            f'<p class="dist-hint">Showing the first {shown} of {int(samples)} samples; both methods use the same '
            "samples. Green intervals contain the true slope (orange line); red ones miss it. With "
            f"{int(samples)} samples, observed coverage fluctuates by roughly ±{moe:.0%} around its true value. "
            f"B = {COVERAGE_B} is the number of bootstrap replications <i>within</i> each sample, not the number "
            "of samples. Bootstrap percentile coverage is itself approximate, particularly for small n.</p>"
        )
    _md(
        f'<p class="dist-takeaway">A {pct} confidence level is the long-run success rate of the method. Once an '
        "interval is computed, the fixed true slope is either inside it or not — the "
        f"{pct} is not the probability that this particular interval contains β₁.</p>"
    )
    _md(
        '<p class="dist-transition">We can now construct a range of plausible values for the true slope. But what '
        "if we want to test a specific hypothesis, such as whether the slope is zero?</p>"
    )
    if st.button("Discover Hypothesis Testing →", key="bs_ci_next", type="primary", on_click=_goto_ttest):
        st.rerun(scope="app")
