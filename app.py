"""Run with streamlit run app.py next to the existing results/ directory."""
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Black-Litterman Strategy", layout="wide")



# Tabs
tab1, tab2 = st.tabs(["Strategy Overview", "Performance"])

# --- Tab 1: Strategy Overview ---
with tab1:

    st.title("Sentiment-Driven Black-Litterman Portfolio Optimization")

    st.markdown("""
    Can investor sentiment on **Stocktwits** improve risk-adjusted returns?

    This backtest compares two portfolios that follow the same optimization
    rules. Only one uses changes in sentiment to adjust expected returns.
    """)

    st.caption("**Backtest period** · January 4, 2016 – March 23, 2020 · Daily rebalancing")

    st.divider()

    st.subheader("Portfolio Comparison")

    col1, col2, col3 = st.columns(3, gap="medium")

    with col1, st.container(border=True):
        st.markdown("#### 🟢 Portfolio with Views")

        st.write(
            "The Black-Litterman model combines market-implied returns "
            "with views derived from changes in investor sentiment."
        )

    with col2, st.container(border=True):
        st.markdown("#### 🔴 Portfolio without Views")

        st.write(
            "The same optimizer uses market-implied returns alone, "
            "keeping all portfolio constraints unchanged."
        )

    with col3, st.container(border=True):
        st.markdown("#### 🔵 Market Portfolio")

        st.write(
            "This benchmark weights each asset by its share of the "
            "total market value of the investment universe."
        )

    st.caption(
        "The same volatility target and transaction cost assumptions "
        "apply to all three portfolios."
    )
    with st.expander("🔬 Strategy Methodology"):
        # --- Tickers Universe ---
        tickers_by_type = {
            "Technology & Growth": ['AAPL', 'AMD', 'AMZN', 'META', 'NFLX', 'TSLA', 'BB'],
            "Biotechnology & Pharmaceuticals": ['AMRN', 'MNKD'],
            "Financials": ['BAC'],
            "Broad Market ETFs": ['QQQ', 'SPY', 'IWM'],
            "Gold Exposure": ['GLD'],
            "Leveraged ETFs": ['JNUG', 'UVXY'],
            "Clean Energy": ['PLUG'],
            "Chinese Equities": ['BABA']
        }

        st.markdown("### 🧾 Ticker Universe")
        st.markdown(
        """The investment universe consists of 18 assets, including individual equities and exchange-traded
        funds (ETFs). Assets were selected based on their discussion volume on Stocktwits to ensure
        sufficient sentiment data for statistical analysis."""
        )


        col1, col2, col3 = st.columns([1,1,1])

        groups = list(tickers_by_type.items())
        half = len(groups) // 2

        for col, subset in zip([col1, col2], [groups[:half], groups[half:]]):
            with col:
                for group, names in subset:
                    st.markdown(f"**{group}:**")
                    st.markdown(", ".join(f"`{ticker}`" for ticker in names) + "\n")
        with col3:
            st.empty()
        # --- Polarity Computation ---
        st.markdown("### 🧮 **Polarity Computation**")
        st.markdown("   - Daily investor sentiment is measured using historical Stocktwits polarity data. The polarity score captures the relative balance between bullish and bearish messages for each asset and ranges from −1 to +1.")
        st.markdown("   - The **polarity score** is defined as:")

        col1, col2, col3 = st.columns([1,1,1])
        with col1:
            st.latex(r"P_{i,t} = \frac{\# \text{Bullish} - \# \text{Bearish}}{\# \text{Bullish} + \# \text{Bearish}}")
        with col2:
            st.latex(r"""
            \begin{array}{rl}
            \scriptstyle \# & \scriptstyle \text{ number of messages} \\
            \scriptstyle i & \scriptstyle \text{ firm} \\
            \scriptstyle t & \scriptstyle \text{ day}
            \end{array}
            """)
        with col3:
            st.empty()
        
        # --- Implied Return Construction ---
        st.markdown("### 📐 Implied Return Construction")
        st.markdown("""
            The starting point of the Black-Litterman model is to derive the expected
            returns implied by a given portfolio through reverse optimization.

            For this strategy, I use a **value-weighted portfolio**, where each asset
            is weighted according to its market value. The resulting implied returns
            serve as a starting point for incorporating sentiment-based views.

            The covariance matrix is estimated using the **Ledoit-Wolf shrinkage estimator**
            over a rolling window of 60 trading days.
            """)

        st.markdown("The implied expected returns are calculated as follows:")
        col1, col2, col3 = st.columns([1,1,1])
        with col1:
            st.latex(
                r"\mu_{\text{implied},t} = r_{f,t-1}\mathbf{1}"
                r"+ \lambda_{\text{mkt}}\Sigma_t w_{\text{VW},t}"
            )

        with col2:
            st.latex(r"""
            \begin{array}{rl}
            \scriptstyle \mu_{\text{implied},t} & \scriptstyle \text{vector of implied expected returns} \\
            \scriptstyle r_{f,t-1} & \scriptstyle \text{previous trading day's risk-free rate} \\
            \scriptstyle \mathbf{1} & \scriptstyle \text{vector of ones} \\
            \scriptstyle \lambda_{\text{mkt}} & \scriptstyle \text{market risk aversion coefficient (set to 2)} \\
            \scriptstyle \Sigma_t & \scriptstyle \text{estimated covariance matrix} \\
            \scriptstyle w_{\text{VW},t} & \scriptstyle \text{value-weighted portfolio weights}
            \end{array}
            """)
        with col3:
            st.empty()
        
        st.markdown("""
            The market risk aversion coefficient is fixed at 2 throughout the backtest.
            The investor's risk aversion, used in the portfolio optimization, can be
            adjusted independently in the **Strategy Performance** tab.
            """) 
        # --- Signal Estimation ---
        st.markdown("### 🧪 **Signal Estimation**")
        st.markdown("- A rolling ordinary least squares (OLS) regression is estimated independently for each asset to assess the relationship between changes in investor sentiment and subsequent changes in daily returns:")


        col1, col2, col3 = st.columns([1, 1, 1])
        with col1:
            st.latex(
                r"\Delta r_{i,t+1} = \alpha_{i,t} + "
                r"\beta_{i,t}\Delta P_{i,t} + \varepsilon_{i,t+1}"
            )
        with col2:
            st.latex(r"""
            \begin{array}{rl}
            \scriptstyle \Delta r_{i,t+1} & \scriptstyle \text{change in return of stock } i \text{ from } t \text{ to } t{+}1 \\
            \scriptstyle \beta_i & \scriptstyle \text{sensitivity to polarity} \\
            \scriptstyle \Delta \text{Polarity}_{i,t} & \scriptstyle \text{change in polarity from } t{-}1 \text{ to } t \\
            \scriptstyle \epsilon_{i,t+1} & \scriptstyle \text{regression residual}
            \end{array}
            """)
        with col3:
            st.empty()

        st.markdown("""
                    Three quantities are extracted from each regression:\n
                    - **Regression coefficient (β)** : Measures the estimated sensitivity of return changes to changes in sentiment.
                    - **T-statistic** : Determines whether a sentiment signal is retained and influences its magnitude.
                    - **Residual variance** : Measures unexplained return variation and determines the uncertainty associated with each view.""")

        # --- View Construction ---
        st.markdown("### 🧠 **View Construction (Q Matrix)**")
        st.markdown("""
                    Sentiment-based views are constructed by adjusting market-implied expected returns using the estimated relationship between changes in sentiment and changes in returns.

                    The adjustment depends on the regression coefficient, the most recent change in polarity and the statistical strength of the estimated relationship.""")
        
        col1, col2 = st.columns([1,2])
        with col1:
            st.empty()
        with col2:
            st.empty()
                   
        st.empty()
        col1, col2 = st.columns([1,2])
        with col1:
            st.latex(r"Q = \mu_{\text{implied}} + \gamma \cdot \Delta \text{ Polarity} \times \beta")
        with col2:
            st.latex(r"""
                \gamma_{i,t} =
                \begin{cases}
                \frac{1}{1+e^{-2(|t_{i,t}|-2)}} & \text{if } |t_{i,t}| > 2 \\
                0 & \text{otherwise}
                \end{cases}
                """)
        st.markdown(r"""
                    Only signals with an absolute t-statistic above 2 are retained. A sigmoid function progressively increases the magnitude of the adjustment as the absolute t-statistic increases.
                    """,unsafe_allow_html=True)

        # --- Omega matrix ---
        st.markdown("### 📏 **Omega Matrix Construction**")
        st.markdown("""
                    The diagonal Omega matrix represents the uncertainty associated with each sentiment-based view.

                    For active views, uncertainty is estimated using the residual variance of the corresponding rolling regression. Higher residual variance reduces the influence of the view on posterior expected returns.

                    Inactive views are assigned an extremely large variance, effectively eliminating their influence on the Black-Litterman update.""")
        col1,col2,col3 = st.columns(3)
        with col1:
            st.latex(r"""
                        \Omega_{ii} =
                        \begin{cases}
                        \sigma^2_{\varepsilon,i} & \text{if } |t_i| > 2 \\
                        +\infty & \text{otherwise}
                        \end{cases}
                        """)
        with col2:
                st.latex(r"""
                \begin{array}{rl}
                \scriptstyle \sigma^2_{\varepsilon,i} & \scriptstyle \text{residual variance of the regression for asset } i \\
                \scriptstyle t_i & \scriptstyle \text{t-statistic of the polarity-return relationship for asset } i \\
                \end{array}
                """)
        with col3:
            st.empty()   
    
        st.markdown("### 🔄 Black-Litterman Posterior Returns")

        st.markdown("""
        The Black-Litterman model combines market-implied expected returns
        with sentiment-based views, accounting for the uncertainty associated
        with both sources of information.
        """)

        st.latex(r"""
        \mu_{BL} =
        \mu_{\text{implied}}
        + \tau\Sigma P^\top
        (P\tau\Sigma P^\top + \Omega)^{-1}
        (Q-P\mu_{\text{implied}})
        """)

        st.markdown(r"""
        - **$P = I$** : Each view corresponds to an absolute return view on an individual asset.
        - **$Q$** : Vector of sentiment-adjusted expected returns.
        - **$\Omega$** : Diagonal matrix of view uncertainty.
        - **$\tau = 0.05$** : Scaling parameter controlling uncertainty in the prior.

        The resulting posterior expected returns are used as inputs
        to the portfolio optimization process.
        """)
        
        
        st.markdown("### 🧩 Portfolio Optimization & Constraints")

        st.markdown("""
        Portfolio weights are determined through mean-variance optimization,
        with an additional penalty to limit portfolio turnover.
        """)

        st.latex(r"""
        \min_{w}
        \quad
        \frac{1}{2} w^\top \Sigma_t w
        - \frac{w^\top \mu_t}{\lambda}
        + \eta \left\lVert e_t w - w_{\text{pre-trade},t} \right\rVert_1
        """)

        st.markdown(r"""
        - $\lambda$ : Investor risk aversion coefficient.
        - $\eta$ : Turnover penalty coefficient.
        - $e_t$ : Exposure multiplier determined by volatility targeting.
        - $w_{\text{pre-trade},t}$ : Portfolio weights before rebalancing.
        """)

        st.markdown("""
        Portfolio weights sum to 100% before exposure adjustment.
        Individual weight limits and short-selling permissions depend
        on the selected constraints. When short selling is enabled,
        gross exposure may exceed 100%.
        """)

        st.markdown("### 🎯 Volatility Targeting")

        st.markdown("""
        Portfolio exposure is adjusted using an exponentially weighted
        volatility estimate with a span of 20 trading days.
        """)

        st.latex(r"""
        e_t = \min \left(1, \frac{\sigma_{\text{target}}}{\hat{\sigma}_t}\right)
        """)

        st.markdown(r"""
        - $e_t$ — Portfolio exposure multiplier.
        - $\sigma_{\text{target}}$ — Target annualized volatility.
        - $\hat{\sigma}_t$ — Estimated annualized volatility before exposure adjustment.
        """)

        st.markdown("""
        When estimated volatility exceeds the target, exposure to risky
        assets is proportionally reduced. The remaining capital is allocated
        to cash, earning the effective federal funds rate.

        When volatility falls below the target, the original portfolio
        allocation is maintained.
        """)


        st.markdown("### 🧪 Backtesting & Parameter Selection")

        st.markdown("""
        The application provides access to 4,752 precomputed parameter
        configurations for each optimized strategy.

        Users can manually adjust portfolio parameters or select
        historically optimized configurations based on four criteria:

        - **Max Sharpe** : Highest annualized Sharpe ratio.
        - **Min Volatility** : Lowest annualized volatility.
        - **Min Drawdown** : Smallest maximum drawdown in absolute terms.
        - **Max Return** : Highest annualized return.

        Transaction costs and short-selling permissions remain fixed
        when selecting a predefined configuration.

        **Methodological limitation:** Parameter selection is based on
        historical backtest performance. The best-performing configurations
        are identified retrospectively and may be subject to selection bias.
        Past performance does not guarantee future results.
        """)

# --- Tab 2: Performance -----------------------------------------------------
# All reported metrics come from the backtest exports. Only descriptive
# differences and chart coordinates are computed here.
PORTFOLIOS = {
    "BL": ("With views", "#21B486"),
    "NV": ("Without views", "#EE7276"),
    "VW": ("Market", "#518FF0"),
}
METRICS = {
    "Total Return": "Total return",
    "Annualized Return": "Ann. return",
    "Annualized Volatility": "Ann. volatility",
    "Annualized Sharpe Ratio": "Sharpe",
    "Max Drawdown": "Max drawdown",
}
PRESETS = {
    "Max Sharpe": ("Annualized Sharpe Ratio", "max", "Highest annualized Sharpe ratio"),
    "Min Volatility": ("Annualized Volatility", "min", "Lowest annualized volatility"),
    "Min Drawdown": ("Max Drawdown", "max", "Smallest peak-to-trough loss"),
    "Max Return": ("Annualized Return", "max", "Highest annualized return"),
}
HORIZON = 60
CONTROL_KEYS = {
    "risk": "risk_aversion_value", "tp": "turnover_penalty",
    "cap": "cap_label", "tv": "target_vol_label", "tc": "trans_cost_label",
}
CONTROL_LABELS = {
    "risk": "Risk aversion", "tp": "Turnover penalty", "cap": "Weight cap",
    "tv": "Target volatility", "tc": "Transaction costs",
}
CONTROL_HELP = {
    "risk": "Higher values give less weight to expected return relative to portfolio risk.",
    "tp": "A higher penalty discourages trading. The penalty is separate from transaction costs.",
    "cap": "Maximum absolute weight per asset in the optimized portfolios, before exposure scaling.",
    "tv": "Annual volatility target for all three portfolios. Exposure is scaled down only when estimated volatility exceeds the target.",
    "tc": "Cost per unit traded. For example, 0.10% is 10 basis points on the amount bought or sold.",
}


@st.cache_resource(show_spinner=False, max_entries=9)
def read_export(path, modified_ns, size):
    """Share read-only source tables across reruns. Copy before any transformation."""
    path = Path(path)
    is_metric = path.name.startswith("metric_")
    frame = pd.read_csv(path, index_col=0, parse_dates=not is_metric)
    if is_metric:
        return frame.loc[list(METRICS)].astype(float)
    if not isinstance(frame.index, pd.DatetimeIndex) or not frame.index.is_unique:
        raise ValueError(f"Invalid date index in {path.name}.")
    return frame if frame.index.is_monotonic_increasing else frame.sort_index()


def exports():
    root = Path(__file__).resolve().parent / "results"
    if not root.is_dir():
        root = Path.cwd() / "results"
    files = {
        (kind, code): root / f"{kind}_df_{code}.csv"
        for kind in ("metric", "cum_ret", "drawdown") for code in PORTFOLIOS
    }
    missing = [f.name for f in files.values() if not f.is_file()]
    if missing:
        raise ValueError("Missing files in results/ — " + ", ".join(missing))
    tables = {}
    for item, path in files.items():
        meta = path.stat()
        tables[item] = read_export(str(path), meta.st_mtime_ns, meta.st_size)
    return tables


@st.cache_data(show_spinner=False, max_entries=3)
def parameter_grid(names, market_names):
    """Parse labels once and match numeric values exactly, including zero costs."""
    def parse(labels):
        rows = [dict(part.split("=", 1) for part in label.split("_")) for label in labels]
        return pd.DataFrame(rows, index=labels).replace("none", "inf").astype(float)

    grid = parse(names)
    grid = grid.loc[grid["win"].eq(HORIZON)]
    market = parse(market_names)
    if grid.empty or market.empty:
        raise ValueError("The requested backtest is missing from the results.")
    keys = ["tc", "short", "risk", "tp", "cap", "tv"]
    if grid.duplicated(keys).any() or market.duplicated(["tc", "tv"]).any():
        raise ValueError("Duplicate parameter combinations in the metric files.")
    return grid, market


def control_text(field, value):
    if np.isinf(value):
        return "No cap" if field == "cap" else "Off"
    if field == "risk":
        return f"{value:g}"
    if field == "tp":
        return f"{value:.4f}"
    return f"{value:.2%}" if field == "tc" else f"{value:.0%}"


def options_for(grid):
    options = {}
    for field in CONTROL_KEYS:
        # The first choice matches the default of the original app.
        ordered = sorted(grid[field].unique(), key=lambda x: (not np.isinf(x), x))
        options[field] = {control_text(field, x): float(x) for x in ordered}
    return options


def manual_selection():
    st.session_state["perf_preset"] = None


def reset_selection():
    for key in [*CONTROL_KEYS.values(), "short_sell_toggle", "perf_preset"]:
        st.session_state.pop(key, None)


def apply_preset(label, values):
    for field, value in values.items():
        st.session_state[CONTROL_KEYS[field]] = value
    st.session_state["perf_preset"] = label


def preset_choices(eligible, metrics):
    # Drawdowns are negative, so the least severe drawdown is the maximum.
    scores = metrics.loc[:, eligible.index]
    winners = {}
    for label, (metric, direction, _) in PRESETS.items():
        row = scores.loc[metric].dropna()
        if row.empty:
            continue
        name = row.idxmax() if direction == "max" else row.idxmin()
        winners[label] = {
            field: control_text(field, eligible.at[name, field])
            for field in ("risk", "tp", "cap", "tv")
        }
    return winners


def controls(grid, metrics):
    choices = options_for(grid)
    for field, key in CONTROL_KEYS.items():
        if st.session_state.get(key) not in choices[field]:
            st.session_state[key] = next(iter(choices[field]))
            manual_selection()
    tc = choices["tc"][st.session_state[CONTROL_KEYS["tc"]]]
    short = int(st.session_state.get("short_sell_toggle", False))
    eligible = grid.loc[grid["tc"].eq(tc) & grid["short"].eq(short)]
    winners = preset_choices(eligible, metrics)
    active = st.session_state.get("perf_preset")

    with st.container(key="perfcontrols", border=True):
        with st.container(key="perfpresets"):
            row = st.columns(5, gap="small", vertical_alignment="center")
            for slot, (label, (_, _, hint)) in zip(row, PRESETS.items()):
                slot.button(
                    label, key="preset_" + label.replace(" ", "_"),
                    type="primary" if active == label else "secondary",
                    help=f"{hint} for the portfolio with views. Costs and short selling stay fixed.",
                    disabled=label not in winners, use_container_width=True,
                    on_click=apply_preset, args=(label, winners.get(label, {})),
                )
            row[-1].toggle("Short selling", key="short_sell_toggle", on_change=manual_selection)

        with st.container(key="perfinputs"):
            selected = {}
            for col, (field, key) in zip(st.columns(5), CONTROL_KEYS.items()):
                value = col.selectbox(
                    CONTROL_LABELS[field], list(choices[field]),
                    key=key, help=CONTROL_HELP[field], on_change=manual_selection,
                )
                selected[field] = choices[field][value]
        selection = f"{active} selected" if active else "Historical presets"
        st.caption(
            f"**{selection}** · Each preset ranks {len(eligible):,} configurations of the portfolio "
            "with views over this backtest, holding costs and short selling fixed."
        )
    selected["short"] = short
    return selected


def match_one(grid, params):
    matches = grid
    for field, value in params.items():
        matches = matches.loc[matches[field].eq(value)]
    if len(matches) != 1:
        raise ValueError("This combination is unavailable. Change a setting or reset the controls.")
    return matches.index[0]


def selected_results(tables, grid, market, params):
    label = match_one(grid, params)
    benchmark = match_one(market, {f: params[f] for f in ("tc", "tv")})
    scores, daily, losses = {}, {}, {}
    for code, (name, _) in PORTFOLIOS.items():
        key = benchmark if code == "VW" else label
        scores[code] = tables["metric", code][key]
        series = pd.concat({
            "return": tables["cum_ret", code][key] - 1.0,
            "drawdown": tables["drawdown", code][key],
        }, axis=1).sort_index()
        # No extrapolation past a total loss. The terminal -100% is a real point.
        exhausted = series.index[series["return"].le(-1.0)]
        if len(exhausted):
            losses[code] = exhausted[0]
            series = series.loc[:exhausted[0]]
        series = series.dropna(how="all")
        if series.empty or not np.isfinite(series.to_numpy()).all():
            raise ValueError(f"Incomplete return or drawdown data for {name}.")
        daily[code] = series
    return pd.DataFrame(scores).T, daily, losses


def date_label(day):
    return f"{day.day} {day.strftime('%b %Y')}"


def number(metric, value, *, delta=False):
    if not np.isfinite(value):
        return "—"
    if metric == "Annualized Sharpe Ratio":
        text = f"{value:+.2f}" if delta else f"{value:.2f}"
    elif delta:
        text = f"{100 * value:+.2f} pp"
    else:
        text = f"{value:.2%}"
    return text.replace("-", "−")


def comparison_table(scores, daily, losses):
    heads = "".join(f'<th scope="col">{title}</th>' for title in METRICS.values())
    body = []
    for code, (name, color) in PORTFOLIOS.items():
        note = f'<small>Through {date_label(losses[code])}</small>' if code in losses else ""
        cells = "".join(f"<td>{number(m, scores.at[code, m])}</td>" for m in METRICS)
        body.append(
            f'<tr><th scope="row"><span class="pf-dot" style="background:{color}"></span>'
            f'{name}{note}</th>{cells}</tr>'
        )
    comparable = not losses and daily["BL"].index.equals(daily["NV"].index)
    if comparable:
        change = scores.loc["BL"] - scores.loc["NV"]
        cells = "".join(f"<td>{number(m, change[m], delta=True)}</td>" for m in METRICS)
        body.append(f'<tr class="pf-difference"><th scope="row">With − without views</th>{cells}</tr>')
    st.html(
        '<div class="pf-wrap"><table class="pf-table" aria-label="Portfolio performance">'
        f'<thead><tr><th scope="col">Portfolio</th>{heads}</tr></thead>'
        f'<tbody>{"".join(body)}</tbody></table></div>'
    )
    if comparable:
        st.caption("Differences are in percentage points (pp), except for the Sharpe ratio. A positive drawdown difference means a smaller loss.")
    else:
        st.caption("The series cover different periods. Each row uses its own available history.")


def comparison_export(params, scores, daily):
    """Keep original precision in machine-readable, reproducible downloads."""
    names = {key: spec[0] for key, spec in PORTFOLIOS.items()}
    summary = scores.copy()
    summary["Start"] = [daily[k].index[0].date() for k in summary.index]
    summary["End"] = [daily[k].index[-1].date() for k in summary.index]
    summary = summary.rename(index=names)
    summary.index.name = "Portfolio"
    series = pd.concat([
        frame.rename(columns={"return": f"{names[k]} - cumulative return",
                              "drawdown": f"{names[k]} - drawdown"})
        for k, frame in daily.items()
    ], axis=1).sort_index()
    series.index.name = "Date"
    configuration = {
        "Window (trading days)": HORIZON,
        **{CONTROL_LABELS[k]: control_text(k, params[k]) for k in CONTROL_KEYS},
        "Short selling": "On" if params["short"] else "Off",
        "Preset (in-sample)": st.session_state.get("perf_preset") or "Manual",
    }
    settings = pd.Series(configuration, name="Value").rename_axis("Parameter")
    buffer = BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
        for filename, data in [("metrics", summary), ("daily", series), ("settings", settings)]:
            archive.writestr(f"{filename}.csv", data.to_csv().encode("utf-8-sig"))
    return buffer.getvalue()


def performance_chart(daily, losses):
    """Two plots on the same trading calendar, with one shared time axis."""
    fig = go.Figure()
    for code, (name, color) in PORTFOLIOS.items():
        frame = daily[code]
        days = frame.index.strftime("%Y-%m-%d").tolist()
        for field, axis, suffix in (("return", "y", "return"), ("drawdown", "y2", "drawdown")):
            fig.add_trace(go.Scatter(
                x=days, y=frame[field].tolist(), yaxis=axis, mode="lines",
                name=name, legendgroup=code, showlegend=field == "return",
                line=dict(color=color, width=2.25 if code == "BL" else 1.7),
                connectgaps=False,
                hovertemplate=f"<b>{name}</b>  {suffix}  %{{y:.2%}}<extra></extra>",
            ))
    for code, day in losses.items():
        name, color = PORTFOLIOS[code]
        fig.add_trace(go.Scatter(
            x=[day.strftime("%Y-%m-%d")], y=[-1], mode="markers",
            marker=dict(size=9, color=color, line=dict(width=1, color="white")),
            name=f"{name} · Total loss", legendgroup=code, showlegend=False,
            hoverinfo="skip",
        ))
    grid = "rgba(135,149,171,0.17)"
    zero = "rgba(135,149,171,0.46)"
    ystyle = dict(tickformat=".0%", showgrid=True, gridcolor=grid,
                  zeroline=True, zerolinecolor=zero, automargin=True,
                  fixedrange=True, rangemode="tozero", ticklabelposition="outside")
    start = min(d.index[0] for d in daily.values())
    end = max(d.index[-1] for d in daily.values())
    fig.update_layout(
        height=510, margin=dict(t=42, l=8, b=8, r=16),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Source Sans Pro, Arial, sans-serif", size=13),
        hovermode="x unified", dragmode="zoom",
        hoverlabel=dict(bgcolor="#182333", bordercolor="#394C60",
                        font=dict(color="#F4F7FC", size=13)),
        legend=dict(orientation="h", x=0, y=1.03, xanchor="left", yanchor="bottom",
                    font=dict(size=13), tracegroupgap=8, groupclick="togglegroup"),
        xaxis=dict(
            type="date", range=[start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")],
            anchor="y2", showgrid=False, automargin=True, nticks=8,
            tickformat="%b %Y", hoverformat="%d %b %Y", showspikes=True,
            spikecolor="#8997AA", spikemode="across", spikethickness=1,
            spikedash="dot", spikesnap="data",
        ),
        yaxis=dict(**ystyle, domain=[0.41, 1.0], nticks=6,
                   title=dict(text="Cumulative return", standoff=10)),
        yaxis2=dict(**ystyle, domain=[0.0, 0.31], nticks=4,
                    title=dict(text="Drawdown", standoff=10)),
    )
    if "hoversubplots" in fig.layout:
        fig.update_layout(hoversubplots="axis")
    return fig


def dashboard_styles():
    # Scoped to the Performance tab. The overview keeps its original theme.
    st.html("""
    <style>
    .st-key-performance {
        --pf-border: rgba(136,151,172,.27);
        --pf-muted: rgba(136,151,172,.085);
        --pf-accent: #21b486;
    }
    .st-key-performance .pf-title {
        font-size: clamp(1.45rem, 3vw, 2rem);
        font-weight: 650; letter-spacing: -.025em; line-height: 1.16;
        margin: 0 0 .35rem; padding: 0;
    }
    .st-key-performance .pf-period {
        font-size: .91rem; opacity: .77; line-height: 1.4;
    }
    .st-key-performance .st-key-perfcontrols {
        background: rgba(135,149,171,.032);
        border-radius: 12px;
    }
    .st-key-performance .st-key-perfcontrols [data-testid="stVerticalBlock"] {
        gap: .7rem;
    }
    .st-key-performance .st-key-perfpresets button {
        min-height: 2.35rem; border-radius: 8px;
    }
    .st-key-performance .st-key-perfpresets button p {
        font-size: .93rem; font-weight: 600;
    }
    .st-key-performance .st-key-perfpresets button[kind="primary"] {
        background-color: rgba(33,180,134,.14); color: inherit;
        border-color: var(--pf-accent); box-shadow: inset 0 -2px var(--pf-accent);
    }
    .st-key-performance .st-key-perfpresets button:hover {
        border-color: var(--pf-accent); color: inherit;
    }
    .st-key-performance [data-testid="stWidgetLabel"] p { font-weight: 550; }
    .st-key-performance .pf-wrap {
        overflow-x: auto; border: 1px solid var(--pf-border);
        border-radius: 12px; width: 100%; box-sizing: border-box;
    }
    .st-key-performance table.pf-table {
        margin: 0; width: 100%; min-width: 675px; border-collapse: collapse;
        font-size: .98rem; line-height: 1.3; font-variant-numeric: tabular-nums;
        background: transparent; color: inherit;
    }
    .st-key-performance .pf-table th, .st-key-performance .pf-table td {
        text-align: right; border: none; padding: .75rem clamp(.45rem, 1.2vw, 1.25rem);
        white-space: nowrap; vertical-align: middle;
    }
    .st-key-performance .pf-table thead th {
        font-size: .86rem; font-weight: 600; background: var(--pf-muted);
    }
    .st-key-performance .pf-table tbody th {font-weight: 550;}
    .st-key-performance .pf-table th:first-child {text-align: left;}
    .st-key-performance .pf-table tbody tr {border-top: 1px solid var(--pf-border);}
    .st-key-performance .pf-table tbody tr:first-child {font-weight: 650;}
    .st-key-performance .pf-table tbody tr:hover {background-color: var(--pf-muted);}
    .st-key-performance .pf-dot {
        display: inline-block; border-radius: 50%; width: .62rem;
        height: .62rem; margin-right: .6rem; vertical-align: .025rem;
    }
    .st-key-performance .pf-table small {
        display: block; margin: .15rem 0 0 1.22rem; opacity: .8;
    }
    .st-key-performance .pf-table tr.pf-difference {
        font-size: .91rem; font-weight: 600; background: rgba(60,150,165,.085);
    }
    @media (max-width: 960px) {
        .st-key-performance .pf-table th, .st-key-performance .pf-table td {padding: .65rem .5rem;}
        .st-key-performance .st-key-perfinputs [data-testid="stHorizontalBlock"] {flex-wrap: wrap;}
        .st-key-performance .st-key-perfinputs [data-testid="stHorizontalBlock"] > div {
            flex: 1 1 135px; min-width: 118px;
        }
    }
    @media (max-width: 710px) {
        .st-key-performance .pf-table tbody th:first-child {
            white-space: normal; min-width: 105px; max-width: 128px;
        }
        .st-key-performance .st-key-perfpresets [data-testid="stHorizontalBlock"],
        .st-key-performance .st-key-perfheader [data-testid="stHorizontalBlock"] {
            flex-wrap: wrap; gap: .6rem;
        }
        .st-key-performance .st-key-perfpresets [data-testid="stHorizontalBlock"] > div,
        .st-key-performance .st-key-perfheader [data-testid="stHorizontalBlock"] > div,
        .st-key-performance .st-key-perfinputs [data-testid="stHorizontalBlock"] > div {
            flex: 1 1 43%; min-width: 115px; width: auto !important;
        }
        .st-key-performance .st-key-perfheader [data-testid="stHorizontalBlock"] > div:first-child {
            flex-basis: 100%;
        }
    }
    </style>
    """)


def render_performance():
    dashboard_styles()
    tables = exports()
    grid, market = parameter_grid(tuple(tables["metric", "BL"].columns),
                                  tuple(tables["metric", "VW"].columns))
    calendar = tables["cum_ret", "VW"].index
    with st.container(key="perfheader"):
        title, reset, download = st.columns([5, 1, 1.5], vertical_alignment="center")
        title.html(
            '<h2 class="pf-title">Portfolio performance</h2>'
            f'<div class="pf-period">{date_label(calendar[0])} – {date_label(calendar[-1])}'
            ' &nbsp;·&nbsp; Daily rebalancing &nbsp;·&nbsp; Net of trading costs</div>'
        )
        reset.button("Reset", key="perf_reset", on_click=reset_selection,
                     help="Restore the original backtest settings.", use_container_width=True)

    params = controls(grid, tables["metric", "BL"])
    scores, daily, losses = selected_results(tables, grid, market, params)
    download.download_button(
        "Export data", data=comparison_export(params, scores, daily),
        file_name="portfolio_comparison.zip", mime="application/zip",
        key="perf_download", icon=":material/download:", use_container_width=True,
        help="Download metrics, daily cumulative returns and drawdowns, and the selected settings as CSV files.",
    )
    for code, day in losses.items():
        st.warning(
            f"**{PORTFOLIOS[code][0]} · Total loss on {date_label(day)}.** "
            "The portfolio lost 100% of its initial capital. Its chart and performance metrics "
            "end on that date. The other portfolios continue through the backtest."
        )
    comparison_table(scores, daily, losses)
    with st.container(border=True, key="perfchart"):
        st.plotly_chart(
            performance_chart(daily, losses), use_container_width=True,
            key="perf_returns_drawdown",
            config={"displaylogo": False, "scrollZoom": False, "displayModeBar": False,
                    "doubleClick": "reset"},
        )
        st.caption("Hover to compare portfolios. Drag to zoom in, double-click to reset, or select a legend entry to hide a portfolio.")


with tab2, st.container(key="performance"):
    try:
        render_performance()
    except (OSError, KeyError, ValueError) as error:
        st.error(f"Unable to display this backtest. {error}")
