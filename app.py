"""
AI Robo-Advisor (educational demo)
----------------------------------
A basic robo-advisor built with Streamlit.

Pipeline:
  1. Risk questionnaire  -> risk score (0-100) -> risk profile
  2. Market data (yfinance) -> expected returns + covariance
  3. Mean-variance optimisation (max Sharpe under a volatility cap)
  4. Monte Carlo projection of the portfolio
  5. Plain-English explanation (Claude if ANTHROPIC_API_KEY is set,
     otherwise a rule-based summary)

DISCLAIMER: For educational purposes only. Not financial advice.

Run:  streamlit run app.py
"""

import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from scipy.optimize import minimize

TRADING_DAYS = 252
RISK_FREE_RATE = 0.04  # annual, adjust as needed

# Asset universe: ticker -> description
UNIVERSE = {
    "VTI": "US Total Stock Market",
    "VXUS": "International Stocks",
    "VWO": "Emerging Markets",
    "BND": "US Total Bond Market",
    "TIP": "Inflation-Protected Bonds",
    "VNQ": "US Real Estate (REITs)",
    "GLD": "Gold",
}

st.set_page_config(page_title="AI Robo-Advisor", page_icon="📈", layout="wide")


# --------------------------------------------------------------------------
# 1. Risk profiling
# --------------------------------------------------------------------------
def compute_risk_score(age, horizon, drop_reaction, experience, income_stability):
    """Combine questionnaire answers into a 0-100 risk score."""
    score = 0
    score += np.clip((65 - age) / 45, 0, 1) * 20           # younger -> more capacity
    score += np.clip(horizon / 30, 0, 1) * 25              # longer horizon
    score += {"Sell everything": 0, "Sell some": 8,
              "Hold": 17, "Buy more": 25}[drop_reaction]   # behavioural tolerance
    score += {"None": 0, "Some": 7, "Experienced": 15}[experience]
    score += {"Unstable": 0, "Moderate": 5, "Very stable": 15}[income_stability]
    return float(np.clip(score, 0, 100))


def risk_profile(score):
    if score < 25:
        return "Conservative"
    if score < 45:
        return "Moderately Conservative"
    if score < 65:
        return "Balanced"
    if score < 85:
        return "Growth"
    return "Aggressive"


def target_volatility(score):
    """Map risk score to max annual portfolio volatility (5% -> 18%)."""
    return 0.05 + (score / 100) * 0.13


# --------------------------------------------------------------------------
# 2. Market data
# --------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def load_prices(tickers, period="5y"):
    data = yf.download(list(tickers), period=period, auto_adjust=True, progress=False)
    prices = data["Close"] if "Close" in data else data
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=tickers[0])
    return prices.dropna(axis=1, how="all").dropna()


def estimate_inputs(prices):
    returns = prices.pct_change().dropna()
    mu_hist = returns.mean() * TRADING_DAYS
    # Shrink historical returns toward a long-run prior (reduces over-fitting)
    mu = 0.5 * mu_hist + 0.5 * 0.06
    cov = returns.cov() * TRADING_DAYS
    return mu, cov, returns


# --------------------------------------------------------------------------
# 3. Optimisation
# --------------------------------------------------------------------------
def portfolio_stats(w, mu, cov):
    ret = float(w @ mu)
    vol = float(np.sqrt(w @ cov @ w))
    return ret, vol


def optimise(mu, cov, max_vol, max_weight=0.40):
    """Maximise Sharpe ratio subject to volatility cap and weight bounds."""
    n = len(mu)
    mu_v, cov_v = mu.values, cov.values
    x0 = np.repeat(1 / n, n)
    bounds = [(0.0, max_weight)] * n

    def neg_sharpe(w):
        r, v = portfolio_stats(w, mu_v, cov_v)
        return -(r - RISK_FREE_RATE) / v

    constraints = [
        {"type": "eq", "fun": lambda w: np.sum(w) - 1},
        {"type": "ineq", "fun": lambda w: max_vol - portfolio_stats(w, mu_v, cov_v)[1]},
    ]
    res = minimize(neg_sharpe, x0, method="SLSQP", bounds=bounds, constraints=constraints)

    if not res.success:  # volatility cap infeasible -> fall back to min variance
        res = minimize(
            lambda w: w @ cov_v @ w, x0, method="SLSQP", bounds=bounds,
            constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1}],
        )
    w = np.clip(res.x, 0, 1)
    w = w / w.sum()
    return pd.Series(w, index=mu.index)


# --------------------------------------------------------------------------
# 4. Monte Carlo projection
# --------------------------------------------------------------------------
def monte_carlo(initial, annual_contrib, years, mu, sigma, n_sims=5000, seed=42):
    rng = np.random.default_rng(seed)
    rets = rng.normal(mu, sigma, size=(n_sims, years))
    values = np.zeros((n_sims, years + 1))
    values[:, 0] = initial
    for t in range(years):
        values[:, t + 1] = values[:, t] * (1 + rets[:, t]) + annual_contrib
    return values


# --------------------------------------------------------------------------
# 5. Explanation
# --------------------------------------------------------------------------
def rule_based_explanation(profile, weights, ret, vol, sharpe):
    top = weights.sort_values(ascending=False).head(3)
    holdings = ", ".join(f"{t} ({w:.0%})" for t, w in top.items())
    return (
        f"Based on your answers you are a **{profile}** investor. "
        f"The portfolio is built around {holdings}. "
        f"It has an estimated expected return of {ret:.1%} per year with "
        f"volatility of {vol:.1%} (Sharpe ratio {sharpe:.2f}). "
        "Diversifying across stocks, bonds and real assets reduces the impact "
        "of any single market falling. Rebalance about once a year."
    )


def ai_explanation(profile, weights, ret, vol, sharpe, horizon):
    """Use Claude when a key is available; otherwise rule-based."""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    fallback = rule_based_explanation(profile, weights, ret, vol, sharpe)
    if not api_key:
        return fallback
    try:
        import anthropic

        client = anthropic.Anthropic(api_key=api_key)
        alloc = {k: f"{v:.1%}" for k, v in weights.items() if v > 0.005}
        prompt = (
            "You are a friendly robo-advisor assistant. In under 150 words, explain "
            "this portfolio to a beginner. Be balanced, mention risks, and do not "
            "promise returns.\n"
            f"Risk profile: {profile}\nHorizon: {horizon} years\nAllocation: {alloc}\n"
            f"Expected return: {ret:.1%}, volatility: {vol:.1%}, Sharpe: {sharpe:.2f}"
        )
        msg = client.messages.create(
            model="claude-sonnet-5-5",
            max_tokens=400,
            messages=[{"role": "user", "content": prompt}],
        )
        return msg.content[0].text
    except Exception as e:  # network, auth, etc.
        return fallback + f"\n\n_(AI explanation unavailable: {e})_"


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------
st.title("📈 AI Robo-Advisor")
st.caption("Educational demo only. This is not financial advice.")

with st.sidebar:
    st.header("Your profile")
    age = st.slider("Age", 18, 80, 30)
    horizon = st.slider("Investment horizon (years)", 1, 40, 15)
    initial = st.number_input("Initial investment ($)", 100, 10_000_000, 10_000, step=500)
    monthly = st.number_input("Monthly contribution ($)", 0, 100_000, 300, step=50)

    st.subheader("Risk questionnaire")
    drop_reaction = st.selectbox(
        "If your portfolio fell 20% in a month, you would:",
        ["Sell everything", "Sell some", "Hold", "Buy more"], index=2,
    )
    experience = st.selectbox("Investing experience", ["None", "Some", "Experienced"], index=1)
    income_stability = st.selectbox("Income stability", ["Unstable", "Moderate", "Very stable"], index=1)

    st.subheader("Asset universe")
    selected = st.multiselect(
        "ETFs to include", list(UNIVERSE), default=list(UNIVERSE),
        format_func=lambda t: f"{t} - {UNIVERSE[t]}",
    )
    run = st.button("Build my portfolio", type="primary", use_container_width=True)

if not run:
    st.info("Fill in your profile in the sidebar, then click **Build my portfolio**.")
    st.stop()

if len(selected) < 2:
    st.error("Select at least two ETFs.")
    st.stop()

# --- Risk profile
score = compute_risk_score(age, horizon, drop_reaction, experience, income_stability)
profile = risk_profile(score)
max_vol = target_volatility(score)

# --- Data + optimisation
with st.spinner("Downloading market data and optimising..."):
    prices = load_prices(tuple(selected))

if prices.empty or prices.shape[1] < 2:
    st.error("Could not download enough market data. Check your internet connection.")
    st.stop()

mu, cov, returns = estimate_inputs(prices)
weights = optimise(mu, cov, max_vol)
p_ret, p_vol = portfolio_stats(weights.values, mu.values, cov.values)
sharpe = (p_ret - RISK_FREE_RATE) / p_vol

# --- Summary metrics
c1, c2, c3, c4 = st.columns(4)
c1.metric("Risk profile", profile, f"score {score:.0f}/100")
c2.metric("Expected return", f"{p_ret:.1%}")
c3.metric("Expected volatility", f"{p_vol:.1%}", f"cap {max_vol:.1%}", delta_color="off")
c4.metric("Sharpe ratio", f"{sharpe:.2f}")

# --- Allocation
left, right = st.columns([1, 1])
with left:
    st.subheader("Recommended allocation")
    alloc = weights[weights > 0.005].sort_values(ascending=False)
    fig = px.pie(values=alloc.values, names=alloc.index, hole=0.45)
    fig.update_traces(textinfo="label+percent")
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Holdings")
    table = pd.DataFrame({
        "Ticker": alloc.index,
        "Asset": [UNIVERSE[t] for t in alloc.index],
        "Weight": [f"{w:.1%}" for w in alloc.values],
        "Amount ($)": [f"{w * initial:,.0f}" for w in alloc.values],
    })
    st.dataframe(table, hide_index=True, use_container_width=True)

# --- Backtest
st.subheader("Historical backtest (5y, buy and hold)")
port_ret = (returns[weights.index] * weights).sum(axis=1)
growth = (1 + port_ret).cumprod() * initial
equal = (1 + returns.mean(axis=1)).cumprod() * initial
bt = go.Figure()
bt.add_trace(go.Scatter(x=growth.index, y=growth, name="Robo-advisor portfolio"))
bt.add_trace(go.Scatter(x=equal.index, y=equal, name="Equal-weight", line=dict(dash="dot")))
bt.update_layout(yaxis_title="Value ($)", margin=dict(t=20), legend=dict(orientation="h"))
st.plotly_chart(bt, use_container_width=True)
dd = (growth / growth.cummax() - 1).min()
st.caption(f"Maximum historical drawdown of the portfolio: {dd:.1%}")

# --- Monte Carlo
st.subheader(f"Projection over {horizon} years (Monte Carlo, 5,000 simulations)")
sims = monte_carlo(initial, monthly * 12, horizon, p_ret, p_vol)
years_axis = np.arange(horizon + 1)
p10, p50, p90 = np.percentile(sims, [10, 50, 90], axis=0)
invested = initial + monthly * 12 * years_axis

mc = go.Figure()
mc.add_trace(go.Scatter(x=years_axis, y=p90, name="90th percentile", line=dict(width=0)))
mc.add_trace(go.Scatter(x=years_axis, y=p10, name="10th-90th range", fill="tonexty",
                        line=dict(width=0)))
mc.add_trace(go.Scatter(x=years_axis, y=p50, name="Median", line=dict(width=3)))
mc.add_trace(go.Scatter(x=years_axis, y=invested, name="Total contributed",
                        line=dict(dash="dash")))
mc.update_layout(xaxis_title="Years", yaxis_title="Value ($)", margin=dict(t=20),
                 legend=dict(orientation="h"))
st.plotly_chart(mc, use_container_width=True)

m1, m2, m3 = st.columns(3)
m1.metric("Pessimistic (10th pct)", f"${p10[-1]:,.0f}")
m2.metric("Median outcome", f"${p50[-1]:,.0f}")
m3.metric("Optimistic (90th pct)", f"${p90[-1]:,.0f}")

# --- Explanation
st.subheader("Why this portfolio?")
st.markdown(ai_explanation(profile, weights, p_ret, p_vol, sharpe, horizon))

st.divider()
st.caption(
    "Disclaimer: This tool uses historical data and simplified models. Past performance "
    "does not guarantee future results. Consult a licensed financial advisor before investing."
)
