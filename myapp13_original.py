"""Bloomberg-style portfolio dashboard, reconstructed from Topic 2 PDF pp. 57-70.
Run: streamlit run myapp13.py
Research/demo only; not investment advice.
"""
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.express as px
import plotly.graph_objects as go
from scipy.optimize import minimize

st.set_page_config(page_title="Bloomberg Portfolio Terminal", layout="wide")
st.title("📊 Bloomberg-Style Portfolio Terminal")
st.caption("Portfolio analytics • risk • signals • backtest • factors | Educational demonstration")

@st.cache_data(ttl=3600, show_spinner=False)
def download_close(tickers, start):
    raw = yf.download(tickers, start=start, auto_adjust=True, progress=False, threads=False)
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        data = raw['Close']
    else:
        data = raw[['Close']].rename(columns={'Close': tickers[0]})
    if isinstance(data, pd.Series):
        data = data.to_frame(name=tickers[0])
    return data.reindex(columns=tickers).dropna(how='all').ffill()

with st.sidebar:
    st.header("Portfolio Builder")
    raw_tickers = st.text_input("Tickers (comma-separated)", "AAPL,MSFT,NVDA")
    ticker_list = list(dict.fromkeys(t.strip().upper() for t in raw_tickers.split(',') if t.strip()))
    start_date = st.date_input("Start Date", pd.Timestamp('2023-01-01'))
    st.subheader("Weights")
    raw_weights = np.array([st.slider(t, 0.0, 1.0, 1.0 / max(1, len(ticker_list)), 0.01) for t in ticker_list])
    max_weight = st.slider("Maximum optimized weight", 0.1, 1.0, 0.5, 0.05)

if not ticker_list:
    st.error("Enter at least one ticker.")
    st.stop()
if max_weight * len(ticker_list) < 1 - 1e-9:
    st.error("Optimization constraint infeasible: maximum weight × number of assets must be ≥ 1.")
    st.stop()
weights = raw_weights / raw_weights.sum() if raw_weights.sum() else np.ones(len(ticker_list)) / len(ticker_list)
allocation = pd.DataFrame({'Ticker': ticker_list, 'Weight': weights})

with st.spinner("Downloading prices from Yahoo Finance..."):
    prices = download_close(ticker_list, str(start_date))
    spy_prices = download_close(['SPY'], str(start_date))
    factor_prices = download_close(['SPY', 'QQQ', 'IWM', '^VIX'], str(start_date))

if prices.empty or spy_prices.empty:
    st.error("No market data returned. Check tickers, Internet connection and start date.")
    st.stop()
missing = [t for t in ticker_list if t not in prices or prices[t].dropna().empty]
if missing:
    st.error(f"No price data for: {', '.join(missing)}. Please remove invalid tickers.")
    st.stop()
prices = prices[ticker_list].dropna()
if len(prices) < 60:
    st.error("Need at least 60 common trading days to calculate this dashboard. Choose an earlier date.")
    st.stop()
returns = prices.pct_change().dropna()
portfolio_returns = returns.dot(weights).rename('Portfolio')
portfolio_cum = (1 + portfolio_returns).cumprod()
mean_returns = returns.mean() * 252
cov_matrix = returns.cov() * 252
asset_stats = pd.DataFrame({'Return': mean_returns, 'Volatility': np.sqrt(np.diag(cov_matrix))})

def performance(w):
    annual_return = float(np.dot(w, mean_returns))
    volatility = float(np.sqrt(max(np.dot(w, cov_matrix @ w), 0)))
    sharpe = annual_return / volatility if volatility > 1e-12 else 0.0
    return annual_return, volatility, sharpe

optimizer = minimize(lambda w: -performance(w)[2], weights, method='SLSQP',
                     bounds=[(0.0, max_weight)] * len(weights),
                     constraints={'type': 'eq', 'fun': lambda w: w.sum() - 1},
                     options={'maxiter': 1000})
opt_weights = optimizer.x if optimizer.success else weights
if not optimizer.success:
    st.warning('Optimizer did not converge; showing the current allocation.')
opt_return, opt_vol, opt_sharpe = performance(opt_weights)
opt_cum = (1 + returns.dot(opt_weights)).cumprod()

# Monte Carlo efficient frontier
rng = np.random.default_rng(42)
mc_rows = []
for _ in range(1000):
    w = rng.dirichlet(np.ones(len(weights)))
    ret, vol, sharpe = performance(w)
    mc_rows.append((ret, vol, sharpe))
mc_df = pd.DataFrame(mc_rows, columns=['Return', 'Volatility', 'Sharpe'])

spy = spy_prices['SPY']
spy_returns = spy.pct_change().dropna()
aligned = pd.concat([portfolio_returns, spy_returns.rename('SPY')], axis=1).dropna()
if aligned.empty:
    st.error('No overlapping dates between portfolio and SPY.')
    st.stop()
portfolio_aligned = aligned['Portfolio']
spy_aligned = aligned['SPY']
spy_cum = (1 + spy_aligned).cumprod()
portfolio_cum_aligned = (1 + portfolio_aligned).cumprod()
spy_drawdown = spy_cum / spy_cum.cummax() - 1
portfolio_drawdown = portfolio_cum / portfolio_cum.cummax() - 1
rolling_vol = portfolio_returns.rolling(20).std() * np.sqrt(252)
rolling_spy_vol = spy_aligned.rolling(20).std() * np.sqrt(252)
rolling_beta = portfolio_aligned.rolling(20).cov(spy_aligned) / spy_aligned.rolling(20).var().replace(0, np.nan)
rolling_alpha = portfolio_aligned.rolling(20).mean() - rolling_beta * spy_aligned.rolling(20).mean()
portfolio_total = 100 * (portfolio_cum_aligned.iloc[-1] - 1)
spy_total = 100 * (spy_cum.iloc[-1] - 1)
alpha = portfolio_total - spy_total
p_vol = portfolio_returns.std() * np.sqrt(252)
p_sharpe = portfolio_returns.mean() * 252 / p_vol if p_vol else np.nan

factor_returns = factor_prices.pct_change().dropna()
factor_betas = {}
for factor in factor_returns.columns:
    pair = pd.concat([portfolio_returns, factor_returns[factor]], axis=1).dropna()
    var = pair.iloc[:, 1].var() if len(pair) > 2 else np.nan
    factor_betas[factor] = pair.iloc[:, 0].cov(pair.iloc[:, 1]) / var if pd.notna(var) and var > 0 else np.nan
factor_table = pd.DataFrame({'Factor': list(factor_betas), 'Beta': list(factor_betas.values())})
market_beta = factor_betas.get('SPY', np.nan)
capm_alpha = portfolio_returns.mean() * 252 - market_beta * spy_returns.mean() * 252
treynor = portfolio_returns.mean() * 252 / market_beta if pd.notna(market_beta) and abs(market_beta) > 1e-9 else np.nan

spy_ma50 = spy.rolling(50).mean()
spy_ma200 = spy.rolling(200).mean()
trend = (spy_ma50 > spy_ma200).astype(int)
momentum = (spy.pct_change(12) > 0).astype(int)
spy_vol_regime = spy_returns.rolling(20).std() * np.sqrt(252)
vol_threshold = spy_vol_regime.quantile(0.7)
vol_signal = (spy_vol_regime < vol_threshold).astype(int)
regime_df = pd.concat([trend.rename('trend'), momentum.rename('momentum'), vol_signal.rename('vol')], axis=1).dropna()
regime_score = regime_df.mean(axis=1)
regime_state = pd.Series(np.select([regime_score > .66, regime_score < .33], ['BULL', 'BEAR'], default='NEUTRAL'), index=regime_score.index)
current_regime = regime_state.iloc[-1]

# Strategy: BULL optimized, NEUTRAL equal weight, BEAR cash (0% daily return).
# Historical hindsight optimization: illustrative backtest, NOT out-of-sample.
strategy_index = returns.index.intersection(regime_state.index)
strategy_returns = pd.Series(index=strategy_index, dtype=float)
for day in strategy_index:
    state = regime_state.loc[day]
    w = opt_weights if state == 'BULL' else (np.zeros(len(weights)) if state == 'BEAR' else np.ones(len(weights)) / len(weights))
    strategy_returns.loc[day] = float(returns.loc[day].dot(w))
strategy_cum = (1 + strategy_returns).cumprod()

signals = pd.DataFrame(index=prices.index)
for t in ticker_list:
    signals[t] = (prices[t].rolling(20).mean() > prices[t].rolling(50).mean()).astype(int)
portfolio_signal = signals.mean(axis=1).rename('Bullish Share')
final_signal = 'BUY' if portfolio_signal.iloc[-1] > .5 else 'SELL'

# Approximate 12-day momentum proxy and rolling correlation
spy_momentum = spy.pct_change(12)
fac_df = pd.concat([portfolio_returns, spy_returns.rename('market'), spy_momentum.rename('momentum')], axis=1).dropna()
rolling_momentum_corr = fac_df['Portfolio'].rolling(20).corr(fac_df['momentum'])

# A basic rolling stock beta table vs SPY
individual_betas = {}
for t in ticker_list:
    pair = pd.concat([returns[t], spy_returns], axis=1).dropna()
    v = pair.iloc[:, 1].var()
    individual_betas[t] = pair.iloc[:, 0].cov(pair.iloc[:, 1]) / v if v > 0 else np.nan
latest_betas = pd.Series(individual_betas, name='Beta').sort_values(ascending=False)

portfolio_tab, risk_tab, signals_tab, backtest_tab, factors_tab = st.tabs(['📊 Portfolio', '⚠️ Risk', '📈 Signals', '🧪 Backtest', '🧬 Factors'])
with portfolio_tab:
    st.subheader('Portfolio Engine')
    cols = st.columns(5)
    cols[0].metric('Portfolio Return', f'{portfolio_total:.2f}%')
    cols[1].metric('SPY Return', f'{spy_total:.2f}%')
    cols[2].metric('Excess Return', f'{alpha:.2f} pp')
    cols[3].metric('Sharpe Ratio', f'{p_sharpe:.2f}')
    cols[4].metric('Optimized Sharpe', f'{opt_sharpe:.2f}')
    left, right = st.columns(2)
    with left:
        st.plotly_chart(px.pie(allocation, names='Ticker', values='Weight', title='Current Allocation'), use_container_width=True)
    with right:
        opt_allocation = pd.DataFrame({'Ticker': ticker_list, 'Weight': opt_weights})
        st.plotly_chart(px.pie(opt_allocation, names='Ticker', values='Weight', title='Max-Sharpe Allocation'), use_container_width=True)
    growth = pd.concat([portfolio_cum_aligned.rename('Portfolio'), spy_cum.rename('SPY'), opt_cum.rename('Optimized')], axis=1)
    st.plotly_chart(px.line(growth, title='Growth of $1 (Portfolio vs SPY vs Optimized)'), use_container_width=True)
    st.subheader('Monte Carlo Efficient Frontier')
    fig = px.scatter(mc_df, x='Volatility', y='Return', color='Sharpe', title='Random Portfolios (unconstrained weights)')
    fig.add_trace(go.Scatter(x=[opt_vol], y=[opt_return], mode='markers', marker=dict(symbol='star', size=16), name='Max Sharpe'))
    st.plotly_chart(fig, use_container_width=True)
    st.subheader('Individual Asset Statistics')
    st.dataframe(asset_stats.style.format('{:.2%}'), use_container_width=True)
with risk_tab:
    st.subheader('Risk Engine')
    st.plotly_chart(px.imshow(returns.corr(), text_auto='.2f', title='Return Correlation Matrix'), use_container_width=True)
    risk_plot = pd.concat([portfolio_drawdown.rename('Portfolio drawdown'), spy_drawdown.rename('SPY drawdown')], axis=1)
    st.plotly_chart(px.line(risk_plot, title='Drawdown Comparison'), use_container_width=True)
    st.plotly_chart(px.line(pd.concat([rolling_vol.rename('Portfolio'), rolling_spy_vol.rename('SPY')], axis=1), title='20-Day Rolling Annualized Volatility'), use_container_width=True)
    st.plotly_chart(px.line(rolling_beta.rename('Beta'), title='Rolling Beta vs SPY (20D)'), use_container_width=True)
    st.plotly_chart(px.line(rolling_momentum_corr.rename('Correlation'), title='Momentum Exposure (20D)'), use_container_width=True)
with signals_tab:
    st.subheader('Signal Engine (MA20 vs MA50)')
    st.metric('Current Portfolio Signal', final_signal)
    st.plotly_chart(px.line(portfolio_signal, title='Share of stocks with bullish crossover'), use_container_width=True)
    st.dataframe(signals.tail(20).replace({0: 'SELL', 1: 'BUY'}), use_container_width=True)
with backtest_tab:
    st.subheader('Backtest Engine')
    backtest = pd.concat([portfolio_cum_aligned.rename('Portfolio'), spy_cum.rename('SPY'), strategy_cum.rename('Regime strategy')], axis=1)
    st.plotly_chart(px.line(backtest, title='Strategy vs Portfolio vs SPY'), use_container_width=True)
    st.plotly_chart(px.histogram(portfolio_returns.to_frame(), x='Portfolio', nbins=50, title='Daily Portfolio Returns'), use_container_width=True)
    st.subheader('Market Regime')
    st.metric('Current Regime', current_regime)
    st.line_chart(regime_score)
    st.dataframe(pd.DataFrame({'Regime': regime_state, 'Score': regime_score}).tail(20), use_container_width=True)
    st.info('This backtest uses today’s optimized weights throughout history and does not include costs, slippage or interest on cash. It is illustrative and has look-ahead bias.')
with factors_tab:
    st.subheader('Factor Analytics')
    cols = st.columns(4)
    cols[0].metric('SPY Beta', f'{market_beta:.2f}')
    cols[1].metric('CAPM Alpha (annual)', f'{capm_alpha:.2%}')
    cols[2].metric('Treynor Ratio', f'{treynor:.2f}')
    cols[3].metric('Regime', current_regime)
    st.dataframe(factor_table, use_container_width=True)
    active = portfolio_aligned - spy_aligned
    active_curve = (1 + active).cumprod() - 1
    st.plotly_chart(px.line(active_curve.rename('Active Return'), title='Cumulative Active Return vs SPY'), use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        st.subheader('Highest Beta Names')
        st.dataframe(latest_betas.head(5), use_container_width=True)
    with c2:
        st.subheader('Lowest Beta Names')
        st.dataframe(latest_betas.tail(5), use_container_width=True)

st.caption('Source: Topic 2 – Portfolio Management App in Streamlit, pp. 57–70. Code reconstructed for current Python/Streamlit APIs.')
