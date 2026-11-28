"""Formula groups observed in the ETL-005 baseline dashboard."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Formula:
    name: str
    tab: str
    lines: str
    inputs: str
    kind: str
    tickers: str
    expression: str
    output: str
    alignment: str = 'Original index'
    missing: str = 'Preserve gaps or propagate NaN'
    window: int | None = None
    minimum: int | None = None
    weighted: bool = False
    dependencies: str = ''
    risk: str = ''
    dates: str = 'Requested historical range; verified session grid where applicable'


FORMULAS = {
    'P_DAILY': Formula('Asset daily returns', 'Portfolio', '220-223', 'prices; sessions_by_ticker', 'price', 'Portfolio', 'safe_session_returns(prices, sessions_by_ticker)', 'returns_partial', 'Adjacent verified sessions'),
    'P_DOT': Formula('Weighted portfolio returns', 'Portfolio', '223-227', 'returns; weights', 'return', 'Portfolio', 'returns.dot(weights)', 'portfolio_returns', 'Complete-case return dates', weighted=True, dependencies='P_DAILY'),
    'P_STATS': Formula('Annualized mean and covariance', 'Portfolio', '230-232', 'returns', 'return', 'Portfolio', 'returns.mean()*252; returns.cov()*252; sqrt(diag(cov_matrix))', 'asset_stats', 'Complete-case return dates', minimum=60, dependencies='P_DAILY'),
    'P_OPT': Formula('Max-Sharpe optimization', 'Portfolio', '234-247', 'weights; mean_returns; cov_matrix; max_weight', 'parameter', 'Portfolio', 'SLSQP minimizes -performance(w)[2]', 'optimizer; opt_weights; opt_sharpe', weighted=True, dependencies='P_STATS', risk='Solver internal evaluations not traced'),
    'P_MC': Formula('Monte Carlo frontier', 'Portfolio', '252-259', 'simulated weights; mean_returns; cov_matrix', 'parameter', 'Portfolio', 'seed 42; 1000 Dirichlet allocations; performance(w)', 'mc_df', weighted=True, dependencies='P_STATS', risk='Simulated weights; internal evaluations not traced'),
    'P_CUM': Formula('Portfolio and optimized growth', 'Portfolio', '228-249;283-301', 'portfolio_returns; portfolio_aligned; returns; opt_weights; portfolio_sessions', 'return', 'Portfolio/SPY', 'safe_cumulative_returns; endpoint excess return', 'portfolio_cum; opt_cum; portfolio_total; alpha', 'Verified prefix through first gap', weighted=True, dependencies='P_DOT;P_ALIGN'),
    'P_ALIGN': Formula('Portfolio and SPY alignment', 'Portfolio', '270-286', 'portfolio_returns; spy_returns', 'return', 'Portfolio/SPY', 'pd.concat(...,axis=1).dropna()', 'aligned', 'Complete-case portfolio/SPY dates', dependencies='P_DOT;F_DAILY'),
    'R_VOL': Formula('Portfolio volatility and Sharpe', 'Risk', '302-303', 'portfolio_returns', 'return', 'Portfolio', 'std()*sqrt(252); mean()*252 / p_vol', 'p_vol; p_sharpe', dependencies='P_DOT'),
    'R_CORR': Formula('Asset return correlation', 'Risk', '403', 'returns', 'return', 'Portfolio', 'returns.corr()', 'Risk correlation heatmap', 'Complete-case return dates', dependencies='P_DAILY'),
    'R_DD': Formula('Portfolio and SPY drawdowns', 'Risk', '287-288', 'spy_cum; portfolio_cum_aligned', 'derived', 'Portfolio/SPY', 'growth/growth.cummax()-1', 'spy_drawdown; portfolio_drawdown', 'Aligned prefix', dependencies='P_CUM;P_ALIGN'),
    'R_ROLL_VOL': Formula('Rolling volatilities', 'Risk', '289-294', 'portfolio_returns_sessions; spy_returns_sessions', 'return', 'Portfolio/SPY', 'rolling(20).std()*sqrt(252)', 'rolling_vol; rolling_spy_vol', 'Equity session rows; each series separately', window=20, minimum=20, dependencies='P_DOT;F_DAILY'),
    'R_ROLL_BETA': Formula('Rolling beta and alpha', 'Risk', '295-296', 'portfolio_returns_sessions; spy_returns_sessions', 'return', 'Portfolio/SPY', 'rolling cov / rolling SPY var; rolling means', 'rolling_beta; rolling_alpha', 'Equity session rows; paired covariance', window=20, minimum=20, dependencies='P_DOT;F_DAILY'),
    'R_MOMCORR': Formula('Rolling momentum exposure', 'Risk', '361-366', 'fac_df.Portfolio; fac_df.momentum', 'derived', 'Portfolio/SPY', 'rolling(20).corr(momentum)', 'rolling_momentum_corr', 'Equity session rows; paired values', window=20, minimum=20, dependencies='P_DOT;B_MOM'),
    'S_MA': Formula('MA20/50 crossover', 'Signals', '346-354', 'ticker_prices', 'price', 'Portfolio', 'rolling(20).mean() > rolling(50).mean()', 'ticker_signal; signals', 'Each ticker’s verified sessions', window=50, minimum=50, dependencies='P_DAILY'),
    'S_SHARE': Formula('Bullish share and latest signal', 'Signals', '355-359', 'signals; portfolio_sessions', 'derived', 'Portfolio', 'mean(axis=1,skipna=False); latest > .5', 'portfolio_signal; final_signal', 'Portfolio sessions; all signals required', dependencies='S_MA'),
    'B_TREND': Formula('SPY regime trend', 'Backtest', '316-320', 'spy_session_prices', 'price', 'SPY', 'MA50 > MA200', 'trend', 'SPY session rows', window=200, minimum=200),
    'B_MOM': Formula('SPY 12-session momentum', 'Backtest', '321-322', 'spy; SPY sessions', 'price', 'SPY', 'safe_session_momentum(...,12); momentum > 0', 'spy_momentum_12; momentum', 'SPY sessions; 13 consecutive prices', window=13, minimum=13),
    'B_VOL': Formula('Regime volatility and quantile', 'Backtest', '323-325', 'spy_returns_sessions; spy_vol_regime', 'return', 'SPY', 'rolling std annualized; full-sample quantile(.7)', 'vol_signal', 'Equity session rows', window=20, minimum=20, risk='Full-sample threshold available to past dates'),
    'B_REGIME': Formula('Regime score and state', 'Backtest', '326-331', 'regime_df', 'derived', 'SPY', 'complete-case mean; thresholds .66/.33', 'regime_score; regime_state', 'Joint trend/momentum/vol dates', dependencies='B_TREND;B_MOM;B_VOL'),
    'B_STRATEGY': Formula('Strategy return and growth', 'Backtest', '335-344', 'returns.loc[day]; regime; w; strategy_returns', 'return', 'Portfolio/SPY', 'daily dot; safe_cumulative_returns', 'strategy_returns; strategy_cum', 'Regime intersection; verified prefix', weighted=True, dependencies='P_OPT;B_REGIME', risk='Full-history optimized weights and same-day regime used historically'),
    'F_DAILY': Formula('Benchmark and factor returns', 'Factors', '270-276;305', 'spy; factor_prices; sessions_by_ticker', 'price', 'SPY,QQQ,IWM,^VIX', 'safe_session_returns', 'spy_returns; factor_returns', 'Adjacent per-ticker verified sessions'),
    'F_BETA': Formula('Factor beta', 'Factors', '306-311', 'pair', 'return', 'Portfolio and each factor', 'cov(portfolio,factor)/var(factor)', 'factor_betas', 'Complete-case per factor', minimum=3, dependencies='P_DOT;F_DAILY'),
    'F_CAPM': Formula('CAPM alpha and Treynor', 'Factors', '312-314', 'portfolio_aligned; spy_aligned; market_beta; portfolio_returns', 'return', 'Portfolio/SPY', '(mean(P)-beta*mean(SPY))*252; annual P / beta', 'capm_alpha; treynor', 'CAPM aligned; Treynor uses full portfolio sample', dependencies='P_ALIGN;F_BETA'),
    'F_ACTIVE': Formula('Cumulative active return', 'Factors', '438-440', 'portfolio_aligned; spy_aligned; portfolio_sessions', 'return', 'Portfolio/SPY', 'safe_cumulative_returns(P-SPY)-1', 'active_curve', 'Aligned prefix', dependencies='P_ALIGN'),
    'F_INDIV': Formula('Individual beta and ranking', 'Factors', '369-374', 'returns[t]; spy_returns; pair', 'return', 'Each asset/SPY', 'cov(asset,SPY)/var(SPY); sort_values', 'latest_betas', 'Complete-case per asset on portfolio sample', minimum=2, dependencies='P_DAILY;F_DAILY'),
}
