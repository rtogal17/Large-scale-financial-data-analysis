"""Bloomberg-style portfolio dashboard, reconstructed from Topic 2 PDF pp. 57-70.
Run: streamlit run myapp13.py
Research/demo only; not investment advice.
"""
import numpy as np
import pandas as pd
import streamlit as st
from session_freshness import session_freshness
from live_market import render_live_monitor
from data_pipeline import (DataCache, FACTORS, safe_cumulative_returns,
                           safe_session_momentum, safe_session_returns)
from storage import SnapshotStore
from formula_audit import FormulaAudit, detail_rows, rolling_windows
from calculation_store import CalculationStore
from market_sources import fetch_hybrid_close, provider_id, SOURCE_NAME
from trading_calendar import TradingCalendarManager
import os
from datetime import datetime, timezone
import plotly.express as px
import plotly.graph_objects as go
from scipy.optimize import minimize

st.set_page_config(page_title="Bloomberg Portfolio Terminal", layout="wide")
st.title("📊 Bloomberg-Style Portfolio Terminal")
st.caption("Portfolio analytics • risk • signals • backtest • factors | Educational demonstration")
st.session_state.pop('_formula_current', None)

@st.cache_resource(show_spinner=False)
def get_shared_cache():
    store = SnapshotStore()
    calendar_manager = TradingCalendarManager(store.db_path)
    return DataCache(store=store, calendar_manager=calendar_manager)

with st.sidebar:
    st.header("Portfolio Builder")
    raw_tickers = st.text_input("Tickers (comma-separated)", "AAPL,MSFT,NVDA")
    ticker_list = list(dict.fromkeys(t.strip().upper() for t in raw_tickers.split(',') if t.strip()))
    start_date = st.date_input("Start Date", pd.Timestamp('2023-01-01'))
    st.subheader("Data controls")
    refresh_now = st.button("🔄 Refresh Now", help="Bypass valid cache and fetch a new batch")
    st.caption("Sources: Alpaca for stocks/ETFs, Yahoo Finance only for ^VIX")
    st.caption("Adaptive cache: <60s → 15 min; ≥60s → 30 min")
    st.subheader("Weights")
    raw_weights = np.array([st.slider(t, 0.0, 1.0, 1.0 / max(1, len(ticker_list)), 0.01) for t in ticker_list])
    max_weight = st.slider("Maximum optimized weight", 0.1, 1.0, 0.5, 0.05)

if not ticker_list:
    st.error("Enter at least one ticker.")
    st.stop()
if '^VIX' in ticker_list:
    st.error('^VIX is an internal factor. Remove it from the list of portfolio assets.')
    st.stop()
if max_weight * len(ticker_list) < 1 - 1e-9:
    st.error("Optimization constraint infeasible: maximum weight × number of assets must be ≥ 1.")
    st.stop()
weights = raw_weights / raw_weights.sum() if raw_weights.sum() else np.ones(len(ticker_list)) / len(ticker_list)
allocation = pd.DataFrame({'Ticker': ticker_list, 'Weight': weights})

all_tickers = tuple(dict.fromkeys(ticker_list + list(FACTORS)))
market_feed = os.getenv('ALPACA_DATA_FEED', 'iex')
market_adjustment = os.getenv('ALPACA_ADJUSTMENT', 'all')

def retry_batch(tickers, retry_start, retry_end, *, corporate=False):
    return fetch_hybrid_close(
        tickers, start=str(retry_start), end=str(retry_end),
        selective_retry=True,
        feed=market_feed, adjustment=market_adjustment, corporate=corporate,
    )

with st.spinner("Loading, validating, and auditing market data..."):
    try:
        market_cache = get_shared_cache()
        bundle = market_cache.get(
            all_tickers, str(start_date), refresh=refresh_now,
            fetcher=lambda *args, **kwargs: fetch_hybrid_close(
                *args, **kwargs, feed=market_feed, adjustment=market_adjustment),
            source_id=provider_id(market_feed, market_adjustment),
            source_name=SOURCE_NAME, retry_fetcher=retry_batch,
            verification_fetcher=lambda *args: retry_batch(*args, corporate=True))
    except Exception as exc:
        failure = getattr(exc, 'stage', type(exc).__name__)
        st.error(f"Market data unavailable ({failure}).")
        st.stop()

prices = bundle.clean.reindex(columns=ticker_list)
spy_prices = bundle.clean.reindex(columns=['SPY'])
factor_prices = bundle.clean.reindex(columns=list(FACTORS))
if bundle.cache_status in ('STALE_FALLBACK', 'DISK_STALE_FALLBACK'):
    age = bundle.age_seconds
    if age is None:
        age = (datetime.now(timezone.utc) - bundle.loaded_at).total_seconds()
    st.warning(f"Refresh failed ({bundle.failure_stage}): using validated cached data from "
               f"{bundle.loaded_at:%Y-%m-%d %H:%M:%S} UTC | age "
               f"{f'{age:.0f}s' if np.isfinite(age) and age >= 0 else 'unknown'}.")
if bundle.persistence_status == 'FAILED':
    st.warning('Latest validated data could not be saved persistently; serving it from RAM until its cache TTL expires.')
st.caption(f"Data source: {bundle.source} | Cache: {bundle.cache_status} | "
           f"Loaded: {bundle.loaded_at:%Y-%m-%d %H:%M:%S} UTC | "
           f"Last fetch: {bundle.load_seconds:.2f}s | TTL: {bundle.ttl_seconds//60}min | "
           f"Persistence: {bundle.persistence_status}")

with st.expander("🗄️ Stored Snapshots (DuckDB + Parquet)", expanded=False):
    st.caption("Only complete committed snapshots are used for cache and API fallback.")
    try:
        st.dataframe(market_cache.store.list_snapshots(), use_container_width=True)
    except Exception:
        st.warning("Stored snapshot listing is unavailable.")


def show_availability(bundle):
    counts = market_cache.metrics()
    rate = counts['fresh_hit_rate']
    age = bundle.age_seconds
    valid_age = age is not None and np.isfinite(age)
    remaining = max(0., bundle.ttl_seconds - age) if valid_age else None
    if bundle.freshness == 'STALE_FALLBACK':
        remaining = 0.
    fetch_age = (age + (bundle.loaded_at - bundle.fetched_at).total_seconds()
                 if valid_age and bundle.fetched_at else None)
    date = bundle.latest_observation
    st.markdown("#### Data Availability Monitor")
    st.write({
        'Cache status': bundle.cache_status,
        'Lookup status': bundle.lookup_status or 'UNKNOWN',
        'Shared fetch': bundle.shared_fetch,
        'Freshness': bundle.freshness,
        'Retrieval source': bundle.retrieval_source or 'UNKNOWN',
        'Market sources': bundle.source,
        'Persistence status': bundle.persistence_status,
        'Failure stage': bundle.failure_stage or '—',
        'Fetched at': bundle.fetched_at.isoformat() if bundle.fetched_at else 'UNKNOWN',
        'Validated at': bundle.loaded_at.isoformat(),
        'Published to RAM at': bundle.published_at.isoformat() if bundle.published_at else 'UNKNOWN',
        'Snapshot committed at': bundle.committed_at.isoformat() if bundle.committed_at else '—',
        'Data age': f'{age:.1f}s' if valid_age else 'UNKNOWN',
        'Time since successful fetch': f'{fetch_age:.1f}s' if fetch_age is not None and fetch_age >= 0 else 'UNKNOWN',
        'TTL': f'{bundle.ttl_seconds}s',
        'TTL remaining': f'{remaining:.1f}s' if remaining is not None else 'UNKNOWN',
        'Latest validated market observation': str(date.date()) if pd.notna(date) else '—',
        'Data_Run_ID': bundle.data_run_id,
        'Snapshot_ID': bundle.snapshot_id or '—',
        'Fresh RAM hit rate': f'{rate:.1%}' if rate is not None else '—',
        'Logical batch fetches': counts.get('logical_batch_fetches', 0),
        'Initial fetch admissions': counts.get('initial_admitted', 0),
        'Initial fetch rejections': counts.get('initial_admission_rejected', 0),
        'Initial deadline expirations': counts.get('initial_deadline_expired', 0),
        'Resident entries': counts.get('current_cache_entries', 0),
        'RAM evictions': counts.get('lru_evictions', 0),
        'Last retrieval duration': (f'{bundle.retrieval_seconds:.3f}s'
                                    if bundle.retrieval_seconds is not None else 'UNKNOWN'),
        'HTTP requests': 'NOT_MEASURED',
    })
    session_rows = session_freshness(bundle, start=start_date, rolling=True)
    if session_rows:
        st.dataframe(pd.DataFrame(session_rows), hide_index=True)
        if any(row['Session freshness'] == 'MISSING_EXPECTED' for row in session_rows):
            st.warning("Some verified completed sessions lack an eligible observation.")
        if bundle.freshness == 'STALE_FALLBACK' and any(
                row['Session freshness'] == 'UNKNOWN' for row in session_rows):
            st.caption("Calendar or publication coverage is unverified for part of this request.")
    st.caption("Age and TTL remaining are measured at lookup. Counters cover this shared cache. "
               "The fresh RAM hit rate excludes Refresh Now.")

@st.fragment
def show_data_quality(bundle, all_tickers, formula_artifact):
    with st.expander("🔎 Data Quality Audit — RAW vs CLEAN vs FORMULA", expanded=False):
        show_availability(bundle)
        q1,q2,q3,q4=st.columns(4)
        q1.metric("Raw price cells",bundle.summary['raw_cells'])
        q2.metric("Usable prices",bundle.summary['retained'])
        q3.metric("Missing / invalid",bundle.summary['missing']+bundle.summary['invalid'])
        q4.metric("Anomaly flags",bundle.summary['anomalies'])
        audit_mode = st.radio('Audit view', ['SUMMARY', 'DETAIL', 'FORMULA INPUTS'], horizontal=True)
        if audit_mode == 'FORMULA INPUTS':
            records = formula_artifact['records']
            st.caption(f"Calculation {formula_artifact['run_id']} | Data {bundle.data_run_id} | "
                       f"Audit persistence {formula_artifact['persistence']}")
            if formula_artifact['persistence'] == 'AUDIT_STORAGE_FAILED':
                st.warning('Formula audit could not be saved. This view uses the current RAM calculation.')
            tab = st.selectbox('Formula tab', list(dict.fromkeys(row['Tab'] for row in records)))
            choices = {row['Input_ID']: row for row in records if row['Tab'] == tab}
            fields = ('Formula_Name', 'Tab', 'Audit_Status', 'Used_Count', 'Excluded_Count',
                      'Count_Unit', 'Date_Range_Start', 'Date_Range_End', 'Execution_Status',
                      'Data_Input_Fingerprint', 'Data_Run_ID', 'Snapshot_ID')
            st.dataframe(pd.DataFrame([{**{field: row.get(field) for field in fields},
                                        'Persistence_Status': formula_artifact['persistence']}
                                       for row in choices.values()]), use_container_width=True)
            record = choices[st.selectbox('Formula input', list(choices))]
            if record.get('Execution_Reason'):
                st.caption(record['Execution_Reason'])
            if record.get('Temporal_Risk'):
                st.warning(record['Temporal_Risk'])
            dates = record.get('Candidate_Dates', [])
            if dates:
                dates = sorted(set(dates))
                span = st.select_slider('Input dates', options=dates, value=(dates[0], dates[-1])) if len(dates) > 1 else (dates[0], dates[0])
                ticker = st.selectbox('Input ticker', ['All', *bundle.clean.columns])
                detail = detail_rows(record, formula_artifact, bundle, start=span[0], end=span[1],
                                     ticker=None if ticker == 'All' else ticker)
                for column in ('Input_Status', 'Primary_Exclusion_Reason'):
                    if column in detail:
                        option = st.selectbox(column, ['All', *sorted(detail[column].dropna().unique())])
                        if option != 'All':
                            detail = detail.loc[detail[column] == option]
                st.dataframe(detail.astype(str), use_container_width=True)
                windows = rolling_windows(record, formula_artifact)
                if not windows.empty:
                    st.dataframe(windows.loc[windows['Evaluation_Date'].between(*span)].astype(str),
                                 use_container_width=True)
            return
        if audit_mode == 'SUMMARY':
            if 'anomaly_candidates' in bundle.summary:
                st.caption(' | '.join(f"{label} {bundle.summary.get(key, 0)}" for label, key in (
                    ('Structural errors', 'structural_errors'), ('Suspected', 'anomaly_candidates'),
                    ('Verified extremes', 'verified_extremes'), ('Corrected', 'corrected_errors'),
                    ('Unresolved', 'unresolved_anomalies'), ('Quarantined', 'quarantined_observations'),
                    ('Eligible prices', 'eligible_prices'), ('Eligible returns', 'formula_eligible_returns'),
                    ('Verification requests', 'verification_requests'))) +
                    f" | Verification {bundle.summary.get('verification_seconds', 0):.3f}s")
            s1, s2, s3, s4 = st.columns(4)
            s1.metric('Expected equity sessions', bundle.summary.get('calendar_expected_sessions', 0))
            s2.metric('Recovered observations', bundle.summary.get('retry_recovered', 0))
            s3.metric('Unresolved missing', bundle.summary.get('retry_unresolved', 0))
            s4.metric('Retry requests', bundle.summary.get('retry_requests', 0))
            skipped_busy = bundle.summary.get('retry_skipped_busy_observations', 0)
            if skipped_busy:
                st.caption(f'Retry skipped for {skipped_busy} ticker-sessions while an earlier request was active. See Retry Evidence.')
            st.caption(f"Calendar unknown tickers: {bundle.summary.get('calendar_unknown_tickers', 0)} | "
                       f"Observed raw closes: {bundle.summary.get('calendar_observed_expected', 0)}/"
                       f"{bundle.summary.get('calendar_expected_observations', 0)} expected ticker-sessions | "
                       f"Formula eligible returns: {bundle.summary.get('formula_eligible_returns', 0)} | "
                       f"Blocked returns: {bundle.summary.get('formula_blocked_returns', 0)}")
            if 'vix_calendar_status' in bundle.summary:
                st.caption(f"^VIX data · {bundle.summary['vix_calendar_status']} | "
                           f"Raw {bundle.summary.get('vix_raw_prices', 0)} | "
                           f"Clean {bundle.summary.get('vix_clean_prices', 0)} | "
                           f"Price eligible {bundle.summary.get('vix_price_eligible', 0)} | "
                           f"Return eligible {bundle.summary.get('vix_return_eligible', 0)}")
        st.caption("RAW is unchanged. Pending anomalies and invalid prices stay in RAW/audit but are masked from calculations.")
        st.subheader("0. Provider routing")
        provider_map = pd.DataFrame({'Ticker':list(all_tickers),
                                    'Source':['Yahoo Finance' if t=='^VIX' else 'Alpaca' for t in all_tickers]})
        st.dataframe(provider_map, use_container_width=True)
        st.subheader("1. Detection and decision log")
        audit_view = bundle.audit.copy()
        if not audit_view.empty:
            audit_view.insert(2, 'Source', audit_view['Ticker'].map(lambda t: 'Yahoo Finance' if t == '^VIX' else 'Alpaca'))
        st.dataframe(audit_view, use_container_width=True)
        st.download_button("Download audit CSV", audit_view.to_csv(index=False).encode('utf-8-sig'),
                           file_name='data_quality_audit.csv', mime='text/csv')
        st.subheader("2. Raw vs clean comparison (selected ticker)")
        inspect = st.selectbox('Ticker for audit', list(bundle.clean.columns), key='audit_ticker')
        raw_col = bundle.raw.loc[:, bundle.raw.columns == inspect]
        if raw_col.shape[1] == 1:
            raw_col = raw_col.iloc[:,0]
        else:
            raw_col = raw_col.iloc[:,0] if not raw_col.empty else pd.Series(dtype=float)
        before = raw_col[~raw_col.index.duplicated(keep='first')].rename('RAW')
        after = bundle.clean[inspect].rename('CLEAN')
        check = pd.concat([before,after],axis=1)
        st.dataframe(check.tail(100),use_container_width=True)
        st.download_button('Download full raw-clean comparison CSV',
                           check.to_csv().encode('utf-8-sig'),
                           file_name=f'{inspect}_raw_clean.csv',mime='text/csv')
        st.subheader('3. Formula audit (daily return eligibility)')
        detail = bundle.formula_eligibility
        if not detail.empty:
            detail = detail.loc[detail['Ticker'] == inspect].copy()
            detail = detail.rename(columns={'Clean': 'PRICE_CLEAN', 'Return': 'DAILY_RETURN',
                                            'Price_Eligible': 'PRICE_ELIGIBLE',
                                            'Return_Eligible': 'FORMULA_ELIGIBLE'})
        st.dataframe(detail.tail(100),use_container_width=True)
        st.download_button('Download formula audit CSV', detail.to_csv().encode('utf-8-sig'),
                           file_name=f'{inspect}_formula_audit.csv',mime='text/csv')
        if audit_mode == 'DETAIL':
            st.subheader('Calendar, retry and formula trace')
            ticker_filter = st.selectbox('Ticker filter', list(all_tickers), key='detail_ticker')
            calendar_detail = bundle.calendar_audit
            if not calendar_detail.empty and 'Ticker' in calendar_detail:
                calendar_detail = calendar_detail.loc[calendar_detail['Ticker'] == ticker_filter]
            st.dataframe(calendar_detail, use_container_width=True)
            retry_detail = bundle.retry_evidence.loc[
                bundle.retry_evidence.get('Ticker', pd.Series(dtype=str)) == ticker_filter
            ] if not bundle.retry_evidence.empty else bundle.retry_evidence
            st.dataframe(retry_detail, use_container_width=True)
            for label, frame in [('Calendar audit', calendar_detail), ('Retry evidence', retry_detail)]:
                st.download_button(f'Download {label} CSV', frame.to_csv(index=False).encode('utf-8-sig'),
                                   file_name=f"{ticker_filter}_{label.lower().replace(' ', '_')}.csv",
                                   mime='text/csv')
            formula_detail = bundle.formula_eligibility
            if not formula_detail.empty:
                st.dataframe(formula_detail.loc[formula_detail['Ticker'] == ticker_filter],
                             use_container_width=True)
            for label, audit_frame in [('Anomaly audit', bundle.anomaly_audit),
                                       ('Verification evidence', bundle.verification_evidence)]:
                if audit_frame.empty:
                    continue
                rows = audit_frame.loc[audit_frame['Ticker'] == ticker_filter].copy()
                if 'Resolution_Status' in rows:
                    status = st.selectbox('Resolution status', ['All', *sorted(rows['Resolution_Status'].unique())])
                    if status != 'All':
                        rows = rows.loc[rows['Resolution_Status'] == status]
                    days = sorted(rows['Session_Date'].dropna().unique())
                    if len(days) > 1:
                        first, last = st.select_slider('Anomaly dates', options=days, value=(days[0], days[-1]),
                                                      format_func=lambda day: day.isoformat())
                        rows = rows.loc[rows['Session_Date'].between(first, last)]
                for column in rows.select_dtypes(include='object'):
                    rows[column] = rows[column].map(str)
                st.subheader(label)
                st.dataframe(rows, use_container_width=True)
                st.download_button(f'Download {label} CSV', rows.to_csv(index=False).encode('utf-8-sig'),
                                   file_name=f'{ticker_filter}_{label.lower().replace(" ", "_")}.csv')


quality_slot = st.container()
observer = FormulaAudit(bundle, ticker_list, weights, max_weight)


def render_data_quality(halted=None):
    store = get_shared_cache().store
    artifact = observer.finish(CalculationStore(store.root, store.db_path) if store is not None else None,
                               halted=halted)
    st.session_state['_formula_current'] = artifact
    with quality_slot:
        show_data_quality(bundle, all_tickers, artifact)



vix_calendar_status = bundle.summary.get('vix_calendar_status')
vix_calendar_unknown = vix_calendar_status == 'CALENDAR_UNKNOWN' or not bundle.sessions_by_ticker.get('^VIX')

if prices.empty or spy_prices.empty:
    render_data_quality("FORMULA_NOT_EXECUTED:EMPTY_DATA")
    st.error("No market data returned. Check tickers, Internet connection and start date.")
    st.stop()
missing = [t for t in ticker_list if t not in prices or prices[t].dropna().empty]
if missing:
    render_data_quality("FORMULA_NOT_EXECUTED:MISSING_ASSET")
    st.error(f"No price data for: {', '.join(missing)}. Please remove invalid tickers.")
    st.stop()
prices = prices[ticker_list]  # preserve missing values in price history
sessions_by_ticker = bundle.sessions_by_ticker
returns_partial = safe_session_returns(prices, sessions_by_ticker)
observer.session_returns('P_DAILY', prices, returns_partial)
returns = returns_partial.dropna(how='any')  # only complete same-session returns for portfolio math
if len(returns) < 60:
    observer.capture("P_DOT", returns, candidates=returns_partial, weights=weights, execution="NOT_EXECUTED",
                     reason="INSUFFICIENT_HISTORY")
    render_data_quality("INSUFFICIENT_HISTORY")
    st.error(f'Need at least 60 eligible daily portfolio returns (currently {len(returns)}). See Data Audit.')
    st.stop()
portfolio_returns = observer.capture('P_DOT', returns, candidates=returns_partial, weights=weights).dot(weights).rename('Portfolio')
observer.observed_output('P_DOT', portfolio_returns, leg='result')
portfolio_sessions = sessions_by_ticker.get(ticker_list[0], []) if ticker_list else []
portfolio_cum, portfolio_history_complete = safe_cumulative_returns(observer.capture('P_CUM', portfolio_returns,
    leg='portfolio', expected=portfolio_sessions[1:]), portfolio_sessions)
mean_returns = observer.capture('P_STATS', returns, candidates=returns_partial).mean() * 252
cov_matrix = returns.cov() * 252
asset_stats = pd.DataFrame({'Return': mean_returns, 'Volatility': np.sqrt(np.diag(cov_matrix))})

def performance(w):
    annual_return = float(np.dot(w, mean_returns))
    volatility = float(np.sqrt(max(np.dot(w, cov_matrix @ w), 0)))
    sharpe = annual_return / volatility if volatility > 1e-12 else 0.0
    return annual_return, volatility, sharpe

observer.capture('P_OPT', mean_returns, leg='mean_returns')
observer.capture('P_OPT', cov_matrix, leg='covariance')
optimization_bounds = [(0.0, max_weight)] * len(weights)
objective_weights = []


def objective(w):
    objective_weights.append(w.copy())
    return -performance(w)[2]


optimizer = minimize(objective, observer.capture('P_OPT', weights, leg='initial'), method='SLSQP',
                     bounds=observer.capture('P_OPT', optimization_bounds, leg='bounds'),
                     constraints={'type': 'eq', 'fun': lambda w: w.sum() - 1},
                     options={'maxiter': 1000})
observer.parameter_trace('P_OPT', objective_weights, 'objective_weights')
opt_weights = optimizer.x if optimizer.success else weights
observer.observed_output('P_OPT', opt_weights, leg='solution')
if not optimizer.success:
    st.warning('Optimizer did not converge; showing the current allocation.')
opt_return, opt_vol, opt_sharpe = performance(opt_weights)
opt_cum, optimized_history_complete = safe_cumulative_returns(
    observer.capture('P_CUM', returns.dot(opt_weights), leg='optimized',
                     expected=portfolio_sessions[1:], weights=opt_weights), portfolio_sessions
)

# Monte Carlo efficient frontier
rng = np.random.default_rng(42)
mc_rows = []
mc_weights = []
for _ in range(1000):
    w = rng.dirichlet(np.ones(len(weights)))
    mc_weights.append(w)
    ret, vol, sharpe = performance(w)
    mc_rows.append((ret, vol, sharpe))
observer.capture('P_MC', mean_returns, leg='mean_returns')
observer.capture('P_MC', cov_matrix, leg='covariance')
observer.parameter_trace('P_MC', mc_weights, 'simulated_weights')
mc_df = pd.DataFrame(mc_rows, columns=['Return', 'Volatility', 'Sharpe'])

formula_prices = prices.copy()
for ticker in formula_prices.columns:
    allowed_dates = set(bundle.formula_eligibility.loc[
        (bundle.formula_eligibility['Ticker'] == ticker)
        & bundle.formula_eligibility['Price_Eligible'], 'Date'
    ]) if not bundle.formula_eligibility.empty else set()
    formula_prices[ticker] = formula_prices[ticker].where(
        [stamp.date() in allowed_dates for stamp in formula_prices.index]
    )
spy = spy_prices['SPY'].where(
    [stamp.date() in set(bundle.formula_eligibility.loc[
        (bundle.formula_eligibility['Ticker'] == 'SPY')
        & bundle.formula_eligibility['Price_Eligible'], 'Date'
    ]) for stamp in spy_prices.index]
) if not bundle.formula_eligibility.empty else spy_prices['SPY'] * np.nan
spy_input = spy.to_frame()
spy_return_frame = safe_session_returns(spy_input, sessions_by_ticker)
observer.session_returns('F_DAILY', spy_input, spy_return_frame, leg='SPY')
spy_returns = spy_return_frame.iloc[:,0].dropna()
observer.observed_output('F_DAILY', spy_returns, leg='spy_result')
alignment_candidates = pd.concat([portfolio_returns, spy_returns.rename('SPY')], axis=1)
aligned = alignment_candidates.dropna()
if aligned.empty:
    observer.capture('P_ALIGN', aligned, candidates=alignment_candidates, execution='NOT_EXECUTED',
                     reason='NO_ALIGNED_OBSERVATIONS')
    render_data_quality('NO_ALIGNED_OBSERVATIONS')
    st.error('No overlapping dates between portfolio and SPY.')
    st.stop()
portfolio_aligned = observer.capture('P_ALIGN', aligned, candidates=alignment_candidates)['Portfolio']
spy_aligned = aligned['SPY']
portfolio_cum_aligned, aligned_history_complete = safe_cumulative_returns(
    observer.capture('P_CUM', portfolio_aligned, leg='aligned', expected=portfolio_sessions[1:]), portfolio_sessions
)
spy_cum, spy_history_complete = safe_cumulative_returns(observer.capture('P_CUM', spy_aligned, leg='spy', expected=portfolio_sessions[1:]), portfolio_sessions)
spy_drawdown = observer.capture('R_DD', spy_cum, leg='spy') / spy_cum.cummax() - 1
portfolio_drawdown = observer.capture('R_DD', portfolio_cum_aligned, leg='portfolio') / portfolio_cum_aligned.cummax() - 1
session_index = pd.DatetimeIndex(sorted({pd.Timestamp(day) for ticker, days in sessions_by_ticker.items()
                                         if ticker != '^VIX' for day in days}))
portfolio_returns_sessions = portfolio_returns.reindex(session_index)
spy_returns_sessions = spy_returns.reindex(session_index)
rolling_vol = observer.capture('R_ROLL_VOL', portfolio_returns_sessions, leg='portfolio', window=20, minimum=20).rolling(20).std() * np.sqrt(252)
rolling_spy_vol = observer.capture('R_ROLL_VOL', spy_returns_sessions, leg='spy', window=20, minimum=20).rolling(20).std() * np.sqrt(252)
rolling_covariance = observer.capture('R_ROLL_BETA', portfolio_returns_sessions, leg='cov_left',
                                      effective='partial').rolling(20).cov(
    observer.capture('R_ROLL_BETA', spy_returns_sessions, leg='cov_right', effective='partial'))
rolling_beta = rolling_covariance / spy_returns_sessions.rolling(20).var().replace(0, np.nan)
observer.capture('R_ROLL_BETA', pd.concat([portfolio_returns_sessions, spy_returns_sessions], axis=1),
                 leg='covariance_pair', window=20, minimum=20, output=rolling_covariance)
observer.paired_operand_usage('R_ROLL_BETA', 'covariance_pair', ('cov_left', 'cov_right'))
observer.capture('R_ROLL_BETA', spy_returns_sessions, leg='spy_variance_mean', window=20, minimum=20)
observer.capture('R_ROLL_BETA', portfolio_returns_sessions, leg='portfolio_mean', window=20, minimum=20)
rolling_alpha = portfolio_returns_sessions.rolling(20).mean() - rolling_beta * spy_returns_sessions.rolling(20).mean()
portfolio_total = (100 * (portfolio_cum_aligned.dropna().iloc[-1] - 1)
                   if aligned_history_complete and portfolio_cum_aligned.notna().any() else np.nan)
spy_total = (100 * (spy_cum.dropna().iloc[-1] - 1)
             if spy_history_complete and spy_cum.notna().any() else np.nan)
alpha = portfolio_total - spy_total if pd.notna(portfolio_total) and pd.notna(spy_total) else np.nan
p_vol = observer.capture('R_VOL', portfolio_returns).std() * np.sqrt(252)
p_sharpe = portfolio_returns.mean() * 252 / p_vol if p_vol else np.nan

factor_returns = safe_session_returns(factor_prices, sessions_by_ticker)
observer.session_returns('F_DAILY', factor_prices, factor_returns, leg='factors')
observer.observed_output('F_DAILY', factor_returns, leg='factor_result')
factor_betas = {}
for factor in factor_returns.columns:
    factor_candidates = pd.concat([portfolio_returns, factor_returns[factor]], axis=1)
    pair = factor_candidates.dropna()
    var = observer.capture('F_BETA', pair.iloc[:, 1], leg=f'{factor}:variance', ticker=factor).var() if len(pair) > 2 else np.nan
    if pd.notna(var) and var > 0:
        observer.capture('F_BETA', pair, leg=factor, candidates=factor_candidates, minimum=3)
    else:
        observer.capture('F_BETA', pair, leg=factor, candidates=factor_candidates, minimum=3,
                         execution='NOT_EXECUTED',
                         reason='MISSING_FACTOR_DATA' if factor_returns[factor].dropna().empty else
                         'INSUFFICIENT_HISTORY' if len(pair) <= 2 else 'ZERO_VARIANCE')
    factor_betas[factor] = pair.iloc[:, 0].cov(pair.iloc[:, 1]) / var if pd.notna(var) and var > 0 else np.nan
factor_table = pd.DataFrame({'Factor': list(factor_betas), 'Beta': list(factor_betas.values())})
market_beta = factor_betas.get('SPY', np.nan)
observer.capture('F_CAPM', aligned, leg='capm')
observer.capture('F_CAPM', market_beta, leg='beta')
if pd.notna(market_beta) and abs(market_beta) > 1e-9:
    observer.capture('F_CAPM', portfolio_returns, leg='treynor')
else:
    observer.not_executed('F_CAPM', 'MARKET_BETA_UNAVAILABLE', leg='treynor')
capm_alpha = (portfolio_aligned.mean() - market_beta * spy_aligned.mean()) * 252
treynor = portfolio_returns.mean() * 252 / market_beta if pd.notna(market_beta) and abs(market_beta) > 1e-9 else np.nan

spy_session_index = pd.DatetimeIndex(sorted(pd.Timestamp(day) for day in sessions_by_ticker.get('SPY', [])))
spy_session_prices = spy.reindex(spy_session_index)
spy_ma50 = observer.capture('B_TREND', spy_session_prices, leg='MA50', window=50, minimum=50).rolling(50, min_periods=50).mean()
spy_ma200 = observer.capture('B_TREND', spy_session_prices, leg='MA200', window=200, minimum=200).rolling(200, min_periods=200).mean()
trend = (spy_ma50 > spy_ma200).where(spy_ma50.notna() & spy_ma200.notna()).astype(float)
spy_momentum_12 = safe_session_momentum(observer.capture('B_MOM', spy, leg='actual_input', effective='partial'), sessions_by_ticker.get('SPY', []), 12)
observer.capture('B_MOM', spy_session_prices, leg='session_grid', window=13, minimum=13,
                 output=spy_momentum_12)
observer.momentum_operand_usage()
momentum = (spy_momentum_12 > 0).where(spy_momentum_12.notna()).astype(float)
spy_vol_regime = observer.capture('B_VOL', spy_returns_sessions, leg='rolling', window=20, minimum=20).rolling(20, min_periods=20).std() * np.sqrt(252)
vol_threshold = observer.capture('B_VOL', spy_vol_regime, leg='full_sample_quantile').quantile(0.7)
vol_signal = (spy_vol_regime < vol_threshold).where(spy_vol_regime.notna()).astype(float)
observer.observed_output('B_REGIME', trend, leg='trend')
observer.observed_output('B_REGIME', momentum, leg='momentum')
observer.observed_output('B_REGIME', vol_signal, leg='volatility')
regime_df = pd.concat([trend.rename('trend'), momentum.rename('momentum'), vol_signal.rename('vol')], axis=1).dropna()
regime_score = observer.capture('B_REGIME', regime_df).mean(axis=1)
regime_state = pd.Series(np.select([regime_score > .66, regime_score < .33], ['BULL', 'BEAR'], default='NEUTRAL'), index=regime_score.index)
observer.observed_output('B_REGIME', regime_state, leg='state')
current_regime = regime_state.reindex(spy_session_index[-1:]).iloc[0] if len(spy_session_index) else np.nan
if pd.isna(current_regime):
    current_regime = 'N/A'

# Strategy: BULL optimized, NEUTRAL equal weight, BEAR cash (0% daily return).
# Historical hindsight optimization: illustrative backtest, NOT out-of-sample.
strategy_index = returns.index.intersection(regime_state.index)
strategy_returns = pd.Series(index=strategy_index, dtype=float)
strategy_trace = []
for day in strategy_index:
    state = regime_state.loc[day]
    w = opt_weights if state == 'BULL' else (np.zeros(len(weights)) if state == 'BEAR' else np.ones(len(weights)) / len(weights))
    strategy_row = returns.loc[day]
    strategy_trace.append((day, strategy_row, w, state))
    strategy_returns.loc[day] = float(strategy_row.dot(w))
observer.strategy(strategy_trace, returns)
strategy_cum, strategy_history_complete = safe_cumulative_returns(
    observer.capture('B_STRATEGY', strategy_returns, leg='growth', expected=portfolio_sessions[199:]),
    portfolio_sessions[198:]  # MA200 first becomes eligible on the 200th session.
)

signals = pd.DataFrame(index=prices.index)
for t in ticker_list:
    ticker_sessions = pd.DatetimeIndex(sorted(pd.Timestamp(day) for day in sessions_by_ticker.get(t, [])))
    ticker_prices = formula_prices[t].reindex(ticker_sessions)
    observer.capture('S_MA', ticker_prices, leg=f'{t}:MA20', ticker=t, window=20, minimum=20)
    observer.capture('S_MA', ticker_prices, leg=f'{t}:MA50', ticker=t, window=50, minimum=50)
    ticker_signal = (ticker_prices.rolling(20, min_periods=20).mean()
                     > ticker_prices.rolling(50, min_periods=50).mean()).where(
                         ticker_prices.rolling(50, min_periods=50).count().eq(50)
                     ).astype(float)
    signals[t] = ticker_signal.reindex(prices.index)
    observer.observed_output('S_SHARE', signals[t], leg=f'signal:{t}')
portfolio_signal = observer.capture('S_SHARE', signals).mean(axis=1, skipna=False).reindex(
    pd.DatetimeIndex(portfolio_sessions)
).rename('Bullish Share')
latest_signal = portfolio_signal.iloc[-1]
final_signal = 'NO SIGNAL' if pd.isna(latest_signal) else ('BUY' if latest_signal > .5 else 'SELL')

# Approximate 12-day momentum proxy and rolling correlation
spy_momentum = spy_momentum_12
fac_df = pd.concat([portfolio_returns_sessions.rename('Portfolio'),
                    spy_returns_sessions.rename('market'),
                    spy_momentum.reindex(session_index).rename('momentum')], axis=1)
rolling_momentum_corr = observer.capture('R_MOMCORR', fac_df['Portfolio'], leg='left',
                                          effective='partial').rolling(20).corr(
    observer.capture('R_MOMCORR', fac_df['momentum'], leg='right', effective='partial'))
observer.capture('R_MOMCORR', fac_df[['Portfolio', 'momentum']], window=20, minimum=20,
                 output=rolling_momentum_corr)
observer.paired_operand_usage('R_MOMCORR', 'main', ('left', 'right'))

# A basic rolling stock beta table vs SPY
individual_betas = {}
for t in ticker_list:
    beta_candidates = pd.concat([returns[t], spy_returns], axis=1)
    pair = beta_candidates.dropna()
    v = observer.capture('F_INDIV', pair.iloc[:, 1], leg=f'{t}:variance').var()
    observer.capture('F_INDIV', pair, leg=t, candidates=beta_candidates,
                     execution='EXECUTED' if v > 0 else 'NOT_EXECUTED',
                     reason=None if v > 0 else 'INSUFFICIENT_HISTORY_OR_ZERO_VARIANCE')
    individual_betas[t] = pair.iloc[:, 0].cov(pair.iloc[:, 1]) / v if v > 0 else np.nan
latest_betas = pd.Series(individual_betas, name='Beta').sort_values(ascending=False)

portfolio_tab, risk_tab, signals_tab, backtest_tab, factors_tab = st.tabs(['📊 Portfolio', '⚠️ Risk', '📈 Signals', '🧪 Backtest', '🧬 Factors'])
with portfolio_tab:
    st.subheader('Portfolio Engine')
    cols = st.columns(5)
    cols[0].metric('Portfolio Return', f'{portfolio_total:.2f}%' if pd.notna(portfolio_total) else 'N/A')
    cols[1].metric('SPY Return', f'{spy_total:.2f}%' if pd.notna(spy_total) else 'N/A')
    cols[2].metric('Excess Return', f'{alpha:.2f} pp' if pd.notna(alpha) else 'N/A')
    cols[3].metric('Sharpe Ratio', f'{p_sharpe:.2f}')
    cols[4].metric('Optimized Sharpe', f'{opt_sharpe:.2f}')
    left, right = st.columns(2)
    with left:
        st.plotly_chart(px.pie(allocation, names='Ticker', values='Weight', title='Current Allocation'), use_container_width=True)
    with right:
        opt_allocation = pd.DataFrame({'Ticker': ticker_list, 'Weight': opt_weights})
        st.plotly_chart(px.pie(opt_allocation, names='Ticker', values='Weight', title='Max-Sharpe Allocation'), use_container_width=True)
    growth = pd.concat([portfolio_cum_aligned.rename('Portfolio'), spy_cum.rename('SPY'), opt_cum.rename('Optimized')], axis=1)
    st.plotly_chart(px.line(growth, title='Growth of $1 (curves stop at first missing expected session)'), use_container_width=True)
    if not (aligned_history_complete and spy_history_complete and optimized_history_complete):
        st.warning('Cumulative return totals are unavailable because at least one expected session is missing; curves stop before the first gap.')
    st.subheader('Monte Carlo Efficient Frontier')
    fig = px.scatter(mc_df, x='Volatility', y='Return', color='Sharpe', title='Random Portfolios (unconstrained weights)')
    fig.add_trace(go.Scatter(x=[opt_vol], y=[opt_return], mode='markers', marker=dict(symbol='star', size=16), name='Max Sharpe'))
    st.plotly_chart(fig, use_container_width=True)
    st.subheader('Individual Asset Statistics')
    st.dataframe(asset_stats.style.format('{:.2%}'), use_container_width=True)
    st.fragment(run_every=1)(render_live_monitor)(tuple(ticker_list), bundle.calendar_audit)
with risk_tab:
    st.subheader('Risk Engine')
    st.plotly_chart(px.imshow(observer.capture("R_CORR", returns, candidates=returns_partial).corr(), text_auto='.2f', title='Return Correlation Matrix'), use_container_width=True)
    risk_plot = pd.concat([portfolio_drawdown.rename('Portfolio drawdown'), spy_drawdown.rename('SPY drawdown')], axis=1)
    st.plotly_chart(px.line(risk_plot, title='Drawdown Comparison'), use_container_width=True)
    st.plotly_chart(px.line(pd.concat([rolling_vol.rename('Portfolio'), rolling_spy_vol.rename('SPY')], axis=1), title='20-Day Rolling Annualized Volatility'), use_container_width=True)
    st.plotly_chart(px.line(rolling_beta.rename('Beta'), title='Rolling Beta vs SPY (20D)'), use_container_width=True)
    st.plotly_chart(px.line(rolling_momentum_corr.rename('Correlation'), title='Momentum Exposure (20D)'), use_container_width=True)
with signals_tab:
    st.subheader('Signal Engine (MA20 vs MA50)')
    st.metric('Current Portfolio Signal', final_signal)
    st.plotly_chart(px.line(portfolio_signal, title='Share of stocks with bullish crossover'), use_container_width=True)
    st.dataframe(signals.tail(20).replace({0: 'SELL', 1: 'BUY'}).fillna('NO DATA'), use_container_width=True)
with backtest_tab:
    st.subheader('Backtest Engine')
    backtest = pd.concat([portfolio_cum_aligned.rename('Portfolio'), spy_cum.rename('SPY'), strategy_cum.rename('Regime strategy')], axis=1)
    st.plotly_chart(px.line(backtest, title='Strategy vs Portfolio vs SPY'), use_container_width=True)
    if not strategy_history_complete:
        st.warning('Backtest cumulative path stops at the first missing expected session; no return is imputed across the gap.')
    st.plotly_chart(px.histogram(portfolio_returns.to_frame(), x='Portfolio', nbins=50, title='Daily Portfolio Returns'), use_container_width=True)
    st.subheader('Market Regime')
    st.metric('Current Regime', current_regime)
    st.line_chart(regime_score)
    st.dataframe(pd.DataFrame({'Regime': regime_state, 'Score': regime_score}).tail(20), use_container_width=True)
    st.info('This backtest uses today’s optimized weights throughout history and does not include costs, slippage or interest on cash. It is illustrative and has look-ahead bias.')
with factors_tab:
    st.subheader('Factor Analytics')
    cols = st.columns(4)
    cols[0].metric('SPY Beta', f'{market_beta:.2f}' if pd.notna(market_beta) else 'N/A')
    cols[1].metric('CAPM Alpha (annual)', f'{capm_alpha:.2%}' if pd.notna(capm_alpha) else 'N/A')
    cols[2].metric('Treynor Ratio', f'{treynor:.2f}' if pd.notna(treynor) else 'N/A')
    cols[3].metric('Regime', current_regime)
    st.dataframe(factor_table, use_container_width=True)
    if vix_calendar_unknown:
        st.caption('^VIX data status · N/A · n=0 · CALENDAR_UNKNOWN')
    elif vix_calendar_status == 'PARTIALLY_VERIFIED':
        st.caption('^VIX uses verified historical sessions. Current Yahoo daily-bar completion remains unverified.')
    active = portfolio_aligned - spy_aligned
    active_cumulative, active_history_complete = safe_cumulative_returns(observer.capture('F_ACTIVE', active, expected=portfolio_sessions[1:]), portfolio_sessions)
    active_curve = active_cumulative - 1
    st.plotly_chart(px.line(active_curve.rename('Active Return'), title='Cumulative Active Return vs SPY'), use_container_width=True)
    if not active_history_complete:
        st.warning('Active cumulative curve stops at the first missing expected portfolio session.')
    c1, c2 = st.columns(2)
    with c1:
        st.subheader('Highest Beta Names')
        st.dataframe(latest_betas.head(5), use_container_width=True)
    with c2:
        st.subheader('Lowest Beta Names')
        st.dataframe(latest_betas.tail(5), use_container_width=True)

render_data_quality()

st.caption('Source: Topic 2 – Portfolio Management App in Streamlit, pp. 57–70. Code reconstructed for current Python/Streamlit APIs.')
