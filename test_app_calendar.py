from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from data_pipeline import DataCache, DataResult, FACTORS, safe_session_returns
from storage import SnapshotStore
from trading_calendar import TradingCalendarManager


@pytest.mark.parametrize('vix_verified', [False, True])
def test_dashboard_keeps_five_tabs_with_gap_and_unavailable_regime(monkeypatch, tmp_path, vix_verified):
    from streamlit.testing.v1 import AppTest

    index = pd.bdate_range('2023-01-02', periods=120)
    equities = ('AAPL', 'MSFT', 'NVDA', *FACTORS[:-1])
    clean = pd.DataFrame({ticker: np.linspace(100 + i, 130 + 2*i, len(index))
                          for i, ticker in enumerate(equities)}, index=index)
    clean.loc[index[75], 'AAPL'] = np.nan
    clean['^VIX'] = np.linspace(20., 25., len(index)) if vix_verified else 20.
    sessions = {ticker: list(index.date) for ticker in equities}
    sessions['^VIX'] = list(index[:-1].date) if vix_verified else []
    returns = safe_session_returns(clean, sessions)
    formula = pd.DataFrame([
        {'Ticker': ticker, 'Date': day.date(), 'Clean': price,
         'Price_Eligible': day.date() in sessions[ticker] and pd.notna(price),
         'Return': returns.at[day, ticker], 'Return_Eligible': pd.notna(returns.at[day, ticker]),
         'Formula_Block_Reason': ''}
        for ticker in clean.columns for day, price in clean[ticker].items()
    ])
    bundle = DataResult(clean.copy(), clean, pd.DataFrame(),
                        dict(raw_cells=clean.size, retained=int(clean.count().sum()),
                             missing=1, invalid=0, anomalies=0,
                             vix_calendar_status='PARTIALLY_VERIFIED' if vix_verified else 'CALENDAR_UNKNOWN'),
                        datetime.now(timezone.utc), .1, 900,
                        formula_eligibility=formula, sessions_by_ticker=sessions)
    monkeypatch.setattr('storage.SnapshotStore', lambda: SnapshotStore(tmp_path / 'store'))
    monkeypatch.setattr('trading_calendar.TradingCalendarManager', lambda db: TradingCalendarManager(db))
    requests = []

    def get(_cache, tickers, *_args, **_kwargs):
        requests.append(tickers)
        return bundle

    monkeypatch.setattr(DataCache, 'get', get)

    app = AppTest.from_file('myapp13.py').run(timeout=20)
    assert not app.exception
    assert [tab.label.split(' ', 1)[-1] for tab in app.tabs] == [
        'Portfolio', 'Risk', 'Signals', 'Backtest', 'Factors',
    ]
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics['Current Portfolio Signal'] == 'NO SIGNAL'
    assert metrics['Current Regime'] == 'N/A'
    assert metrics['Portfolio Return'] == 'N/A'
    factors = next(table.value for table in app.dataframe if list(table.value.columns) == ['Factor', 'Beta'])
    vix_beta = factors.set_index('Factor').at['^VIX', 'Beta']
    if vix_verified:
        assert pd.notna(vix_beta)
        assert any('uses verified historical sessions' in c.value for c in app.caption)
    else:
        assert pd.isna(vix_beta)
        assert any('^VIX data status · N/A · n=0 · CALENDAR_UNKNOWN' == c.value for c in app.caption)

    reference_returns = clean.pct_change(fill_method=None)
    portfolio = reference_returns[['AAPL', 'MSFT', 'NVDA']].dropna().mean(axis=1)
    aligned = pd.concat([portfolio.rename('portfolio'), reference_returns['SPY']], axis=1).dropna()
    expected_beta = aligned['portfolio'].cov(aligned['SPY']) / aligned['SPY'].var()
    expected_alpha = (aligned['portfolio'].mean() - expected_beta * aligned['SPY'].mean()) * 252
    expected_sharpe = portfolio.mean() / portfolio.std() * np.sqrt(252)
    assert len(aligned) == 117
    assert metrics['Sharpe Ratio'] == f'{expected_sharpe:.2f}'
    assert metrics['SPY Beta'] == f'{expected_beta:.2f}'
    assert metrics['CAPM Alpha (annual)'] == f'{expected_alpha:.2%}'
    assert any('first missing expected portfolio session' in warning.value for warning in app.warning)

    app.text_input[0].set_value('AAPL,MSFT,NVDA,^VIX').run(timeout=20)
    assert not app.exception
    assert any('^VIX is an internal factor' in error.value for error in app.error)
    assert len(requests) == 1
    assert '^VIX' in requests[0]
    assert not app.tabs


def test_anomaly_audit_filters_without_requesting_verification(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    index = pd.date_range('2026-01-05', periods=3)
    clean = pd.DataFrame({'AAPL': [100., np.nan, 101.]}, index=index)
    audit = pd.DataFrame({
        'Ticker': ['AAPL'] * 3, 'Session_Date': list(index.date),
        'Resolution_Status': ['VALID', 'UNRESOLVED_ANOMALY', 'VALID'],
        'Raw_Price': [100., 140., 101.],
    })
    bundle = DataResult(clean.copy(), clean, pd.DataFrame(),
                        dict(raw_cells=3, retained=2, missing=0, invalid=0, anomalies=1),
                        datetime.now(timezone.utc), .1, 900, anomaly_audit=audit)

    monkeypatch.setattr('storage.SnapshotStore', lambda: SnapshotStore(tmp_path / 'store'))
    monkeypatch.setattr(DataCache, 'get', lambda *_args, **_kwargs: bundle)
    app = AppTest.from_file('myapp13.py').run(timeout=20)
    app.radio[0].set_value('DETAIL').run(timeout=20)
    assert not app.exception
    assert app.select_slider[0].label == 'Anomaly dates'
    status = next(widget for widget in app.selectbox if widget.label == 'Resolution status')
    status.set_value('UNRESOLVED_ANOMALY').run(timeout=20)
    assert not app.exception
    table = next(table.value for table in app.dataframe if 'Resolution_Status' in table.value.columns)
    assert table.Resolution_Status.tolist() == ['UNRESOLVED_ANOMALY']


def test_weight_change_reuses_scope_and_has_distinct_formula_run(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    index = pd.bdate_range('2023-01-02', periods=80)
    tickers = ('AAPL', 'MSFT', 'NVDA', *FACTORS)
    clean = pd.DataFrame({ticker: np.linspace(100+i, 101+i*3, len(index))
                          for i, ticker in enumerate(tickers)}, index=index)
    sessions = {ticker: list(index.date) for ticker in tickers}
    eligibility = pd.DataFrame([{'Ticker': ticker, 'Date': day.date(), 'Price_Eligible': True}
                                for ticker in tickers for day in index])
    bundle = DataResult(clean.copy(), clean, pd.DataFrame(),
                        dict(raw_cells=clean.size, retained=clean.size, missing=0, invalid=0, anomalies=0),
                        datetime.now(timezone.utc), .1, 900, formula_eligibility=eligibility,
                        sessions_by_ticker=sessions)
    calls = []

    def get(*args, **kwargs):
        calls.append(kwargs['refresh'])
        return bundle

    monkeypatch.setattr('storage.SnapshotStore', lambda: SnapshotStore(tmp_path / 'store'))
    monkeypatch.setattr(DataCache, 'get', get)
    app = AppTest.from_file('myapp13.py').run(timeout=30)
    assert not app.exception
    before = app.session_state['_formula_current']
    app.slider[0].set_value(.45).run(timeout=30)
    assert not app.exception
    after = app.session_state['_formula_current']
    assert calls == [False, False]
    assert before['run_id'] != after['run_id']
    assert {row['Data_Run_ID'] for row in after['records']} == {bundle.data_run_id}
    p_before = next(row for row in before['records'] if row['Formula_ID'] == 'P_DOT')
    p_after = next(row for row in after['records'] if row['Formula_ID'] == 'P_DOT')
    assert p_before['Data_Input_Fingerprint'] == p_after['Data_Input_Fingerprint']
    assert p_before['Calculation_Context_Fingerprint'] != p_after['Calculation_Context_Fingerprint']
