"""Offline source-routing contract tests. No credentials or live API needed."""
import numpy as np
import pandas as pd
import pytest
import market_sources as ms
from data_pipeline import DataCache, safe_daily_returns


def test_hybrid_routes_once_per_provider(monkeypatch):
    days=pd.bdate_range('2026-01-05',periods=85)
    calls=[]
    def alpaca(names, start, **kw):
        calls.append(('alpaca',tuple(names)))
        return pd.DataFrame({t:100+np.arange(len(days),dtype=float)*0.1 for t in names},index=days)
    def vix(start,**kw):
        calls.append(('yahoo','^VIX'))
        return pd.Series([20.0]*len(days),index=days,name='^VIX')
    monkeypatch.setattr(ms,'alpaca_daily_close',alpaca)
    monkeypatch.setattr(ms,'yahoo_vix_close',vix)
    result=ms.fetch_hybrid_close(['AAPL','SPY','AAPL','^VIX','QQQ'],start='2026-01-01')
    assert calls==[('alpaca',('AAPL','SPY','QQQ')),('yahoo','^VIX')]
    assert result.columns.tolist()==[('Close','AAPL'),('Close','SPY'),('Close','^VIX'),('Close','QQQ')]
    assert len(result)==85


def test_vix_missing_fails_whole_batch(monkeypatch):
    days=pd.bdate_range('2026-01-05',periods=2)
    monkeypatch.setattr(ms,'alpaca_daily_close',lambda names,start,**kw: pd.DataFrame({'AAPL':[100,101]},index=days))
    monkeypatch.setattr(ms,'yahoo_vix_close',lambda start,**kw: pd.Series(dtype=float))
    with pytest.raises(ValueError, match='No observations'):
        ms.fetch_hybrid_close(['AAPL','^VIX'],start='2026-01-01')


def test_hybrid_cache_no_redownload_on_rerun(monkeypatch):
    days=pd.bdate_range('2026-01-05',periods=85)
    calls=[]
    def a(names,start,**kw):
        calls.append('a')
        return pd.DataFrame({t:np.linspace(100,102,len(days)) for t in names},index=days)
    def y(start,**kw):
        calls.append('y')
        return pd.Series(np.full(len(days),20.0),index=days,name='^VIX')
    monkeypatch.setattr(ms,'alpaca_daily_close',a)
    monkeypatch.setattr(ms,'yahoo_vix_close',y)
    cache=DataCache()
    first=cache.get(['AAPL','^VIX'],'2026-01-01',fetcher=ms.fetch_hybrid_close,
                    source_id=ms.provider_id(),source_name=ms.SOURCE_NAME)
    second=cache.get(['^VIX','AAPL'],'2026-01-01',fetcher=ms.fetch_hybrid_close,
                     source_id=ms.provider_id(),source_name=ms.SOURCE_NAME)
    assert calls==['a','y']
    assert second.cache_status=='HIT' and first.source==ms.SOURCE_NAME
    assert safe_daily_returns(second.clean)['AAPL'].notna().sum()==84


def test_provider_id_separates_feeds():
    assert ms.provider_id('iex','all') != ms.provider_id('sip','all')
    assert ms.provider_id('iex','all') != ms.provider_id('iex','raw')


def test_daily_index_preserves_alpaca_session_date():
    # UTC midnight represents the designated session date; NY conversion would shift back a day.
    result=ms._daily_index(pd.DatetimeIndex(['2026-01-05 00:00:00+00:00']))
    assert result[0]==pd.Timestamp('2026-01-05')


def test_alpaca_dataframe_conversion_with_stub_sdk(monkeypatch):
    """Exercise the actual SDK adapter without network or API credentials."""
    import sys
    from types import ModuleType, SimpleNamespace
    def mod(name):
        m=ModuleType(name)
        monkeypatch.setitem(sys.modules,name,m)
        return m
    for n in ['alpaca','alpaca.data','alpaca.data.historical',
              'alpaca.data.requests','alpaca.data.timeframe','alpaca.data.enums']:
        mod(n)
    class Request:
        def __init__(self, **kwargs):
            self.kwargs=kwargs
    class Client:
        def get_stock_bars(self, req):
            assert req.kwargs['symbol_or_symbols']==['AAPL','SPY']
            idx=pd.MultiIndex.from_tuples([
                ('AAPL',pd.Timestamp('2026-01-05',tz='UTC')),
                ('SPY',pd.Timestamp('2026-01-05',tz='UTC')),
                ('AAPL',pd.Timestamp('2026-01-06',tz='UTC')),
                ('SPY',pd.Timestamp('2026-01-06',tz='UTC')),
            ], names=['symbol','timestamp'])
            return SimpleNamespace(df=pd.DataFrame({'close':[100., 400.,101.,405.]},index=idx))
    sys.modules['alpaca.data.historical'].StockHistoricalDataClient=Client
    sys.modules['alpaca.data.requests'].StockBarsRequest=Request
    sys.modules['alpaca.data.timeframe'].TimeFrame=SimpleNamespace(Day='1Day')
    sys.modules['alpaca.data.enums'].DataFeed=SimpleNamespace(IEX='iex',SIP='sip',DELAYED_SIP='delayed_sip')
    sys.modules['alpaca.data.enums'].Adjustment=SimpleNamespace(RAW='raw',SPLIT='split',DIVIDEND='dividend',ALL='all')
    df=ms.alpaca_daily_close(['AAPL','SPY'],'2026-01-01',client=Client())
    assert list(df.columns)==['AAPL','SPY']
    assert df.loc[pd.Timestamp('2026-01-06'),'SPY']==405


def test_alpaca_sdk_cannot_start_next_retry_page_after_deadline(monkeypatch):
    from concurrent.futures import wait
    from datetime import date
    from urllib.parse import parse_qs, urlsplit

    from requests import Response, Session
    import retry_transport

    class WorkerCompletionFuture(retry_transport.Future):
        def result(self, timeout=None):
            # Exercise the worker's HTTP deadline independently of real caller wait.
            # The separate blocking-retry test covers the production caller timeout.
            assert wait((self,), timeout=10).done, 'SDK pagination worker did not finish'
            return super().result(timeout=0)

    # Synthetic credentials for SDK construction. All sends are intercepted.
    monkeypatch.setenv('ALPACA_API_KEY', 'offline-test-key')
    monkeypatch.setenv('ALPACA_SECRET_KEY', 'offline-test-secret')
    clock = [0.]
    sends = []
    closed = []
    attempted_pages = []
    workers = []
    original_guard = ms.send_retry_request
    original_thread = retry_transport.Thread

    def guarded_send(send, request, **kwargs):
        page = parse_qs(urlsplit(request.url).query).get('page_token', [None])[0]
        attempted_pages.append((page, clock[0]))
        return original_guard(send, request, **kwargs)

    def track_thread(*args, **kwargs):
        worker = original_thread(*args, **kwargs)
        workers.append(worker)
        return worker

    def send(session, request, **kwargs):
        sends.append((request.url, kwargs['timeout']))
        assert len(sends) == 1
        response = Response()
        response.status_code = 200
        response.url = request.url
        response._content = b'{"bars": {}, "next_page_token": "page-two"}'
        clock[0] = 2.
        return response

    monkeypatch.setattr(Session, 'send', send)
    monkeypatch.setattr(Session, 'close', lambda session: closed.append(True))
    monkeypatch.setattr(ms, 'send_retry_request', guarded_send)
    monkeypatch.setattr(retry_transport, 'Future', WorkerCompletionFuture)
    monkeypatch.setattr(retry_transport, 'Thread', track_thread)

    def fetch():
        return ms.alpaca_daily_close(('AAPL',), date(2026, 1, 5), end=date(2026, 1, 6),
                                     selective_retry=True)

    try:
        with pytest.raises(TimeoutError, match='^Retry deadline expired before HTTP send$'):
            retry_transport.fetch_before_deadline(fetch, (), 2., lambda: clock[0])
    finally:
        for worker in workers:
            worker.join(timeout=10)
            assert not worker.is_alive()
    assert len(workers) == 1
    assert attempted_pages == [(None, 0.), ('page-two', 2.)]
    assert len(sends) == 1
    assert sends[0][1] == 2.
    assert closed == [True]


def test_verification_requests_route_to_same_price_provider(monkeypatch):
    calls = []
    index = pd.to_datetime(['2025-01-07'])

    def stock(tickers, *args, **kwargs):
        calls.append(('Alpaca', tickers, kwargs['feed'], kwargs['adjustment']))
        return pd.DataFrame({t: [100.] for t in tickers}, index=index)

    def vix(*args, **kwargs):
        calls.append(('Yahoo Finance', ('^VIX',), kwargs['selective_retry']))
        return pd.Series([20.], name='^VIX', index=index)

    def events(tickers, start, end):
        calls.append(('Corporate Actions', tickers))
        return {}

    monkeypatch.setattr(ms, 'alpaca_daily_close', stock)
    monkeypatch.setattr(ms, 'yahoo_vix_close', vix)
    monkeypatch.setattr(ms, 'alpaca_corporate_actions', events)
    for tickers in [('SPY', 'AAPL'), ('^VIX',)]:
        ms.fetch_hybrid_close(tickers, start='2025-01-07', end='2025-01-08',
                              feed='sip', adjustment='split', selective_retry=True, corporate=True)
    assert calls == [('Alpaca', ['SPY', 'AAPL'], 'sip', 'split'),
                     ('Corporate Actions', ['SPY', 'AAPL']), ('Yahoo Finance', ('^VIX',), True)]


def test_cross_provider_alignment_preserves_duplicates_without_contaminating_other_symbol(monkeypatch):
    from data_pipeline import normalize_close, validate_prices

    day = pd.Timestamp('2025-01-07')
    alpaca = pd.DataFrame({'AAPL': [100., 102.]}, index=[day, day])
    alpaca.attrs['source_counts'] = {('AAPL', day): 2}
    yahoo = pd.Series([20.], name='^VIX', index=[day])
    yahoo.attrs['source_counts'] = {('^VIX', day): 1}
    monkeypatch.setattr(ms, 'alpaca_daily_close', lambda *args, **kwargs: alpaca)
    monkeypatch.setattr(ms, 'yahoo_vix_close', lambda *args, **kwargs: yahoo)
    response = ms.fetch_hybrid_close(('AAPL', '^VIX'), start='2025-01-06')
    raw, clean, audit, _ = validate_prices(
        normalize_close(response, ('AAPL', '^VIX')), ('AAPL', '^VIX'), structural_only=True,
        source_counts=response.attrs['source_counts'], log=False,
    )
    assert len(raw) == 2
    assert audit.Issue.tolist() == ['DUPLICATE_CONFLICTING']
    assert audit.Raw.iloc[0] == [100., 102.]
    assert clean.at[day, '^VIX'] == 20.
