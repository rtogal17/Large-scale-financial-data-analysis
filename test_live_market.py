"""Offline checks through Alpaca's SDK protocol helpers and Streamlit fragments."""
import asyncio
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
import os
from queue import Empty, Queue
from time import monotonic, sleep

import msgpack
import pytest

import live_market


def wait_for(condition):
    deadline = monotonic() + 4
    while not condition():
        assert monotonic() < deadline, 'Timed out waiting for offline stream'
        sleep(.01)


class Wire:
    def __init__(self):
        self.frames = Queue()
        self.events = []
        self.closed = 0
        self.emit({'T': 'success', 'msg': 'connected'})

    def emit(self, *messages):
        self.frames.put(msgpack.packb(messages, datetime=True))

    async def send(self, frame):
        message = msgpack.unpackb(frame if isinstance(frame, bytes) else b''.join(frame))
        action = message['action']
        self.events.append((action, message.get('trades')))
        if action == 'auth':
            self.emit({'T': 'success', 'msg': 'authenticated'})
        elif action == 'subscribe':
            self.emit({'T': 'subscription', 'trades': message['trades']})

    async def recv(self):
        while True:
            try:
                return self.frames.get_nowait()
            except Empty:
                await asyncio.sleep(.005)

    async def close(self):
        self.closed += 1


@pytest.fixture
def offline_stream(monkeypatch):
    sockets = []
    monitor = live_market.LiveMonitor(capacity=2)

    async def connect(endpoint, **kwargs):
        assert endpoint.endswith('/v2/iex')
        socket = Wire()
        sockets.append(socket)
        return socket

    monkeypatch.setenv('ALPACA_API_KEY', 'fixture')
    monkeypatch.setenv('ALPACA_SECRET_KEY', 'fixture')
    monkeypatch.setattr('alpaca.data.live.websocket.websockets.connect', connect)
    monkeypatch.setattr(live_market, 'monitor', monitor)
    yield monitor, sockets
    if monitor._worker:
        monitor.stop(monitor._owner)
        monitor._worker.join(4)
        assert not monitor._worker.is_alive()


def trade(symbol, price, trade_id, stamp=None):
    return {'T': 't', 'S': symbol, 'p': price, 'i': trade_id,
            't': stamp if stamp is not None else datetime.now(timezone.utc) - timedelta(seconds=1)}


def test_stream_validates_switches_and_closes_single_connection(offline_stream):
    monitor, sockets = offline_stream
    monitor.start('a', 'AAPL')
    monitor.start('a', 'AAPL')
    monitor.start('b', 'MSFT')
    wait_for(lambda: monitor.view('a', 'AAPL')[0] == 'Connected')
    assert monitor.view('b', 'MSFT')[0] == 'Monitor in use by another session'
    assert monitor.view('a', 'AAPL')[1] == []
    socket, = sockets
    good = trade('AAPL', 200., 1)
    socket.emit(good, good, trade('AAPL', 0., 2), trade('AAPL', float('nan'), 3),
                trade('AAPL', 999., 4, 'invalid'), trade('MSFT', 999., 5))
    wait_for(lambda: len(monitor.view('a', 'AAPL')[1]) == 1)
    socket.emit(trade('AAPL', 201., 6), trade('AAPL', 202., 7))
    wait_for(lambda: [p for _, p in monitor.view('a', 'AAPL')[1]] == [201., 202.])
    assert monitor.view('a', 'MSFT')[1] == []
    wait_for(lambda: monitor.view('a', 'MSFT')[0] == 'Connected')
    socket.emit(trade('AAPL', 203., 8), trade('MSFT', 401., 9))
    wait_for(lambda: [p for _, p in monitor.view('a', 'MSFT')[1]] == [401.])
    monitor.stop('b')
    assert monitor.view('a', 'MSFT')[0] == 'Connected'
    monitor.stop('a')
    wait_for(lambda: monitor.view('a', 'MSFT')[0] == 'Stopped')
    assert socket.closed == 1
    assert socket.events == [('auth', None), ('subscribe', ['AAPL']),
                             ('unsubscribe', ['AAPL']), ('subscribe', ['MSFT'])]


def test_portfolio_fragment_uses_same_historical_snapshot_and_bounded_minute_rest(offline_stream, monkeypatch, tmp_path):
    import pandas as pd
    from streamlit.runtime.scriptrunner import ScriptRunner
    from streamlit.testing.v1 import AppTest
    from streamlit.testing.v1.local_script_runner import LocalScriptRunner
    from data_pipeline import DataCache, DataResult, FACTORS, safe_session_returns
    from storage import SnapshotStore

    monitor, sockets = offline_stream
    now = datetime(2025, 1, 8, 16, 2, 30, tzinfo=timezone.utc)
    minute_requests = []

    def minute_bars(symbol, start, end):
        minute_requests.append((symbol, start, end))
        return [(now.replace(minute=1, second=0), 200.)]

    monkeypatch.setattr(live_market, '_market_now', lambda: now)
    monkeypatch.setattr(live_market, '_minute_bars', minute_bars)
    index = pd.bdate_range('2025-01-02', periods=90)
    clean = pd.DataFrame({ticker: [100 + i + j * (.08 + .01*i) + (j % (5 + i)) * .17
                                   for j in range(len(index))]
                          for i, ticker in enumerate(('AAPL', 'MSFT', 'NVDA', *FACTORS))}, index=index)
    sessions = {ticker: list(index.date) for ticker in clean}
    returns = safe_session_returns(clean, sessions)
    eligibility = pd.DataFrame([dict(Ticker=ticker, Date=day.date(), Clean=value,
                                     Price_Eligible=True, Return=returns.at[day, ticker],
                                     Return_Eligible=pd.notna(returns.at[day, ticker]), Formula_Block_Reason='')
                                for ticker in clean for day, value in clean[ticker].items()])
    store = SnapshotStore(tmp_path / 'market')
    key = store.key(tuple(clean), '2025-01-02', .35)
    supplied = DataResult(clean.copy(), clean, pd.DataFrame(), dict(raw_cells=clean.size, retained=clean.size,
                          missing=0, invalid=0, anomalies=0), datetime.now(timezone.utc), .1, 900,
                          sessions_by_ticker=sessions, formula_eligibility=eligibility)
    store.save(supplied, key)
    bundle = store.load_latest(key)
    assert bundle.snapshot_id
    if os.getenv('PORTFOLIO_VERIFY_SAVED_LIVE') == '1':
        import duckdb
        from pathlib import Path
        from threading import RLock

        root = Path('market_store').resolve()
        historical = SnapshotStore.__new__(SnapshotStore)
        historical.root, historical.snapshots, historical._lock = root, root / 'snapshots', RLock()
        historical._connect = lambda: duckdb.connect(str(root / 'metadata.duckdb'), read_only=True)
        with historical._connect() as con:
            request_key, = con.execute('select request_key from snapshots where snapshot_id=?',
                                       ['85c268a615b74727b630a354a54d5728']).fetchone()
        bundle = historical.load_latest(request_key)
        assert bundle.snapshot_id and tuple(bundle.clean) == tuple(clean)
    before_raw, before_clean, before_eligibility = (frame.copy(deep=True) for frame in
                                                     (bundle.raw, bundle.clean, bundle.formula_eligibility))
    history = []
    rest = []

    def get(*args, **kwargs):
        history.append(bundle.snapshot_id)
        return bundle

    def deny(*args, **kwargs):
        rest.append(True)
        raise AssertionError('Unexpected historical provider request')

    monkeypatch.setattr(DataCache, 'get', get)
    monkeypatch.setattr('storage.SnapshotStore', lambda: store)
    monkeypatch.setattr('market_sources.fetch_hybrid_close', deny)
    automatic_fragments = set()
    forward = LocalScriptRunner.forward_msgs

    def forward_msgs(runner):
        messages = forward(runner)
        automatic_fragments.update(m.auto_rerun.fragment_id for m in messages if m.HasField('auto_rerun'))
        return messages

    monkeypatch.setattr(LocalScriptRunner, 'forward_msgs', forward_msgs)
    app = AppTest.from_file('myapp13.py', default_timeout=60).run()
    assert not app.exception
    assert len(app.tabs) == 5

    def fingerprints():
        return {x['Input_ID']: x['Data_Input_Fingerprint'] for x in
                app.session_state['_formula_current']['records'] if x['Data_Input_Fingerprint']}

    baseline = fingerprints()
    assert baseline
    financial_metrics = {x.label: x.value for x in app.metric if not x.label.startswith('Last IEX')}
    assert [m.value for m in app.metric if m.label == 'Last IEX minute close'] == ['$200.00']
    fragment_id, = automatic_fragments
    request = LocalScriptRunner.request_rerun
    initialize = ScriptRunner.__init__
    fragment_only = True

    def scoped(data):
        return replace(data, fragment_id_queue=[fragment_id], is_auto_rerun=True) if fragment_only else data

    def initial_rerun(runner, *args, **kwargs):
        # AppTest constructs a runner per call. Its initial full rerun would
        # otherwise absorb the targeted rerun when the test requests one.
        kwargs['initial_rerun_data'] = scoped(kwargs['initial_rerun_data'])
        return initialize(runner, *args, **kwargs)

    monkeypatch.setattr(ScriptRunner, '__init__', initial_rerun)
    monkeypatch.setattr(LocalScriptRunner, 'request_rerun', lambda runner, data: request(runner, scoped(data)))
    app.button(key='_iex_monitor_start').click()
    app._run(app._tree.get_widget_states())
    owner = app.session_state['_iex_monitor_owner']
    wait_for(lambda: monitor.view(owner, 'AAPL')[0] == 'Connected')
    socket, = sockets
    socket.emit(trade('AAPL', 666., 3, now - timedelta(minutes=1)),
                trade('AAPL', 202.5, 2, now - timedelta(seconds=1)))
    wait_for(lambda: len(monitor.view(owner, 'AAPL')[1]) == 2)
    for _ in range(3):
        app._run()
        assert not app.exception
        assert [m.value for m in app.metric if m.label == 'Last IEX trade'] == ['$202.50']
        chart, = (c for c in app.get('plotly_chart') if c.proto.id.endswith('-_iex_monitor_chart'))
        assert json.loads(chart.proto.spec)['data'][0]['y'] == [200., 202.5]
        assert fingerprints() == baseline
    assert history == [bundle.snapshot_id] and not rest and len(minute_requests) == 1
    fragment_only = False
    app.run()
    assert not app.exception
    assert len(sockets) == 1
    assert fingerprints() == baseline
    socket.emit({'T': 'error', 'msg': 'fixture disconnect', 'code': 406})
    wait_for(lambda: monitor.view(owner, 'AAPL')[0].startswith('Disconnected'))
    app.run()
    assert not app.exception and len(app.tabs) == 5 and len(sockets) == 1
    assert fingerprints() == baseline
    assert {x.label: x.value for x in app.metric if not x.label.startswith('Last IEX')} == financial_metrics
    chart, = (c for c in app.get('plotly_chart') if c.proto.id.endswith('-_iex_monitor_chart'))
    assert json.loads(chart.proto.spec)['data'][0]['y'] == [200., 202.5]
    assert len(history) == 3 and not rest and len(minute_requests) == 1
    for actual, expected in zip((bundle.raw, bundle.clean, bundle.formula_eligibility),
                                (before_raw, before_clean, before_eligibility)):
        pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    print(f'OFFLINE transport fixture | snapshot={bundle.snapshot_id} | fragment cycles=4 | '
          f'websocket opens={len(sockets)} closes={socket.closed} | fragment loader calls=0 daily REST=0 1Min REST={len(minute_requests)} | '
          f'formula fingerprints={len(baseline)} | tabs={len(app.tabs)} | last trade fixture=$202.50')


def test_minute_chart_closed_open_rollover_and_symbol(monkeypatch):
    from datetime import date

    def stamp(day, hour, minute=0, second=0):
        return datetime(2025, 11, day, hour, minute, second, tzinfo=timezone.utc)

    calendar = {
        date(2025, 11, 27): None,
        date(2025, 11, 28): (stamp(28, 14, 30), stamp(28, 18)),
        date(2025, 11, 29): None, date(2025, 11, 30): None,
        date(2025, 12, 1): (datetime(2025, 12, 1, 14, 30, tzinfo=timezone.utc),
                           datetime(2025, 12, 1, 21, tzinfo=timezone.utc)),
    }
    calls = []

    def read(symbol, start, end):
        calls.append((symbol, start, end))
        latest = datetime(2025, 12, 1, 14, 30, tzinfo=timezone.utc)
        value = 99. if symbol == 'AAPL' else 400.
        return [(stamp(28, 17, 59), value), (stamp(28, 18, 1), 666.), (latest, value + 1)]

    monkeypatch.setattr(live_market, '_minute_bars', read)
    chart = live_market.MinuteChart('AAPL')
    assert chart.update(stamp(30, 16), calendar, []) == 'Market closed'
    assert chart.day == date(2025, 11, 28)
    assert chart.points == {stamp(28, 17, 59): (None, 99.)}
    assert calls[0][2] == stamp(28, 18)
    for second in range(5):
        chart.update(stamp(30, 16, second=second), calendar, [])
    assert len(calls) == 1

    switched = live_market.MinuteChart('MSFT')
    switched.update(stamp(30, 17), calendar, [])
    assert switched.points[stamp(28, 17, 59)][1] == 400.
    assert [symbol for symbol, _, _ in calls] == ['AAPL', 'MSFT']

    now = datetime(2025, 12, 1, 14, 30, 30, tzinfo=timezone.utc)
    assert chart.update(now, calendar, []) == 'Market open'
    assert chart.day == date(2025, 11, 28)
    chart.update(now, calendar, [(now - timedelta(seconds=8), 101.), (now - timedelta(seconds=2), 102.)])
    assert chart.day == date(2025, 12, 1)
    assert list(chart.points.values()) == [(now - timedelta(seconds=2), 102.)]
    chart.update(now, calendar, [(now - timedelta(seconds=6), 999.)])
    assert list(chart.points.values()) == [(now - timedelta(seconds=2), 102.)]
    # A no-trade tick (including Stop/disconnect) keeps the existing minute.
    chart.update(now, calendar, [])
    assert list(chart.points.values()) == [(now - timedelta(seconds=2), 102.)]
    assert len(calls) == 3


def test_minute_adapter_uses_iex_and_no_synthetic_prices(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    client = Mock()
    client.get_stock_bars.return_value = SimpleNamespace(data={})
    monkeypatch.setenv('ALPACA_API_KEY', 'fixture')
    monkeypatch.setenv('ALPACA_SECRET_KEY', 'fixture')
    monkeypatch.setattr(live_market, 'StockHistoricalDataClient', lambda **_: client)
    now = datetime(2025, 1, 8, 16, 3, tzinfo=timezone.utc)
    assert live_market._minute_bars('AAPL', now - timedelta(minutes=10), now) == []
    request, = client.get_stock_bars.call_args.args
    assert request.feed == live_market.DataFeed.IEX and str(request.timeframe) == '1Min'
    assert request.symbol_or_symbols == 'AAPL' and request.adjustment == live_market.Adjustment.RAW
    client._session.close.assert_called_once()
