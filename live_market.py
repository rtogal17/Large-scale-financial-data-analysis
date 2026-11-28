"""Process-wide, display-only IEX trade monitor."""
import asyncio
from collections import deque
from datetime import datetime, time, timedelta, timezone
from functools import partial
from math import isfinite
import os
from threading import Lock, Thread
from time import monotonic

import msgpack
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.live import StockDataStream
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

from trading_calendar import EQUITY_CALENDAR_ID, NEW_YORK


class _SingleConnection(StockDataStream):
    """Use the SDK protocol helpers without its indefinite reconnect loop (alpaca-py 0.45)."""

    async def watch(self, target, on_trade, on_ready):
        if target() is None:
            return
        async with asyncio.timeout(10):
            await self._start_ws()
        subscribed = None
        ack_deadline = None
        while (symbol := target()) is not None:
            if symbol != subscribed:
                async with asyncio.timeout(5):
                    if subscribed is not None:
                        await self._send_unsubscribe_msg('trades', [subscribed])
                        self.unsubscribe_trades(subscribed)
                    self.subscribe_trades(on_trade, symbol)
                    await self._send_subscribe_msg()
                subscribed = symbol
                ack_deadline = monotonic() + 5
            if ack_deadline is not None and monotonic() >= ack_deadline:
                raise TimeoutError('Subscription acknowledgement timed out')
            try:
                frame = await asyncio.wait_for(self._ws.recv(), .25)
            except TimeoutError:
                continue
            for message in msgpack.unpackb(frame):
                kind = message.get('T')
                if kind == 'error':
                    raise ConnectionError('IEX rejected the stream or subscription')
                if kind == 'subscription' and subscribed in message.get('trades', ()):
                    ack_deadline = None
                    on_ready(subscribed)
                elif kind == 't':
                    await self._dispatch(message)


class LiveMonitor:
    def __init__(self, capacity=1000):
        self._lock = Lock()
        self._worker = None
        self._owner = None
        self._symbol = None
        self._status = 'Stopped'
        self._lease = 0.
        self._trades = deque(maxlen=capacity)
        self._seen = set()

    def start(self, owner, symbol):
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return
            key, secret = os.getenv('ALPACA_API_KEY'), os.getenv('ALPACA_SECRET_KEY')
            self._owner = owner
            self._symbol = symbol
            self._clear()
            if not key or not secret:
                self._status = 'Alpaca credentials unavailable'
                return
            self._lease = monotonic() + 30
            self._status = 'Connecting'
            self._worker = Thread(target=self._run, args=(key, secret), daemon=True, name='portfolio-iex')
            self._worker.start()

    def stop(self, owner):
        with self._lock:
            if self._owner == owner and self._active():
                self._status = 'Stopping'

    def _active(self):
        return self._status in ('Connecting', 'Connected')

    def view(self, owner, symbol):
        with self._lock:
            if self._owner != owner:
                busy = self._worker is not None and self._worker.is_alive()
                return ('Monitor in use by another session' if busy else 'Stopped'), ()
            if self._active():
                self._lease = monotonic() + 30
                if symbol != self._symbol:
                    self._symbol = symbol
                    self._status = 'Connecting'
                    self._clear()
            points = sorted(((stamp, price) for stamp, price, _ in self._trades),
                            key=lambda point: point[0]) if symbol == self._symbol else ()
            # Stable sort by timestamp keeps arrival order for trades at the same time.
            return self._status, points

    def _clear(self):
        self._trades.clear()
        self._seen.clear()

    def _target(self):
        with self._lock:
            if self._active() and monotonic() < self._lease:
                return self._symbol
            return None

    def _ready(self, symbol):
        with self._lock:
            if symbol == self._symbol and self._active():
                self._status = 'Connected'

    async def _on_trade(self, message):
        price, stamp = message.get('p'), message.get('t')
        if (isinstance(price, bool) or not isinstance(price, (int, float))
                or not isfinite(price) or price <= 0):
            return
        try:
            if isinstance(stamp, msgpack.Timestamp):
                stamp = stamp.to_datetime()
            if not isinstance(stamp, datetime) or stamp.utcoffset() is None:
                return
            stamp = stamp.astimezone(timezone.utc)
            if stamp > datetime.now(timezone.utc):
                return
        except (ValueError, OverflowError, OSError):
            return
        trade_id = message.get('i')
        identity = (stamp, price, trade_id if isinstance(trade_id, (str, int)) else None)
        with self._lock:
            if not self._active() or message.get('S') != self._symbol or identity in self._seen:
                return
            if len(self._trades) == self._trades.maxlen:
                self._seen.remove(self._trades.popleft())
            self._trades.append(identity)
            self._seen.add(identity)

    def _run(self, key, secret):
        async def watch():
            stream = _SingleConnection(key, secret, feed=DataFeed.IEX, raw_data=True,
                                       websocket_params={'ping_timeout': 10, 'close_timeout': 2, 'max_queue': 64})
            try:
                await stream.watch(self._target, self._on_trade, self._ready)
            finally:
                await stream.close()

        failed = False
        try:
            asyncio.run(watch())
        except Exception:
            # Provider exceptions can contain sensitive payloads. Keep UI output generic.
            failed = True
        finally:
            with self._lock:
                self._status = ('Disconnected. Press Start to reconnect.'
                                if failed and self._status != 'Stopping' else 'Stopped')


def _market_now():
    return datetime.now(timezone.utc)


def _minute(stamp):
    return stamp.astimezone(timezone.utc).replace(second=0, microsecond=0)


def _minute_bars(symbol, start, end):
    key = os.getenv('ALPACA_API_KEY', '').strip()
    secret = os.getenv('ALPACA_SECRET_KEY', '').strip()
    if not key or not secret:
        raise RuntimeError('Alpaca credentials unavailable')
    client = StockHistoricalDataClient(api_key=key, secret_key=secret)
    client._retry = 0
    session = client._session
    # This SDK version has no client-level timeout argument.
    session.request = partial(session.request, timeout=5)
    request = StockBarsRequest(symbol_or_symbols=symbol, start=start, end=end,
                               timeframe=TimeFrame.Minute, feed=DataFeed.IEX,
                               adjustment=Adjustment.RAW, limit=10000)
    try:
        return [(bar.timestamp, bar.close) for bar in client.get_stock_bars(request).data.get(symbol, ())]
    finally:
        session.close()


def _calendar_bounds(audit, symbol):
    if audit is None or not {'Calendar_ID', 'Ticker', 'Session_Status'} <= set(audit):
        return {}
    rows = audit[(audit.Calendar_ID == EQUITY_CALENDAR_ID) & (audit.Ticker == symbol)].tail(20)
    bounds = {}
    for row in rows.itertuples():
        if row.Session_Status in ('NON_TRADING_DAY', 'MARKET_HOLIDAY', 'CALENDAR_SOURCE_MISMATCH'):
            bounds[row.Date] = None
        else:
            opening, closing = getattr(row, 'Session_Open', None), getattr(row, 'Session_Close', None)
            if isinstance(opening, str) and isinstance(closing, str):
                left, right = datetime.fromisoformat(opening), datetime.fromisoformat(closing)
                if left.utcoffset() is not None and right.utcoffset() is not None and left < right:
                    bounds[row.Date] = left, right
    return bounds


class MinuteChart:
    """Session-local display state, independent of the historical portfolio bundle."""

    def __init__(self, symbol):
        self.symbol = symbol
        self.day = self.requested = self.retry_at = self.last_trade = None
        self.points = {}
        self.note = ''

    @staticmethod
    def hours(day, calendar):
        if day in calendar:
            return calendar[day]
        if day.weekday() < 5:
            return (datetime.combine(day, time(9, 30), NEW_YORK),
                    datetime.combine(day, time(16), NEW_YORK))
        return None

    def _add(self, stamp, price, calendar, *, trade=False):
        if not isinstance(stamp, datetime) or stamp.utcoffset() is None or not isfinite(price) or price <= 0:
            return
        day = stamp.astimezone(NEW_YORK).date()
        hours = self.hours(day, calendar)
        if not hours or not hours[0] <= stamp < hours[1] or (self.day is not None and day < self.day):
            return
        if day != self.day:
            self.day, self.last_trade = day, None
            self.points.clear()
        minute = _minute(stamp)
        previous = self.points.get(minute)
        if trade:
            if previous is not None and (previous[0] is None or stamp < previous[0]):
                return
            self.points[minute] = stamp, price
            if self.last_trade is None or stamp >= self.last_trade[0]:
                self.last_trade = stamp, price
        elif previous is None:
            self.points[minute] = None, price

    def update(self, now, calendar, trades):
        today = now.astimezone(NEW_YORK).date()
        sessions = []
        for offset in range(10):
            day = today - timedelta(days=offset)
            hours = self.hours(day, calendar)
            if hours and hours[0] <= now:
                sessions.append((day, hours))
        if sessions:
            target, (opening, closing) = sessions[0]
            due = self.retry_at is not None and now >= self.retry_at
            if target != self.requested or due:
                first = target != self.requested
                self.requested, self.retry_at = target, None
                end = min(_minute(now), closing)
                # Without calendar coverage use a bounded lookback, still selecting one session.
                candidates = sessions[:2] if today in calendar else sessions
                start = candidates[-1][1][0]
                try:
                    bars = _minute_bars(self.symbol, start, end)
                    for stamp, price in sorted(bars):
                        if start <= stamp < end:
                            self._add(stamp, price, calendar)
                    self.note = ('' if self.day == target else
                                 'No IEX minute bars for the scheduled session yet.')
                    if first and self.day != target and opening <= now < opening + timedelta(minutes=2):
                        self.retry_at = opening + timedelta(minutes=2)
                except Exception:
                    self.note = 'IEX minute bars unavailable.'
        for stamp, price in trades:
            self._add(stamp, price, calendar, trade=True)
        hours = self.hours(today, calendar)
        if today not in calendar and hours:
            if hours[0] <= now < hours[1]:
                return 'Within standard NY hours · calendar unverified'
            return 'Outside standard NY hours · calendar unverified'
        if hours is None or now >= hours[1]:
            return 'Market closed'
        return 'Market open' if now >= hours[0] else 'Before market open'


monitor = LiveMonitor()


def render_live_monitor(tickers, calendar_audit=None):
    import streamlit as st
    import plotly.graph_objects as go
    from uuid import uuid4

    st.subheader('Live Market Monitor')
    st.caption('Alpaca IEX · REST 1Min closes + WebSocket trades · USD · Display only')
    if '_iex_monitor_owner' not in st.session_state:
        st.session_state['_iex_monitor_owner'] = uuid4().hex
    owner = st.session_state['_iex_monitor_owner']
    symbol = st.selectbox('Ticker to monitor', tuple(dict.fromkeys(tickers)), key='_iex_monitor_symbol')
    left, right = st.columns(2)
    if left.button('Start monitoring', key='_iex_monitor_start'):
        monitor.start(owner, symbol)
    if right.button('Stop monitoring', key='_iex_monitor_stop'):
        monitor.stop(owner)
    status, trades = monitor.view(owner, symbol)
    st.caption(f'Connection · {status}')
    if '_iex_minute_chart' not in st.session_state or st.session_state['_iex_minute_chart'].symbol != symbol:
        st.session_state['_iex_minute_chart'] = MinuteChart(symbol)
    series = st.session_state['_iex_minute_chart']
    calendar = _calendar_bounds(calendar_audit, symbol)
    market = series.update(_market_now(), calendar, trades)
    st.caption(market if series.day is None else f'{symbol} · Session {series.day:%Y-%m-%d} (New York) · {market}')
    if series.note:
        st.caption(series.note)
    if not series.points:
        st.info('No IEX prices available for the chart.')
        return
    minutes = sorted(series.points)
    prices = [series.points[minute][1] for minute in minutes]
    if series.last_trade is not None:
        stamp, price = series.last_trade
        st.metric('Last IEX trade', f'${price:,.2f}')
        st.caption(f'Last trade · {stamp:%Y-%m-%d %H:%M:%S.%f} UTC')
    else:
        st.metric('Last IEX minute close', f'${prices[-1]:,.2f}')
    chart = go.Figure(go.Scatter(x=minutes, y=prices, mode='lines+markers'))
    chart.update_layout(xaxis_title='Minute (UTC)', yaxis_title='Trade price (USD)')
    st.plotly_chart(chart, key='_iex_monitor_chart', width='stretch')
