"""Source adapter: Alpaca US equity/ETF daily bars; Yahoo Finance ^VIX ONLY.

Returns the yfinance-compatible (field, symbol) Close dataframe expected by
Data Pipeline v2, preserving missing values. Does NOT fetch ticker overlap.
"""
from __future__ import annotations

from datetime import datetime, timezone
from functools import partial
from threading import Lock
import os
from typing import Callable
import pandas as pd

from anomaly_quality import BarEvidence
from data_pipeline import LOG, unique_symbols
from retry_transport import send_retry_request

VIX_SYMBOL = '^VIX'
_YAHOO_DOWNLOAD_LOCK = Lock()
SOURCE_NAME = 'Alpaca (stocks/ETFs) + Yahoo Finance (^VIX)'


def provider_id(feed: str = 'iex', adjustment: str = 'all') -> str:
    """Non-secret provider scope and processing-policy version for cache identity."""
    return f'alpaca_{feed.lower()}_{adjustment.lower()}__yahoo_vix__daily_v3'


def _bar_evidence(frame, source, basis, feed):
    evidence = {}
    for (ticker, date), row in frame.loc[~frame.index.duplicated(keep=False)].iterrows():
        evidence[(ticker, date.date())] = BarEvidence(
            source, basis, feed, row.get('open'), row.get('high'), row.get('low'),
            row.get('volume'), ohlc_basis=basis)
    return evidence


def alpaca_corporate_actions(symbols, start, end):
    from alpaca.data.historical.corporate_actions import CorporateActionsClient
    from alpaca.data.requests import CorporateActionsRequest

    client = CorporateActionsClient(api_key=os.getenv('ALPACA_API_KEY'),
                                    secret_key=os.getenv('ALPACA_SECRET_KEY'), raw_data=True)
    client._retry = 0
    session = client._session
    session.send = partial(send_retry_request, session.send)
    try:
        response = client.get_corporate_actions(CorporateActionsRequest(
            symbols=list(symbols), start=start, end=end,
            types=['forward_split', 'reverse_split', 'cash_dividend', 'stock_dividend']))
    finally:
        session.close()
    events = {}
    for kind in ('forward_splits', 'reverse_splits', 'cash_dividends', 'stock_dividends'):
        for event in response.get(kind, ()):
            if event.get('symbol') in symbols and event.get('ex_date') and event.get('id'):
                day = pd.Timestamp(event['ex_date']).date()
                events[(event['symbol'], day)] = {'kind': kind[:-1], 'id': str(event['id']),
                                                 'source': 'Alpaca', 'ex_date': day,
                                                 'new_rate': event.get('new_rate'), 'old_rate': event.get('old_rate'),
                                                 'rate': event.get('rate')}
    return events


def _daily_index(index) -> pd.DatetimeIndex:
    """Daily bar timestamps are session dates, not intraday timestamps.

    Alpaca daily bars are typically midnight UTC. Converting that instant to
    New York local time would shift the session to the preceding day. Preserve
    the date component of the Alpaca daily-bar timestamp instead.
    """
    dates = pd.to_datetime(index, utc=True, errors='raise')
    return pd.DatetimeIndex(dates).tz_localize(None).normalize()


def alpaca_daily_close(symbols, start, *, end=None, client=None, feed='iex', adjustment='all',
                       selective_retry=False) -> pd.DataFrame:
    symbols = list(unique_symbols(symbols))
    if not symbols:
        return pd.DataFrame()
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame
    from alpaca.data.enums import DataFeed, Adjustment
    feeds = {'iex': DataFeed.IEX, 'sip': DataFeed.SIP, 'delayed_sip': DataFeed.DELAYED_SIP}
    adjustments = {'raw': Adjustment.RAW, 'split': Adjustment.SPLIT,
                   'dividend': Adjustment.DIVIDEND, 'all': Adjustment.ALL}
    if feed.lower() not in feeds:
        raise ValueError('Unsupported Alpaca feed: ' + str(feed))
    if adjustment.lower() not in adjustments:
        raise ValueError('Unsupported Alpaca adjustment: ' + str(adjustment))
    retry_session = None
    if client is None:
        key = os.getenv('ALPACA_API_KEY', '').strip()
        secret = os.getenv('ALPACA_SECRET_KEY', '').strip()
        if not key or not secret:
            raise RuntimeError('Missing ALPACA_API_KEY / ALPACA_SECRET_KEY. Set environment variables before starting Streamlit.')
        client = StockHistoricalDataClient(api_key=key, secret_key=secret)
        if selective_retry:
            # alpaca-py 0.45 has no public timeout or zero-retry constructor option.
            client._retry = 0
            retry_session = client._session
            retry_session.send = partial(send_retry_request, retry_session.send)
    start_dt = datetime.combine(pd.Timestamp(start).date(), datetime.min.time(), tzinfo=timezone.utc)
    end_dt = (datetime.combine(pd.Timestamp(end).date(), datetime.min.time(), tzinfo=timezone.utc)
              if end is not None else None)
    request = StockBarsRequest(symbol_or_symbols=symbols, start=start_dt,
                               end=end_dt,
                               timeframe=TimeFrame.Day, adjustment=adjustments[adjustment.lower()],
                               feed=feeds[feed.lower()])
    LOG.info('[SOURCE] ALPACA symbols=%s feed=%s adjustment=%s', ','.join(symbols), feed, adjustment)
    try:
        response = client.get_stock_bars(request)
    finally:
        if retry_session is not None:
            retry_session.close()
    bars = response.df.copy()
    if bars.empty:
        if selective_retry:
            return pd.DataFrame(columns=symbols, index=pd.DatetimeIndex([], name='Date'))
        raise ValueError('Alpaca returned no daily bars')
    if not isinstance(bars.index, pd.MultiIndex) or 'symbol' not in bars.index.names or 'timestamp' not in bars.index.names:
        raise ValueError('Unexpected Alpaca bar index; expected symbol/timestamp MultiIndex')
    if 'close' not in bars.columns:
        raise ValueError('Alpaca bars did not include close')
    close = bars.reset_index()
    close = close.rename(columns={'close': 'Close'})
    close['symbol'] = close['symbol'].astype(str).str.upper()
    close['Date'] = _daily_index(close['timestamp'])
    grouped = close.groupby(['symbol', 'Date'], sort=False)
    close['Occurrence'] = grouped.cumcount()
    wide = close.pivot(index=['Date', 'Occurrence'], columns='symbol', values='Close')
    wide.index = pd.DatetimeIndex(wide.index.get_level_values('Date'), name='Date')
    wide = wide.reindex(columns=symbols).sort_index(kind='stable')
    wide.attrs['bar_evidence'] = _bar_evidence(close.set_index(['symbol', 'Date']), 'Alpaca', adjustment.lower(), feed.lower())
    wide.attrs['source_counts'] = {(ticker, date): int(n) for (ticker, date), n in grouped.size().items()}
    return wide


def yahoo_vix_close(start, *, end=None, download: Callable | None = None, selective_retry=False) -> pd.Series:
    session = None
    owns_download = download is None
    if download is None:
        import yfinance as yf
        download = yf.download
        if selective_retry:
            from yfinance.data import new_session

            session = new_session()
            session.request = partial(send_retry_request, session.request)
    LOG.info('[SOURCE] YAHOO_FINANCE symbol=^VIX (only)')
    options = {'start': str(start), 'auto_adjust': False, 'progress': False, 'threads': False}
    if end is not None:
        options['end'] = str(end)
    if session is not None:
        options['session'] = session
    acquired = not owns_download or _YAHOO_DOWNLOAD_LOCK.acquire(timeout=0 if selective_retry else 10)
    try:
        if not acquired:
            raise TimeoutError('Yahoo Finance transport still busy')
        response = download(VIX_SYMBOL, **options)
    finally:
        if session is not None:
            session.close()
        if owns_download and acquired:
            _YAHOO_DOWNLOAD_LOCK.release()
    if response is None or response.empty:
        raise ValueError('Yahoo Finance returned no ^VIX bars')
    if isinstance(response.columns, pd.MultiIndex):
        if 'Close' in response.columns.get_level_values(0):
            values = response['Close']
        elif 'Close' in response.columns.get_level_values(-1):
            values = response.xs('Close', axis=1, level=-1)
        else:
            raise ValueError('Yahoo ^VIX response missing Close')
        if isinstance(values, pd.DataFrame):
            if values.shape[1] != 1:
                raise ValueError('Unexpected multi-column ^VIX response')
            values = values.iloc[:, 0]
    else:
        if 'Close' not in response.columns:
            raise ValueError('Yahoo ^VIX response missing Close')
        values = response['Close']
    values = values.copy()
    values.index = _daily_index(values.index)
    fields = response.copy()
    if isinstance(fields.columns, pd.MultiIndex):
        ticker_level = next((level for level in range(fields.columns.nlevels)
                             if VIX_SYMBOL in fields.columns.get_level_values(level)), None)
        fields = fields.xs(VIX_SYMBOL, axis=1, level=ticker_level) if ticker_level is not None else pd.DataFrame(index=response.index)
    fields.columns = fields.columns.astype(str).str.lower()
    fields.index = pd.MultiIndex.from_arrays([[VIX_SYMBOL] * len(fields), values.index])
    values = values.rename(VIX_SYMBOL).sort_index(kind='stable')
    values.attrs['bar_evidence'] = _bar_evidence(fields, 'Yahoo Finance', 'yahoo_unadjusted', 'yahoo')
    values.attrs['source_counts'] = {(VIX_SYMBOL, day): int(n) for day, n in values.groupby(level=0).size().items()}
    return values


def fetch_hybrid_close(tickers, *, start, end=None, auto_adjust=True, progress=False, threads=False,
                       alpaca_client=None, yahoo_download=None, feed=None, adjustment=None,
                       selective_retry=False, corporate=False):
    """Compatible with perform_download(fetcher=...), no silent source fallback.

    Returns MultiIndex columns [('Close', symbol)], which normalize_close already
    supports. Combined union dates preserves missing values for auditing.
    """
    names = unique_symbols(tickers)
    if not names:
        raise ValueError('No tickers requested')
    feed = (feed or os.getenv('ALPACA_DATA_FEED', 'iex')).lower()
    adjustment = (adjustment or os.getenv('ALPACA_ADJUSTMENT', 'all')).lower()
    equities = [s for s in names if s != VIX_SYMBOL]
    pieces = []
    if equities:
        options = {'selective_retry': True} if selective_retry else {}
        pieces.append(alpaca_daily_close(equities, start, end=end, client=alpaca_client,
                                         feed=feed, adjustment=adjustment, **options))
    if VIX_SYMBOL in names:
        options = {'selective_retry': True} if selective_retry else {}
        vix = yahoo_vix_close(start, end=end, download=yahoo_download, **options)
        piece = vix.to_frame()
        piece.attrs.update(vix.attrs)
        pieces.append(piece)
    bars, counts, indexed = {}, {}, []
    for piece in pieces:
        bars.update(piece.attrs.get('bar_evidence', {}))
        counts.update(piece.attrs.get('source_counts', {}))
        piece = piece.copy()
        piece.attrs.clear()
        occurrence = piece.groupby(level=0).cumcount()
        piece.index = pd.MultiIndex.from_arrays([piece.index, occurrence])
        indexed.append(piece)
    combined = pd.concat(indexed, axis=1, join='outer').sort_index()
    combined.index = combined.index.get_level_values(0)
    combined = combined.reindex(columns=list(names))
    # VIX is essential for Factors; fail before committing incomplete snapshots.
    missing = [s for s in names if combined[s].notna().sum() == 0]
    if missing and not selective_retry:
        raise ValueError('No observations for requested ticker(s): '+', '.join(missing))
    combined.columns = pd.MultiIndex.from_product([['Close'], combined.columns], names=['Field','Ticker'])
    combined.attrs['provider_adapter_calls'] = len(pieces)
    combined.attrs['bar_evidence'] = bars
    combined.attrs['source_counts'] = counts
    if corporate and equities and end is not None:
        try:
            combined.attrs['corporate_actions'] = alpaca_corporate_actions(
                equities, pd.Timestamp(start).date(), pd.Timestamp(end).date() - pd.Timedelta(days=1))
            combined.attrs['corporate_action_status'] = 'RETURNED'
        except Exception as exc:
            combined.attrs['corporate_action_status'] = f'UNAVAILABLE:{type(exc).__name__}'
    LOG.info('[SOURCE] HYBRID rows=%d cols=%d alpaca=%d yahoo_vix=%d',
             len(combined), len(names), len(equities), int(VIX_SYMBOL in names))
    return combined
