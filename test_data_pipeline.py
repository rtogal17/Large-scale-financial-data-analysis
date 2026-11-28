import pandas as pd
import numpy as np
from data_pipeline import (validate_prices, safe_cumulative_returns,
                           safe_daily_returns, safe_session_momentum, DataCache)


def test_missing_and_return_no_bridge():
    dates=pd.date_range('2026-01-05',periods=5,freq='B')
    f=pd.DataFrame({'AAA':[100,102,np.nan,106,105],'BBB':[20,21,22,23,24]},index=dates)
    raw,clean,audit,s=validate_prices(f,('AAA','BBB'))
    assert pd.isna(clean.loc[dates[2],'AAA'])
    r=safe_daily_returns(clean)
    assert np.isclose(r.loc[dates[1],'AAA'],.02)
    assert pd.isna(r.loc[dates[2],'AAA']) and pd.isna(r.loc[dates[3],'AAA'])
    assert np.isclose(r.loc[dates[4],'AAA'],105/106-1)
    assert len(raw)==5


def test_duplicate_conflict_and_invalid():
    d=pd.to_datetime(['2026-01-05','2026-01-05','2026-01-06'])
    f=pd.DataFrame({'AAA':[100,101,-4]},index=d)
    _,clean,audit,s=validate_prices(f,('AAA',))
    assert pd.isna(clean.loc[d[0],'AAA']) and pd.isna(clean.loc[d[2],'AAA'])
    assert 'CONFLICTING_DUPLICATES' in set(audit.Issue)
    assert 'NONPOSITIVE_PRICE' in set(audit.Issue)


def test_large_move_flagged_and_saved():
    f=pd.DataFrame({'AAA':[100,150,151]},index=pd.date_range('2026-01-05',periods=3,freq='B'))
    raw,clean,audit,s=validate_prices(f,('AAA',))
    assert raw.iloc[1,0]==150
    assert clean.iloc[1,0]==150
    assert audit.empty

    from anomaly_quality import resolve_anomalies
    clean, anomaly, _, _ = resolve_anomalies(
        raw, clean, {'AAA': list(f.index.date)}, {}, audit, None,
        deadline=15, clock=lambda: 0, sleeper=lambda _: None, next_request_at=0, retry_after=lambda _: 0,
    )
    assert pd.isna(clean.iloc[1,0])
    assert anomaly.iloc[1].Detection_Reasons == ('ASSET_THRESHOLD',)
    assert anomaly.iloc[1].Resolution_Action == 'QUARANTINE'


def test_cache_refresh_and_fallback():
    calls=[]
    def fetcher(tickers,**kwargs):
        calls.append(1)
        if len(calls)>1:
            raise RuntimeError('offline')
        return pd.DataFrame({'Close':[100,101]},index=pd.date_range('2026-01-05',periods=2,freq='B'))
    cache=DataCache()
    first=cache.get(['AAA'],'2026-01-01',fetcher=fetcher)
    hit=cache.get(['AAA'],'2026-01-01',fetcher=fetcher)
    stale=cache.get(['AAA'],'2026-01-01',refresh=True,fetcher=fetcher)
    assert len(calls)==2
    assert first.cache_status=='MISS' and hit.cache_status=='HIT'
    assert stale.cache_status=='STALE_FALLBACK'


def test_cumulative_return_stops_at_first_expected_session_gap():
    sessions = pd.date_range('2026-01-05', periods=4, freq='B')
    returns = pd.Series([.01, .02], index=sessions[[1, 3]])
    cumulative, complete = safe_cumulative_returns(returns, list(sessions))

    assert complete is False
    assert np.isclose(cumulative.loc[sessions[1]], 1.01)
    assert pd.isna(cumulative.loc[sessions[3]])


def test_cumulative_return_detects_nan_inside_index_as_gap():
    sessions = pd.date_range('2026-01-05', periods=4, freq='B')
    returns = pd.Series([.01, np.nan, .03], index=sessions[1:])

    cumulative, complete = safe_cumulative_returns(returns, list(sessions))

    assert complete is False
    assert pd.isna(cumulative.loc[sessions[2]])
    assert pd.isna(cumulative.loc[sessions[3]])


def test_session_momentum_blocks_interior_gap():
    sessions = pd.date_range('2026-01-05', periods=14, freq='B')
    prices = pd.Series(np.linspace(100, 113, 14), index=sessions)
    prices.loc[sessions[7]] = np.nan

    momentum = safe_session_momentum(prices, list(sessions), 12)

    assert pd.isna(momentum.loc[sessions[12]])
    assert pd.isna(momentum.loc[sessions[13]])
