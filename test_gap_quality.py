from datetime import datetime, time, timezone

import numpy as np
import pandas as pd
import pytest

from calendar_quality import apply_calendar_quality
from data_pipeline import DataCache, PipelineStageError
from market_sources import provider_id
from storage import SnapshotStore
from test_anomaly_quality import bars, prepared
from test_cache_availability import START, prices, unavailable
from test_calendar_quality import _result


def gap_result(values, *, correction=False, mismatch=False, restore_missing=False,
               verify=None, monotonic=None):
    ticker = 'AAPL'
    dates, raw, manager = prepared(ticker, values)
    day = dates[2]
    if correction or mismatch:
        raw.attrs['bar_evidence'] = {
            (ticker, dates[0]): bars(ticker, 100., 101., 99., basis='split' if mismatch else 'all'),
            (ticker, day): bars(ticker, 100., 105., 99.),
        }
    calls = []
    def verified(names, start, end):
        calls.append((names, start, end))
        reply = pd.DataFrame({'Close':[102.]}, index=pd.to_datetime([day]))
        reply.attrs['bar_evidence'] = {(ticker, day):bars(ticker, 100., 105., 99.)}
        return reply
    def retry(*args):
        return pd.DataFrame({'Close':[101.]},index=pd.to_datetime([dates[1]]))
    kwargs = {} if monotonic is None else {'monotonic':monotonic}
    result = apply_calendar_quality(_result(raw), (ticker,), dates[0], manager,
              retry_fetcher=retry if restore_missing else None,
              now=lambda:datetime.combine(dates[-1], time(23), timezone.utc),
              sleeper=lambda _:None, verification_fetcher=verified if correction else verify, **kwargs)
    return result, dates, calls


@pytest.mark.parametrize('correction', [False,True])
def test_spike_after_gap_and_downstream_propagation(correction):
    result, dates, calls = gap_result([100.,np.nan,700.,103.],correction=correction)
    third = pd.Timestamp(dates[2])
    audit = result.anomaly_audit.set_index('Session_Date').loc[dates[2]]
    eligibility = result.formula_eligibility.set_index('Date')
    assert result.raw.at[third,'AAPL'] == 700.
    assert audit.Gap_Horizon == 2 and audit.Missing_Expected_Observation_Count == 1
    assert audit.Last_Eligible_Reference_Date == dates[0] and audit.Last_Eligible_Reference_Price == 100.
    assert audit.Gap_Change == 6. and pd.isna(audit.Observed_Return)
    assert not eligibility.loc[dates[2],'Return_Eligible']
    assert result.clean.at[pd.Timestamp(dates[3]),'AAPL'] == 103.
    if correction:
        assert calls == [(('AAPL',),dates[2],dates[3])]
        assert result.clean.at[third,'AAPL'] == 102. and eligibility.loc[dates[2],'Price_Eligible']
        assert eligibility.loc[dates[3],'Return'] == pytest.approx(103/102-1)
    else:
        assert not calls and pd.isna(result.clean.at[third,'AAPL'])
        assert not eligibility.loc[dates[3],'Return_Eligible']


def test_recovered_session_uses_contiguous_screen():
    result, dates, _ = gap_result([100.,np.nan,700.,103.],restore_missing=True)
    row = result.anomaly_audit.set_index('Session_Date').loc[dates[2]]
    assert row.Observed_Return == pytest.approx(700/101-1)
    assert 'ASSET_THRESHOLD' in row.Detection_Reasons
    assert 'GAP_ASSET_THRESHOLD' not in row.Detection_Reasons


def test_consecutive_candidates_use_only_last_trusted_reference():
    result, dates, _ = gap_result([100.,np.nan,700.,800.,103.])
    for horizon, day in enumerate(dates[2:4],2):
        row = result.anomaly_audit.set_index('Session_Date').loc[day]
        assert row.Last_Eligible_Reference_Price == 100. and row.Gap_Horizon == horizon
        assert 'GAP_ASSET_THRESHOLD' in row.Detection_Reasons
    assert result.clean.AAPL.dropna().tolist()==[100.,103.]


def test_incompatible_gap_context_cannot_authorize_comparison():
    result, dates, _ = gap_result([100.,np.nan,102.,103.],mismatch=True)
    row = result.anomaly_audit.set_index('Session_Date').loc[dates[2]]
    assert row.Gap_Reference_Status == 'REFERENCE_CONTEXT_NOT_CONFIRMED'
    assert row.Screening_Method == 'NOT_EXECUTED' and pd.isna(row.Gap_Change)
    assert not row.Return_Eligible


def test_gap_downside_log_boundary_remains_informative_after_long_horizon():
    result, dates, _ = gap_result([100.]+[np.nan]*19+[2.,103.])
    row = result.anomaly_audit.set_index('Session_Date').loc[dates[-2]]
    assert row.Gap_Horizon==20 and not row.Price_Eligible
    assert 'GAP_ASSET_THRESHOLD' in row.Detection_Reasons
    assert result.clean.AAPL.iloc[-1]==103.


def test_old_hybrid_snapshot_readable_but_not_current_fallback(tmp_path):
    store = SnapshotStore(tmp_path)
    new = provider_id()
    old = 'alpaca_iex_all__yahoo_vix__daily_v1'
    legacy = DataCache(store).get(('AAPL',),START,fetcher=prices,source_id=old)
    assert store.load_latest(store.key(('AAPL',),START,.35,source_id=old)).snapshot_id==legacy.snapshot_id
    with pytest.raises(PipelineStageError,match='fixture'):
        DataCache(store).get(('AAPL',),START,fetcher=unavailable,source_id=new)
    current=DataCache(store).get(('AAPL',),START,fetcher=prices,source_id=new)
    repeated=DataCache(store).get(('AAPL',),START,fetcher=unavailable,source_id=new)
    assert repeated.snapshot_id==current.snapshot_id!=legacy.snapshot_id


def test_gap_audit_v4_roundtrip(tmp_path):
    result, dates, _ = gap_result([100.,np.nan,700.,103.],correction=True)
    store = SnapshotStore(tmp_path)
    key=store.key(('AAPL',),dates[0].isoformat(),.35,source_id=provider_id())
    store.save(result,key)
    restored=store.load_latest(key)
    for field in ('raw','clean','anomaly_audit','verification_evidence','formula_eligibility'):
        pd.testing.assert_frame_equal(getattr(restored,field),getattr(result,field))
    from formula_audit import price_lineage
    linked = price_lineage(restored,'AAPL',dates[2])
    assert linked['Verification_Reference']
    row = restored.anomaly_audit.iloc[linked['Detection_Reference'][0]['row']]
    assert row.Last_Eligible_Reference_Date==dates[0]
