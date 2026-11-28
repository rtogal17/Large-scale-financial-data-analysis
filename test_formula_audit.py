from dataclasses import replace
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from calculation_store import CalculationStore
from data_pipeline import DataResult, safe_session_returns
from formula_audit import (FormulaAudit, decode_input, detail_rows, input_fingerprint,
                           price_lineage, return_lineage, rolling_windows)
from storage import SnapshotStore


def fixture():
    days = pd.date_range('2025-01-06', periods=5)
    prices = pd.DataFrame({'AAPL': [100., 102., 105., 107., 110.],
                           'SPY': [200., 202., np.nan, 206., 208.]}, index=days)
    sessions = {ticker: list(days.date) for ticker in prices}
    returns = safe_session_returns(prices, sessions)
    rows = []
    for ticker in prices:
        for i, day in enumerate(days):
            has = pd.notna(prices.at[day, ticker])
            used = pd.notna(returns.at[day, ticker])
            reason = '' if used else 'PRICE_MISSING_OR_INVALID' if not has else (
                'NO_PREVIOUS_EXPECTED_SESSION' if not i else 'PREVIOUS_SESSION_MISSING')
            rows.append(dict(Ticker=ticker, Date=day.date(), Price_Eligible=has, Return_Eligible=used,
                             Formula_Block_Reason=reason))
    raw = prices.copy()
    raw.iloc[1, 0] = 1000.
    bundle = DataResult(raw, prices, pd.DataFrame(), {}, datetime.now(timezone.utc), .1, 900,
                        formula_eligibility=pd.DataFrame(rows), sessions_by_ticker=sessions,
                        anomaly_audit=pd.DataFrame([dict(Ticker='AAPL', Session_Date=days[1].date(),
                                                         Resolution_Status='CORRECTED_ERROR',
                                                         Adjustment_Basis='all')]),
                        verification_evidence=pd.DataFrame([dict(Ticker='AAPL', Session_Date=days[1].date(),
                                                                 Verification_Value=102.)]))
    return bundle, returns


def aligned_observer(bundle, returns, weights=None):
    weights = np.array([1.]) if weights is None else weights
    audit = FormulaAudit(bundle, ('AAPL',), weights, 1.)
    actual = pd.concat([returns.AAPL.rename('Portfolio'), returns.SPY], axis=1)
    selected = actual.dropna()
    assert audit.capture('P_ALIGN', selected, candidates=actual) is selected
    return audit


def test_capture_uses_real_input_and_alignment_counts():
    bundle, returns = fixture()
    audit = aligned_observer(bundle, returns)
    artifact = audit.finish()
    record = next(row for row in artifact['records'] if row['Formula_ID'] == 'P_ALIGN')
    assert (record['Candidate_Count'], record['Used_Count'], record['Excluded_Count']) == (5, 2, 3)
    assert record['Available_By_Column'] == {'Portfolio': 4, 'SPY': 2}
    assert record['Used_Dates'] == ['2025-01-07', '2025-01-10']
    frame = decode_input(artifact['sets'][record['Data_Input_Fingerprint']])
    pd.testing.assert_frame_equal(frame, pd.concat([returns.AAPL.rename('Portfolio'), returns.SPY], axis=1).dropna())
    detail = detail_rows(record, artifact, bundle, ticker='AAPL')
    assert detail.Primary_Exclusion_Reason.tolist() == [
        'NO_PREVIOUS_EXPECTED_SESSION', None, 'ALIGNMENT_EXCLUDED', 'ALIGNMENT_EXCLUDED', None,
    ]
    assert len(detail.query("Input_Status == 'INPUT_USED'")) == 2


def test_fingerprint_preserves_order_dtype_timezone_nulls_and_array():
    index = pd.date_range('2025-01-06', periods=2, tz='America/New_York')
    data = pd.DataFrame({'B': [1., np.nan], 'A': ['confirmed', None]}, index=index)
    import json
    from formula_audit import encode_input

    clean = decode_input(json.loads(json.dumps(encode_input(data))))
    pd.testing.assert_frame_equal(clean, data, check_freq=False)
    assert input_fingerprint(clean) == input_fingerprint(data)
    assert input_fingerprint(data[::-1]) != input_fingerprint(data)
    assert input_fingerprint(data[['A', 'B']]) != input_fingerprint(data)
    assert input_fingerprint(data.shift(1, freq='D')) != input_fingerprint(data)
    assert input_fingerprint(data.fillna({'B': 0})) != input_fingerprint(data)
    arr = np.array([[1, 2]], dtype=np.int16)
    np.testing.assert_array_equal(decode_input(encode_input(arr)), arr)
    assert input_fingerprint(arr.astype('int64')) != input_fingerprint(arr)


def test_lineage_has_both_clean_prices_and_distinct_duplicate_ordinals():
    bundle, returns = fixture()
    derived = return_lineage(bundle, 'AAPL', '2025-01-07')
    raw_index = derived['Raw_Reference'][0]['row']
    assert bundle.raw.iloc[raw_index, 0] == 1000.
    verify_index = derived['Verification_Reference'][0]['row']
    assert bundle.verification_evidence.iloc[verify_index].Verification_Value == 102.
    prev = derived['Previous_Price_Lineage']['Clean_Reference']['row']
    curr = derived['Clean_Reference']['row']
    assert returns.AAPL.iloc[1] == bundle.clean.iloc[curr, 0] / bundle.clean.iloc[prev, 0] - 1
    duplicate = replace(bundle, raw=pd.concat([bundle.raw, bundle.raw.iloc[[1]]]))
    refs = price_lineage(duplicate, 'AAPL', '2025-01-07')['Raw_Reference']
    assert [ref['row'] for ref in refs] == [1, 5]
    assert all(ref['snapshot_id'] is None for ref in refs)


def test_rolling_compact_windows_have_actual_counts_and_no_gap_uses():
    bundle, returns = fixture()
    audit = FormulaAudit(bundle, ('AAPL',), np.array([1.]), 1.)
    values = returns.SPY
    returned = audit.capture('R_ROLL_VOL', values, window=2, minimum=2)
    assert returned is values
    artifact = audit.finish()
    row = next(row for row in artifact['records'] if row['Formula_ID'] == 'R_ROLL_VOL')
    windows = rolling_windows(row, artifact)
    assert windows.Actual_Observation_Count.tolist() == [0, 1, 1, 0, 1]
    assert windows.Insufficient_History_Status.all()
    assert row['Used_Count'] == 0
    assert not any(windows.Used_Observation_Dates)


def test_not_executed_and_unknown_effective_samples_are_distinct():
    bundle, returns = fixture()
    audit = FormulaAudit(bundle, ('AAPL',), np.array([1.]), 1.)
    audit.capture('F_BETA', returns.iloc[0:0], candidates=returns, execution='NOT_EXECUTED',
                  reason='MISSING_FACTOR_DATA')
    audit.capture('R_DD', returns.SPY, effective='unknown')
    artifact = audit.finish()
    rows = {row['Formula_ID']: row for row in artifact['records']}
    blocked = rows['F_BETA']
    assert blocked['Used_Count'] == 0 and blocked['Data_Input_Fingerprint'] is None
    assert not detail_rows(blocked, artifact, bundle).Input_Status.eq('INPUT_USED').any()
    assert rows['R_DD']['Used_Count'] is None and rows['R_DD']['Audit_Status'] == 'NOT_VERIFIED'


def test_store_roundtrip_dedup_weights_and_failure_isolation(tmp_path, monkeypatch):
    bundle, returns = fixture()
    snapshots = SnapshotStore(tmp_path)
    key = snapshots.key(('AAPL', 'SPY'), '2025-01-06', .35)
    sid = snapshots.save(bundle, key)
    restored = snapshots.load_latest(key)
    assert (restored.data_run_id, restored.snapshot_id) == (bundle.data_run_id, sid)
    store = CalculationStore(snapshots.root, snapshots.db_path)
    baseline = aligned_observer(restored, returns).finish(store)
    same = aligned_observer(restored, returns).finish(store)
    changed = aligned_observer(restored, returns, np.array([.5])).finish(store)
    assert baseline['persistence'] == same['persistence'] == changed['persistence'] == 'COMMITTED'
    assert baseline['run_id'] == same['run_id'] != changed['run_id']
    assert len(list(store.root.iterdir())) == 2
    loaded = store.load_calculation(baseline['run_id'])
    assert loaded['records'] == baseline['records']
    row = next(row for row in loaded['records'] if row['Formula_ID'] == 'P_ALIGN')
    assert input_fingerprint(decode_input(loaded['sets'][row['Data_Input_Fingerprint']])) == row['Data_Input_Fingerprint']
    assert len(detail_rows(row, loaded, restored, ticker='AAPL')) == 5
    with pytest.raises(ValueError):
        detail_rows(row, loaded, replace(restored, data_run_id='another'))
    with snapshots._connect() as db:
        db.execute("UPDATE calculation_audits SET status='PENDING' WHERE run_id=?", [changed['run_id']])
    assert store.load_calculation(changed['run_id']) is None

    def fail(*_):
        raise OSError('offline failure')

    monkeypatch.setattr(store, 'save_calculation', fail)
    failure = aligned_observer(restored, returns, np.array([.7])).finish(store)
    assert failure['persistence'] == 'AUDIT_STORAGE_FAILED'
    pd.testing.assert_frame_equal(restored.clean, snapshots.load_latest(key).clean)
    assert store.load_calculation(failure['run_id']) is None


def test_ram_recovery_reference_stays_uncommitted():
    bundle, returns = fixture()
    day = returns.index[3]
    bundle.retry_evidence = pd.DataFrame([dict(Ticker='SPY', Date=day.date(),
                                               Result='RECOVERED', Retry_Value=206.)])
    bundle.raw.at[day, 'SPY'] = np.nan
    audit = aligned_observer(bundle, returns).finish()
    assert audit['persistence'] == 'RAM_ONLY'
    price = price_lineage(bundle, 'SPY', day)
    assert price['Verification_Reference'][0]['table'] == 'recovery'
    assert price['Clean_Reference']['snapshot_id'] is None


def test_portfolio_context_keeps_actual_weights_and_constituents():
    bundle, returns = fixture()
    matrix = returns.dropna()
    weights = np.array([.3, .7])
    audit = FormulaAudit(bundle, matrix.columns, weights, .7)
    expected = matrix.dot(weights)
    observed = audit.capture('P_DOT', matrix, candidates=returns, weights=weights).dot(weights)
    pd.testing.assert_series_equal(observed, expected)
    artifact = audit.finish()
    row = next(row for row in artifact['records'] if row['Formula_ID'] == 'P_DOT')
    np.testing.assert_array_equal(decode_input(artifact['sets'][row['Weight_Input_Reference']]), weights)
    used = detail_rows(row, artifact, bundle).query("Input_Status == 'INPUT_USED'")
    assert set(used.Ticker) == {'AAPL', 'SPY'}
    assert used.Previous_Price_Lineage.map(lambda v: v['Clean_Reference'] is not None).all()
