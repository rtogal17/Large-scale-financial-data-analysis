from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from data_pipeline import DataCache
from formula_audit import FormulaAudit, decode_input, detail_rows, input_fingerprint
from formula_lineage import resolve_links
from storage import SnapshotStore
from test_formula_audit import fixture


def item(artifact, input_id):
    return next(row for row in artifact['records'] if row['Input_ID'] == input_id)


def test_input_exact_content_reuse_detects_mutation_order_and_weight_changes():
    bundle, returns = fixture()
    weights = np.array([.3, .7])
    audit = FormulaAudit(bundle, tuple(returns.columns), weights, .8)
    original = returns.dropna()
    copy = original.copy()
    audit.capture('P_DOT', original, weights=weights)
    audit.capture('P_STATS', copy)
    copy.iloc[0, 0] += .02
    audit.capture('R_CORR', copy)
    audit.capture('P_STATS', original.iloc[::-1], leg='reordered')
    artifact = audit.finish()
    first = item(artifact, 'P_DOT:main')['Data_Input_Fingerprint']
    assert first == item(artifact, 'P_STATS:main')['Data_Input_Fingerprint']
    assert first != item(artifact, 'R_CORR:main')['Data_Input_Fingerprint']
    assert first != item(artifact, 'P_STATS:reordered')['Data_Input_Fingerprint']
    assert artifact['timings']['fingerprint_reuses'] >= 1
    assert artifact['timings']['date_metadata_reuses'] >= 1
    assert first == input_fingerprint(original)
    other = FormulaAudit(bundle, tuple(returns.columns), weights[::-1], .8)
    other.capture('P_DOT', original, weights=weights[::-1])
    other.observed_output('P_DOT', original.dot(weights[::-1]), leg='result')
    audit.observed_output('P_DOT', original.dot(weights), leg='result')
    assert item(audit.finish(), 'P_DOT:result')['Data_Input_Fingerprint'] != item(other.finish(), 'P_DOT:result')['Data_Input_Fingerprint']


def test_solver_inputs_have_unit_counts_and_exact_source_matrix():
    bundle, returns = fixture()
    weights = np.array([.3, .7])
    source = returns.dropna()
    audit = FormulaAudit(bundle, tuple(source), weights, .8)
    audit.capture('P_STATS', source, candidates=returns)
    actual_covariance = source.cov() * 252
    assert audit.capture('P_OPT', actual_covariance, leg='covariance') is actual_covariance
    audit.capture('P_OPT', weights, leg='initial')
    artifact = audit.finish()
    cov = item(artifact, 'P_OPT:covariance')
    assert cov['Used_Count'] == 4 and cov['Input_Shape'] == [2, 2]
    assert cov['Exclusion_Status'] == 'NOT_APPLICABLE' and cov['Exclusion_Scope_Reason']
    dep, = resolve_links(cov, artifact)
    assert dep['Ordinals'] == [0, 2] and dep['Input_ID'] == 'P_STATS:main'
    reconstructed = decode_input(artifact['sets'][dep['Input_Set']])
    pd.testing.assert_frame_equal(reconstructed, source)
    pd.testing.assert_frame_equal(reconstructed.cov()*252, actual_covariance)
    assert item(artifact, 'F_ACTIVE:main')['Audit_Status'] == 'NOT_VERIFIED'


def test_rolling_pair_and_exact_source_ordinal_for_factor_and_portfolio():
    bundle, returns = fixture()
    weights = np.array([1.])
    assets = returns[['AAPL']].dropna()
    audit = FormulaAudit(bundle, ('AAPL',), weights, 1.)
    audit.capture('P_DOT', assets, weights=weights)
    portfolio = assets.dot(weights).rename('Portfolio')
    audit.observed_output('P_DOT', portfolio, leg='result')
    audit.session_returns('F_DAILY', bundle.clean[['SPY']], returns[['SPY']], leg='factors')
    audit.observed_output('F_DAILY', returns[['SPY']], leg='factor_result')
    pair = pd.concat([portfolio, returns.SPY], axis=1).dropna()
    audit.capture('F_BETA', pair, leg='SPY')
    left, right = pair.iloc[:, 0], pair.iloc[:, 1]
    audit.capture('R_ROLL_BETA', left, leg='cov_left', effective='partial')
    audit.capture('R_ROLL_BETA', right, leg='cov_right', effective='partial')
    actual = left.rolling(2).cov(right)
    audit.capture('R_ROLL_BETA', pair, leg='covariance_pair', window=2, minimum=2, output=actual)
    audit.paired_operand_usage('R_ROLL_BETA', 'covariance_pair', ('cov_left', 'cov_right'))
    artifact = audit.finish()
    day = pair.index[-1].date().isoformat()
    assert item(artifact, 'R_ROLL_BETA:cov_left')['Used_Count'] == 2
    assert item(artifact, 'R_ROLL_BETA:cov_right')['Used_Count'] == 2
    deps = resolve_links(item(artifact, 'F_BETA:SPY'), artifact, day)
    p, spy = deps
    assert decode_input(artifact['sets'][p['Input_Set']]).iloc[p['Ordinals'][0]] == pair.iloc[-1, 0]
    assert decode_input(artifact['sets'][spy['Input_Set']]).iloc[spy['Ordinals'][0]]['SPY'] == pair.iloc[-1, 1]
    root = resolve_links(item(artifact, 'F_DAILY:factor_result'), artifact, day, ticker='SPY')[0]
    assert root['Ordinals'] == [3, 4]


def test_missing_legacy_evidence_does_not_manufacture_lineage():
    bundle, returns = fixture()
    bundle.formula_eligibility = pd.DataFrame()
    observer = FormulaAudit(bundle, ('AAPL',), np.array([1.]), 1.)
    observer.capture('P_DOT', returns[['AAPL']].dropna())
    artifact = observer.finish()
    details = detail_rows(item(artifact, 'P_DOT:main'), artifact, bundle, ticker='AAPL')
    assert details.Lineage_Status.eq('NOT_VERIFIED').all()
    assert details.Lineage_Limitation.str.contains('eligibility').all()


@pytest.mark.parametrize('ttl', [900, 1800])
def test_adaptive_ttl_refresh_and_expiry_fallback_keep_version_identity(monkeypatch, tmp_path, ttl):
    import data_pipeline as pipeline

    wall = [datetime(2026, 1, 1, tzinfo=timezone.utc)]
    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return wall[0]
    monkeypatch.setattr(pipeline, 'datetime', Frozen)
    store = SnapshotStore(tmp_path)
    cache = DataCache(store=store)
    requests = []
    fail = [False]

    def load(names, start, fetcher, *args, **kwargs):
        return fetcher()

    def fetcher():
        requests.append(wall[0])
        if fail[0]:
            raise pipeline.PipelineStageError('FETCH_FAILED', OSError('fixture outage'))
        bundle, _ = fixture()
        bundle.loaded_at = wall[0]
        bundle.ttl_seconds = ttl
        bundle.cache_status = 'MISS'
        return bundle

    monkeypatch.setattr(pipeline, 'perform_download', load)
    key = ('AAPL', 'SPY'), '2025-01-06'
    first = cache.get(*key, fetcher=fetcher)
    wall[0] += timedelta(seconds=ttl-1)
    hit = cache.get(*key, fetcher=fetcher)
    assert len(requests) == 1 and hit.cache_status == 'HIT'
    assert (hit.data_run_id, hit.snapshot_id) == (first.data_run_id, first.snapshot_id)
    wall[0] += timedelta(seconds=1)
    expired = cache.get(*key, fetcher=fetcher)
    assert len(requests) == 2 and expired.data_run_id != first.data_run_id
    assert expired.snapshot_id != first.snapshot_id
    refreshed = cache.get(*key, refresh=True, fetcher=fetcher)
    assert len(requests) == 3 and refreshed.snapshot_id != expired.snapshot_id
    wall[0] += timedelta(seconds=ttl)
    fail[0] = True
    fallback = DataCache(store=store).get(*key, fetcher=fetcher)
    assert len(requests) == 4 and fallback.cache_status == 'DISK_STALE_FALLBACK'
    assert fallback.data_run_id == refreshed.data_run_id and fallback.snapshot_id == refreshed.snapshot_id
    assert (wall[0]-fallback.loaded_at).total_seconds() == ttl


def test_dashboard_weights_and_refresh_obey_expiration(monkeypatch, tmp_path):
    import data_pipeline as pipeline
    import calendar_quality
    from data_pipeline import DataResult, FACTORS
    from streamlit.testing.v1 import AppTest

    wall = [datetime.now(timezone.utc)]
    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return wall[0]
    monkeypatch.setattr(pipeline, 'datetime', Frozen)
    store = SnapshotStore(tmp_path / 'market')
    idx = pd.bdate_range('2023-01-02', periods=72)
    tickers = ('AAPL', 'MSFT', 'NVDA', *FACTORS)
    clean = pd.DataFrame({ticker: np.linspace(100+i, 102+i*2, len(idx))
                          for i, ticker in enumerate(tickers)}, index=idx)
    eligibility = pd.DataFrame([dict(Ticker=ticker, Date=day.date(), Price_Eligible=True) for day in idx for ticker in tickers])
    loader, logical = [], []
    fail = [False]
    real_get = DataCache.get

    def get(cache, *args, **kwargs):
        loader.append(kwargs['refresh'])
        return real_get(cache, *args, **kwargs)

    def prices(*args, **kwargs):
        logical.append(wall[0])
        if fail[0]:
            raise pipeline.PipelineStageError('FETCH_FAILED', OSError('fixture outage'))
        return DataResult(clean.copy(), clean.copy(), pd.DataFrame(),
                          dict(raw_cells=clean.size, retained=clean.size, missing=0, invalid=0,
                               anomalies=0, anomaly_candidates=0), wall[0], .1, 900,
                          formula_eligibility=eligibility,
                          sessions_by_ticker={ticker: list(idx.date) for ticker in tickers})

    monkeypatch.setattr(DataCache, 'get', get)
    monkeypatch.setattr('storage.SnapshotStore', lambda: store)
    monkeypatch.setattr('market_sources.fetch_hybrid_close', prices)
    monkeypatch.setattr(pipeline, 'perform_download', lambda names, start, fetcher, *a, **kw: fetcher(names))
    monkeypatch.setattr(calendar_quality, 'apply_calendar_quality', lambda result, *a, **kw: result)
    app = AppTest.from_file('myapp13.py').run(timeout=30)

    def ids():
        rows = app.session_state['_formula_current']['records']
        return rows[0]['Data_Run_ID'], rows[0]['Snapshot_ID']

    assert not app.exception
    initial = ids()
    wall[0] += timedelta(seconds=899)
    app.slider[0].set_value(.45).run(timeout=30)
    assert len(logical) == 1 and ids() == initial
    wall[0] += timedelta(seconds=1)
    app.slider[0].set_value(.46).run(timeout=30)
    expired = ids()
    assert len(logical) == 2 and expired != initial
    next(button for button in app.sidebar.button if button.label == "🔄 Refresh Now").click().run(timeout=30)
    refreshed = ids()
    assert len(logical) == 3 and refreshed != expired
    wall[0] += timedelta(seconds=900)
    fail[0] = True
    app.slider[0].set_value(.47).run(timeout=30)
    assert not app.exception
    assert len(logical) == 4 and ids() == refreshed
    assert loader == [False, False, False, True, False]
    assert any('CACHE' not in warning.value and 'age ' in warning.value and 'FETCH_FAILED' in warning.value
               for warning in app.warning)
    assert len(app.tabs) == 5
    print('UI TTL fixture: 5 loader entries, 4 logical market fetches, HTTP stubbed; stale fallback kept refreshed IDs')


def test_pending_calculation_cannot_appear_committed_or_modify_market_files(tmp_path):
    from hashlib import sha256

    from calculation_store import CalculationStore

    bundle, returns = fixture()
    store = SnapshotStore(tmp_path)
    sid = store.save(bundle, store.key(('AAPL', 'SPY'), '2025-01-06', .35))
    market_files = store.snapshots / sid
    def fingerprints():
        return {path.name: sha256(path.read_bytes()).hexdigest() for path in market_files.iterdir()}

    before = fingerprints()
    audit = FormulaAudit(bundle, ('AAPL', 'SPY'), np.array([.3, .7]), .7)
    audit.capture('P_STATS', returns.dropna())
    calc = CalculationStore(store.root, store.db_path)
    first = audit.finish(calc)
    with store._connect() as connection:
        connection.execute("UPDATE calculation_audits SET status='PENDING' WHERE run_id=?", [first['run_id']])
    second = audit.finish(calc)
    assert second['run_id'] == first['run_id']
    assert second['persistence'] == 'AUDIT_STORAGE_FAILED'
    assert calc.load_calculation(first['run_id']) is None
    assert fingerprints() == before
