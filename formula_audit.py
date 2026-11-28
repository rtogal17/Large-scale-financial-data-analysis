"""Read-only capture of actual formula inputs. No financial calculations live here."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import pandas as pd

from formula_inventory import FORMULAS
from formula_lineage import attach_graph, resolve_links
from storage import _decode_value, _encode_value

FINGERPRINT_VERSION = 1


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def digest(value):
    return sha256(canonical_json(value).encode()).hexdigest()


def _axis(index):
    return {'values': [_encode_value(value) for value in index], 'dtype': str(index.dtype),
            'names': [_encode_value(name) for name in index.names],
            'timezone': str(getattr(index, 'tz', None)), 'multi': isinstance(index, pd.MultiIndex),
            'freq': getattr(index, 'freqstr', None),
            'range': [index.start, index.stop, index.step] if isinstance(index, pd.RangeIndex) else None}


def _restore_axis(schema):
    values = [_decode_value(value) for value in schema['values']]
    names = [_decode_value(name) for name in schema['names']]
    if schema['multi']:
        return pd.MultiIndex.from_tuples(values, names=names)
    if schema.get('range') is not None:
        return pd.RangeIndex(*schema['range'], name=names[0])
    if str(schema['dtype']).startswith('datetime64') and schema['timezone'] != 'None':
        index = pd.DatetimeIndex(pd.to_datetime(values, utc=True), name=names[0]).tz_convert(schema['timezone'])
    else:
        index = pd.Index(values, dtype=schema['dtype'], name=names[0])
    return pd.DatetimeIndex(index, freq=schema['freq']) if isinstance(index, pd.DatetimeIndex) and schema.get('freq') else index


def encode_input(value):
    if isinstance(value, pd.Series):
        return {'kind': 'Series', 'name': _encode_value(value.name), 'index': _axis(value.index),
                'dtype': str(value.dtype), 'values': [_encode_value(item) for item in value]}
    if isinstance(value, pd.DataFrame):
        return {'kind': 'DataFrame', 'index': _axis(value.index), 'columns': _axis(value.columns),
                'fields': [encode_input(value.iloc[:, i])['values'] for i in range(value.shape[1])],
                'dtypes': [str(dtype) for dtype in value.dtypes]}
    if isinstance(value, np.ndarray):
        return {'kind': 'ndarray', 'dtype': value.dtype.str, 'shape': value.shape,
                'values': [_encode_value(item) for item in value.flat]}
    return {'kind': 'scalar', 'value': _encode_value(value)}


def decode_input(payload):
    kind = payload['kind']
    if kind == 'Series':
        return pd.Series([_decode_value(value) for value in payload['values']],
                         index=_restore_axis(payload['index']), dtype=payload['dtype'],
                         name=_decode_value(payload['name']))
    if kind == 'DataFrame':
        index = _restore_axis(payload['index'])
        columns = _restore_axis(payload['columns'])
        result = pd.DataFrame({i: pd.Series([_decode_value(value) for value in items], index=index, dtype=dtype)
                               for i, (items, dtype) in enumerate(zip(payload['fields'], payload['dtypes']))}, index=index)
        result.columns = columns
        return result
    if kind == 'ndarray':
        return np.asarray([_decode_value(value) for value in payload['values']], dtype=payload['dtype']).reshape(payload['shape'])
    return _decode_value(payload['value'])


def input_fingerprint(value):
    return digest({'version': FINGERPRINT_VERSION, 'input': encode_input(value)})


def _present(value):
    return value.notna().all(axis=1) if isinstance(value, pd.DataFrame) else value.notna()


def _day(value):
    return pd.Timestamp(value).date().isoformat()


def _date_content(index):
    return index.asi8.tobytes(), str(index.dtype), str(index.tz)


def _numeric_content(value):
    """Exact numeric content key. Mutable inputs are read again on every lookup."""
    def axis(index):
        if isinstance(index, pd.DatetimeIndex):
            return ('datetime', _date_content(index), canonical_json(_encode_value(index.name)),
                    index.freqstr)
        return canonical_json(_axis(index))

    def array(values):
        if values.dtype.kind not in 'biuf':
            raise TypeError('not a plain numeric dtype')
        return values.dtype.str, values.shape, values.tobytes(order='C')

    try:
        if isinstance(value, pd.Series):
            return ('series', axis(value.index), str(value.dtype), canonical_json(_encode_value(value.name)),
                    array(value.to_numpy(copy=False)))
        if isinstance(value, pd.DataFrame):
            return ('frame', axis(value.index), axis(value.columns), tuple(map(str, value.dtypes)),
                    tuple(array(value.iloc[:, i].to_numpy(copy=False)) for i in range(value.shape[1])))
        if isinstance(value, np.ndarray):
            return ('array', array(value))
    except (TypeError, ValueError):
        return None
    return None


def _weighted(formula):
    spec = FORMULAS[formula]
    return spec.weighted or any(_weighted(group) for group in spec.dependencies.split(';') if group)


class FormulaAudit:
    def __init__(self, bundle, tickers, weights, max_weight):
        self.bundle = bundle
        self.created_at = datetime.now(timezone.utc).isoformat()
        self.context = {'tickers': list(tickers), 'weights': input_fingerprint(weights),
                        'max_weight': max_weight, 'version': FINGERPRINT_VERSION}
        self.context_fingerprint = digest(self.context)
        self.sets = {}
        self.records = []
        self._fingerprints_by_content = {}
        self._dates_by_content = {}
        self.fingerprint_reuses = self.date_metadata_reuses = 0
        self.capture_seconds = self.fingerprint_seconds = self.lineage_seconds = 0.

    def _save_input(self, value):
        started = perf_counter()
        key = _numeric_content(value)
        if key is not None and key in self._fingerprints_by_content:
            self.fingerprint_reuses += 1
            fingerprint = self._fingerprints_by_content[key]
        else:
            payload = encode_input(value)
            fingerprint = digest({'version': FINGERPRINT_VERSION, 'input': payload})
            self.sets.setdefault(fingerprint, payload)
            if key is not None:
                self._fingerprints_by_content[key] = fingerprint
        self.fingerprint_seconds += perf_counter() - started
        return fingerprint

    def _dates(self, index):
        key = _date_content(index)
        if key in self._dates_by_content:
            self.date_metadata_reuses += 1
        else:
            self._dates_by_content[key] = tuple(_day(day) for day in index)
        return self._dates_by_content[key]

    def session_returns(self, formula, value, output, *, leg='main'):
        """Observe actual price operands using the defined returns emitted by the existing helper."""
        frame = value if isinstance(value, pd.DataFrame) else value.to_frame()
        used_by_ticker, eligible_by_ticker, expected_by_ticker = {}, {}, {}
        for position, ticker in enumerate(frame.columns):
            days = [_day(day) for day in self.bundle.sessions_by_ticker.get(ticker, ())]
            expected_by_ticker[ticker] = days
            expected = set(days)
            previous = dict(zip(days[1:], days[:-1]))
            used = {_day(day) for day in output[ticker].dropna().index}
            used.update(previous[day] for day in tuple(used) if day in previous)
            used_by_ticker[ticker] = sorted(used)
            price = frame.iloc[:, position]
            eligible_by_ticker[ticker] = sorted(_day(day) for day, close in price.items()
                                               if _day(day) in expected and pd.notna(close)
                                               and np.isfinite(close) and close > 0)
        self.capture(formula, value, leg=leg)
        record = self.records[-1]
        if record.get('Audit_Status') == 'AUDIT_FAILED':
            return
        used = sum(map(len, used_by_ticker.values()))
        record.update(Used_Dates=sorted({day for values in used_by_ticker.values() for day in values}),
                      Count_Unit='ticker/date price cells', Candidate_Count=frame.size,
                      Selected_Count=frame.size, Used_Count=used, Excluded_Count=frame.size-used,
                      Eligible_Count=sum(map(len, eligible_by_ticker.values())),
                      Used_By_Ticker=used_by_ticker, Eligible_By_Ticker=eligible_by_ticker,
                      Expected_Sessions_By_Ticker=expected_by_ticker)

    def capture(self, formula, value, *, leg='main', candidates=None, eligibility=None, weights=None,
                effective='complete', window=None, minimum=None, ticker=None, risk=None, output=None,
                execution='EXECUTED', reason=None, expected=None):
        """Observe and return the identical object passed to the current expression."""
        started = perf_counter()
        try:
            self._capture(formula, value, leg, candidates, eligibility, weights, effective,
                          window, minimum, ticker, risk, output, execution, reason, expected)
        except Exception as exc:
            self.not_executed(formula, f'AUDIT_CAPTURE_ERROR:{type(exc).__name__}', leg=leg,
                              status='AUDIT_FAILED')
        self.capture_seconds += perf_counter() - started
        return value

    def _capture(self, formula, value, leg, candidates, eligibility, weights, effective, window,
                 minimum, ticker, risk, output, execution, reason, expected):
        spec = FORMULAS[formula]
        fingerprint = self._save_input(value) if execution == 'EXECUTED' else None
        rolling = window is not None
        indexed = isinstance(value, (pd.Series, pd.DataFrame)) and isinstance(value.index, pd.DatetimeIndex)
        if indexed:
            base = value if candidates is None else candidates
            eligible = _present(base) if eligibility is None else eligibility
            selected = value.index if execution == 'EXECUTED' else value.index[:0]
            counts = None
            effective_mask = _present(value)
            if expected is not None:
                dates = pd.DatetimeIndex(expected)
                eligible_prefix = value.reindex(dates).notna().cummin()
                effective_mask = pd.Series(value.index.isin(dates[eligible_prefix]), index=value.index)
            if rolling:
                counts = effective_mask.astype(int).rolling(window, min_periods=1).sum()
                default_outputs = counts.ge(minimum or window)
                if output is not None:
                    default_outputs &= output.notna()
                elif effective == 'unknown':
                    default_outputs &= False
                used = np.zeros(len(value), dtype=bool)
                for pos in np.flatnonzero(default_outputs.to_numpy()):
                    start = max(0, pos-window+1)
                    used[start:pos+1] |= effective_mask.iloc[start:pos+1].to_numpy()
                effective_mask = pd.Series(used, index=value.index)
                if not default_outputs.any() and reason is None:
                    reason = 'INSUFFICIENT_HISTORY' if not counts.ge(minimum or window).any() else 'STATISTIC_UNAVAILABLE'
            used_dates = value.index[effective_mask] if execution == 'EXECUTED' and effective != 'unknown' else value.index[:0]
            status = ('NOT_EXECUTED' if execution != 'EXECUTED' else 'NOT_VERIFIED' if effective == 'unknown'
                      else 'PARTIALLY_AUDITED' if effective == 'partial' else 'AUDITED')
            used_count = (None if effective in ('partial', 'unknown') and execution == 'EXECUTED'
                          else len(used_dates))
            candidate_count = len(base)
            selected_count = len(selected)
            dates_start = _day(base.index[0]) if len(base) else None
            dates_end = _day(base.index[-1]) if len(base) else None
            unit = 'session dates'
        else:
            base = eligible = selected = used_dates = counts = default_outputs = None
            parameter_count = int(np.size(value)) if execution == 'EXECUTED' else 0
            status = 'NOT_EXECUTED' if execution != 'EXECUTED' else (
                'AUDITED' if effective == 'complete' else 'NOT_VERIFIED' if effective == 'unknown' else 'PARTIALLY_AUDITED')
            used_count = parameter_count if effective == 'complete' or execution != 'EXECUTED' else None
            candidate_count = selected_count = parameter_count
            dates_start = dates_end = None
            unit = 'parameter components'

        lineage = perf_counter()
        # Inputs are keyed by ordinal. Candidate dates and window descriptors only
        # reference values in the input set and the shared market snapshot.
        candidate_dates = self._dates(base.index) if indexed else ()
        selected_dates = self._dates(selected) if indexed else ()
        used_day_set = set(self._dates(used_dates)) if indexed else set()
        eligible_dates = self._dates(base.index[eligible]) if indexed else ()
        excluded = (candidate_count - used_count if candidate_count is not None and used_count is not None else None)
        dependencies = spec.dependencies + ';B_STRATEGY' if formula == 'B_STRATEGY' and leg == 'growth' else spec.dependencies
        weight_ref = self._save_input(weights) if weights is not None and execution == 'EXECUTED' else None
        scope = self.context if _weighted(formula) else {key: self.context[key] for key in ('tickers', 'version')}
        context = digest({'context': scope, 'formula': formula, 'leg': leg, 'weight_input': weight_ref,
                          'window': window, 'minimum': minimum, 'ticker': ticker, 'alignment': spec.alignment})
        self.records.append(dict(
            Data_Run_ID=self.bundle.data_run_id, Snapshot_ID=self.bundle.snapshot_id,
            Formula_ID=formula, Formula_Name=spec.name, Tab=spec.tab, Input_ID=f'{formula}:{leg}',
            Input_Type=spec.kind, Required_Tickers=ticker or spec.tickers, Ticker=ticker,
            Candidate_Count=candidate_count, Eligible_Count=len(eligible_dates) if indexed else selected_count,
            Selected_Count=selected_count, Used_Count=used_count, Excluded_Count=excluded, Count_Unit=unit,
            Date_Range_Start=dates_start, Date_Range_End=dates_end, Alignment_Method=spec.alignment,
            Configured_Window=window, Minimum_Observations=minimum, Actual_Window_Count=int(counts.iloc[-1]) if counts is not None and len(counts) else None,
            Data_Input_Fingerprint=fingerprint, Calculation_Context_Fingerprint=context,
            Fingerprint_Schema_Version=FINGERPRINT_VERSION, Execution_Status=execution,
            Audit_Status=status, Execution_Reason=reason, Temporal_Risk=risk or spec.risk or None,
            Dependency_References=dependencies, Weight_Input_Reference=weight_ref,
            Candidate_Dates=list(candidate_dates), Eligible_Dates=list(eligible_dates), Selected_Dates=list(selected_dates),
            Capture_Kind='ACTUAL_OPERAND', Exclusion_Status='APPLICABLE' if indexed else 'NOT_APPLICABLE',
            Exclusion_Scope_Reason=None if indexed else 'Parameters/derived statistics have no date axis',
            Input_Shape=list(np.shape(value)), Transformation=spec.expression,
            Expected_Sessions=[_day(day) for day in expected] if expected is not None else None,
            Solver_Internal_Status='OUT_OF_SCOPE' if formula == 'P_OPT' else None,
            Used_Dates=[day for day in selected_dates if day in used_day_set] if used_count is not None else [],
            Evaluated_Window_Ends=[_day(day) for day in value.index[default_outputs]] if rolling else [],
            Audit_Created_At=self.created_at,
            Portfolio_Tickers=self.context['tickers'],
            Available_By_Column=({str(col): int(base.iloc[:, pos].notna().sum())
                                  for pos, col in enumerate(base.columns)}
                                 if indexed and isinstance(base, pd.DataFrame) else None),
        ))
        self.lineage_seconds += perf_counter() - lineage

    def strategy(self, trace, candidates):
        """Group the actual row-wise dot operands without repeating weight arrays."""
        if not trace:
            self.not_executed('B_STRATEGY', 'NO_ALIGNED_OBSERVATIONS', leg='daily_dot')
            return
        rows = pd.DataFrame([row for _, row, _, _ in trace])
        self.capture('B_STRATEGY', rows, leg='daily_dot', candidates=candidates)
        if self.records[-1].get('Audit_Status') == 'AUDIT_FAILED':
            return
        weights_by_regime = {}
        for _, _, weights, regime in trace:
            if regime not in weights_by_regime:
                weights_by_regime[regime] = self._save_input(weights)
        self.records[-1]['Window_Weight_References'] = {
            _day(day): weights_by_regime[regime] for day, _, _, regime in trace
        }
        self.records[-1]['Regime_By_Session'] = {_day(day): regime for day, _, _, regime in trace}
        self.records[-1]['Grouping'] = 'Exact row and weights for each scalar dot'

    def parameter_trace(self, formula, values, leg):
        if values:
            self.capture(formula, np.stack(values), leg=leg)
            if self.records[-1].get('Audit_Status') != 'AUDIT_FAILED':
                record = self.records[-1]
                record.update(Parameter_Vector_Count=len(values), Count_Unit='parameter vectors',
                              Candidate_Count=len(values), Eligible_Count=len(values), Selected_Count=len(values),
                              Used_Count=len(values), Excluded_Count=0)
                self.records[-1]['Grouping'] = 'Actual weight vectors, in evaluation order'

    def observed_output(self, formula, value, *, leg):
        self.capture(formula, value, leg=leg)
        self.records[-1]['Capture_Kind'] = 'OBSERVED_OUTPUT'

    def paired_operand_usage(self, formula, evidence_leg, actual_legs):
        """Use the pairwise membership derived from output of the real pandas reducer."""
        evidence = next(r for r in reversed(self.records) if r['Input_ID'] == f'{formula}:{evidence_leg}')
        if evidence.get('Audit_Status') != 'AUDITED':
            return
        evidence['Capture_Kind'] = 'PAIR_MEMBERSHIP_EVIDENCE'
        pair = decode_input(self.sets[evidence['Data_Input_Fingerprint']])
        for position, leg in enumerate(actual_legs):
            row = next(r for r in reversed(self.records) if r['Input_ID'] == f'{formula}:{leg}')
            if (row.get('Selected_Dates') != evidence['Selected_Dates']
                    or row.get('Audit_Status') == 'AUDIT_FAILED'):
                continue
            actual = decode_input(self.sets[row['Data_Input_Fingerprint']])
            if not actual.equals(pair.iloc[:, position]):
                continue
            dates = evidence['Used_Dates']
            row.update(Used_Dates=dates.copy(), Used_Count=len(dates),
                       Excluded_Count=row['Candidate_Count']-len(dates), Audit_Status='AUDITED',
                       Effective_Sample_Method='Rows in pairwise windows yielding the actual reducer output',
                       Membership_Input_ID=evidence['Input_ID'])

    def momentum_operand_usage(self):
        grid = self.records[-1]
        operand = self.records[-2]
        if (grid.get('Audit_Status') != 'AUDITED' or operand.get('Audit_Status') == 'AUDIT_FAILED'):
            return
        grid['Capture_Kind'] = 'SESSION_GRID_EVIDENCE'
        price = decode_input(self.sets[operand['Data_Input_Fingerprint']])
        reference = decode_input(self.sets[grid['Data_Input_Fingerprint']])
        if not price.reindex(reference.index).equals(reference):
            return
        dates = grid['Used_Dates']
        operand.update(Used_Dates=dates.copy(), Used_Count=len(dates), Audit_Status='AUDITED',
                       Excluded_Count=operand['Candidate_Count']-len(dates),
                       Effective_Sample_Method='13-session guard and endpoints of the actual non-null momentum output',
                       Membership_Input_ID=grid['Input_ID'])

    def not_executed(self, formula, reason, *, leg='main', status='NOT_EXECUTED'):
        spec = FORMULAS[formula]
        self.records.append(dict(Data_Run_ID=self.bundle.data_run_id, Snapshot_ID=self.bundle.snapshot_id,
                                 Formula_ID=formula, Formula_Name=spec.name, Tab=spec.tab,
                                 Input_ID=f'{formula}:{leg}', Input_Type=spec.kind, Required_Tickers=spec.tickers,
                                 Execution_Status='NOT_EXECUTED' if status == 'NOT_EXECUTED' else 'UNKNOWN',
                                 Audit_Status=status, Execution_Reason=reason, Used_Count=0 if status == 'NOT_EXECUTED' else None,
                                 Data_Input_Fingerprint=None, Audit_Created_At=self.created_at,
                                 Fingerprint_Schema_Version=FINGERPRINT_VERSION))

    def finish(self, store=None, *, halted=None):
        summarize = perf_counter()
        present = {row['Formula_ID'] for row in self.records}
        for formula in FORMULAS.keys() - present:
            self.not_executed(formula, halted or 'Input capture not implemented for this group',
                              status='NOT_EXECUTED' if halted else 'NOT_VERIFIED')
        self.records.sort(key=lambda row: (list(FORMULAS).index(row['Formula_ID']), row['Input_ID']))
        records = [row.copy() for row in self.records]
        attach_graph(records)
        signature = [{key: value for key, value in row.items() if key != 'Audit_Created_At'} for row in records]
        run_id = digest({'scope': self.context, 'records': signature})
        for row in records:
            row['Calculation_Run_ID'] = run_id
        summary_seconds = perf_counter() - summarize
        persistence = 'RAM_ONLY'
        started = perf_counter()
        if store is not None and self.bundle.snapshot_id and self.bundle.persistence_status == 'COMMITTED':
            try:
                store.save_calculation(run_id, self.bundle.snapshot_id,
                                       [dict(row, Persistence_Status='COMMITTED') for row in records],
                                       self.sets)
                persistence = 'COMMITTED'
            except Exception:
                persistence = 'AUDIT_STORAGE_FAILED'
        for row in records:
            row['Persistence_Status'] = persistence
        return dict(run_id=run_id, persistence=persistence, records=records, sets=self.sets,
                    tickers=self.context['tickers'],
                    market_persistence=self.bundle.persistence_status,
                    timings=dict(capture=self.capture_seconds, fingerprint=self.fingerprint_seconds,
                                 lineage=self.lineage_seconds, summary=summary_seconds,
                                 fingerprint_reuses=self.fingerprint_reuses,
                                 date_metadata_reuses=self.date_metadata_reuses,
                                 persistence=perf_counter()-started))


def _reference(bundle, table, row, column=None):
    return {'data_run_id': bundle.data_run_id, 'snapshot_id': bundle.snapshot_id, 'table': table,
            'row': int(row), 'column': int(column) if column is not None else None}


class LineageResolver:
    def __init__(self, bundle):
        from collections import defaultdict

        self.bundle = bundle
        self.raw_rows = defaultdict(list)
        for pos, day in enumerate(bundle.raw.index):
            self.raw_rows[_day(day)].append(pos)
        self.raw_cols = defaultdict(list)
        for pos, ticker in enumerate(bundle.raw.columns):
            self.raw_cols[ticker].append(pos)
        self.clean_rows = {_day(day): pos for pos, day in enumerate(bundle.clean.index)}
        self.clean_cols = {ticker: pos for pos, ticker in enumerate(bundle.clean.columns)}
        self.previous = {}
        for ticker, days in bundle.sessions_by_ticker.items():
            dates = [_day(day) for day in days]
            self.previous[ticker] = dict(zip(dates[1:], dates[:-1]))
        self.links = {}
        for tag, frame, date_column in (
            ('eligibility', bundle.formula_eligibility, 'Date'),
            ('calendar', bundle.calendar_audit, 'Date'),
            ('detection', bundle.anomaly_audit, 'Session_Date'),
            ('verification', bundle.verification_evidence, 'Session_Date'),
            ('recovery', bundle.retry_evidence, 'Date'),
            ('quality', bundle.audit, 'Date'),
        ):
            lookup = defaultdict(list)
            if not frame.empty and {date_column, 'Ticker'}.issubset(frame.columns):
                for pos, (ticker, day) in enumerate(zip(frame['Ticker'], frame[date_column])):
                    if pd.notna(day) and day != '':
                        lookup[ticker, _day(day)].append(pos)
            self.links[tag] = lookup
        self.prices = {}

    def price(self, ticker, day):
        day = _day(day)
        key = ticker, day
        if key in self.prices:
            return self.prices[key]
        bundle = self.bundle
        raw = [_reference(bundle, 'raw', row, col) for row in self.raw_rows[day] for col in self.raw_cols[ticker]]
        clean = (_reference(bundle, 'validated', self.clean_rows[day], self.clean_cols[ticker])
                 if day in self.clean_rows and ticker in self.clean_cols else None)
        links = {tag: [_reference(bundle, tag, row) for row in lookup[key]]
                 for tag, lookup in self.links.items()}
        detection = links['detection']
        basis = bundle.anomaly_audit.iloc[detection[0]['row']].get('Adjustment_Basis') if detection else None
        result = dict(Raw_Reference=raw, Clean_Reference=clean, Eligibility_Reference=links['eligibility'],
                      Verification_Reference=links['verification'] + links['recovery'],
                      Detection_Reference=detection + links['quality'], Calendar_Reference=links['calendar'],
                      Source='Yahoo Finance' if ticker == '^VIX' else 'Alpaca',
                      Calendar_ID='VIX_CBOE_DAILY' if ticker == '^VIX' else 'US_EQUITY_ALPACA',
                      Adjustment_Basis=basis)
        self.prices[key] = result
        return result

    def returns(self, ticker, day):
        previous = self.previous.get(ticker, {}).get(_day(day))
        return {**self.price(ticker, day), 'Previous_Expected_Session': previous,
                'Previous_Price_Lineage': self.price(ticker, previous) if previous else None}

    def reason(self, ticker, day, kind):
        bundle = self.bundle
        links = self.price(ticker, day)
        if any(ref['table'] == 'quality' and bundle.audit.iloc[ref['row']].get('Issue')
               in ('CONFLICTING_DUPLICATES', 'DUPLICATE_CONFLICTING') for ref in links['Detection_Reference']):
            return 'DUPLICATE_CONFLICTING'
        for ref in links['Detection_Reference']:
            if ref['table'] == 'detection':
                status = bundle.anomaly_audit.iloc[ref['row']].get('Resolution_Status')
                if status == 'UNRESOLVED_ANOMALY':
                    return 'QUARANTINED_ANOMALY'
                if status == 'INVALID_DATA':
                    return 'INVALID_PRICE'
            else:
                issue = bundle.audit.iloc[ref['row']].get('Issue')
                if issue in ('CONFLICTING_DUPLICATES', 'DUPLICATE_CONFLICTING'):
                    return 'DUPLICATE_CONFLICTING'
                if issue in ('INVALID_FORMAT', 'NON_POSITIVE_PRICE', 'NON_FINITE_PRICE', 'NONPOSITIVE_PRICE'):
                    return 'INVALID_PRICE'
        if links['Eligibility_Reference']:
            row = bundle.formula_eligibility.iloc[links['Eligibility_Reference'][0]['row']]
            if kind == 'price' and row.get('Price_Eligible'):
                return None
            reason = row.get('Formula_Block_Reason')
            if reason == 'PRICE_MISSING_OR_INVALID':
                return 'MISSING_PRICE'
            if reason == 'PREVIOUS_SESSION_MISSING' and kind == 'return':
                prev = self.previous.get(ticker, {}).get(_day(day))
                if prev and self.reason(ticker, prev, 'price') in (
                        'INVALID_PRICE', 'DUPLICATE_CONFLICTING', 'QUARANTINED_ANOMALY'):
                    return 'PREVIOUS_SESSION_INVALID'
            if pd.notna(reason) and reason:
                return str(reason)
        return None


def price_lineage(bundle, ticker, day):
    return LineageResolver(bundle).price(ticker, day)


def return_lineage(bundle, ticker, day):
    return LineageResolver(bundle).returns(ticker, day)


def detail_rows(record, artifact, bundle, *, start=None, end=None, ticker=None, lineage=True):
    """Expand compact membership only for the requested input and dates."""
    if record.get('Data_Run_ID') != bundle.data_run_id or record.get('Snapshot_ID') != bundle.snapshot_id:
        raise ValueError('Calculation audit belongs to a different market-data version')
    resolver = LineageResolver(bundle) if lineage else None
    fingerprint = record.get('Data_Input_Fingerprint')
    value = decode_input(artifact['sets'][fingerprint]) if fingerprint else None
    if value is not None and not isinstance(value, (pd.Series, pd.DataFrame)):
        return pd.DataFrame()
    if not record.get('Candidate_Dates'):
        return pd.DataFrame()
    selected = {day: i for i, day in enumerate(record['Selected_Dates'])}
    used = set(record['Used_Dates'])
    eligible = set(record['Eligible_Dates'])
    output = []
    known = set(bundle.clean.columns)
    ticker_names = (record['Ticker'],) if record.get('Ticker') else tuple(
        name for name in (value.columns if isinstance(value, pd.DataFrame) else [value.name] if value is not None else []) if name in known)
    # Portfolio-aligned inputs have constituent portfolio tickers as well as SPY.
    if value is not None and 'Portfolio' in (value.columns if isinstance(value, pd.DataFrame) else [value.name]):
        ticker_names = tuple(dict.fromkeys((*ticker_names, *artifact.get('tickers', ()))))
    ticker_names = tuple(dict.fromkeys(ticker_names))
    if ticker and ticker not in ticker_names:
        return pd.DataFrame()
    ticker_names = (ticker,) if ticker else ticker_names
    dependencies = record.get('Dependency_References') or ''
    dependency_ordinals = []
    for dependency in artifact['records']:
        if (dependency['Input_ID'] != record['Input_ID'] and dependency['Formula_ID'] in dependencies.split(';')
                and dependency.get('Data_Input_Fingerprint')):
            dependency_ordinals.append((dependency['Input_ID'], dependency['Data_Input_Fingerprint'],
                                        {day: i for i, day in enumerate(dependency.get('Selected_Dates', []))}))
    for day in record['Candidate_Dates']:
        if (start and day < str(start)) or (end and day > str(end)):
            continue
        index = selected.get(day)
        extra = tuple(dict.fromkeys(reason for name in ticker_names
                                    if (reason := resolver.reason(name, day, record['Input_Type'])))) if lineage and day not in used else ()
        if record.get('Execution_Status') == 'NOT_EXECUTED':
            status, primary = 'INPUT_ELIGIBLE' if day in eligible else 'INPUT_AVAILABLE', record.get('Execution_Reason') or 'FORMULA_NOT_EXECUTED'
        elif day in used:
            status, primary = 'INPUT_USED', None
        elif index is not None and record.get('Used_Count') is None:
            status, primary = 'INPUT_SELECTED', 'EFFECTIVE_SAMPLE_NOT_VERIFIED'
        elif day not in eligible:
            status, primary = 'INPUT_AVAILABLE', extra[0] if extra else 'RETURN_NOT_ELIGIBLE'
        elif index is None:
            status, primary = 'INPUT_ELIGIBLE', 'ALIGNMENT_EXCLUDED'
        else:
            status, primary = 'INPUT_SELECTED', ('INSUFFICIENT_HISTORY' if record.get('Configured_Window') else
                                                'OUTSIDE_WINDOW' if record.get('Alignment_Method') == 'Verified prefix through first gap'
                                                else 'OTHER_WITH_EVIDENCE')
        for name in ticker_names or (None,):
            cell_status, cell_reason = status, primary
            if name and 'Used_By_Ticker' in record:
                ticker_used = day in set(record['Used_By_Ticker'].get(name, ()))
                ticker_eligible = day in set(record['Eligible_By_Ticker'].get(name, ()))
                if ticker_used:
                    cell_status, cell_reason = 'INPUT_USED', None
                elif ticker_eligible:
                    cell_status, cell_reason = 'INPUT_ELIGIBLE', 'NO_ELIGIBLE_ADJACENT_RETURN'
                else:
                    cell_status, cell_reason = 'INPUT_AVAILABLE', resolver.reason(name, day, 'price') if resolver else 'RETURN_NOT_ELIGIBLE'
            if (name and lineage and index is None and record.get('Execution_Status') == 'EXECUTED'
                    and status == 'INPUT_AVAILABLE' and 'Complete-case' in record.get('Alignment_Method', '')):
                name_reason = resolver.reason(name, day, record['Input_Type'])
                if not name_reason:
                    cell_status, cell_reason = 'INPUT_ELIGIBLE', 'ALIGNMENT_EXCLUDED'
                else:
                    cell_reason = name_reason
            refs = {}
            if name and lineage:
                refs = (resolver.price(name, day) if record['Input_Type'] == 'price'
                        else resolver.returns(name, day))
            actual = None
            if index is not None:
                if isinstance(value, pd.DataFrame):
                    actual = list(zip(value.columns, value.iloc[index]))
                else:
                    actual = value.iloc[index]
            ref = f"{fingerprint}:{index}" if index is not None else None
            output.append(dict(Calculation_Run_ID=artifact['run_id'], Formula_ID=record['Formula_ID'],
                               Input_ID=record['Input_ID'], Ticker=name, Session_Date=day,
                               Input_Ordinal=index, Observation_Reference=ref,
                               Input_Type=record['Input_Type'], Input_Value=actual,
                               Input_Status=cell_status, Primary_Exclusion_Reason=cell_reason, Additional_Reasons=extra,
                               Exclusion_Group=('Data Quality Exclusion' if cell_reason in extra or cell_reason == 'RETURN_NOT_ELIGIBLE'
                                                else 'Sample Selection Exclusion' if cell_reason in ('ALIGNMENT_EXCLUDED', 'OUTSIDE_WINDOW')
                                                else 'Formula Execution Limitation' if cell_reason else None),
                               Explicit_Dependency_References=resolve_links(record, artifact, day, ticker=name),
                               Lineage_Status=('NOT_VERIFIED' if name and not refs.get('Eligibility_Reference')
                                               else record.get('Lineage_Status')),
                               Lineage_Limitation=('Market snapshot lacks observation-level eligibility evidence'
                                                   if name and not refs.get('Eligibility_Reference')
                                                   else record.get('Lineage_Limitation')),
                               Dependency_References=[{'input_id': input_id, 'input_set': fingerprint,
                                                       'ordinal': positions.get(day)}
                                                      for input_id, fingerprint, positions in dependency_ordinals
                                                      if day in positions or not positions],
                               Weight_Input_Reference=record.get('Window_Weight_References', {}).get(
                                   day, record.get('Weight_Input_Reference')), **refs))
    return pd.DataFrame(output)


def rolling_windows(record, artifact):
    if not record.get('Configured_Window') or not record.get('Data_Input_Fingerprint'):
        return pd.DataFrame()
    value = decode_input(artifact['sets'][record['Data_Input_Fingerprint']])
    size, minimum = record['Configured_Window'], record['Minimum_Observations']
    present = _present(value)
    evaluated = set(record['Evaluated_Window_Ends'])
    results = []
    for pos, index in enumerate(value.index):
        left = max(0, pos - size + 1)
        dates = value.index[left:pos+1]
        valid = present.iloc[left:pos+1].to_numpy()
        count = int(valid.sum())
        day = _day(index)
        results.append(dict(Evaluation_Date=day, Window_Start=_day(dates[0]), Window_End=day,
                            Configured_Window_Size=size, Required_Minimum_Observations=minimum,
                            Actual_Observation_Count=count, Missing_Observation_Count=len(dates)-count,
                            Excluded_Observation_Count=0,
                            Insufficient_History_Status=count < minimum,
                            Used_Observation_Dates=[_day(d) for d in dates[valid]] if day in evaluated else []))
    return pd.DataFrame(results)
