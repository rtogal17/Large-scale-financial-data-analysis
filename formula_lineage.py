"""Explicit edges between captured dashboard operands and observed outputs."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Dependency:
    source: str
    selection: str = 'ROW_BY_SESSION'
    column: str | None = None


def dependencies(input_id):
    group, leg = input_id.split(':', 1)
    row = Dependency
    all_rows = lambda source: row(source, 'ORDERED_ALL')
    fixed = {
        'P_ALIGN:main': (row('P_DOT:result'), row('F_DAILY:spy_result')),
        'P_CUM:portfolio': (row('P_DOT:result'),),
        'P_CUM:optimized': (row('P_DOT:main'), all_rows('P_OPT:solution')),
        'P_CUM:aligned': (row('P_ALIGN:main', column='Portfolio'),),
        'P_CUM:spy': (row('P_ALIGN:main', column='SPY'),),
        'R_DD:portfolio': (row('P_CUM:aligned', 'PREFIX_THROUGH_SESSION'),),
        'R_DD:spy': (row('P_CUM:spy', 'PREFIX_THROUGH_SESSION'),),
        'R_ROLL_BETA:covariance_pair': (row('R_ROLL_BETA:cov_left'), row('R_ROLL_BETA:cov_right')),
        'R_MOMCORR:main': (row('R_MOMCORR:left'), row('R_MOMCORR:right')),
        'B_MOM:session_grid': (row('B_MOM:actual_input'),),
        'B_VOL:full_sample_quantile': (row('B_VOL:rolling', 'WINDOW_THROUGH_SESSION'),),
        'B_REGIME:main': tuple(row(f'B_REGIME:{part}') for part in ('trend', 'momentum', 'volatility')),
        'B_REGIME:trend': (row('B_TREND:MA50', 'WINDOW_THROUGH_SESSION'),
                           row('B_TREND:MA200', 'WINDOW_THROUGH_SESSION')),
        'B_REGIME:momentum': (row('B_MOM:session_grid', 'WINDOW_THROUGH_SESSION'),),
        'B_REGIME:volatility': (row('B_VOL:full_sample_quantile'), all_rows('B_VOL:full_sample_quantile')),
        'B_REGIME:state': (row('B_REGIME:main'),),
        'B_STRATEGY:daily_dot': (row('P_DOT:main'), row('B_REGIME:state'), all_rows('P_OPT:solution')),
        'B_STRATEGY:growth': (row('B_STRATEGY:daily_dot'),),
        'F_CAPM:capm': (row('P_ALIGN:main'),),
        'F_CAPM:treynor': (row('P_DOT:result'), all_rows('F_CAPM:beta')),
        'F_CAPM:beta': (all_rows('F_BETA:SPY'),),
        'F_ACTIVE:main': (row('P_ALIGN:main', column='Portfolio'), row('P_ALIGN:main', column='SPY')),
        'P_DOT:result': (row('P_DOT:main'),),
        'F_DAILY:spy_result': (row('F_DAILY:SPY', 'ADJACENT_SESSION_PAIR', 'SPY'),),
        'F_DAILY:factor_result': (row('F_DAILY:factors', 'ADJACENT_SESSION_PAIR'),),
        'P_OPT:solution': (all_rows('P_OPT:initial'), all_rows('P_OPT:bounds'),
                           all_rows('P_OPT:mean_returns'), all_rows('P_OPT:covariance')),
    }
    if input_id in fixed:
        return fixed[input_id]
    if group in ('P_OPT', 'P_MC') and leg in ('mean_returns', 'covariance'):
        return (all_rows('P_STATS:main'),)
    if group == 'R_VOL' or input_id in ('R_ROLL_VOL:portfolio', 'R_ROLL_BETA:cov_left',
                                        'R_ROLL_BETA:portfolio_mean', 'R_MOMCORR:left'):
        return (row('P_DOT:result'),)
    if input_id in ('R_ROLL_VOL:spy', 'R_ROLL_BETA:cov_right', 'R_ROLL_BETA:spy_variance_mean',
                    'B_VOL:rolling'):
        return (row('F_DAILY:spy_result'),)
    if input_id == 'R_MOMCORR:right':
        return (row('B_MOM:session_grid', 'WINDOW_THROUGH_SESSION'),)
    if group == 'F_BETA':
        ticker = leg.split(':')[0]
        if leg.endswith(':variance'):
            return (row('F_DAILY:factor_result', column=ticker),)
        return (row('P_DOT:result'), row('F_DAILY:factor_result', column=ticker))
    if group == 'F_INDIV':
        ticker = leg.split(':')[0]
        if leg.endswith(':variance'):
            return (row('F_DAILY:spy_result'),)
        return (row('P_DOT:main', column=ticker), row('F_DAILY:spy_result'))
    if group == 'S_SHARE' and leg.startswith('signal:'):
        ticker = leg.split(':', 1)[1]
        return (row(f'S_MA:{ticker}:MA20', 'WINDOW_THROUGH_SESSION'),
                row(f'S_MA:{ticker}:MA50', 'WINDOW_THROUGH_SESSION'))
    return ()


def attach_graph(records):
    by_id = {row['Input_ID']: row for row in records}
    signals = tuple(row['Input_ID'] for row in records if row['Input_ID'].startswith('S_SHARE:signal:'))
    for record in records:
        wanted = dependencies(record['Input_ID'])
        if record['Input_ID'] == 'S_SHARE:main':
            wanted = tuple(Dependency(signal) for signal in signals)
        links = []
        for dep in wanted:
            parent = by_id.get(dep.source)
            link = {'Input_ID': dep.source, 'Selection': dep.selection, 'Column': dep.column,
                    'Input_Set': parent.get('Data_Input_Fingerprint') if parent else None,
                    'Ordered_Row_Count': parent.get('Selected_Count') if parent else None,
                    'Transform': parent.get('Transformation') if parent else None}
            links.append(link)
        record['Dependency_Links'] = links
        if record.get('Execution_Status') != 'EXECUTED':
            status, why = 'NOT_APPLICABLE', 'Formula branch did not execute'
        elif links and all(link['Input_Set'] for link in links):
            status, why = 'REFERENCES_CAPTURED', None
        elif links:
            status, why = 'NOT_VERIFIED', 'One or more source operands did not execute or were not captured'
        elif record.get('Input_Type') == 'parameter':
            status, why = 'NOT_APPLICABLE', 'Configured or library-generated parameter with no market observation'
        elif record['Formula_ID'] in ('P_DAILY', 'F_DAILY', 'P_DOT', 'P_STATS', 'R_CORR', 'S_MA', 'B_TREND', 'B_MOM'):
            status, why = 'MARKET_REFERENCES_AVAILABLE', 'Per-observation market evidence is resolved against the source snapshot'
        else:
            status, why = 'NOT_VERIFIED', 'No explicit dependency contract for this input'
        record['Lineage_Status'] = status
        record['Lineage_Limitation'] = why


def resolve_links(record, artifact, day=None, *, ticker=None):
    """Resolve explicit parent input ordinals, including compact windows and prefixes."""
    parents = {item['Input_ID']: item for item in artifact['records']}
    result = []
    for link in record.get('Dependency_Links', []):
        if (record['Input_ID'] == 'B_STRATEGY:daily_dot' and link['Input_ID'] == 'P_OPT:solution'
                and day is not None and record.get('Regime_By_Session', {}).get(day) != 'BULL'):
            continue
        parent = parents.get(link['Input_ID'])
        if not parent or not link['Input_Set']:
            result.append({**link, 'Status': 'NOT_VERIFIED'})
            continue
        dates = parent.get('Selected_Dates', [])
        selection = link['Selection']
        ordinals = []
        if selection == 'ORDERED_ALL':
            # Bounds denote offsets in the ordered value or parameter input set.
            ordinals = [0, len(dates) if dates else parent.get('Selected_Count', 0)]
        elif day in dates:
            position = dates.index(day)
            if selection == 'WINDOW_THROUGH_SESSION':
                ordinals = list(range(max(0, position - (parent.get('Configured_Window') or 1) + 1), position + 1))
            elif selection == 'PREFIX_THROUGH_SESSION':
                ordinals = [0, position+1]
            elif selection == 'ADJACENT_SESSION_PAIR':
                sessions = parent.get('Expected_Sessions_By_Ticker', {}).get(link['Column'] or ticker, [])
                if day in sessions and sessions.index(day) > 0:
                    previous = sessions[sessions.index(day)-1]
                    if previous in dates:
                        ordinals = [dates.index(previous), position]
            else:
                ordinals = [position]
        result.append({**link, 'Ordinals': ordinals, 'Status': 'RESOLVED' if ordinals else 'NO_PARENT_ROW',
                       'Ordinal_Encoding': 'HALF_OPEN_RANGE' if selection in (
                           'ORDERED_ALL', 'PREFIX_THROUGH_SESSION') else 'EXPLICIT_POSITIONS',
                       'Data_Run_ID': parent.get('Data_Run_ID'), 'Snapshot_ID': parent.get('Snapshot_ID'),
                       'Calculation_Run_ID': artifact['run_id']})
    return result
