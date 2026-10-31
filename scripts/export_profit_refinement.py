#!/usr/bin/env python3
"""Assemble verified frozen profit replays, then use the common PDF exporter.

Assembly never fits a model or chooses a setting. The immutable reference is
captured before publication and remains the source for every old/new comparison.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
METHODS = ('payoff_calibration', 'measurement_recovery', 'learned_repair', 'decision_focused')
TABLES = ('daily', 'performance', 'prediction', 'comparison')
CELL_FILES = ('daily.csv', 'performance.csv', 'prediction.csv', 'fits.json')
BASELINES = ('original', 'permuted_original', 'condition', 'permuted_condition')


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n')


def verify_reference(reference):
    reference = Path(reference)
    manifest = json.loads((reference / 'snapshot.json').read_text())
    required = {f'method_{name}.csv' for name in TABLES} | {'method_protocol.json'}
    if not manifest.get('complete') or not required.issubset(manifest.get('files', {})):
        raise ValueError('Reference snapshot is incomplete')
    for name, expected in manifest['files'].items():
        if Path(name).name != name or not (reference / name).is_file() or digest(reference / name) != expected:
            raise ValueError(f'Modified reference snapshot: {name}')
    for name in TABLES:
        if digest(reference / f'{name}.csv') != digest(reference / f'method_{name}.csv'):
            raise ValueError(f'Reference alias differs: {name}')
    return manifest


def snapshot_reference(public=ROOT / 'results', reference=ROOT / 'runs/profit_refinement/reference'):
    """Create once; subsequent calls verify the saved bytes without rereading public results."""
    public, reference = Path(public), Path(reference)
    if reference.exists():
        return verify_reference(reference)
    names = sorted(path.name for path in public.glob('method_*') if path.suffix in {'.csv', '.json'})
    required = {f'method_{name}.csv' for name in TABLES} | {'method_protocol.json'}
    if not required.issubset(names):
        raise ValueError('Published reference tables are incomplete')
    reference.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.profit-reference-', dir=reference.parent) as directory:
        staged = Path(directory) / 'reference'
        staged.mkdir()
        for name in names:
            shutil.copyfile(public / name, staged / name)
        for name in TABLES:
            shutil.copyfile(staged / f'method_{name}.csv', staged / f'{name}.csv')
        manifest = dict(complete=True, source=str(public), files={
            path.name: digest(path) for path in staged.iterdir()})
        save(staged / 'snapshot.json', manifest)
        verify_reference(staged)
        os.rename(staged, reference)
    return manifest


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _tables_valid(tables, market, methods, factors, dates, prediction_methods=None):
    """Require complete paired accounts and one diagnostic row per real factor."""
    daily, performance, prediction = (tables[key] for key in TABLES[:3])
    label = f'{market}/{",".join(methods)}'
    for name, table in zip(TABLES, (daily, performance, prediction)):
        _require(not table.empty and 'method' in table, f'{label}: missing {name} rows')
        if 'market' in table:
            _require(set(table.market) == {market}, f'{label}: incorrect market')
    _require(set(daily.method) == set(methods), f'{label}: incomplete daily methods')
    _require(not daily.duplicated(['date', 'method']).any(), f'{label}: duplicate daily rows')
    for method in methods:
        part = daily[daily.method.eq(method)]
        _require(sorted(part.date.tolist()) == dates, f'{label}: unpaired or incomplete dates')
        _require(np.isfinite(part.net_return).all() and (part.net_return > -1).all(),
                 f'{label}: invalid returns')
    _require(set(performance.method) == set(methods) and not performance.method.duplicated().any(),
             f'{label}: incomplete performance rows')
    _require((performance.signals == len(factors)).all(), f'{label}: factor count differs')
    for row in performance.itertuples():
        returns = daily.loc[daily.method.eq(row.method), 'net_return']
        total = np.prod(1 + returns) - 1
        _require(row.trading_days == len(dates), f'{label}: trading-day count differs')
        _require(np.isclose(row.net_total_return, total, rtol=1e-8, atol=1e-10),
                 f'{label}: performance does not compound daily accounts')
        _require(np.isclose(row.annual_return, (1 + total) ** (252 / len(dates)) - 1,
                            rtol=1e-8, atol=1e-10), f'{label}: annual return differs')
    real = set(prediction_methods) if prediction_methods is not None else {
        method for method in methods if not method.startswith('permuted_')}
    _require(set(prediction.method) == real and not prediction.duplicated(['method', 'signal']).any(),
             f'{label}: incomplete prediction methods')
    for method in real:
        part = prediction[prediction.method.eq(method)]
        _require(set(part.signal) == set(factors) and len(part) == len(factors),
                 f'{label}: incomplete factor diagnostics')
        _require((part.dates == len(dates)).all(), f'{label}: prediction dates differ')


def assemble(reference_tables, reference_protocol, cells, plan):
    """Pure assembly over DataFrames/JSON; return tables and a compatible protocol.

    ``cells[(market, method)]`` contains daily/performance/prediction DataFrames,
    ``protocol`` and ``fits`` JSON. Disk verification belongs to ``assemble_run``.
    No input objects are mutated and no output or plotting occurs here.
    """
    plan = deepcopy(plan)
    markets = list(plan['markets'])
    factors = list(reference_protocol['factors'])
    _require(reference_protocol.get('complete') is True, 'Reference protocol is incomplete')
    _require(len(factors) == plan['factor_count'] and len(set(factors)) == len(factors),
             'Reference factor set differs')
    _require(plan['methods'] == ['condition', *METHODS], 'Expected the fixed five methods')
    _require(set(reference_protocol['markets']) == set(markets), 'Reference markets differ')
    _require(set(cells) == {(market, method) for market in markets for method in METHODS},
             'Missing or unexpected method cells')
    pieces = {key: [] for key in TABLES[:3]}
    provenance, profits = {}, []
    for market in markets:
        baseline = {key: reference_tables[key].loc[
            reference_tables[key].market.eq(market) & reference_tables[key].method.isin(BASELINES)
        ].copy() for key in TABLES[:3]}
        dates = sorted(baseline['daily'].loc[baseline['daily'].method.eq('original'), 'date'].tolist())
        _require(bool(dates) and dates[0] >= plan['test'][0] and dates[-1] <= plan['test'][1],
                 f'{market}: reference dates outside replay interval')
        _tables_valid(baseline, market, BASELINES, factors, dates)
        for key in pieces:
            pieces[key].append(baseline[key])
        provenance[market] = {}
        common = None
        for method in METHODS:
            cell = cells[(market, method)]
            record, fits = cell['protocol'], cell['fits']
            _require(record.get('complete') is True, f'{market}/{method}: incomplete cell')
            inputs = record['inputs']
            _require(record.get('fingerprint') == signature(inputs), f'{market}/{method}: fingerprint differs')
            _require(inputs['market'] == market and inputs['method'] == method,
                     f'{market}/{method}: incorrect input identity')
            _require(inputs['test'] == plan['test'] and inputs['seed'] == plan['seed'] and
                     inputs['permutation_seed'] == plan['permutation_seed'] and inputs['refit_months'] == 3,
                     f'{market}/{method}: replay settings differ')
            _require(inputs['data']['factors'] == factors, f'{market}/{method}: factor set differs')
            _require(bool(inputs.get('sources')) and all(
                source.get('path') and source.get('sha256') for source in inputs['sources']),
                f'{market}/{method}: missing source hashes')
            _require(inputs['data']['actual_start'] >= plan['training_lower_bound'],
                     f'{market}/{method}: training lower bound differs')
            _require(set(inputs['directions']) == set(factors), f'{market}/{method}: incomplete directions')
            selection = record['selection']
            selected = selection.get('selected')
            chosen = selected['params'] if isinstance(selected, dict) and 'params' in selected else (
                selection.get('parameters', selection.get('params', {})))
            _require(inputs['parameters'] == chosen, f'{market}/{method}: selected parameters differ')
            _require(inputs['selection']['path'] == plan['selection_files'][method],
                     f'{market}/{method}: incorrect selection source')
            comparable = {key: inputs[key] for key in ('data', 'execution', 'directions', 'direction_source')}
            if common is None:
                common = comparable
            _require(comparable == common, f'{market}/{method}: common evaluation inputs differ')
            tables = {key: cell[key].copy() for key in TABLES[:3]}
            _tables_valid(tables, market, (method, 'permuted_' + method), factors, dates,
                          prediction_methods=(method, 'permuted_' + method))
            quarters = sorted(set(str(pd.Period(date, freq='Q')) for date in dates))
            _require([fit['quarter'] for fit in fits] == quarters,
                     f'{market}/{method}: missing quarterly fit records')
            for fit in fits:
                cutoff = pd.Period(fit['quarter'], freq='Q').start_time
                _require(pd.Timestamp(fit['cutoff']) == cutoff and
                         plan['training_lower_bound'] <= fit['observations_max'] < fit['cutoff'] and
                         fit['parameters'] == inputs['parameters'] and bool(fit['checkpoint'].get('sha256')),
                         f'{market}/{method}: noncausal or inconsistent quarterly fit')
            for key in pieces:
                tables[key]['market'] = market
                pieces[key].append(tables[key])
            provenance[market][method] = dict(protocol=deepcopy(record), quarterly_fits=deepcopy(fits))
        old = reference_tables['performance'].loc[reference_tables['performance'].market.eq(market)].set_index('method')
        for method in plan['methods']:
            new = (baseline['performance'] if method == 'condition' else cells[(market, method)]['performance'])
            new = new.loc[new.method.eq(method)].iloc[0]
            profits.append(dict(market=market, method=method,
                reference_net_total_return=float(old.loc[method, 'net_total_return']),
                net_total_return=float(new.net_total_return),
                net_total_gain_over_reference_pp=100 * (new.net_total_return-old.loc[method, 'net_total_return']),
                reference_annual_return=float(old.loc[method, 'annual_return']),
                annual_return=float(new.annual_return),
                annual_gain_over_reference_pp=100 * (new.annual_return-old.loc[method, 'annual_return']),
                original_annual_return=float(old.loc['original', 'annual_return']),
                annual_gain_over_original_pp=100 * (new.annual_return-old.loc['original', 'annual_return']),
                reference_sharpe=float(old.loc[method, 'sharpe']), sharpe=float(new.sharpe),
                reference_max_drawdown=float(old.loc[method, 'max_drawdown']), max_drawdown=float(new.max_drawdown)))
    tables = {key: pd.concat(value, ignore_index=True) for key, value in pieces.items()}
    comparisons = []
    for market in markets:
        wide = tables['daily'].loc[tables['daily'].market.eq(market)].pivot(
            index='date', columns='method', values='net_return')
        for method in plan['methods']:
            gain, shuffled = wide[method]-wide.original, wide['permuted_'+method]-wide.permuted_original
            comparisons.append(dict(market=market, method=method, real_gain_pp=25200*gain.mean(),
                permuted_gain_pp=25200*shuffled.mean(), repair_dependence_pp=25200*(gain-shuffled).mean()))
    tables['comparison'] = pd.DataFrame(comparisons)
    tables['profit_comparison'] = pd.DataFrame(profits)
    protocol = dict(complete=True, markets=markets, factors=factors, plan=plan,
        assembly=dict(baseline_methods=list(BASELINES), cells=provenance,
                      selection='Frozen chronological development choices; no final-return selection'))
    return tables, protocol


def _file_records(value):
    if isinstance(value, dict):
        if isinstance(value.get('path'), str) and isinstance(value.get('sha256'), str):
            yield value
        for child in value.values():
            yield from _file_records(child)
    elif isinstance(value, list):
        for child in value:
            yield from _file_records(child)


def preservation_tables(source, protocol, tables, root):
    """Load the frozen F-versus-A diagnostic only for matching selected models."""
    folder = Path(source) / 'preservation'
    if not (folder / 'protocol.json').exists():
        return {}, None
    record = json.loads((folder / 'protocol.json').read_text())
    _require(record.get('complete') and record.get('no_fitting'), 'Incomplete preservation diagnostic')
    plan = protocol['plan']
    versions = plan.get('selected_versions', {})
    expected = {method: ('reference' if method == 'condition' or versions.get(method) == 'reference'
                        else plan['method_modules'][method].rsplit('.', 1)[-1])
                for method in plan['methods']}
    _require(record['versions'] == expected, 'Preservation diagnostic uses different method versions')
    for name, value in record['files'].items():
        _require(digest(folder / name) == value, f'Modified preservation data: {name}')
    for item in record['market_protocols']:
        path = Path(root) / item['path']
        _require(digest(path) == item['sha256'], 'Modified preservation market protocol')
        market_record = json.loads(path.read_text())
        for inputs in _file_records(market_record):
            _require(digest(Path(root) / inputs['path']) == inputs['sha256'],
                     f'Modified preservation input: {inputs["path"]}')
    summary = pd.read_csv(folder / 'summary.csv')
    _require(not summary.duplicated(['market','method']).any() and len(summary) == 30,
             'Incomplete preservation market-method grid')
    for market in plan['markets']:
        dates = pd.to_datetime(tables['daily'].loc[tables['daily'].market.eq(market), 'date']).drop_duplicates()
        part = summary.loc[summary.market.eq(market)]
        _require(set(part.method) == set(plan['methods']) and (part.total_factor_count == 41).all(),
                 f'{market}: preservation methods or factor count differ')
        _require((part.evaluated_date_count == len(dates)).all() and
                 (pd.to_datetime(part.evaluated_start) == dates.min()).all() and
                 (pd.to_datetime(part.evaluated_end) == dates.max()).all(),
                 f'{market}: preservation dates differ from selected return accounts')
    return {'method_preservation':summary,
            'factor_preservation':pd.read_csv(folder / 'per_factor.csv')}, record


def assemble_run(source=ROOT / 'runs/profit_refinement', destination=None, *,
                 reference=None, public=ROOT / 'results', plan=None, root=ROOT):
    """Validate every saved input/output before writing a staged comparison directory."""
    source, root = Path(source).resolve(), Path(root).resolve()
    destination = Path(destination or source / 'published').resolve()
    reference = Path(reference or source / 'reference').resolve()
    _require(destination not in {source, reference, Path(public).resolve()} and
             not destination.is_relative_to(source / 'markets') and
             not reference.is_relative_to(destination), 'Assembly destination overlaps protected input or public files')
    plan = deepcopy(plan if plan is not None else json.loads((root / 'configs/profit_refinement.json').read_text()))
    method_directories = plan.get('method_run_directories', {})
    _require(set(method_directories).issubset(METHODS), 'Only experimental methods can override their run directory')
    method_sources = {method: (root / method_directories[method]).resolve()
                      if method in method_directories else source for method in METHODS}
    if method_directories:
        plan['method_run_directories'] = {
            method: Path(os.path.relpath(method_sources[method], root)).as_posix() for method in method_directories}
    manifest = snapshot_reference(public, reference)
    reference_tables = {key: pd.read_csv(reference / f'method_{key}.csv') for key in TABLES}
    reference_protocol = json.loads((reference / 'method_protocol.json').read_text())
    cells, cache = {}, {}
    for market in plan['markets']:
        for method in METHODS:
            folder = method_sources[method] / 'markets' / market / method
            try:
                protocol = json.loads((folder / 'protocol.json').read_text())
                _require(protocol.get('complete') is True, f'{market}/{method}: incomplete cell')
                _require(set(protocol['files']) == set(CELL_FILES), f'{market}/{method}: incomplete file manifest')
                for filename, expected in protocol['files'].items():
                    _require(digest(folder / filename) == expected, f'{market}/{method}: modified result {filename}')
                fits = json.loads((folder / 'fits.json').read_text())
                for record in _file_records([protocol['inputs'], fits]):
                    path = (root / record['path']).resolve()
                    _require(path.is_relative_to(root), 'Provenance path escapes repository')
                    stat = path.stat()
                    key = (str(path), stat.st_size, stat.st_mtime_ns)
                    if key not in cache:
                        cache[key] = digest(path)
                    _require(cache[key] == record['sha256'], f'{market}/{method}: modified provenance {record["path"]}')
                selection_path = root / protocol['inputs']['selection']['path']
                _require(json.loads(selection_path.read_text()) == protocol['selection'],
                         f'{market}/{method}: embedded selection differs')
                cells[(market, method)] = dict(protocol=protocol, fits=fits, **{
                    key: pd.read_csv(folder / f'{key}.csv') for key in TABLES[:3]})
            except (FileNotFoundError, KeyError, json.JSONDecodeError) as error:
                raise ValueError(f'{market}/{method}: missing or incomplete replay: {error}') from error
    plan['reference'] = Path(os.path.relpath(reference, root)).as_posix()
    tables, protocol = assemble(reference_tables, reference_protocol, cells, plan)
    if plan.get('retain_best_versions'):
        from scripts.select_profit_versions import retain_best_versions
        tables, protocol = retain_best_versions(tables, protocol, reference_tables, reference_protocol)
    extra, preservation = preservation_tables(source, protocol, tables, root)
    tables.update(extra)
    protocol['assembly']['reference_snapshot'] = manifest
    protocol['assembly']['reference_directory'] = plan['reference']
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.profit-assembly-', dir=destination.parent) as directory:
        staged = Path(directory) / 'published'
        staged.mkdir()
        for key, table in tables.items():
            table.to_csv(staged / f'{key}.csv', index=False)
        protocol['assembly']['profit_comparison_sha256'] = digest(staged / 'profit_comparison.csv')
        if preservation is not None:
            save(staged / 'preservation_protocol.json', preservation)
            protocol['preservation'] = preservation
            protocol['assembly']['preservation_files'] = {
                name:digest(staged/name) for name in
                ('method_preservation.csv','factor_preservation.csv','preservation_protocol.json')}
        for market in plan['markets']:
            folder = staged / 'markets' / market
            folder.mkdir(parents=True)
            for key in TABLES[:3]:
                tables[key].loc[tables[key].market.eq(market)].to_csv(folder / f'{key}.csv', index=False)
            save(folder / 'protocol.json', dict(complete=True, factors=protocol['factors'],
                files={f'{key}.csv': digest(folder / f'{key}.csv') for key in TABLES[:3]},
                provenance=protocol['assembly']['cells'][market]))
        save(staged / 'protocol.json', protocol)
        verify_reference(reference)
        if destination.exists():
            shutil.rmtree(destination)
        os.rename(staged, destination)
    return destination


def publish(assembled, output=ROOT / 'results'):
    """Stage the common PDF and profit table together before changing public files."""
    from scripts import export_method_comparison
    assembled, output = Path(assembled).resolve(), Path(output).resolve()
    protocol = json.loads((assembled / 'protocol.json').read_text())
    table = assembled / 'profit_comparison.csv'
    _require(digest(table) == protocol['assembly']['profit_comparison_sha256'],
             'Modified assembled profit comparison')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.profit-export-', dir=output.parent) as directory:
        staged = Path(directory) / 'results'
        if output.exists():
            shutil.copytree(output, staged)
        else:
            staged.mkdir()
        diagnostic_names = ('method_preservation.csv','factor_preservation.csv','preservation_protocol.json')
        diagnostic_files = protocol['assembly'].get('preservation_files', {})
        for name in diagnostic_names:
            if name in diagnostic_files:
                _require(digest(assembled/name) == diagnostic_files[name], f'Modified preservation output: {name}')
                shutil.copyfile(assembled/name, staged/name)
            else:
                (staged/name).unlink(missing_ok=True)
        export_method_comparison.export(assembled, staged)
        staged_table = staged / table.name
        shutil.copyfile(table, staged_table)
        _require(digest(staged_table) == protocol['assembly']['profit_comparison_sha256'],
                 'Modified assembled profit comparison')
        manifest = json.loads((staged / 'manifest.json').read_text())
        additions = [table.name, *diagnostic_files]
        manifest['files'] = sorted([
            record for record in manifest['files'] if record['path'] not in additions
        ] + [dict(path=name, bytes=(staged/name).stat().st_size, sha256=digest(staged/name),
                  source=manifest['source']) for name in additions], key=lambda record: record['path'])
        save(staged / 'manifest.json', manifest)
        missing_recovery = not (staged / 'method_recovery.csv').exists()
        output.mkdir(parents=True, exist_ok=True)
        for path in sorted(staged.iterdir(), key=lambda path: path.name == 'manifest.json'):
            if path.is_file():
                os.replace(path, output / path.name)
        if missing_recovery:
            (output / 'method_recovery.csv').unlink(missing_ok=True)
    return output


def export(source=ROOT / 'runs/profit_refinement', output=ROOT / 'results', **kwargs):
    assembled = assemble_run(source, **kwargs)
    publish(assembled, output)
    return assembled


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'runs/profit_refinement')
    parser.add_argument('--destination', type=Path, help='complete comparison directory (default SOURCE/published)')
    parser.add_argument('--reference', type=Path, help='immutable reference snapshot (default SOURCE/reference)')
    parser.add_argument('--output', type=Path, default=ROOT / 'results')
    parser.add_argument('--plan', type=Path, default=ROOT / 'configs/profit_refinement.json')
    parser.add_argument('--assemble-only', action='store_true', help='validate and assemble without rendering or publishing')
    args = parser.parse_args(argv)
    assembled = assemble_run(args.source, args.destination, reference=args.reference,
        public=args.output, plan=json.loads(args.plan.read_text()))
    if not args.assemble_only:
        publish(assembled, args.output)
    print(f'Verified complete profit comparison: {assembled}', flush=True)


if __name__ == '__main__':
    main()
