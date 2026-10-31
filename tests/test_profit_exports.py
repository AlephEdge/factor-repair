"""Frozen baseline assembly, complete account pairing and publication guards."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from scripts import export_profit_refinement as publication


def mock_records():
    plan = json.loads((publication.ROOT / 'configs/profit_refinement.json').read_text())
    plan.pop('method_run_directories', None)
    factors = [f'f{i}' for i in range(41)]
    dates = ['2024-01-02', '2024-04-02']
    pieces = {key: [] for key in publication.TABLES[:3]}
    cells = {}

    def tables(market, real_methods, permuted_predictions=False):
        rows, performance, predictions = [], [], []
        for index, method in enumerate(real_methods):
            for permuted in (False, True):
                name = ('permuted_' if permuted else '') + method
                returns = [.0001 * (index+1), -.0002 * (index+1)]
                if permuted:
                    returns = [value * .7 for value in returns]
                rows.extend(dict(market=market, method=name, date=date, net_return=value)
                            for date, value in zip(dates, returns))
                total = np.prod(1+np.array(returns))-1
                performance.append(dict(market=market, method=name, signals=41, trading_days=len(dates),
                    net_total_return=total, annual_return=(1+total)**(252/len(dates))-1,
                    sharpe=.5, max_drawdown=.02))
                if not permuted or permuted_predictions:
                    predictions.extend(dict(market=market, method=name, signal=factor, dates=len(dates), rank_ic=.01)
                                       for factor in factors)
        return dict(daily=pd.DataFrame(rows), performance=pd.DataFrame(performance),
                    prediction=pd.DataFrame(predictions))

    for market in plan['markets']:
        reference = tables(market, ['original', *plan['methods']])
        for key in pieces:
            pieces[key].append(reference[key])
        for method in publication.METHODS:
            params = {'mask': 'linear'} if method == 'learned_repair' else {'strength': .1}
            selection = {'selected': {'params': params}} if method == 'learned_repair' else {'parameters': params}
            inputs = dict(market=market, method=method, parameters=params,
                selection=dict(path=plan['selection_files'][method], sha256='selection'),
                sources=[dict(path='source.py', sha256='source')],
                data=dict(factors=factors, actual_start='2019-01-02'),
                execution=dict(topk=10), directions={factor: 1 for factor in factors},
                direction_source=dict(path='directions.json', sha256='directions'),
                seed=7, permutation_seed=0, test=plan['test'], refit_months=3)
            fits = [dict(quarter=quarter, cutoff=cutoff, observations_max=past, parameters=params,
                         checkpoint=dict(path=f'checkpoints/{market}/{method}/{quarter}.pkl', sha256='checkpoint'))
                    for quarter, cutoff, past in [('2024Q1', '2024-01-01', '2023-12-29'),
                                                  ('2024Q2', '2024-04-01', '2024-03-28')]]
            cells[(market, method)] = dict(**tables(market, [method], permuted_predictions=True), fits=fits,
                protocol=dict(complete=True, inputs=inputs, selection=selection,
                              fingerprint=publication.signature(inputs)))
    reference = {key: pd.concat(value, ignore_index=True) for key, value in pieces.items()}
    reference['comparison'] = pd.DataFrame([dict(market=market, method=method,
        real_gain_pp=0., permuted_gain_pp=0., repair_dependence_pp=0.)
        for market in plan['markets'] for method in plan['methods']])
    return reference, dict(complete=True, factors=factors, markets=plan['markets']), cells, plan


def disk_records(tmp_path):
    reference, protocol, cells, plan = mock_records()
    public = tmp_path / 'results'
    public.mkdir()
    for name, table in reference.items():
        table.to_csv(public / f'method_{name}.csv', index=False)
    publication.save(public / 'method_protocol.json', protocol)
    source = tmp_path / 'runs/profit_refinement'
    for (market, method), cell in cells.items():
        folder = source / 'markets' / market / method
        folder.mkdir(parents=True)
        for name in publication.TABLES[:3]:
            cell[name].to_csv(folder / f'{name}.csv', index=False)
        inputs = cell['protocol']['inputs']
        for record in publication._file_records([inputs, cell['fits']]):
            path = tmp_path / record['path']
            path.parent.mkdir(parents=True, exist_ok=True)
            if record is inputs['selection']:
                publication.save(path, cell['protocol']['selection'])
            else:
                path.write_bytes(b'immutable provenance')
            record['sha256'] = publication.digest(path)
        publication.save(folder / 'fits.json', cell['fits'])
        cell['protocol']['fingerprint'] = publication.signature(inputs)
        cell['protocol']['files'] = {name: publication.digest(folder / name) for name in publication.CELL_FILES}
        publication.save(folder / 'protocol.json', cell['protocol'])
    return source, public, plan


def test_pure_assembly_preserves_reference_accounts_and_all_methods():
    reference, protocol, cells, plan = mock_records()
    before = deepcopy(reference)
    tables, assembled = publication.assemble(reference, protocol, cells, plan)
    assert assembled['complete'] and not assembled['plan']['independent_refinement']
    assert len(tables['performance']) == 6 * 12
    assert len(tables['prediction']) == 6 * 10 * 41
    assert len(tables['comparison']) == len(tables['profit_comparison']) == 30
    for name in publication.TABLES[:3]:
        actual = tables[name].loc[tables[name].method.isin(publication.BASELINES)].reset_index(drop=True)
        expected = reference[name].loc[reference[name].method.isin(publication.BASELINES)].reset_index(drop=True)
        pd.testing.assert_frame_equal(actual, expected)
        pd.testing.assert_frame_equal(reference[name], before[name])
    assert len(assembled['assembly']['cells']) == 6
    assert len(assembled['assembly']['cells']['sp500']['learned_repair']['quarterly_fits']) == 2
    profits = tables['profit_comparison']
    assert 'gain_over_reference_pp' not in profits
    assert (profits.query("method == 'condition'").net_total_gain_over_reference_pp == 0).all()
    np.testing.assert_allclose(profits.net_total_gain_over_reference_pp,
        100 * (profits.net_total_return-profits.reference_net_total_return))
    np.testing.assert_allclose(profits.annual_gain_over_reference_pp,
        100 * (profits.annual_return-profits.reference_annual_return))
    np.testing.assert_allclose(profits.annual_gain_over_original_pp,
        100 * (profits.annual_return-profits.original_annual_return))
    assert (profits[['reference_sharpe', 'sharpe']] == .5).all().all()
    assert (profits[['reference_max_drawdown', 'max_drawdown']] == .02).all().all()


@pytest.mark.parametrize('problem', ['missing_cell', 'missing_date', 'missing_factor', 'wrong_count',
    'duplicate', 'incomplete', 'fit_missing', 'future_fit', 'changed_params', 'bad_fingerprint', 'wrong_execution'])
def test_pure_assembly_rejects_partial_or_inconsistent_records(problem):
    reference, protocol, cells, plan = mock_records()
    key = ('sp500', 'payoff_calibration')
    cell = cells[key]
    if problem == 'missing_cell': del cells[key]
    elif problem == 'missing_date': cell['daily'] = cell['daily'].iloc[1:]
    elif problem == 'missing_factor': cell['prediction'] = cell['prediction'].iloc[1:]
    elif problem == 'wrong_count': cell['performance'].loc[0, 'signals'] = 40
    elif problem == 'duplicate': cell['daily'] = pd.concat([cell['daily'], cell['daily'].iloc[[0]]])
    elif problem == 'incomplete': cell['protocol']['complete'] = False
    elif problem == 'fit_missing': cell['fits'].pop()
    elif problem == 'future_fit': cell['fits'][0]['observations_max'] = '2024-01-01'
    elif problem == 'changed_params': cell['fits'][0]['parameters'] = {'strength': 3}
    elif problem == 'bad_fingerprint': cell['protocol']['fingerprint'] = 'changed'
    elif problem == 'wrong_execution':
        other = cells[('sp500', 'measurement_recovery')]['protocol']
        other['inputs']['execution'] = {'topk': 99}
        other['fingerprint'] = publication.signature(other['inputs'])
    with pytest.raises(ValueError):
        publication.assemble(reference, protocol, cells, plan)


def test_snapshot_uses_original_bytes_after_public_results_change(tmp_path):
    source, public, plan = disk_records(tmp_path)
    saved = source / 'reference'
    manifest = publication.snapshot_reference(public, saved)
    old = (saved / 'method_performance.csv').read_bytes()
    (public / 'method_performance.csv').write_text('new publication')
    assert publication.snapshot_reference(public, saved) == manifest
    assert (saved / 'method_performance.csv').read_bytes() == old
    (saved / 'performance.csv').write_text('tampered')
    with pytest.raises(ValueError, match='Modified reference'):
        publication.snapshot_reference(public, saved)


@pytest.mark.parametrize('filename', ['daily.csv', 'fits.json', 'checkpoint', 'source', 'selection'])
def test_tampering_never_calls_public_export_or_changes_public_files(tmp_path, filename):
    source, public, plan = disk_records(tmp_path)
    cell = source / 'markets/sp500/payoff_calibration'
    targets = dict(checkpoint=tmp_path / 'checkpoints/sp500/payoff_calibration/2024Q1.pkl',
                   source=tmp_path / 'source.py', selection=tmp_path / plan['selection_files']['payoff_calibration'])
    path = targets.get(filename, cell / filename)
    path.write_bytes(path.read_bytes() + b' tampered')
    before = {path.name: path.read_bytes() for path in public.iterdir()}
    with patch('scripts.export_method_comparison.export') as export:
        with pytest.raises(ValueError):
            publication.export(source, public, public=public, root=tmp_path, plan=plan)
        export.assert_not_called()
    assert before == {path.name: path.read_bytes() for path in public.iterdir()}
    assert not (source / 'published').exists()


def test_complete_disk_assembly_is_compatible_with_existing_exporter(tmp_path):
    source, public, plan = disk_records(tmp_path)
    destination = publication.assemble_run(source, public=public, root=tmp_path, plan=plan)
    from scripts import export_method_comparison as common
    output = tmp_path / 'rendered'
    def render(arguments, **kwargs):
        Path(arguments[arguments.index('--output')+1]).write_bytes(b'%PDF-test')
    with patch.object(common.subprocess, 'run', side_effect=render) as plot:
        common.export(destination, output)
    plot.assert_called_once()
    assert (output / 'main_result.pdf').read_bytes() == b'%PDF-test'
    assert not (output / 'method_refinement.csv').exists()
    assert len(pd.read_csv(output / 'method_comparison.csv')) == 30
    published_protocol = json.loads((output / 'method_protocol.json').read_text())
    assert published_protocol['assembly']['reference_snapshot']['complete']
    assert (destination / 'profit_comparison.csv').exists()


def test_failed_reassembly_preserves_last_complete_assembly(tmp_path):
    source, public, plan = disk_records(tmp_path)
    destination = publication.assemble_run(source, public=public, root=tmp_path, plan=plan)
    old = (destination / 'protocol.json').read_bytes()
    (source / 'markets/sp500/learned_repair/protocol.json').unlink()
    with pytest.raises(ValueError, match='missing or incomplete'):
        publication.assemble_run(source, public=public, root=tmp_path, plan=plan)
    assert (destination / 'protocol.json').read_bytes() == old


def test_reference_directory_uses_project_relative_path(tmp_path):
    source, public, plan = disk_records(tmp_path)
    destination = publication.assemble_run(source, public=public, root=tmp_path, plan=plan)
    protocol = json.loads((destination / 'protocol.json').read_text())
    assert protocol['assembly']['reference_directory'] == 'runs/profit_refinement/reference'
    assert protocol['plan']['reference'] == 'runs/profit_refinement/reference'
    assert not Path(protocol['assembly']['reference_directory']).is_absolute()


def test_method_run_directory_override_keeps_other_method_sources(tmp_path):
    source, public, plan = disk_records(tmp_path)
    alternate = tmp_path / 'runs/independent_candidate'
    for market in plan['markets']:
        target = alternate / 'markets' / market / 'learned_repair'
        target.parent.mkdir(parents=True)
        shutil.move(str(source / 'markets' / market / 'learned_repair'), target)
    plan['method_run_directories'] = {'learned_repair': 'runs/independent_candidate'}
    destination = publication.assemble_run(source, public=public, root=tmp_path, plan=plan)
    protocol = json.loads((destination / 'protocol.json').read_text())
    assert protocol['plan']['method_run_directories'] == {'learned_repair': 'runs/independent_candidate'}
    assert len(pd.read_csv(destination / 'performance.csv')) == 72
    assert (source / 'markets/sp500/payoff_calibration/protocol.json').exists()
    assert not (source / 'markets/sp500/learned_repair').exists()
    assert (alternate / 'markets/sp500/learned_repair/protocol.json').exists()


@pytest.mark.parametrize('shape', ['parameters', 'params', 'selected_params'])
def test_selection_parameter_fields_are_generic_across_methods(shape):
    reference, protocol, cells, plan = mock_records()
    for market in plan['markets']:
        record = cells[(market, 'learned_repair')]['protocol']
        params = record['inputs']['parameters']
        record['selection'] = {'selected': {'params': params}} if shape == 'selected_params' else {shape: params}
    publication.assemble(reference, protocol, cells, plan)


def test_publication_includes_profit_table_with_attribution_and_checksum(tmp_path):
    source, public, plan = disk_records(tmp_path)
    (public / 'method_recovery.csv').write_text('previous controlled-recovery summary')
    from scripts import export_method_comparison as common
    def render(arguments, **kwargs):
        Path(arguments[arguments.index('--output')+1]).write_bytes(b'%PDF-test')
    with patch.object(common.subprocess, 'run', side_effect=render) as plot:
        assembled = publication.export(source, public, public=public, root=tmp_path, plan=plan)
    plot.assert_called_once()
    assert (public / 'profit_comparison.csv').read_bytes() == (assembled / 'profit_comparison.csv').read_bytes()
    manifest = json.loads((public / 'manifest.json').read_text())
    records = [record for record in manifest['files'] if record['path'] == 'profit_comparison.csv']
    assert len(records) == 1
    assert records[0] == dict(path='profit_comparison.csv', source=manifest['source'],
        bytes=(public / 'profit_comparison.csv').stat().st_size,
        sha256=publication.digest(public / 'profit_comparison.csv'))
    assert records[0]['source'] == str(assembled)
    profits = pd.read_csv(public / 'profit_comparison.csv')
    assert 'annual_gain_over_reference_pp' in profits and 'net_total_gain_over_reference_pp' in profits
    assert 'gain_over_reference_pp' not in profits
    assert not (public / 'method_recovery.csv').exists()


def test_render_failure_preserves_old_profit_table_and_manifest(tmp_path):
    source, public, plan = disk_records(tmp_path)
    (public / 'profit_comparison.csv').write_bytes(b'previous profits')
    (public / 'manifest.json').write_text(json.dumps(dict(source='runs/previous', files=[])))
    before = {path.name: path.read_bytes() for path in public.iterdir()}
    with patch('scripts.export_method_comparison.subprocess.run', side_effect=RuntimeError('render failed')):
        with pytest.raises(RuntimeError, match='render failed'):
            publication.export(source, public, public=public, root=tmp_path, plan=plan)
    assert before == {path.name: path.read_bytes() for path in public.iterdir()}


def test_tampered_assembled_profit_table_is_rejected_before_rendering(tmp_path):
    source, public, plan = disk_records(tmp_path)
    assembled = publication.assemble_run(source, public=public, root=tmp_path, plan=plan)
    (assembled / 'profit_comparison.csv').write_text('modified profits')
    before = {path.name: path.read_bytes() for path in public.iterdir()}
    with patch('scripts.export_method_comparison.export') as common:
        with pytest.raises(ValueError, match='Modified assembled profit comparison'):
            publication.publish(assembled, public)
    common.assert_not_called()
    assert before == {path.name: path.read_bytes() for path in public.iterdir()}
