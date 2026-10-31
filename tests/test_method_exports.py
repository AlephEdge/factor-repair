"""Publication must use verified records and preserve the last complete result."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from scripts import export_method_comparison as publication
from scripts import reproduce
from tests.test_comparison_figure import toy_tables


def completed_run(root):
    source=root/'run'; source.mkdir()
    daily,comparison,protocol=toy_tables()
    predictions=[]; performances=[]
    for market in publication.NAMES:
        directory=source/'markets'/market; directory.mkdir(parents=True)
        subset=daily[daily.market.eq(market)].reset_index(drop=True)
        performance=[]
        for method,part in subset.groupby('method',sort=False):
            wealth=float(np.prod(1+part.net_return))
            performance.append(dict(market=market,method=method,
                net_total_return=wealth-1,annual_return=wealth**(252/len(part))-1))
        performance=pd.DataFrame(performance)
        prediction=pd.DataFrame(dict(market=[market],method=['original'],rank_ic=[0.]))
        performances.append(performance);predictions.append(prediction)
        files={}
        for name,table in [('daily',subset),('performance',performance),('prediction',prediction)]:
            path=directory/f'{name}.csv';table.to_csv(path,index=False)
            files[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        (directory/'protocol.json').write_text(json.dumps(dict(factors=protocol['factors'],files=files)))
    daily.to_csv(source/'daily.csv',index=False)
    comparison.to_csv(source/'comparison.csv',index=False)
    pd.concat(performances,ignore_index=True).to_csv(source/'performance.csv',index=False)
    pd.concat(predictions,ignore_index=True).to_csv(source/'prediction.csv',index=False)
    protocol['markets']=list(publication.NAMES)
    (source/'protocol.json').write_text(json.dumps(protocol))
    return source


def test_tampered_aggregate_is_rejected_without_changing_public_files(tmp_path):
    source=completed_run(tmp_path)
    performance=pd.read_csv(source/'performance.csv');performance.loc[0,'annual_return']+=1
    performance.to_csv(source/'performance.csv',index=False)
    output=tmp_path/'results';output.mkdir();(output/'main_result.pdf').write_bytes(b'previous result')
    with patch.object(publication.subprocess,'run') as plot:
        with pytest.raises(AssertionError):publication.export(source,output)
    assert (output/'main_result.pdf').read_bytes()==b'previous result'
    assert not (output/'method_daily.csv').exists()
    plot.assert_not_called()


def test_plot_failure_does_not_publish_partial_tables(tmp_path):
    source=completed_run(tmp_path)
    output=tmp_path/'results';output.mkdir();(output/'method_daily.csv').write_text('previous table')
    with patch.object(publication.subprocess,'run',side_effect=RuntimeError('render failed')):
        with pytest.raises(RuntimeError,match='render failed'):publication.export(source,output)
    assert (output/'method_daily.csv').read_text()=='previous table'
    assert not (output/'method_protocol.json').exists()


def test_success_retains_all_source_attribution_and_verified_bar_values(tmp_path):
    source=completed_run(tmp_path)
    output=tmp_path/'results';output.mkdir();legacy=output/'legacy.csv';legacy.write_text('old')
    manifest=dict(source='runs/previous',historical_source='runs/earlier',files=[
        dict(path='legacy.csv',bytes=3,sha256=hashlib.sha256(b'old').hexdigest())])
    (output/'manifest.json').write_text(json.dumps(manifest))
    def render(arguments,**kwargs):
        Path(arguments[arguments.index('--output')+1]).write_bytes(b'%PDF-test')
    with patch.object(publication.subprocess,'run',side_effect=render):publication.export(source,output)
    result=json.loads((output/'manifest.json').read_text())
    assert result['historical_sources']==['runs/earlier','runs/previous']
    assert next(row for row in result['files'] if row['path']=='legacy.csv')['source']=='runs/earlier'
    pd.testing.assert_frame_equal(pd.read_csv(output/'method_comparison.csv'),pd.read_csv(source/'comparison.csv'),atol=1e-10)
    assert (output/'main_result.pdf').read_bytes()==b'%PDF-test'


def test_incomplete_explicit_replay_never_falls_back_to_other_results(tmp_path,monkeypatch):
    monkeypatch.setattr(reproduce,'ROOT',tmp_path)
    monkeypatch.setattr('sys.argv',['reproduce','--artifacts','--output','runs/incomplete'])
    with patch.object(reproduce,'run') as run:
        with pytest.raises(SystemExit,match='incomplete'):reproduce.main()
    run.assert_not_called()


def test_full_reproduction_defaults_to_published_configuration(tmp_path,monkeypatch):
    (tmp_path/'results').mkdir();(tmp_path/'configs').mkdir();(tmp_path/'runs/new').mkdir(parents=True)
    (tmp_path/'results/method_protocol.json').write_text(json.dumps(dict(plan={'configuration':'configs/new.json'})))
    (tmp_path/'configs/new.json').write_text(json.dumps({'run_directory':'runs/new'}))
    (tmp_path/'runs/new/protocol.json').write_text(json.dumps({'complete':True}))
    monkeypatch.setattr(reproduce,'ROOT',tmp_path)
    monkeypatch.setattr('sys.argv',['reproduce','--all'])
    with patch.object(reproduce,'check'),patch.object(reproduce,'run') as run:reproduce.main()
    assert run.call_args_list[0].args==('scripts/run_method_comparison.py','--plan','configs/new.json','--output','runs/new')
    assert run.call_args_list[1].args==('scripts/export_method_comparison.py','--source','runs/new')
