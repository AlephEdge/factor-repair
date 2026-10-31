"""Declared profit experiments load frozen settings and preserve references."""
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from scripts import run_profit_study as study
from scripts import reproduce


def test_parameter_schemas_have_unambiguous_precedence():
    assert study.selected_parameters({'selected':{'params':{'x':1}},'parameters':{'x':2}})=={'x':1}
    assert study.selected_parameters({'parameters':{'x':2}})=={'x':2}
    assert study.selected_parameters({'params':{'x':3}})=={'x':3}
    with pytest.raises(ValueError,match='frozen parameters'):
        study.selected_parameters({'selected':'candidate'})


def test_configured_methods_keep_condition_as_unchanged_reference():
    methods=list(study.replay.METHODS)
    plan={'methods':['condition',*methods],
          'method_modules':{m:'module.'+m for m in methods},
          'selection_files':{m:'selection/'+m+'.json' for m in methods}}
    assert set(study.configured_methods(plan))==set(methods)
    plan['methods'].remove(methods[0])
    with pytest.raises(ValueError,match='four experimental methods'):
        study.configured_methods(plan)


def test_loader_restored_after_failed_cell(tmp_path,monkeypatch):
    methods=list(study.replay.METHODS)
    plan={'reference':'reference','methods':['condition',*methods],'markets':['market'],
          'method_modules':{m:'module.'+m for m in methods},
          'selection_files':{m:'selection/'+m+'.json' for m in methods}}
    (tmp_path/'selection').mkdir()
    for m in methods:(tmp_path/plan['selection_files'][m]).write_text(json.dumps({'params':{}}))
    monkeypatch.setattr(study,'ROOT',tmp_path)
    loader=study.replay.selection_for
    with patch.object(study,'snapshot_reference'),patch.object(study,'DataProvider'),\
         patch.object(study.replay,'replay',side_effect=RuntimeError('interrupted')):
        with pytest.raises(RuntimeError,match='interrupted'):
            study.run(plan,tmp_path/'output')
    assert study.replay.selection_for is loader


def test_profit_reproduction_uses_selected_adapters_and_checked_assembly(tmp_path,monkeypatch):
    (tmp_path/'configs').mkdir()
    (tmp_path/'configs/profit.json').write_text(json.dumps({
        'profit_refinement':True,'run_directory':'runs/profit'}))
    monkeypatch.setattr(reproduce,'ROOT',tmp_path)
    monkeypatch.setattr('sys.argv',['reproduce','--all','--plan','configs/profit.json'])
    with patch.object(reproduce,'check'),patch.object(reproduce,'run') as run:
        reproduce.main()
    assert run.call_args_list[0].args==('scripts/run_profit_study.py','--plan','configs/profit.json',
                                      '--output','runs/profit','--run-only')
    assert run.call_args_list[1].args==('scripts/export_profit_refinement.py','--plan','configs/profit.json',
                                      '--source','runs/profit')


def test_profit_artifacts_use_raw_run_directory_instead_of_published_assembly(tmp_path,monkeypatch):
    (tmp_path/'configs').mkdir()
    (tmp_path/'results').mkdir()
    (tmp_path/'configs/profit.json').write_text(json.dumps({
        'profit_refinement':True,'run_directory':'runs/profit'}))
    (tmp_path/'results/manifest.json').write_text(json.dumps({'source':'runs/profit/published'}))
    monkeypatch.setattr(reproduce,'ROOT',tmp_path)
    monkeypatch.setattr('sys.argv',['reproduce','--artifacts','--plan','configs/profit.json'])
    with patch.object(reproduce,'run') as run:
        reproduce.main()
    assert run.call_args.args==('scripts/export_profit_refinement.py','--plan','configs/profit.json',
                               '--source','runs/profit')
