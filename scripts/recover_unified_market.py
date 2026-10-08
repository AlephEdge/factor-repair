#!/usr/bin/env python3
"""Finish account verification from a completed search's log and state snapshots.

This does not choose new formulas. It recovers the selections emitted by the
actual GP run, verifies its saved state chain, then uses the normal scalar
continuous-account replay to independently check every daily return.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import numpy as np
import pandas as pd
import run_unified_study as study
from factor_repair.execution import average_long_only_portfolios
from factor_repair.expressions import evaluate
from factor_repair.sources import save_json
from gp_repair.residual_typed_gp import ResidualRepairProgram
from gp_repair.typed_repair_gp import GateAtom
from scripts.analysis.evaluate_residual_typed_gp import protected_atom,relative_program_id
from scripts.analysis.evaluate_typed_repair_gp import view_for,clone_state
from scripts.analysis.evaluate_online_policy_portfolio import daily_rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--market',required=True);p.add_argument('--log',type=Path,required=True)
    args=p.parse_args();plan=json.loads((study.ROOT/'configs/unified_benchmark.json').read_text())
    output=study.ROOT/'runs/unified_six_markets';dest=output/args.market
    directions=json.loads((output/'factor_directions.json').read_text())['directions']
    history=pd.read_csv(dest/'candidate_history.csv')
    baseline=pd.read_csv(dest/'base_operations.csv')
    cache=pd.read_csv(dest/'china_relative_paired_delta_cache.csv')
    selections=re.findall(r'residual GP (china|us)/(\d{4}Q\d): (\w+) -> (\w+); evaluated=(\d+)',args.log.read_text())
    if len(selections)!=len(baseline):raise ValueError('Search log is not complete')
    programs={'protected_residual_identity':ResidualRepairProgram.identity()}
    for record in cache.itertuples(index=False):
        companion=None
        if pd.notna(record.relative_companion):
            tag,feature,direction,threshold=json.loads(record.relative_companion)
            if tag!='atom':raise ValueError('Unsupported companion record')
            companion=GateAtom(feature,direction,threshold)
        program=ResidualRepairProgram(record.relative_mode,record.relative_intensity,companion)
        if relative_program_id(program)!=record.relative_program_id:raise ValueError('Program hash mismatch')
        programs[record.relative_program_id]=program
    expected={str(row.quarter):str(row.candidate) for row in baseline.itertuples(index=False)}
    selected={q:(country,candidate,programs[program_id],int(count)) for country,q,candidate,program_id,count in selections}
    if set(selected)!=set(expected) or any(selected[q][1]!=expected[q] for q in expected):
        raise ValueError('Selection log and protected operation table do not match')

    def cached_history(frame,cfg,environment,out):
        # Independently check the first shadow quarter, whose account starts flat.
        quarter=history.quarter.min();view=study.make_quarter_view(frame,quarter)
        env={name:value[view.full_mask] for name,value in environment.items()}
        for candidate in ['original',*study.CANDIDATES]:
            signals=np.array([evaluate(f if candidate=='original' else study.canonical_expression(f,candidate,''),env) for f in cfg.factors])
            account=average_long_only_portfolios(view.full_frame,signals,cfg)
            value=study.compound(account.loc[account.index<=view.settled_frame.date.max(),'net_return'])
            saved=float(history[(history.quarter==quarter)&(history.candidate==candidate)]['return'].iloc[0])
            if not np.isclose(value,saved,rtol=1e-10,atol=1e-12):raise ValueError('Cached shadow does not match the current inputs')
        return history

    def selected_replay(country,inputs,prepared,operations,out,space,config):
        decisions=[];daily=[];ops=[];snapshot_rows=[]
        cfg=inputs['config'];market=args.market;data=prepared[market]
        previous_terminal=None
        for operation in operations.itertuples(index=False):
            q=str(operation.quarter);logged_country,candidate,program,count=selected[q]
            if country!=logged_country:raise ValueError('Wrong country in search record')
            snapshot=dest/'common_prefix_snapshots'/country/f'{q}.json.gz'
            payload=json.loads(gzip.decompress(snapshot.read_bytes()))
            states=[payload['states'][market][f] for f in cfg.factors]
            if previous_terminal is not None:
                for actual,saved in zip(previous_terminal,states):
                    if set(actual['positions'])!=set(saved['positions']):raise ValueError('State chain position mismatch')
                    if not np.isclose(actual['cash'],saved['cash'],atol=1e-12):raise ValueError('State chain cash mismatch')
                    if any(not np.isclose(actual['positions'][a],saved['positions'][a],atol=1e-12) for a in actual['positions']):
                        raise ValueError('State chain holding mismatch')
            incumbent=protected_atom(candidate)
            formulas=[f if incumbent is None else program.compile(incumbent,f) for f in cfg.factors]
            view=view_for(data,q);env={name:value[view.full_mask] for name,value in data['environment'].items()}
            signals=np.array([evaluate(formula,env) for formula in formulas])
            account=average_long_only_portfolios(view.full_frame,signals,cfg,initial_states=states,return_terminal_states=True)
            previous_terminal=account.attrs['terminal_states']
            d=pd.DataFrame(daily_rows(market,q,'residual_typed_gp',account));d['country']=country;daily.append(d)
            for f,formula in zip(cfg.factors,formulas):
                for policy,expression in [('market_state',f if candidate=='original' else study.canonical_expression(f,candidate,'')),('residual_typed_gp',formula)]:
                    decisions.append({'country':country,'market':market,'quarter':q,'policy':policy,'factor':f,'expression':expression,'candidate':candidate if policy=='market_state' else relative_program_id(program)})
            complexity={'nodes':1,'depth':1} if incumbent is None else program.compiled_complexity(incumbent)
            ops.append({'country':country,'quarter':q,'protected_candidate':candidate,'selected_relative_program_id':relative_program_id(program),
                'selected_mode':program.mode,'selected_intensity':program.intensity,'selected_expression_template':'A' if incumbent is None else program.compile(incumbent,'A'),
                'selected_nodes':complexity['nodes'],'selected_depth':complexity['depth'],'attempted_unique_programs':count,
                'recovery_source':'actual emitted GP selection; saved state chain verified'})
            snapshot_rows.append({'country':country,'quarter':q,'sha256':hashlib.sha256(snapshot.read_bytes()).hexdigest()})
            print('recovered selected account',market,q,flush=True)
        return {'decisions':pd.DataFrame(decisions),'online_daily':pd.concat(daily,ignore_index=True),
                'operations':pd.DataFrame(ops),'paired_cache':cache,'snapshots':pd.DataFrame(snapshot_rows)}

    study.candidate_evidence=cached_history
    study.run_country_online=selected_replay
    study.run_market(plan,args.market,directions,output)
    protocol=json.loads((dest/'protocol.json').read_text());protocol['recovery']={
        'search_log_sha256':hashlib.sha256(args.log.read_bytes()).hexdigest(),
        'selections_changed':False,'saved_state_chain_verified':True,
        'reason':'search completed; original final replay was stopped for excessive signal-array cache memory',
        'generation_trace':'not recovered; paired candidate labels and emitted selections retained'}
    save_json(dest/'protocol.json',protocol)

if __name__=='__main__':main()
