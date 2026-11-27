#!/usr/bin/env python3
"""Build the complete M6_q methods paper with XeLaTeX and frozen evidence.

No backtests or historical reports are overwritten. TeX auxiliary files live in /private/tmp.
Usage: .venv/bin/python possible_dir/m6_explained/build_paper.py
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import numpy as np
import pandas as pd
import pypdfium2 as pdfium

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
RESULTS=HERE/'results'
MARKETS=['sp500','nasdaq100','csi300','star50','sse50','csi1000']
NAMES=['标普500','纳斯达克100','沪深300','科创50','上证50','中证1000']
DIMS=['liq5','liq20','liq60','vol5','vol20','vol60']


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def tex(s):
    return str(s).replace('\\',r'\textbackslash{}').replace('&',r'\&').replace('%',r'\%').replace('_',r'\_').replace('#',r'\#')


def select(df,**kw):
    mask=np.ones(len(df),bool)
    for k,v in kw.items():mask&=(df[k]==v).to_numpy()
    return df.loc[mask]


def table_macro(name,header,rows,align,caption,label,notes=''):
    text='\\newcommand{\\'+name+'}{%\n\\begin{table}[htbp]\n\\centering\\small\n'
    text+=r'\caption{'+caption+'}'+r'\label{'+label+'}\n'+r'\begin{tabular}{'+align+'}\n\\toprule\n'
    text+=' & '.join(header)+r' \\'+'\n\\midrule\n'
    text+='\n'.join(' & '.join(map(str,row))+r' \\' for row in rows)
    text+='\n\\bottomrule\n\\end{tabular}\n'
    if notes:text+='\\par\\vspace{3pt}\\begin{minipage}{.96\\linewidth}\\footnotesize '+notes+'\\end{minipage}\n'
    text+='\\end{table}\n}\n'
    return text


def generate_tables():
    S=pd.read_csv(RESULTS/'summary.csv');P=pd.read_csv(RESULTS/'performance.csv')
    W=pd.read_csv(RESULTS/'weight_diagnostics.csv');R=pd.read_csv(RESULTS/'rank_preservation.csv');C=pd.read_csv(RESULTS/'style_correlations.csv')
    def stat(m,method='M6_q',ref='A',freq='M',period='all'):
        return select(S,market=m,method=method,reference=ref,frequency=freq,period=period).iloc[0]
    output=[];rows=[]
    weights=pd.read_csv(ROOT/'runs/v5_long/m6_q/weights.csv',parse_dates=['date'])
    for m,name in zip(MARKETS,NAMES):
        manifest=json.loads((ROOT/f'runs/m6_explained/{m}/manifest.json').read_text())
        d=weights[weights.market==m];nz=d.filter(regex='^w_').abs().sum(axis=1)>0
        rows.append([name,d.date.min().strftime('%Y-%m-%d'),d.loc[d.online,'date'].min().strftime('%Y-%m-%d'),d.loc[nz,'date'].min().strftime('%Y-%m-%d'),manifest['topk'],manifest['n_drop']])
    output.append(table_macro('MarketTable',['市场','影子历史起点','在线起点','首次非零季度权重','$K_m$','$D_m$'],rows,'lccc rr','市场、历史与交易规模','tab:markets',r'$K_m$按名义指数规模的20\%固定设置；$D_m=\lceil0.1K_m\rceil$。首次非零权重是计算结果，不是人为选择的起跑日。'))
    rows=[]
    for m,name in zip(MARKETS,NAMES):
        a,b,both=stat(m),stat(m,ref='B'),stat(m,ref='both')
        rows.append([name,f'{a.wins:.0f}/46',f'{a.win_rate*100:.1f}',f'{b.wins:.0f}/46',f'{b.win_rate*100:.1f}',f'{both.win_rate*100:.1f}',f'{a.mean_delta_pp:+.3f}',f'{b.mean_delta_pp:+.3f}'])
    output.append(table_macro('BaselineTable',['市场','胜A月数',r'胜A(\%)','胜B月数',r'胜B(\%)',r'同时胜(\%)',r'$\overline\Delta_A$',r'$\overline\Delta_B$'],rows,'lrrrrrrr',r'M6\_q的月度相对表现：2022年7月至2026年4月','tab:baseline',r'$\overline\Delta$单位为百分点/月，先按日平均41个因子收益，再复利到月。平局保留在胜率分母。均值与胜率不互相替代。'))
    rows=[]
    for m,name in zip(MARKETS,NAMES):
        a,b=stat(m),stat(m,ref='B');qa,qb=stat(m,freq='Q'),stat(m,ref='B',freq='Q')
        rows.append([name,f'{a.factors_winning_majority:.0f}/41',f'{b.factors_winning_majority:.0f}/41',f'{qa.wins:.0f}/15',f'{qb.wins:.0f}/15'])
    output.append(table_macro('BreadthTable',['市场','多数月份胜A的因子','多数月份胜B的因子','胜A季度数','胜B季度数'],rows,'lrrrr','因子覆盖与季度一致性','tab:breadth',r'因子覆盖要求单因子月胜率严格超过50\%。季度截至2026Q1，共15个；月度截至2026年4月，共46个，二者终点不同。因子之间不独立。'))
    rows=[]
    for m,name in zip(MARKETS,NAMES):
        m2=stat(m,method='M2_q',ref='B');m6minusm2=-stat(m,method='M2_q',ref='M6_q').mean_delta_pp
        rows.append([name,f'{m2.mean_delta_pp:+.3f}',f'{m6minusm2:+.3f}',f'{stat(m,ref="B").mean_delta_pp:+.3f}'])
    output.append(table_macro('BridgeTable',['市场',r'M2\_q$-$B',r'M6\_q$-$M2\_q',r'M6\_q$-$B'],rows,'lrrr','两维中间对照与六维增量（百分点/月）','tab:bridge',r'差额在月收益层面可加，但不是纯因果分解。M2\_q在2022年7月克隆M6\_q的现金与持仓，B维持自身连续历史；B到M2\_q还同时改变信号、截面修复函数和组合规则。'))
    labels={'M2_q':'仅20日两维','liq_only_q':'仅流动性三维','vol_only_q':'仅波动率三维','winner_q':'只保留最强一维','equal_sign_q':'方向等权','reverse_q':'全部反向','static_pre2022':'冻结历史平均配方','static_direction_q':'历史方向＋当前强度','monthly':'每月更新','weekly':'每周更新','daily':'每日更新','lookback63_q':'63日观察期','lookback252_q':'252日观察期','strength_half':r'$\lambda=0.25$','strength_double':r'$\lambda=1.00$','shrink25_static':r'向历史配方收缩25\%','observed_only_q':'缺失影子值不填零'}
    rows=[[label]+[f'{stat(m,method=method,ref="M6_q").mean_delta_pp:+.3f}' for m in MARKETS] for method,label in labels.items()]
    output.append(table_macro('AblationTable',['干预','标普','纳指','沪深300','科创50','上证50','中证1000'],rows,'lrrrrrr',r'全部预设干预相对M6\_q的平均月净收益差（百分点）','tab:ablation',r'正数表示替代规则更好。主设定为3个月分块bootstrap并校正102项比较；没有任何一项同时区间排除0。此表主要提供描述性机制证据。'))
    rows=[]
    for m,name in zip(MARKETS,NAMES):
        rr=select(R,market=m).mean(numeric_only=True);ww=select(W,market=m,method='M6_q').iloc[0];cc=select(C,market=m).iloc[0]
        rows.append([name,f'{rr.spearman:.4f}',f'{rr.ideal_top_overlap*100:.1f}',f'{rr.actual_name_overlap*100:.1f}',f'{cc.effective_dimension:.2f}',f'{ww.l1_saturated_fraction*100:.1f}'])
    output.append(table_macro('MechanismTable',['市场','秩相关',r'目标重合(\%)',r'持仓重合(\%)','有效维数',r'$G=1$(\%)'],rows,'lrrrrr','排序保留、风格冗余与归一化饱和','tab:mechanism',r'前三列按月首日采样后在时间与因子间平均；目标重合以固定$K_m$计，持仓重合以M6\_q实际持仓只数计。有效维数是特征相关矩阵的谱统计，不是独立收益赌注数量。$G=1$按全部评估交易日计算。'))
    rows=[]
    for m,name in zip(MARKETS,NAMES):
        row=select(P,market=m,method='M6_q').iloc[0]
        rows.append([name,f'{row.cagr*100:.2f}',f'{row.annual_vol*100:.2f}',f'{row.max_drawdown*100:.2f}',f'{row.worst_month*100:.2f}'])
    output.append(table_macro('RiskTable',['市场',r'年化净收益(\%)',r'年化波动(\%)',r'最大回撤(\%)',r'最差月(\%)'],rows,'lrrrr',r'M6\_q的绝对风险与收益：与月度主窗口一致','tab:risk',r'年化收益按实际日历跨度，年化波动采用252交易日；最大回撤在期初净值1上计算。不包含未完成的2026年5月。'))
    day=pd.Timestamp('2023-04-03');signals=pd.read_parquet(ROOT/'runs/m6_explained/csi300/signals.parquet');row=signals.loc[day]
    raw=row[['quarter_'+k for k in DIMS]].to_numpy(float);den=max(1.,abs(raw).sum());u=raw/den
    rows=[[tex(k),f'{row["mean_"+k]*10000:+.4f}',f'{row["scale_"+k]*10000:.4f}',f'{raw[j]:+.6f}',f'{u[j]:+.6f}'] for j,k in enumerate(DIMS)]
    output.append(table_macro('ExampleWeights',['维度','$m$（bp/日）','$q$（bp/日）','$w$','$u$'],rows,'lrrrr','真实权重算例：沪深300，2023年4月3日','tab:exampleweights',f'六个原始系数的绝对值和为{den:.6f}；该日为季度首个交易日，故表中日权重直接成为该季度的冻结权重。'))
    base=ROOT/'runs/v23_rank_quality/cache/csi300';meta=json.loads((base/'manifest.json').read_text());frame=pd.read_parquet(base/'frame.parquet')
    idx=np.flatnonzero((frame.date==day)&frame.eligible);A=np.load(base/'ranks.npy',mmap_mode='r')[meta['factor_names'].index('ROC5'),idx];g=np.load(base/'tilts.npy',mmap_mode='r')[1,idx]
    d=pd.DataFrame({'asset':frame.iloc[idx].asset.to_numpy(),'A':A,'g':g,'score':A*(1+.5*g)})
    d['old']=d.A.rank(method='first',ascending=False).astype(int);d['new']=d.score.rank(method='first',ascending=False).astype(int)
    selected=pd.concat([d[(d.old>=45)&(d.old<=60)&(d.new>60)].sort_values('old').head(3),d[(d.old>60)&(d.new<=60)].sort_values('old').head(3)])
    rows=[[tex(x.asset),f'{x.A:.6f}',f'{x.g:+.6f}',f'{x.score:.6f}',x.old,x.new] for x in selected.itertuples(index=False)]
    output.append(table_macro('ExampleStocks',['股票代码','$A$','$g$','$S$','原排名','新排名'],rows,'lrrrrr','同日ROC5因子的真实截面排序变化','tab:examplestocks',r'当日合格股票300只，目标$K_m=60$。表格只说明分数及理想名单变化，不表示所有跨线股票都能在当日完成买卖；仍受$D_m=6$及可交易性约束。'))
    return '\n'.join(output),{'weight_example_denominator':den,'weight_example_raw':dict(zip(DIMS,raw.tolist())),
        'weight_example_effective':dict(zip(DIMS,u.tolist())),'stock_examples':selected.to_dict('records')}


def main():
    audit=json.loads((RESULTS/'analysis_audit.json').read_text())
    assert audit['analysis_script_sha256']==sha(HERE/'analyze.py')
    assert all(sha(RESULTS/k)==v for k,v in audit['output_sha256'].items())
    for market in MARKETS:
        assert sha(ROOT/f'runs/m6_explained/{market}/manifest.json')==audit['replay_manifests'][market]
    csi_manifest=json.loads((ROOT/'runs/m6_explained/csi300/manifest.json').read_text())
    assert sha(ROOT/'runs/m6_explained/csi300/signals.parquet')==csi_manifest['outputs']['signals.parquet']
    cache=ROOT/'runs/v23_rank_quality/cache/csi300'
    cache_meta=json.loads((cache/'manifest.json').read_text())
    assert all(sha(cache/k)==cache_meta['outputs'][k] for k in ['frame.parquet','ranks.npy','tilts.npy'])
    inputs=[HERE/'paper.tex',HERE/'build_paper.py',HERE/'protocol.json',RESULTS/'analysis_audit.json',
        *[RESULTS/k for k in audit['output_sha256']],HERE.parent/'v5_long/momentum.py',HERE.parent/'v5_long/train.py',
        HERE.parent/'v5_long/style_model.py',HERE.parent/'v5_long/raw_features.py',HERE.parent/'v5_long/shadow.py',
        HERE.parent/'b_ml_v2/raw_features.py',HERE.parent/'b_ml_v2/shadow.py',
        ROOT/'src/factor_repair/research_data.py',ROOT/'src/factor_repair/execution.py',ROOT/'src/factor_repair/evaluation.py',
        HERE.parent/'v23_rank_quality/research_engine.py',ROOT/'configs/factor_repair_us.json',
        ROOT/'runs/unified_six_markets/factor_directions.json',ROOT/'runs/v5_long/m6_q/weights.csv',
        ROOT/'runs/m6_explained/csi300/signals.parquet',*[cache/k for k in ['frame.parquet','ranks.npy','tilts.npy','manifest.json']],
        ROOT/'scripts/run_unified_study.py',ROOT/'configs/unified_benchmark.json',ROOT/'runs/v5_long/m6_q/settings.json',
        *[ROOT/f'runs/m6_explained/{m}/manifest.json' for m in MARKETS],
        *[RESULTS/x for x in ['01_机制流程.png','02_真实权重计算.png','05_相对净值路径.png','07_六维并不独立.png']]]
    hashes={str(p.relative_to(ROOT)):sha(p) for p in inputs}
    tables,example=generate_tables()
    build=Path(tempfile.mkdtemp(prefix='m6_q_paper_',dir='/private/tmp'))
    source=(HERE/'paper.tex').read_text().replace(r'\input{paper_tables.tex}',tables)
    assert r'\input{paper_tables.tex}' not in source
    (build/'m6_q_paper.tex').write_text(source)
    engine=shutil.which('xelatex');assert engine,'XeLaTeX required'
    for iteration in range(3):
        command=[engine,'-no-shell-escape','-interaction=nonstopmode','-halt-on-error','-file-line-error','-output-directory',str(build),str(build/'m6_q_paper.tex')]
        result=subprocess.run(command,cwd=HERE,capture_output=True,text=True)
        (build/f'compile_{iteration+1}.txt').write_text(result.stdout+result.stderr)
        if result.returncode:
            print((result.stdout+result.stderr)[-10000:]);raise SystemExit(result.returncode)
    log=(build/'m6_q_paper.log').read_text(errors='replace')
    problems=[line for line in log.splitlines() if re.search(r'Overfull|Missing character|undefined|multiply defined|LaTeX Error|Package .* Error',line)]
    print('Typesetting diagnostics:',json.dumps(problems,ensure_ascii=False))
    if problems:raise RuntimeError(f'Fix typesetting diagnostics before delivery: {build}')
    pdf=pdfium.PdfDocument(build/'m6_q_paper.pdf');text='\n'.join(p.get_textpage().get_text_range() for p in pdf)
    assert len(pdf)>=12
    for phrase in ['影子账户','伪代码','信息','126','250','M2','参考文献','局限','2023']:
        assert phrase in text,phrase
    overflow=[]
    for n,page in enumerate(pdf):
        w,h=page.get_size();tp=page.get_textpage()
        for j in range(tp.count_chars()):
            l,b,rr,t=tp.get_charbox(j)
            if l<-.5 or b<-.5 or rr>w+.5 or t>h+.5:overflow.append((n+1,j,l,b,rr,t))
    assert not overflow,overflow[:10]
    assert all(sha(ROOT/p)==v for p,v in hashes.items()),'An input changed during publication'
    output=RESULTS/'M6_q_方法论文.pdf';shutil.copyfile(build/'m6_q_paper.pdf',output)
    data={'title':'M6_q：基于多尺度修复收益动量的季度因子修复方法','created':'2026-11-10',
        'status':'complete','pages':len(pdf),'extracted_text_characters':len(text),'source_hashes':hashes,
        'pdf_sha256':sha(output),'tex_sha256':sha(HERE/'paper.tex'),'build_directory':str(build),
        'tex_engine':engine,'compile_passes':3,'typesetting_diagnostics':problems,'pdf_text_outside_page':0,
        'empirical_results':'existing verified replay; no new strategy selected or refitted',
        'example':example}
    (RESULTS/'paper_manifest.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    (build/'extracted_text.txt').write_text(text)
    print('COMPLETE',str(output),'pages',len(pdf),'characters',len(text),'build',build,flush=True)


if __name__=='__main__':main()
