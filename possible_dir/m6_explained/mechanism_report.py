#!/usr/bin/env python3
"""Plain-language illustrated M6 profit-mechanism report,with no equation-heavy exposition."""
from __future__ import annotations
import json
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/quantaleph-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import mechanism_replay as m
import mechanism_analyze as a
existing_report=m.r.c.module('m6_existing_report_for_layout',m.HERE/'report.py')
wrap=existing_report.wrap

OUT=a.OUT;MARKETS=m.P['markets'];MN=dict(zip(MARKETS,['标普500','纳斯达克100','沪深300','科创50','上证50','中证1000']))
COLORS=['#387ba7','#e2a14c','#6b4fa1']
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','svg.hashsalt':'m6mechanism20261111'})


def read(name):return pd.read_csv(OUT/(name+'.csv'))


def pick(df,**kw):
    use=np.ones(len(df),bool)
    for k,v in kw.items():use&=(df[k]==v).to_numpy()
    return df.loc[use]


def heat(values,rows,columns,title,subtitle,name,fmt='{:+.3f}',limit=None,figsize=None):
    v=np.asarray(values,float);lim=limit or max(.01,float(np.nanmax(abs(v))))
    fig,ax=plt.subplots(figsize=figsize or (12,max(4,len(rows)*.48+1.7)))
    ax.imshow(v,aspect='auto',cmap='RdBu',vmin=-lim,vmax=lim)
    ax.set_yticks(np.arange(len(rows)),rows,fontsize=10.5);ax.set_xticks(np.arange(len(columns)),columns,fontsize=11)
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):ax.text(j,i,fmt.format(v[i,j]),ha='center',va='center',fontsize=10.5,color='white' if abs(v[i,j])>.65*lim else '#183343')
    ax.tick_params(length=0)
    fig.suptitle(title,fontsize=19,fontweight='bold',y=.98)
    fig.text(.5,.025,subtitle,ha='center',fontsize=10,color='#526171')
    fig.tight_layout(rect=(0,.07,1,.92));save(fig,name);return fig


def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=170,bbox_inches='tight')
    fig.savefig(OUT/(name+'.svg'),bbox_inches='tight',metadata={'Date':None})


class Book:
    def __init__(self):
        self.path=OUT/'M6_q_为什么比B赚钱_机制调研.pdf';self.pdf=PdfPages(self.path);self.n=0;self.text=[]
    def footer(self,fig):
        self.n+=1;fig.text(.045,.025,'QuantAleph · 2026-11-11 · 机制对照研究 · 仅使用已有历史',fontsize=8,color='#687987')
        fig.text(.95,.025,str(self.n),fontsize=9,ha='right',color='#687987')
    def textpage(self,title,paragraphs):
        fig=plt.figure(figsize=(11.7,8.3));fig.text(.055,.92,title,fontsize=22,weight='bold',color='#183743')
        y=.84
        for text in paragraphs:
            txt=wrap(text,124);n=txt.count('\n')+1
            fig.text(.055,y,txt,va='top',fontsize=11.5,linespacing=1.45,color='#253b48')
            y-=n*.028+.023
        assert y>.055,(title,y)
        self.footer(fig);self.pdf.savefig(fig);plt.close(fig)
        self.text.extend([title,'',*paragraphs,''])
    def figure(self,name,title,caption):
        fig=plt.figure(figsize=(11.7,8.3));fig.text(.05,.94,title,fontsize=20,fontweight='bold',color='#183743')
        ax=fig.add_axes([.035,.21,.93,.67]);ax.imshow(plt.imread(OUT/(name+'.png')));ax.axis('off')
        fig.text(.05,.16,wrap(caption,140),va='top',fontsize=10.6,linespacing=1.45,color='#253b48')
        self.footer(fig);self.pdf.savefig(fig);plt.close(fig);self.text.extend([title,caption,''])
    def close(self):self.pdf.close();(OUT/'完整说明.txt').write_text('\n'.join(self.text)+'\n')


def build_figures():
    S=read('summary');W=read('window_attribution');B=read('bridge');F=read('factorial')
    def delta(method,reference='B',period='common46'):
        return pick(S,method=method,reference=reference,period=period).set_index('market').mean_pp.reindex(MARKETS).to_numpy()
    def window(component,normalization='native',period='common46'):
        return pick(W,component=component,normalization=normalization,period=period).set_index('market').mean_pp.reindex(MARKETS).to_numpy()
    # Exact arithmetic monthly bridge;positive and negative components stacked separately.
    fig,axes=plt.subplots(1,2,figsize=(15,5.8),sharey=True)
    for ax,period,label in zip(axes,['all_complete','common46'],['2020年起至2026年4月的完整月份','共同近期窗口：2022年7月—2026年4月']):
        parts=[delta('M2_q',period=period),window('phi5',period=period),window('phi60',period=period)]
        pos=np.zeros(6);neg=np.zeros(6)
        for values,color,name in zip(parts,COLORS,['只用20日，但换成M6做法','加入5日的平均边际贡献','加入60日的平均边际贡献']):
            bottom=np.where(values>=0,pos,neg);ax.bar(np.arange(6),values,bottom=bottom,color=color,label=name,width=.62)
            pos+=np.maximum(values,0);neg+=np.minimum(values,0)
        total=delta('M6_q',period=period);ax.scatter(np.arange(6),total,color='#183743',marker='D',s=30,zorder=3,label='M6 相对 B 总增益')
        for j,v in enumerate(total):ax.text(j,max(pos[j],v)+.015,f'{v:+.3f}',ha='center',fontsize=10)
        ax.axhline(0,color='#7e8b94',lw=.8);ax.set_xticks(np.arange(6),[MN[k] for k in MARKETS],rotation=25,ha='right')
        ax.set_title(label,fontsize=13);ax.grid(axis='y',alpha=.2);ax.margins(y=.18)
    axes[0].set_ylabel('平均每月净收益增量（百分点）')
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,.005),fontsize=10)
    fig.suptitle('M6 相比 B 的增益，先拆成三部分',fontsize=20,weight='bold',y=.99)
    fig.tight_layout(rect=(0,.16,1,.91));save(fig,'01_收益三分解');plt.close(fig)
    bridge_labels=['分组乘分 → 连续乘分（同端点）','连续乘分的相对强度提高','统一影子账户历史起点','完整两季度 → 126日日均对A','对A判断 → 高低修复收益差','原始收益差 → 历史尺度归一化','单一满力度 → M2的实际力度','单一方向 → 两维混合']
    bridge_values=np.array([pick(B,period='common46',to=k).set_index('market').mean_pp.reindex(MARKETS).to_numpy() for k in a.BRIDGE[1:]])
    fig=heat(bridge_values,bridge_labels,[MN[k] for k in MARKETS],'把 B 变成 M2：究竟哪一步贡献收益？','单位：百分点/月；2022年7月—2026年4月。按固定顺序逐步改变，贡献随顺序可能变化。','02_B到M2拆解');plt.close(fig)
    subset=[('W5','只用5日'),('M2_q','只用20日'),('W60','只用60日'),('W5_20','5日＋20日'),('W20_60','20日＋60日'),('W5_60','5日＋60日'),('M6_q','5日＋20日＋60日')]
    vals=np.array([delta(k) for k,_ in subset]);fig=heat(vals,[l for _,l in subset],[MN[k] for k in MARKETS],
        '单独用、两两混合、三个窗口都用','各窗口均含流动性和波动率两类属性；数值为相对 B 的百分点/月。','03_所有窗口组合');plt.close(fig)
    mix=[];mixnames=[]
    for dims,title in [('two','仅20日两维'),('six','全部六维')]:
        for shape,sh in [('continuous','连续乘分'),('binary','二元乘分')]:
            mix.append(pick(F,period='common46',dimensions=dims,shape=shape).set_index('market').mix_gain_pp.reindex(MARKETS).to_numpy())
            mixnames.append(title+'／'+sh)
    fig=heat(mix,mixnames,[MN[k] for k in MARKETS],'混合多个方向，一定比只选最强方向好吗？',
        '正数：混合更好；负数：只选一个更好。总系数力度相同，单位：百分点/月。','04_混合的作用');plt.close(fig)
    vals=np.array([-delta('drop_'+dim,'M6_q') for dim in m.DIMS])
    fig=heat(vals,['删掉 '+k for k in m.DIMS],[MN[k] for k in MARKETS],'六个维度中，少了谁会受损？',
        '正数：保留该维度更好；负数：删掉后更好。其余维度重分配至同总系数力度，非独立可加贡献。','05_逐维删除');plt.close(fig)
    fig=heat(np.array([delta('single_'+dim,'M6_q') for dim in m.DIMS]),m.DIMS,[MN[k] for k in MARKETS],
        '固定只用一种属性，是否已能超过六维混合？',
        '正数：单维更好；方向仍按历史修复收益更新，总系数力度匹配M6。全部单维均展示，未事后选择。','13_单维与混合');plt.close(fig)
    periods=['early','middle','2025Q3','late'];titles=['2022年7月前','2022年7月—2025年6月','2025Q3','2025年10月—2026年4月']
    fig,axes=plt.subplots(3,2,figsize=(13,10))
    for ax,market in zip(axes.flat,MARKETS):
        pos=np.zeros(4);neg=np.zeros(4)
        components=[]
        for p in periods:
            base=pick(S,method='M2_q',reference='B',period=p,market=market).mean_pp.iloc[0]
            add=pick(W,normalization='native',period=p,market=market).set_index('component').mean_pp
            components.append([base,add.phi5,add.phi60])
        for vals,color,label in zip(np.array(components).T,COLORS,['20日M6做法','加5日','加60日']):
            ax.bar(np.arange(4),vals,bottom=np.where(vals>=0,pos,neg),color=color,label=label)
            pos+=np.maximum(vals,0);neg+=np.minimum(vals,0)
        ax.scatter(np.arange(4),np.array(components).sum(axis=1),marker='D',color='#183743',s=25,zorder=3)
        ax.set_xticks(np.arange(4),['前期','中期','2025Q3','后期']);ax.axhline(0,color='#999',lw=.8)
        ax.set_title(MN[market],loc='left',weight='bold');ax.grid(axis='y',alpha=.2)
    fig.suptitle('同一个收益机制，能否跨时期成立？',fontsize=20,weight='bold',y=.99)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,ncol=3,loc='upper center',bbox_to_anchor=(.5,.96),frameon=False)
    fig.supylabel('平均月净收益增量（百分点）')
    fig.text(.5,.015,'前期：截至2022年6月；中期：2022年7月—2025年6月；后期：2025年10月—2026年4月。黑点为总增益。',ha='center',fontsize=10)
    fig.tight_layout(rect=(.025,.04,1,.92));save(fig,'06_不同时期');plt.close(fig)
    # Factor and time breadth:counts explicitly labeled rather than implying independence.
    fig,axes=plt.subplots(1,2,figsize=(13,5.3))
    n=np.arange(6);width=.34
    for ax,col,title,scale in [(axes[0],'factors_majority_months','多数月份胜过 B 的因子数',1),(axes[1],'win_rate','组合胜过 B 的月胜率',100)]:
        for shift,key,label,color in [(-width/2,'M2_q','M2（仅20日）','#387ba7'),(width/2,'M6_q','M6（全部窗口）','#6b4fa1')]:
            v=pick(S,method=key,reference='B',period='common46').set_index('market')[col].reindex(MARKETS).to_numpy()*scale
            ax.bar(n+shift,v,width,color=color,label=label)
            for j,y in enumerate(v):ax.text(j+shift,y+.7,f'{y:.0f}' if scale==1 else f'{y:.1f}%',ha='center',fontsize=8.5)
        ax.set_xticks(n,[MN[k] for k in MARKETS],rotation=25,ha='right');ax.set_title(title,fontsize=13);ax.grid(axis='y',alpha=.2)
        ax.set_ylim(0,46 if scale==1 else 100);ax.axhline(20.5 if scale==1 else 50,color='#999',ls=':',lw=1)
    axes[0].legend(frameon=False);fig.suptitle('收益是否覆盖多数因子和多数月份？',fontsize=20,weight='bold',y=.99)
    fig.tight_layout(rect=(0,0,1,.92));save(fig,'07_因子与时间覆盖');plt.close(fig)
    old=pd.read_csv(m.HERE/'results/summary.csv')
    old=old[(old.frequency=='M')&(old.period=='all')&(old.reference=='M6_q')]
    controls=[('static_pre2022','冻结历史平均配方'),('static_direction_q','历史固定配方＋当期力度'),('monthly','改为每月更新'),('daily','改为每天更新'),
              ('lookback63_q','方向证据改看63日'),('lookback252_q','方向证据改看252日'),('strength_half','乘分力度减半')]
    vals=np.array([-old[old.method==k].set_index('market').mean_delta_pp.reindex(MARKETS).to_numpy() for k,_ in controls])
    fig=heat(vals,[label for _,label in controls],[MN[k] for k in MARKETS],'动态方向、证据长度与更新节奏是否重要？',
        '正数：原版 M6 更好。复用此前同持仓起步实验，2022年7月激活；单位：百分点/月，不能直接并入本轮桥接。','08_已有控制实验');plt.close(fig)
    Q=read('stock_group_pnl');fig,ax=plt.subplots(figsize=(12,5.2));pos=np.zeros(6);neg=np.zeros(6)
    names=['低成交额／低波动','低成交额／高波动','高成交额／低波动','高成交额／高波动','未分类／非成分','费用差']
    for group,label,color in zip(['0','1','2','3','4','fees'],names,['#4d799e','#88b8c9','#b698cc','#e5b46b','#a8acb4','#c55f63']):
        v=pick(Q,period='common46',group=group).set_index('market').mean_month_pp.reindex(MARKETS).fillna(0).to_numpy()
        ax.bar(np.arange(6),v,bottom=np.where(v>=0,pos,neg),color=color,label=label);pos+=np.maximum(v,0);neg+=np.minimum(v,0)
    ax.scatter(np.arange(6),delta('M6_q'),color='#183743',marker='D',s=35,zorder=3)
    ax.set_xticks(np.arange(6),[MN[k] for k in MARKETS]);ax.axhline(0,color='#999',lw=.8);ax.set_ylabel('平均月净收益差的精确贡献（百分点）');ax.grid(axis='y',alpha=.2)
    fig.suptitle('实际多赚的钱，来自哪些持仓？',fontsize=20,weight='bold',y=.99)
    fig.legend(loc='lower center',ncol=3,frameon=False,fontsize=9.5,bbox_to_anchor=(.5,0))
    fig.tight_layout(rect=(0,.16,1,.91));save(fig,'09_实际持仓收益归因');plt.close(fig)
    # All alternatives are displayed,not only successful historical trials.
    alternatives=[k for k in m.ORDINARY if k not in ['A','B','M6_q']]
    fig=heat(np.array([delta(k,'M6_q') for k in alternatives]),alternatives,[MN[k] for k in MARKETS],
        '全部连续账户对照：相对 M6 的平均月收益','正数表示替代规则更好；全部预设对照均展示，未据此选择策略。单位：百分点/月。','附录_全部对照',figsize=(13,20));plt.close(fig)
    # Two-by-two follow-up explicitly identified as explanatory,not primary inference.
    extra=[]
    for market in MARKETS:
        folder=m.OUT/'strength_check'/market;manifest=json.loads((folder/'manifest.json').read_text())
        assert manifest['baseline_error']<2e-11
        assert all(m.r.c.sha(folder/k)==v for k,v in manifest['outputs'].items())
        d=pd.read_parquet(folder/'daily.parquet').pivot(index='date',columns='method',values='net_return')
        x=a.month_returns(d,market);x=x.loc[a.mask(x.index,'common46')]
        extra.append([float((x[k]-x.B).mean()*100) for k in ['B_ramp','B_strong_binary','B_cont']])
    follow=pd.DataFrame(extra,index=MARKETS,columns=['same_contrast_ramp','same_binary_stronger','continuous_stronger'])
    follow.to_csv(OUT/'followup_strength.csv',index_label='market')
    fig=heat(follow.to_numpy().T,['仅把二元变连续（端点比1.5）','仅把端点比由1.5提高到3（二元）','连续＋端点比提高到3'],[MN[k] for k in MARKETS],
        '保持 B 的选择不变：形状和强度分别有多大作用？','后续解释性2×2对照；相同初始现金与交易规则，单位：相对 B 的百分点/月。','10_B强度交叉检查');plt.close(fig)
    matched=np.array([window(component,norm) for norm in ['native','matched_G'] for component in ['phi5','phi60']])
    fig=heat(matched,['原生力度：加5日','原生力度：加60日','相同总系数力度：加5日','相同总系数力度：加60日'],
        [MN[k] for k in MARKETS],'增加窗口的作用，是否只是改变了总力度？',
        '匹配的总力度取自六维M6，仍借用了六维信息；同系数力度不等于同股票倾斜幅度或同风险。单位：百分点/月。','11_同力度窗口检验');plt.close(fig)
    # Pure 20-day follow-up: fixed L1=1 without borrowing any 5/60-day signal.
    pure=[]
    for market in MARKETS:
        folder=m.OUT/'m2_strength'/market;manifest=json.loads((folder/'manifest.json').read_text())
        assert manifest['baseline_error']<2e-11 and manifest['max_exit_excess']==0
        assert all(m.r.c.sha(folder/k)==v for k,v in manifest['outputs'].items())
        assert all(m.r.c.sha(m.ROOT/k)==v for k,v in manifest['sources'].items())
        d=pd.read_parquet(folder/'daily.parquet').pivot(index='date',columns='method',values='net_return')
        ref=pd.read_parquet(m.OUT/market/'daily.parquet');d['B']=ref[ref.method=='B'].set_index('date').net_return
        x=a.month_returns(d,market)
        for period in ['all_complete','common46','through2025','2025Q3']:
            z=x.loc[a.mask(x.index,period)]
            pure.append({'market':market,'period':period,'months':len(z),
                **{k+'_minus_B_pp':float((z[k]-z.B).mean()*100) for k in ['M2_q','M2_full','M6_q']},
                'M6_minus_M2_full_pp':float((z.M6_q-z.M2_full).mean()*100)})
    pure=pd.DataFrame(pure);pure.to_csv(OUT/'followup_m2_strength.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(15,5.7),sharey=True)
    for ax,period,title in zip(axes,['all_complete','common46'],['2020年起的全部完整月份','2022年7月—2026年4月（46个月）']):
        z=pick(pure,period=period).set_index('market').reindex(MARKETS)
        for shift,method,label,color in [(-.24,'M2_q','仅20日：原生力度','#8bb8cf'),(0,'M2_full','仅20日：固定满力度','#2f6f99'),(.24,'M6_q','六维 M6：原版','#6b4fa1')]:
            vals=z[method+'_minus_B_pp'].to_numpy();ax.bar(np.arange(6)+shift,vals,width=.23,label=label,color=color)
        ax.axhline(0,color='#999',lw=.8);ax.set_xticks(np.arange(6),[MN[k] for k in MARKETS],rotation=25,ha='right')
        ax.set_title(title,fontsize=13);ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('相对 B 的平均月净收益增量（百分点）')
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,.005))
    fig.suptitle('完全不用5日、60日信息，只提高两维力度会怎样？',fontsize=20,weight='bold',y=.99)
    fig.tight_layout(rect=(0,.14,1,.91));save(fig,'14_纯20日强度检验');plt.close(fig)
    pred=read('shadow_prediction');fig,axes=plt.subplots(1,2,figsize=(15,5.8))
    for ax,col,title in zip(axes,['sign_hit_rate','spearman'],['当季方向命中率','季度信号强弱与随后收益差的秩相关']):
        v=pred.pivot(index='dimension',columns='market',values=col).reindex(index=m.DIMS,columns=MARKETS).to_numpy()
        ax.imshow(v,aspect='auto',cmap='RdBu',vmin=0 if col=='sign_hit_rate' else -1,vmax=1)
        ax.set_yticks(np.arange(6),m.DIMS);ax.set_xticks(np.arange(6),[MN[k] for k in MARKETS],rotation=25,ha='right')
        ax.set_title(title,fontsize=13);ax.tick_params(length=0)
        for i in range(6):
            for j in range(6):
                label=f'{v[i,j]:.0%}' if col=='sign_hit_rate' else f'{v[i,j]:+.2f}'
                centered=v[i,j]*2-1 if col=='sign_hit_rate' else v[i,j]
                ax.text(j,i,label,ha='center',va='center',fontsize=10,color='white' if abs(centered)>.65 else '#183343')
    fig.suptitle('六个信号是否真的预测了随后一个季度？',fontsize=20,weight='bold',y=.99)
    fig.text(.5,.015,'2022Q3—2026Q1，共15季；目标为高侧减低侧影子账户日收益差的季度加总，不是实际组合收益。',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.06,1,.91));save(fig,'15_方向信号事后诊断');plt.close(fig)
    R=read('quarter_branches');q=R[R.quarter.between('2022Q3','2026Q1')]
    rows=[];labels=[]
    for method in ['B_ramp','B_cont','M2_q','M6_q']:
        for col,label in [('continuous_minus_B_pp','连续持仓'),('branch_minus_B_pp','每季从B持仓分支')]:
            rows.append(q[q.method==method].groupby('market')[col].mean().reindex(MARKETS).to_numpy());labels.append(method+'／'+label)
    fig=heat(rows,labels,[MN[k] for k in MARKETS],'优势来自当季决策，还是此前持仓积累？',
        '单位：百分点/季度；2022Q3—2026Q1。分支只在当季内有效，不能跨季度复利成可交易策略。','12_相同持仓起步');plt.close(fig)
    ci=pick(read('inference'),block_months=3);fig,axes=plt.subplots(3,2,figsize=(14,12))
    labels=['M6相对B','M2相对B','额外窗口合计','加入5日','加入60日','六维混合','B连续化','B连续形状下增大力度']
    for ax,market in zip(axes.flat,MARKETS):
        z=ci[ci.market==market].set_index('contrast').reindex(a.CONTRASTS)
        for j,row in enumerate(z.itertuples()):
            ax.plot([row.sim_low,row.sim_high],[j,j],color='#b5c5ce',lw=3)
            ax.plot([row.ci_low,row.ci_high],[j,j],color='#387ba7',lw=4)
            ax.plot(row.mean_pp,j,'o',color='#162e3b',ms=4)
        ax.axvline(0,color='#a25858',ls='--',lw=1);ax.set_yticks(np.arange(8),labels,fontsize=9);ax.invert_yaxis()
        ax.set_title(MN[market],loc='left',weight='bold');ax.grid(axis='x',alpha=.18);ax.set_xlabel('平均月收益增量（百分点）',fontsize=10)
    fig.suptitle('主要机制的统计区间：很多小差异仍不确定',fontsize=20,weight='bold',y=.99)
    fig.text(.5,.958,'深蓝：单项95%区间；浅色：48项同时校正区间。46个月，3个月区组重采样。',ha='center',fontsize=11)
    fig.tight_layout(rect=(0,0,1,.935));save(fig,'附录_主要机制统计区间');plt.close(fig)
    return S,W,B,F,follow


def main():
    audit=json.loads((OUT/'analysis_audit.json').read_text())
    assert audit['script_sha256']==m.r.c.sha(Path(a.__file__))
    assert all(m.r.c.sha(OUT/k)==v for k,v in audit['outputs'].items())
    S,W,B,F,follow=build_figures()
    summary=pick(S,method='M6_q',reference='B',period='common46').set_index('market').reindex(MARKETS)
    means=summary.mean_pp;win=summary.win_rate
    answer=[]
    for period in ['all_complete','common46']:
        for market in MARKETS:
            total=pick(S,method='M6_q',reference='B',period=period,market=market).iloc[0]
            base=pick(S,method='M2_q',reference='B',period=period,market=market).mean_pp.iloc[0]
            window=pick(W,normalization='native',period=period,market=market).set_index('component').mean_pp
            answer.append({'market':market,'period':period,'months':int(total.n),'M6_minus_B_pp':total.mean_pp,
                'M2_minus_B_pp':base,'add5_pp':window.phi5,'add60_pp':window.phi60,'window_interaction_pp':window.interaction,
                'M6_month_win_vs_B':total.win_rate,'factors_majority_months':int(total.factors_majority_months)})
    ans=pd.DataFrame(answer);ans.to_csv(OUT/'main_answer.csv',index=False)
    avg=ans.groupby('period')[['M6_minus_B_pp','M2_minus_B_pp','add5_pp','add60_pp']].mean()
    book=Book()
    book.textpage('M6 为什么比 B 更好：答案不只有“六个动量”',[
        '本次讨论的是 M6_q 相对 B 多赚了多少，或少亏了多少。并非六个市场都绝对赚钱，也不是证明它在每个市场都胜过原始因子 A。',
        f'在共同的46个月里，六市场等权平均：M6 相对 B 每月增加 {avg.loc["common46","M6_minus_B_pp"]:+.3f} 个百分点。其中只保留20日、改用M6做法贡献 {avg.loc["common46","M2_minus_B_pp"]:+.3f}；加入5日贡献 {avg.loc["common46","add5_pp"]:+.3f}；加入60日贡献 {avg.loc["common46","add60_pp"]:+.3f}。',
        f'换成2020年起的全部完整月份，三部分分别为 {avg.loc["all_complete","M2_minus_B_pp"]:+.3f}、{avg.loc["all_complete","add5_pp"]:+.3f}、{avg.loc["all_complete","add60_pp"]:+.3f} 个百分点/月。这些比例依赖时期和市场，不能永久概括成“一半来自混合、一半来自更多维度”。',
        '关键发现：美股中，现有20日维度换一种判断和组合方式，已解释大部分近期增益。沪深300原先看似属于额外窗口的收益，很大部分与总力度提高有关；上证50的60日、中证1000的5日，在匹配力度后仍有增益。',
        '最关键的补充：完全不用5日、60日信息，只将两个20日维度归一化至固定满力度。沪深300相对B增益从每月0.111提高到0.157个百分点，接近M6的0.168；科创50两维版还更好。因此，增加维度带来的“信息”与“力度变化”必须区分。',
        '另一个容易忽略的变化：B 把一半股票乘1.5，其余乘1；M6 的乘数可到0.5至1.5。最大与最小的比值从1.5变成3，改变排名的力度也扩大了。因此“连续化”与“力度提高”必须分开解释。',
        '研究覆盖43个连续账户版本、4个每季同持仓对照，并补充B二元强度、纯20日满力度两个版本；共45个连续版本，六市场、41个因子均运行。下面分别检查窗口、混合、判断依据、力度与持仓路径。'
    ])
    book.textpage('先把实验对象讲清楚',[
        '5、20、60日，是看股票成交金额与波动率的时间尺度。例如“liq60”就是用过去60日成交金额描述股票；六个维度判断修复方向时，统一回看过去126个交易日的影子修复收益。这里没有把动量观察期直接从20日改成60日。',
        '第一个对照只保留 B 已有的20日流动性、20日波动率，采用M6的判断与连续混合方式，称为 M2。随后分别加入5日、加入60日、两者都加，并平均两种加入顺序的贡献。它先分开“换做法”和“加窗口”，再用力度对照检查是否真是新信息在起作用。',
        '第二个对照把 B 一步步改成 M2：先保持 B 的季度选择不变，只改变股票乘分形状和相对强度；再统一影子账户历史、改变证据计算与尺度，最后才允许两维混合。逐步差额可以相加，但换一条改造路径，分摊比例可能不同。',
        '第三个对照将两维/六维、单选/混合、二元/连续交叉比较，并删除每一个维度、单独使用每一个维度。匹配的是系数绝对值之和；实际股票倾斜幅度和组合波动未必相同，不能把它说成完全相同风险。',
        '所有连续账户从2020年相同现金起步，科创50从2020年7月起步；固定41个因子、每日主动退出股票只数上限10%、买5/卖15基点费用。季度分支则每季从 B 的相同持仓起步，只比较当季，不拼接成可交易净值。',
        '主表用2022年7月至2026年4月的46个完整月；同时报告全部历史、前中后期和2025Q3。全部使用当时可知数据，M6信号截止决策日前两个交易日。原版 A、B、M6 的逐因子逐日收益复现误差为0。'
    ])
    book.textpage('B 和 M6，到底怎样决定修复方向？',[
        '先理解影子账户：假设一直偏向高成交额股票，或者一直偏向低成交额股票，分别运行模拟账户，记录收益。高波动、低波动也各有一个账户。它们提供历史证据，不是今天已经知道明天哪个方向会赢。',
        'B 的做法：只看20日成交额和20日波动率，因此有高成交额、低成交额、高波动、低波动四个候选。每季度比较前两个完整季度各候选相对原始因子A的收益，取平均后选最好的正值候选；如果都没有胜过A，就用A。',
        'B 的实际改分：若选中高成交额，就把高成交额一半股票的因子分数乘1.5，另一半乘1；选中其他候选时同理。这是“选一个方向＋分两组”，再根据新排名进行有限调仓。',
        'M6 的做法：分别用5、20、60日测量成交额和波动率，得到六个维度。每个维度都比较高侧与低侧影子账户过去126个交易日的日均收益差；高侧更好就偏高，低侧更好就偏低。它不要求胜过A才行动。',
        'M6 用各维度自己的历史收益差尺度来衡量当前证据强弱，再把六个有正负号的权重合起来。如果权重绝对值总和超过1，就同比例压回1；未达到1则保持原力度。六维比两维更容易达到这个上限，这是本轮发现的重要差异。',
        'M6 的实际改分：每只股票按六种属性从低到高的连续排名，得到综合倾斜分数，再给原始因子乘上0.5至1.5之间的系数。季度内冻结的是方向与权重，股票属性排名仍随可用数据更新。六维共用一个市场配方，应用于全部41个因子。',
        '因此，B变成M6同时改变了候选维度、比较对象、证据算法、信号尺度、混合方式、乘分形状与力度。只比较两条净值曲线，无法知道哪一项真正起作用；本报告用逐项干预来回答。'
    ])
    book.figure('01_收益三分解','1｜更多窗口贡献多少，要分市场、分时期看',
        '蓝色部分仍包含判断依据、修复形状、强度和两维混合的共同变化；它不能直接命名为“混合收益”。橙色与紫色分别是5日、60日的顺序平均贡献，两者合计精确等于M6相对M2的平均月收益差。科创50完整月份从2020年8月起。')
    book.figure('02_B到M2拆解','2｜仅换成连续分数，并不能解释全部增益',
        '保持B的选择不变时，连续化和增大分数相对差距有时有帮助，但纳斯达克与科创50并非如此。最后“两维混合”一行尤其重要：它与之前的单选对照使用相同的M2总系数力度。影子账户起点一行也保留了，避免把历史持仓差异算成信号改进。')
    book.figure('10_B强度交叉检查','3｜提高力度，不等于一定更赚钱',
        '这个后续对照保持B的季度选择不变，分别改变形状和力度。只提高二元乘分强度，在某些市场会变差；连续形状和强度之间有交互作用。因此不能把所有增益简单归因于“更猛地修复”。该对照属于解释性补充，没有据此选择参数。')
    book.figure('03_所有窗口组合','4｜必须用六个维度吗？数据不支持这种说法',
        '每一行都是真实账户回放，不是把影子账户收益直接加权。全部六维并非每个市场最优；单一窗口或两窗口也可能更好。既有股票属性相关性诊断的有效维数约1.84至2.47，说明六个输入包含较多重叠信息，不是六个独立收益来源。')
    book.figure('11_同力度窗口检验','关键检查｜新增窗口的收益，包含力度变化',
        '六维更容易让总系数力度达到上限：近期M2平均力度为0.66—0.95，M6为0.98—1.00。匹配总力度后，沪深300额外窗口合计增益从每月0.057降至0.004个百分点，上证50与中证1000仍保留较多增益。但这里的目标力度仍来自六维，所以下页再完全移除5日、60日信息。')
    book.figure('14_纯20日强度检验','关键补充｜只用20日，也能获得大部分增益',
        '两维满力度只用20日信号的正负与相对权重，总系数力度固定为1；没有借用5日、60日信息。近期相对B：沪深300为+0.157、科创50为+0.241，M6分别为+0.168、+0.135。上证50、中证1000的M6仍比两维满力度多+0.084、+0.057个百分点/月。这是一个解释性固定设定，未据此选择最优力度；不同账户的股票倾斜与风险仍可能不同。')
    book.figure('04_混合的作用','5｜混合是重要机制，但不是普遍优势',
        '正数说明在该设定下混合胜过只选最强一维，负数则相反。应同时看两维/六维和二元/连续四种设定：如果混合的好处只出现在某一种设定，就不能推广成“多分散一定更好”。附录逐维删除和相同总力度窗口检验进一步检查哪些信息真正有增量。')
    book.figure('13_单维与混合','补充｜胜过动态单选，不代表胜过每个单维规则',
        '在美股，单独跟随某个流动性维度也可能超过M6，而波动率维度较弱。这提示混合相对“每季选最强”的好处，可能是降低选错方向的伤害，而非六个维度都提供正增益。沪深300中，M6则超过每一个单维规则。此表是机制诊断，不是选出历史最佳维度后宣称升级。')
    book.figure('06_不同时期','6｜前期、2025Q3与后期，赚钱机制会变化',
        '每段都重新计算平均月收益增量，不能把累计领先误认为每期都有效。2025Q3只有3个月，后期只有7个月；单段高收益不能证明持久规律。数据表还提供排除2025Q3、截至2025年末、逐年剔除与去掉最佳月份的结果。')
    book.figure('07_因子与时间覆盖','7｜最后多赚了，不代表多数因子都经常受益',
        '左图要求某个因子在严格超过一半月份里胜过自身的B账户，分母为41个因子；右图比较每日等权后复利的组合月收益。41个因子彼此相关，不能当作41个独立统计样本。更广的覆盖可增强机制解释，但不能代替新的样本外验证。')
    book.figure('08_已有控制实验','8｜M6 的优势也不能全部称作择时能力',
        '这些是此前已完成并校验的同持仓起步干预。固定历史配方在部分美股市场并不差，说明M6相对B的优势未必全部来自动态方向判断；部分A股市场则更依赖方向更新。季度更新和126日证据长度有作用，但B本来也是季度更新，不能把共同设定算作两者的差异。')
    book.figure('15_方向信号事后诊断','补充｜判断方向与预测收益大小，是两件事',
        '美股流动性方向在15季中命中11—12季，但信号越强未必随后赚得越多；沪深300的流动性信号强弱与随后差额更一致。中证1000很多方向命中率不足50%，仍可能因少数盈利季度幅度较大而贡献正收益。季度样本少，且这些是影子账户差额，不能直接加总成实际M6收益，也不能据此证明六个维度均有稳定预测力。')
    book.figure('09_实际持仓收益归因','9｜实际钱从哪里来：持仓变化与费用',
        '按每天股票的20日成交额与波动率分组，真实持仓收益差与费用差精确还原月度总差额。正贡献既可能是多持有上涨股票，也可能是少持有下跌股票，不能直接读成“买入该风格就赚钱”。费用差很小；四种增减持来源另列action_pnl.csv。此处不是Barra风险调整后的alpha。')
    book.figure('12_相同持仓起步','10｜检查历史持仓是否夸大了某一步的作用',
        '同持仓分支把每季开局现金和股票都设置为B的实际状态，再执行相应规则。如果当季仍有优势，就不能完全归因于之前累积的持仓差异；若差额明显变化，则交易路径也是机制的一部分。10%上限始终保留，分支没有免费瞬间换成新目标组合。')
    book.textpage('按市场回答：目前最有证据的赚钱原因',[
        '标普500：近期M2已基本解释M6相对B的增益，增加5日的正作用被60日的负作用抵消。两维混合优于动态单选，但某些固定流动性单维也很好；不能把优势全部称作六维分散或动态择时。全历史中额外窗口仍有正贡献，结论依赖时期。',
        '纳斯达克100：近期M2相对B为+0.230个百分点/月，M6为+0.242；两个20日维度已经覆盖绝大部分提升。混合优于每季仅选最强维度，但流动性单维强、波动率单维弱，混合可能降低选错方向的伤害，并非六维都贡献利润。',
        '沪深300：B的连续形状与较大相对力度有明显交互作用。仅20日固定满力度已获得M6近期优势的大部分；额外窗口的原生贡献被总力度变化明显放大。更准确的解释是修复规则与力度共同改变，不能简单归功于新增5日或60日。',
        '上证50：匹配总力度后，增加60日贡献约+0.061、增加5日约+0.025个百分点/月。额外窗口确有较多增益，但连续形状下六维混合并不胜过单选最强维度；2025Q3中60日又是拖累，不能说长窗口始终更可靠。',
        '中证1000：原生M2近期只比B多+0.009个百分点/月，M6多+0.100。匹配力度后5日仍贡献约+0.067，60日接近0，短窗口是近期更明确的增量来源。全历史M6相对B月胜率只有47.4%，说明正平均收益并不等于多数月份有用。',
        '科创50：需要最谨慎。纯20日满力度近期超过M6；M6相对B的平均收益依赖少数好月份，近期窗口截至2025年末仍落后B，加入2026年前四个月后才转正。六维混合优于动态单选，却不足以证明六维方案普遍稳定。',
        '这些是同一历史内的干预证据与解释，不是已识别的风险调整后alpha，也不是新的实盘推荐。价格与成交数据能告诉我们规则在哪些状态有效，仍不能单独证明背后的投资者行为或经济因果。'
    ])
    quality=pick(read('data_quality'),period='common46').set_index('market')
    infer=read('inference');primary=pick(infer,block_months=3,contrast='M6_minus_B')
    strong=primary[(primary.market!='equal_market_mean')&(primary.sim_low>0)]
    con=pick(read('concentration'),period='common46').set_index('market')
    tailnames='、'.join(MN[k] for k in MARKETS if con.loc[k,'without_top3_months_pp']<=0) or '无'
    book.textpage('证据强弱：哪些能下结论，哪些还不能',[
        '能确认的是历史回放机制：改变某个部件后，同一数据与交易规则下的收益如何变化；原版复现、信号信息时点、同力度检查、股票损益和月度归因恒等式均通过。不能据此证明市场未来仍奖励这些规则。',
        f'全部六市场的M6相对B平均月增益为正，但按3个月区组重采样、对48项主要机制比较同时校正后，M6减B区间仍完全大于0的市场只有 {len(strong)} 个。报告另提供6个月区组敏感性；46个月不足以精确识别很多很小的贡献。',
        f'把M6相对B最好的3个月去掉后，平均增益不再为正的市场：{tailnames}。这说明某些市场的“稳定”需要重新限定。剔除月份是事后压力测试，不是一种可执行的选时方法。',
        f'极端个股日收益检查：绝对涨跌超过50%的持仓，对近期月均差额的贡献最大绝对值为 {quality.extreme_stock_mean_pp.abs().max():.4f} 个百分点。巨大跳变多数在未持有的非成分股；极端值并未被直接认定为数据错误。完整记录保留在各市场extreme_returns.csv。',
        '本轮历史已在此前研究中多次使用。对照规则用于解释现有M6，并不是40多个新候选的选美；没有把事后表现最好的单窗口、单维度或强度推荐为已确认的升级版本。',
        '与前一轮“候选修复先胜过A”的实验对照：全期累计收益3个市场改善、3个下降，近期46个月没有出现六维同时关闭。M6的历史增益不能解释为它已学会了在坏时段整体停止修复；它主要在调整修复方向和相对权重。',
        '实务结论应分市场：先确认有效的是方向证据、混合还是窗口，再考虑简化。下一步验证应锁定少量解释性假设，使用未参与本轮分析的后续数据；不能只因这张表里某行更高就替换原模型。'
    ])
    book.textpage('阅读路线、参考依据与复现范围',[
        '最短阅读路线：收益三分解 → B到M2拆解 → 同力度与纯20日检验 → 混合作用 → 不同时期。新增窗口的原生贡献不能直接等同于新增信息贡献。所有图另存为PNG与SVG，不需要打开Excel。',
        '主结果CSV：main_answer、bridge、window_attribution；稳健性：inference、concentration、factor_breadth、quarter_branches；真实持仓证据：stock_group_pnl、stock_pnl、data_quality。附录完整展示全部连续账户对照。',
        '外部文献用于提出可检验机制，不能代替本项目证据。Moskowitz、Ooi与Pedersen（2012）研究资产自身历史收益的持续性；M6这里跟踪的是“修复规则收益差”，对象不同，所以不能直接把文献结论当作M6有效的证明。',
        '原文入口：https://www.aqr.com/Insights/Research/Journal-Article/Time-Series-Momentum',
        'Harvey、Liu与Zhu 的多重检验研究说明，尝试许多因子后，普通单次显著性门槛会夸大证据。本报告采用预设机制比较、区组重采样与同时区间，但这些处理仍不能消除此前反复查看同一历史产生的研究偏差。原文入口：https://www.nber.org/papers/w20592',
        '代码均在m6_explained下：mechanism_replay.py回放主实验；mechanism_strength_check.py与mechanism_m2_strength.py运行两个补充对照；mechanism_analyze.py归因；mechanism_report.py出图与报告。原始研究结果未覆盖，输入/输出哈希保存在manifest/audit文件。'
    ])
    book.close()
    source_paths=[Path(__file__),m.HERE/'report.py',OUT/'analysis_audit.json',m.HERE/'results/summary.csv',m.HERE/'results/style_correlations.csv',
        m.HERE/'results/a_relative/summary.csv',m.HERE/'mechanism_strength_check.py',m.HERE/'mechanism_m2_strength.py',
        *[m.OUT/'strength_check'/k/'manifest.json' for k in MARKETS],*[m.OUT/'m2_strength'/k/'manifest.json' for k in MARKETS]]
    manifest={'pages':book.n,'pdf':book.path.name,'source_hashes':{str(p.relative_to(m.ROOT)):m.r.c.sha(p) for p in source_paths},
        'outputs':{p.name:m.r.c.sha(p) for p in OUT.iterdir() if p.suffix in ['.pdf','.png','.svg','.txt','.csv']},
        'report_sha256':m.r.c.sha(Path(__file__)),'formula_count':0}
    (OUT/'report_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(ans.round(4).to_string(index=False));print('REPORT',book.path,'pages',book.n,flush=True)


if __name__=='__main__':main()
