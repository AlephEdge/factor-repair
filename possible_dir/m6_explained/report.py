#!/usr/bin/env python3
"""Beginner-readable Chinese report, figures and a portable PDF; no Excel required."""
from __future__ import annotations
import base64
import html
import json
import os
import re
import textwrap
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/quantaleph-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
import research as r

OUT=r.HERE/'results';MARKETS=r.P['markets']
MN=dict(zip(MARKETS,['标普500','纳斯达克100','沪深300','科创50','上证50','中证1000']))
LABEL={'A':'A 原因子','B':'B 原修复','M6_q':'M6_q 原版','M2_q':'仅20日两个维度','liq_only_q':'只用流动性','vol_only_q':'只用波动率',
    'winner_q':'只留最强维度（同总强度）','equal_sign_q':'六维等分（保留方向/总强度）','reverse_q':'全部反向',
    'static_pre2022':'冻结2022年前平均权重','static_direction_q':'固定历史方向＋当前总强度','monthly':'每月更新','weekly':'每周更新','daily':'每日更新',
    'lookback63_q':'观察过去63日','lookback252_q':'观察过去252日','strength_half':'修复减半：λ=0.25','strength_double':'修复加倍：λ=1.00',
    'shrink25_static':'75%原版＋25%历史固定','observed_only_q':'缺失影子收益不填零'}
COLORS={'A':'#8b94a5','B':'#df8b32','M6_q':'#187f88'}
for path in ['/System/Library/Fonts/Hiragino Sans GB.ttc','/System/Library/Fonts/STHeiti Medium.ttc']:
    if Path(path).exists():font_manager.fontManager.addfont(path);FONT=font_manager.FontProperties(fname=path).get_name();break
plt.rcParams.update({'font.family':[FONT,'DejaVu Sans'],'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white','pdf.fonttype':42})


def read(name):return pd.read_csv(OUT/(name+'.csv'))


def pick(df,**kw):
    mask=np.ones(len(df),bool)
    for k,v in kw.items():mask &= (df[k]==v).to_numpy()
    return df.loc[mask]


def wrap(s,width=80):
    # Keep numbers/identifiers intact; CJK punctuation should not start a line.
    out=[];line='';n=0
    for token in re.findall(r'[A-Za-z0-9_./%+=−\-]+|.',s,re.S):
        if token=='\n':out.append(line);line='';n=0;continue
        size=sum(2 if ord(char)>255 else 1 for char in token)
        if n+size>width and line and token not in '，。；：、）》」”！？':
            opening=line[-1] if line[-1] in '（《「“' else ''
            out.append(line[:-1] if opening else line);line=opening;n=2 if opening else 0
        line+=token;n+=size
    if line:out.append(line)
    return '\n'.join(out)


def heat(ax,values,rows,columns,limit=None,fmt='{:+.2f}',cmap='RdYlGn',percent=False):
    values=np.asarray(values,float);lim=limit or max(.01,float(np.nanmax(abs(values))))
    im=ax.imshow(values,aspect='auto',cmap=cmap,vmin=-lim,vmax=lim)
    ax.set_xticks(np.arange(len(columns)),columns);ax.set_yticks(np.arange(len(rows)),rows)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j,i,fmt.format(values[i,j]),ha='center',va='center',fontsize=10,color='#172536')
    ax.tick_params(length=0);return im


class Book:
    def __init__(self):
        self.pdf=PdfPages(OUT/'M6_q_图文报告.pdf');self.figures=[];self.sections=[];self.pages=0
    def textpage(self,title,paragraphs):
        fig=plt.figure(figsize=(11.7,8.3));fig.text(.055,.92,title,fontsize=23,color='#183743',weight='bold')
        y=.84
        for p in paragraphs:
            txt=wrap(p,112);lines=txt.count('\n')+1
            fig.text(.055,y,txt,va='top',fontsize=12.5,linespacing=1.65,color='#263747')
            y-=lines*.035+.035
        assert y>-.02,(title,y)
        self.footer(fig);self.pdf.savefig(fig);plt.close(fig)
    def footer(self,fig):
        self.pages+=1
        fig.text(.055,.025,'QuantAleph · M6_q解释研究 · 2026-11-10 · 原始记录只读',fontsize=8,color='#6a7985')
        fig.text(.95,.025,str(self.pages),ha='right',fontsize=9,color='#6a7985')
    def figure(self,name,fig,title,caption):
        path=OUT/(name+'.png');fig.savefig(path,dpi=165,bbox_inches='tight');plt.close(fig)
        self.figures.append({'name':name,'title':title,'caption':caption,'path':path})
        page=plt.figure(figsize=(11.7,8.3));page.text(.055,.94,title,fontsize=19,color='#183743',weight='bold')
        ax=page.add_axes([.035,.17,.93,.72]);ax.imshow(plt.imread(path));ax.axis('off')
        page.text(.055,.13,wrap(caption,138),va='top',fontsize=10,linespacing=1.45,color='#263747')
        self.footer(page);self.pdf.savefig(page);plt.close(page)
    def section(self,title,body):self.sections.append((title,body))
    def embed(self,name):
        f=next(f for f in self.figures if f['name']==name)
        return '<figure><img src="data:image/png;base64,'+base64.b64encode(f['path'].read_bytes()).decode()+'" alt="'+html.escape(f['title'])+'"><figcaption>'+html.escape(f['caption'])+'</figcaption></figure>'
    def finish(self):
        self.pdf.close()
        toc='<nav>'+''.join(f'<a href="#s{i}">{html.escape(title)}</a>' for i,(title,_) in enumerate(self.sections))+'</nav>'
        doc='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>M6_q为什么稳：机制、证据与边界</title><style>
        *{box-sizing:border-box}body{margin:0;background:#f2f5f6;color:#203342;font:17px/1.85 -apple-system,BlinkMacSystemFont,"PingFang SC","Hiragino Sans GB",sans-serif}main{max-width:1120px;margin:auto;background:white;padding:45px 6%}h1{font-size:38px;line-height:1.3;color:#163c46}h2{margin-top:56px;border-top:2px solid #d9e6e7;padding-top:28px;color:#145864}h3{margin-top:28px}p{margin:14px 0}a{color:#086d80}nav{display:flex;flex-wrap:wrap;gap:8px 20px;background:#edf6f6;padding:20px}figure{margin:28px -3%;padding:14px;background:#fafcfc;border:1px solid #e2eaeb;border-radius:10px}img{width:100%;height:auto}figcaption{font-size:14px;color:#4c6270;padding:10px}table{border-collapse:collapse;width:100%;font-size:14px;margin:20px 0}th,td{text-align:right;border-bottom:1px solid #d8e2e5;padding:10px}th:first-child,td:first-child{text-align:left}th{background:#edf4f5}.callout{border-left:5px solid #168b91;padding:16px 22px;background:#eff8f7}.formula{white-space:pre-wrap;background:#f0f3f7;padding:18px;font:16px/1.9 ui-monospace,monospace}.small{font-size:14px;color:#607582}code{background:#f0f4f6;padding:2px 4px}details{margin:20px 0;background:#f6f9fa;padding:12px}input{width:230px}button{padding:8px 15px}.toy{border:1px solid #b8d0d3;padding:20px}footer{margin-top:45px;font-size:14px;color:#697b87}@media(max-width:650px){main{padding:25px 5%}h1{font-size:29px}table{font-size:11px}td,th{padding:5px}}@media print{nav,.toy{display:none}main{max-width:none;padding:0}h2{break-before:page}figure{break-inside:avoid}body{background:white}}
        </style><main><p class="small">2026-11-10 · 6个市场 · 每个市场41个因子账户 · 20种方法 · 10%主动退出只数上限</p><h1>M6_q为什么表现稳？<br>从一张股票评分表，到可核对的实验结论</h1><p>阅读顺序：先看“结论”，再看流程图和数字例子，最后看对照实验。本文的“稳”分别指经常胜出、覆盖多个因子、对参数不敏感；它们不等于不回撤。</p>'''+toc
        for i,(title,body) in enumerate(self.sections):doc+=f'<section id="s{i}"><h2>{html.escape(title)}</h2>{body}</section>'
        doc+='<footer>全部图表已嵌入本文件，可离线阅读。图片、CSV、研究代码和审计文件保存在同一研究目录。完整文字以本HTML为准；PDF为图文导读版。</footer></main></html>'
        (r.HERE/'M6_q_解释报告.html').write_text(doc)
        (OUT/'report_manifest.json').write_text(json.dumps({'pages':self.pages,'figures':[{'name':f['name'],'title':f['title']} for f in self.figures],
            'html':r.c.sha(r.HERE/'M6_q_解释报告.html'),'pdf':r.c.sha(OUT/'M6_q_图文报告.pdf'),'script':r.c.sha(__file__)},ensure_ascii=False,indent=2)+'\n')


def table(frame):return frame.to_html(index=False,escape=False,border=0,classes='data',float_format=lambda v:f'{v:.2f}')


def charts(book,S,I,PERF,R,W,C):
    # Mechanism: information and stock selection are different layers.
    fig,ax=plt.subplots(figsize=(14,7.2));ax.set_xlim(0,14);ax.set_ylim(0,7);ax.axis('off')
    nodes=[(.2,4.5,'① 原因子 A','每天给股票打分\n分数越高，越想买'),(4.9,4.5,'② 六组影子账户','高/低成交额 × 5/20/60日\n高/低波动率 × 5/20/60日'),(9.6,4.5,'③ 判断过去半年','高风格收益 − 低风格收益\n126日均值；信息截至t−2'),
        (9.6,1.2,'④ 季初定六个权重','用历史尺度标准化、截断\n季度内权重固定'),(4.9,1.2,'⑤ 温和调整股票分数','A × (1 + 0.5 × 风格倾斜)\n倍数始终在0.5～1.5'),(.2,1.2,'⑥ 实际买卖','目标：分数前20%的股票\n每天最多主动退出10%只数')]
    for x,y,title,body in nodes:
        ax.add_patch(FancyBboxPatch((x,y),4.1,1.7,boxstyle='round,pad=.12',fc='#eef7f6',ec='#75afb0',lw=1.5))
        ax.text(x+.2,y+1.32,title,fontsize=16,weight='bold',color='#165a67');ax.text(x+.2,y+.67,body,fontsize=12,va='center',linespacing=1.7)
    for start,end in [((4.4,5.35),(4.7,5.35)),((9.1,5.35),(9.4,5.35)),((11.65,4.3),(11.65,3.1)),((9.4,2.05),(9.1,2.05)),((4.7,2.05),(4.4,2.05))]:
        ax.annotate('',xy=end,xytext=start,arrowprops={'arrowstyle':'->','lw':2,'color':'#367d85'})
    ax.text(7,.25,'季度不变的是风格配方；股票特征、原因子和实际持仓仍然每天变化。',ha='center',fontsize=14,color='#8c5d20')
    book.figure('01_机制流程',fig,'一图看懂：M6_q怎样修复因子','影子账户是用于比较的模拟账户，不占六份真实资金。六个权重在同一市场内共享给41个因子；最终对每个因子单独执行股票交易。')
    # Actual reconstructed CSI300 weight.
    signal=pd.read_parquet(r.OUT/'csi300/signals.parquet');x=signal.loc['2020-01-01':r.P['monthly_end']];dim='liq20'
    fig,axs=plt.subplots(3,1,figsize=(13,9),sharex=True)
    axs[0].plot(x.index,x['spread_'+dim].fillna(0).cumsum()*100,color='#187f88');axs[0].set_ylabel('累计日收益差（百分点）');axs[0].set_title('沪深300：高成交额影子账户 − 低成交额影子账户；下行代表低成交额一方较强',loc='left',fontsize=12)
    axs[1].plot(x.index,x['mean_'+dim]*10000,label='126日平均收益差 m',color='#187f88')
    axs[1].plot(x.index,x['scale_'+dim]*10000,'--',label='历史|m|的90%分位数 q',color='#d38c3e');axs[1].plot(x.index,-x['scale_'+dim]*10000,'--',color='#d38c3e');axs[1].set_ylabel('每天基点（bp）');axs[1].legend(loc='upper left',fontsize=9)
    axs[2].plot(x.index,x['daily_'+dim],color='#aab4bd',lw=.8,label='当天可计算的权重')
    axs[2].plot(x.index,x['quarter_'+dim],drawstyle='steps-post',color='#187f88',lw=1.8,label='原版实际季度权重');axs[2].set_ylabel('原始系数 w（非资金比例）');axs[2].legend(loc='upper left',fontsize=9)
    for ax in axs:ax.axhline(0,color='#52616f',lw=.5);ax.grid(alpha=.18)
    fig.tight_layout()
    book.figure('02_真实权重计算',fig,'真实记录：一条风格权重是怎样算出来的','上图是日收益差的累加，属于信号代理，不是可投资净值。1bp=0.01个百分点；90%分位数是历史尺度，不是90%的胜率或置信度。')
    # Numeric stock-ranking toy and signed scores.
    rows=[['甲',.90,-.80],['乙',.75,.80],['丙',.65,.10],['丁',.40,.70],['戊',-.10,-.80],['己',-.50,.80]]
    toy=pd.DataFrame(rows,columns=['股票','原分数 A','风格倾斜 g']);toy['乘数']=1+.5*toy['风格倾斜 g'];toy['修复分数']=toy['原分数 A']*toy['乘数'];toy['原排名']=toy['原分数 A'].rank(ascending=False).astype(int);toy['新排名']=toy['修复分数'].rank(ascending=False).astype(int)
    fig,ax=plt.subplots(figsize=(12,5.4));ax.axis('off');display=toy.copy()
    for k in ['原分数 A','风格倾斜 g','乘数','修复分数']:display[k]=display[k].map(lambda v:f'{v:+.3f}')
    tab=ax.table(cellText=display.values,colLabels=display.columns,cellLoc='center',loc='center');tab.auto_set_font_size(False);tab.set_fontsize(13);tab.scale(1,2.1)
    for (i,j),cell in tab.get_celld().items():cell.set_edgecolor('#d2e0e5');cell.set_facecolor('#d9eded' if i==0 else '#f6fafb' if i%2 else 'white')
    ax.set_title('示意数据：甲原来第一，乙因风格更合适而变成第一；负分仍然是负分',fontsize=14,pad=15)
    book.figure('03_股票排序例子',fig,'修复的含义：保留原分数，再有限度地改变排序','这是教学例子，不是回测样本。A<0时乘数增大会让分数更负，所以“加权”不等于把每只股票都加分。实际策略通常买入正分区的前20%。')
    # Principal baseline table.
    fig,axs=plt.subplots(1,2,figsize=(14,5.4),gridspec_kw={'width_ratios':[1.25,1]})
    data=np.array([[pick(S,market=m,method='M6_q',reference=b,frequency='M',period='all').iloc[0].win_rate*100 for b in ['A','B','both']] for m in MARKETS])
    im=axs[0].imshow(data,cmap='YlGnBu',vmin=0,vmax=100,aspect='auto');axs[0].set_xticks(range(3),['胜过A','胜过B','同时胜过A和B']);axs[0].set_yticks(range(6),[MN[m] for m in MARKETS])
    for i in range(6):
        for j in range(3):axs[0].text(j,i,f'{data[i,j]:.1f}%',ha='center',va='center',fontsize=14,color='white' if data[i,j]>65 else '#172f43')
    axs[0].set_title('组合层面：46个月里有多少个月胜出？')
    a=np.array([pick(S,market=m,method='M6_q',reference='A',frequency='M',period='all').iloc[0].factors_winning_majority for m in MARKETS]);b=np.array([pick(S,market=m,method='M6_q',reference='B',frequency='M',period='all').iloc[0].factors_winning_majority for m in MARKETS]);y=np.arange(6)
    axs[1].barh(y-.17,a,.32,label='相对A',color='#92c5c7');axs[1].barh(y+.17,b,.32,label='相对B',color='#187f88');axs[1].set_yticks(y,[MN[m] for m in MARKETS]);axs[1].invert_yaxis();axs[1].set_xlim(0,44);axs[1].axvline(20.5,color='#8797a2',ls='--');axs[1].set_xlabel('41个因子中，月胜率超过50%的个数');axs[1].set_title('因子层面：优势是否覆盖多数因子？');axs[1].legend(loc='lower right',fontsize=9)
    for i in range(6):axs[1].text(a[i]+.3,i-.17,str(a[i]),va='center',fontsize=10);axs[1].text(b[i]+.3,i+.17,str(b[i]),va='center',fontsize=10)
    fig.tight_layout()
    book.figure('04_胜率与因子覆盖',fig,'先核对“稳定”：经常胜出，不等于每月都有效','范围：2022年7月—2026年4月，46个完整月。先将41个因子的日收益等权平均，再计算组合月收益。平局保留在分母；右图因子之间高度相关，不能当成41个独立实验。')
    # Relative wealth.
    fig,axs=plt.subplots(3,2,figsize=(13,10),sharex=True)
    for ax,m in zip(axs.flat,MARKETS):
        d=pd.read_parquet(r.OUT/m/'daily.parquet');d=d[d.date<=r.P['monthly_end']];v=d.pivot(index='date',columns='method',values='net_return');nav=(1+v).cumprod()
        for ref in ['A','B']:ax.plot(v.index,(nav.M6_q/nav[ref]-1)*100,label=f'相对{ref}的财富差比例',color={'A':'#187f88','B':'#d18c37'}[ref])
        ax.axhline(0,color='#8a97a2',lw=.7);ax.axvspan(pd.Timestamp('2025-07-01'),pd.Timestamp('2025-09-30'),color='#f1d59b',alpha=.35);ax.set_title(MN[m],loc='left');ax.set_ylabel('%');ax.grid(alpha=.15)
    axs[0,0].legend(fontsize=9);fig.tight_layout()
    book.figure('05_相对净值路径',fig,'累计优势也会回吐：M6_q不是回撤保护器','纵轴=M6_q净值÷参考策略净值−1。下行表示这一阶段落后参考策略，不代表M6_q自身一定亏钱。所有净值从共同起点1开始；黄色区域是2025年第三季度。')
    # Weights snapshots.
    fig,axs=plt.subplots(3,2,figsize=(14,10))
    for ax,m in zip(axs.flat,MARKETS):
        p=pd.read_parquet(r.OUT/m/'policies.parquet');p=p[(p.method=='M6_q')&(p.date>=r.P['activation'])&(p.date<=r.P['monthly_end'])].set_index('date');q=p.groupby(p.index.to_period('Q')).first()[r.DIMS]
        im=ax.imshow(q.to_numpy().T,cmap='RdBu_r',vmin=-.5,vmax=.5,aspect='auto');ax.set_yticks(range(6),r.DIMS);ax.set_xticks(range(0,len(q),2),q.index.astype(str)[::2],rotation=35,ha='right');ax.set_title(MN[m],loc='left')
    fig.subplots_adjust(right=.9,hspace=.55,wspace=.25);cax=fig.add_axes([.93,.25,.015,.5]);fig.colorbar(im,cax=cax,label='有效系数 u：红=高风格；蓝=低风格')
    book.figure('06_六维风格路径',fig,'M6_q实际上偏向哪些风格？','显示归一化后的系数u，不是股票仓位。每季度取首日；最后2026Q2只覆盖截至4月的诊断窗口。颜色范围±0.5，超过范围饱和；完整数值见policies.parquet。')
    # Correlations show effective dimensionality.
    fig,axs=plt.subplots(2,3,figsize=(14,8.8))
    for ax,m in zip(axs.flat,MARKETS):
        row=pick(C,market=m).iloc[0];mat=np.array([[row[a+'__'+b] for b in r.DIMS] for a in r.DIMS]);heat(ax,mat,r.DIMS,r.DIMS,1,fmt='{:.2f}',cmap='RdBu_r');ax.tick_params(axis='x',rotation=45,labelsize=9);ax.tick_params(axis='y',labelsize=9);ax.set_title(f'{MN[m]}：有效维数 {row.effective_dimension:.2f}',fontsize=12)
    fig.tight_layout()
    book.figure('07_六维并不独立',fig,'六个维度，通常只有约两类独立信息','在每月首个交易日计算股票截面的风格排名相关，再对月份取均值。有效维数=(特征值之和)²÷特征值平方和；衡量特征冗余，不是收益风险的独立赌注数量。')
    # Preservation.
    fig,axs=plt.subplots(1,3,figsize=(14,5))
    for ax,col,title in zip(axs,['spearman','ideal_top_overlap','actual_name_overlap'],['原分数与修复分数的秩相关','理想前20%股票的重合率','真实持仓股票的重合率']):
        vals=[pick(R,market=m)[col].to_numpy() for m in MARKETS];ax.boxplot(vals,orientation='horizontal',tick_labels=[MN[m] for m in MARKETS],patch_artist=True,boxprops={'facecolor':'#acd4d4'},medianprops={'color':'#155e6c'});ax.set_title(title,fontsize=12);ax.set_xlim(.3,1.01) if col!='spearman' else ax.set_xlim(.9,1.001);ax.grid(axis='x',alpha=.2)
    fig.tight_layout()
    book.figure('08_保留原因子',fig,'高秩相关与持仓变化可以同时出现','每月首个交易日取样；每个箱体包含41个因子的时间平均值。真实重合率=共同持仓股票数÷M6_q持仓股票数，按只数计算，不是资金权重。箱线不代表收益置信区间。')
    # Full ablation effect matrix.
    alternatives=[m for m in r.METHODS if m not in r.BASE]
    fig,ax=plt.subplots(figsize=(14,11))
    vals=np.array([[pick(S,market=market,method=m,reference='M6_q',frequency='M',period='all').iloc[0].mean_delta_pp for market in MARKETS] for m in alternatives]);heat(ax,vals,[LABEL[m] for m in alternatives],[MN[m] for m in MARKETS],limit=max(.1,float(abs(vals).max())),fmt='{:+.3f}');ax.set_title('每月净收益差均值（百分点）：正数=替代方法优于M6_q；负数=M6_q更好',fontsize=13,pad=18)
    for i,m in enumerate(alternatives):
        for j,market in enumerate(MARKETS):
            ci=pick(I,market=market,method=m,block_months=3).iloc[0]
            if ci.family_low_pp>0 or ci.family_high_pp<0:ax.text(j+.39,i-.26,'*',fontsize=14,ha='center',va='center')
    fig.tight_layout()
    book.figure('09_完整对照实验',fig,'17种预先固定的改动：哪些机制经得起对照？','所有替代方法在2022年7月1日前克隆M6_q的现金和持仓，随后真实交易。*表示3个月分块bootstrap、102项比较的Bonferroni同时区间不含0；无*只能作为描述性差异。')
    # Frequency and dimensions winners shown as win probability, not only mean.
    chosen=['static_pre2022','static_direction_q','reverse_q','daily','weekly','monthly','M2_q','winner_q','equal_sign_q']
    fig,ax=plt.subplots(figsize=(13,7))
    vals=np.array([[pick(S,market=m,method=v,reference='M6_q',frequency='M',period='all').iloc[0].win_rate*100 for m in MARKETS] for v in chosen]);im=ax.imshow(vals,vmin=0,vmax=100,cmap='YlGnBu',aspect='auto');ax.set_xticks(range(6),[MN[m] for m in MARKETS]);ax.set_yticks(range(len(chosen)),[LABEL[v] for v in chosen])
    for i in range(len(chosen)):
        for j in range(6):ax.text(j,i,f'{vals[i,j]:.1f}%',ha='center',va='center',color='white' if vals[i,j]>65 else '#172f43',fontsize=12)
    ax.set_title('替代方法胜过M6_q的月数 / 46；超过50%代表多数月份更好',pad=16);fig.tight_layout()
    book.figure('10_对照实验月胜率',fig,'从“平均多赚”再看“多数时间有效”','月胜率与平均收益差回答不同问题；高胜率可能对应很多小赢、少数大亏。需要与上一页和分时期结果一起读，不能只凭某个最高百分比选模型。')
    # Regimes native.
    periods=['pre_2025Q3','2025Q3','post_2025Q3','excluding_2025Q3'];pn=['2022/7—2025/6\n36个月','2025Q3\n3个月','2025/10—2026/4\n7个月','剔除2025Q3\n43个月']
    fig,axs=plt.subplots(1,2,figsize=(14,6))
    for ax,ref in zip(axs,['A','B']):
        vals=np.array([[pick(S,market=m,method='M6_q',reference=ref,frequency='M',period=p).iloc[0].mean_delta_pp for p in periods] for m in MARKETS]);heat(ax,vals,[MN[m] for m in MARKETS],pn,limit=max(.5,float(abs(vals).max())),fmt='{:+.2f}');ax.set_title('M6_q相对'+ref+'：平均月收益差（百分点）',fontsize=12)
    fig.tight_layout()
    book.figure('11_分时期稳定性',fig,'2025Q3前后：稳定性的边界在哪里？','时期是已有研究关注的固定划分。3个月的2025Q3、7个月的后期样本很短，只作案例解释；不同面板各自色阶，数字可直接比较。')
    # Quarterly realized style mismatch proxy and portfolio quarter outcome.
    fig,axs=plt.subplots(1,2,figsize=(14,5.6));proxy=[]
    for m in MARKETS:
        p=pd.read_parquet(r.OUT/m/'policies.parquet');u=p[(p.method=='M6_q')&(p.date>='2025-07-01')&(p.date<='2025-09-30')].iloc[0][r.DIMS].to_numpy(float)
        sig=pd.read_parquet(r.OUT/m/'signals.parquet').loc['2025-07-01':'2025-09-30'];sp=sig[['spread_'+k for k in r.DIMS]].fillna(0).sum().to_numpy();proxy.append(u*sp*100)
    proxy=np.array(proxy);heat(axs[0],proxy,[MN[m] for m in MARKETS],r.DIMS,limit=max(.1,float(abs(proxy).max())),fmt='{:+.2f}');axs[0].set_title('各维度：季初系数 × Q3影子收益差之和',fontsize=12)
    vals=np.array([[pick(S,market=m,method='M6_q',reference=b,frequency='Q',period='2025Q3').iloc[0].mean_delta_pp for b in ['A','B']] for m in MARKETS]);heat(axs[1],vals,[MN[m] for m in MARKETS],['相对A','相对B'],limit=max(.1,float(abs(vals).max())),fmt='{:+.2f}');axs[1].set_title('真实账户：Q3季度净收益差（百分点）',fontsize=12);fig.tight_layout()
    book.figure('12_Q3信号与真实收益',fig,'事后拆解2025Q3：风格方向判断与账户收益','左侧只诊断原配方押中的风格是否延续，不是利润归因：实际股票排序、持仓约束和复利均为非线性。左右不应相加或要求相等；未来收益只用于事后解释，未进入决策。')
    # Candidate intervals.
    fig,ax=plt.subplots(figsize=(12,6));primary=read('improvement_primary')
    for j,block in enumerate([3,6]):
        ci=pick(I,method='shrink25_static',block_months=block).set_index('market').loc[MARKETS];po=pick(primary,block_months=block).iloc[0]
        mean=np.r_[ci.mean_delta_pp.to_numpy(),po.mean_delta_pp];lo=np.r_[ci.ci95_low_pp.to_numpy(),po.ci95_low_pp];hi=np.r_[ci.ci95_high_pp.to_numpy(),po.ci95_high_pp]
        ax.errorbar(mean,np.arange(7)+(j-.5)*.18,xerr=[mean-lo,hi-mean],fmt='o',capsize=3,label=f'{block}个月分块',color=['#187f88','#d08b37'][j])
    ax.set_yticks(range(7),[MN[m] for m in MARKETS]+['六市场同期平均（主检验）']);ax.invert_yaxis();ax.axvline(0,color='#77858e',ls='--');ax.set_xlabel('相对M6_q的平均月收益差（百分点）；线段为95%区间');ax.legend();ax.grid(axis='x',alpha=.15);fig.tight_layout()
    book.figure('13_改进候选与不确定性',fig,'唯一预设改进：向历史固定配方收缩25%','单市场为未做多重校正的描述性95%区间；主检验是预先指定的六市场同期平均增量，保留跨市场相关性。区间包含0，表示当前样本不足以确认方向。')
    # Risk / outcome table.
    rows=[]
    for m in MARKETS:
        for v in ['A','B','M6_q']:
            d=pick(PERF,market=m,method=v).iloc[0];rows.append([MN[m],v,f'{d.cagr*100:.1f}%',f'{d.annual_vol*100:.1f}%',f'{d.max_drawdown*100:.1f}%',f'{d.worst_month*100:.1f}%'])
    fig,ax=plt.subplots(figsize=(12,9.5));ax.axis('off');tab=ax.table(cellText=rows,colLabels=['市场','方法','年化净收益','年化波动','最大回撤','最差月收益'],cellLoc='center',loc='center');tab.auto_set_font_size(False);tab.set_fontsize(11);tab.scale(1,1.7)
    for (i,j),cell in tab.get_celld().items():cell.set_edgecolor('#d9e4e6');cell.set_facecolor('#d9eeee' if i==0 else '#eef7f6' if i%3==0 else 'white')
    book.figure('14_收益与风险边界',fig,'“相对稳定”不代表“绝对安全”','计算区间与主比较一致：2022年7月—2026年4月。最大回撤是净值从此前峰值跌落的最大比例；年化净收益不能替代月胜率，波动率也不是最大可能损失。')
    fig,axs=plt.subplots(1,2,figsize=(14,5.2))
    q=pick(W,method='M6_q').set_index('market').loc[MARKETS]
    y=np.arange(6);axs[0].barh(y,q.l1_saturated_fraction*100,color='#328f96');axs[0].set_yticks(y,[MN[m] for m in MARKETS]);axs[0].invert_yaxis();axs[0].set_xlim(0,110);axs[0].set_xlabel('有效总强度G=1的交易日比例（%）');axs[0].set_title('原版大部分时候已经到总强度上限')
    for i,v in enumerate(q.l1_saturated_fraction*100):axs[0].text(v+.5,i,f'{v:.1f}%',va='center')
    vals=np.array([[pick(S,market=m,method=v,reference='M6_q',frequency='M',period='all').iloc[0].mean_delta_pp for v in ['strength_half','strength_double']] for m in MARKETS]);heat(axs[1],vals,[MN[m] for m in MARKETS],['λ=0.25 减半','λ=1.00 加倍'],fmt='{:+.3f}');axs[1].set_title('替代强度相对原版：平均月差（百分点）',fontsize=12);fig.tight_layout()
    book.figure('15_强度并非自动开关',fig,'关键发现：M6_q几乎一直在修复','G=Σ|u|。原版93%～100%的日期达到G=1，各市场从未完全关掉修复。G=1并不代表每只股票的g=±1；股票特征的大小和维度相互抵消仍会降低实际倾斜。')


def main():
    S=read('summary');I=read('paired_inference');PERF=read('performance');R=read('rank_preservation');W=read('weight_diagnostics');C=read('style_correlations')
    book=Book()
    # Prose is written after the fixed replays, using automatically filled evidence.
    prose(book,S,I,PERF,R,W,C)
    book.finish()
    print('Saved',r.HERE/'M6_q_解释报告.html','PDF pages',book.pages,'figures',len(book.figures))


def prose(book,S,I,PERF,R,W,C):
    def stat(m,v='M6_q',b='A',freq='M',period='all',col='mean_delta_pp'):
        return pick(S,market=m,method=v,reference=b,frequency=freq,period=period).iloc[0][col]
    book.textpage('M6_q：稳定来自哪里，边界又在哪里？',[
        '这次做了什么：6个市场、每市场41个因子、20种方法，共4920条因子账户路径；其中17种改动在读取新实验收益前固定。所有比较沿用10%的每日主动退出只数上限。',
        '最有支持的解释：M6_q用半年尺度的历史风格表现给原分数做有限修正，再将风格配方按季度冻结。它在不同市场选择不同方向，避免频繁更新在多数市场引入不利的变化。',
        '不能简单归因于“长期低波、低流动性”或“六个独立信号分散风险”。美股常偏高成交额；六个特征的有效维数只有1.84～2.47。简化方案在个别市场也会更好。',
        '必须修正的印象：M6_q并非所有市场都稳定胜过A。标普500、科创50的月胜率只有45.7%；科创50的最大回撤仍达53.1%。',
        '最值得继续研究的缺口：归一化后总强度在93%～100%的日期已达上限。现有方法擅长选择修复配方，却几乎没有真正的“不修复”开关。'
    ])
    book.textpage('从零理解：你需要的六个概念',[
        '因子：一条给股票打分的规则。例如“价格变化”“成交活跃程度”的某种计算。这里有41个原因子，每个因子都有自己的股票账户；组合日收益取41个账户的等权平均。',
        '风格：股票的一种属性。liq表示过去若干天的平均成交金额，是流动性的代理；vol表示过去若干天收益变化的标准差，是波动率。5、20、60是属性的计算天数，不是六种预测期限。',
        '影子账户：假设一直按某一种修复规则交易的模拟账户。一组偏高风格，一组偏低风格。两组收益作差，帮助判断哪边更合适；它不是股票指数收益，也不占实际资金。',
        '择时：这里主要是在判断什么时候偏哪种股票风格，而不是预测市场涨跌、在股票和现金之间进出。M6_q是多头选股修复，负系数也不等于做空股票。',
        'A与B：A直接按原因子排序买股；B在四种20日风格修复里，按前两个完整季度的表现选择一项，若没有正增益则不修复。M6_q则把六个连续风格信号合成一份配方。',
        '胜率：若一个月M6_q收益3%、A收益2%，它胜过A，收益差为1个百分点；即使两者都亏钱，少亏的一方也算胜出。胜率高不代表总利润一定高。'
    ])
    book.textpage('精确公式：为什么是“有限修复”？',[
        '第一步：d(k,t)=高风格影子账户日净收益−低风格影子账户日净收益。m(k,t)取截至t−2的126个交易日d的平均值，避开最近尚未可靠结算的信息。',
        '第二步：q(k,t)取历史|m|的90%分位数，至少已有250个有效m。原始系数w=clip(m/q,−1,1)，也就是比值超过1按1处理，低于−1按−1处理。历史不足时记0。每季度首个交易日算一次并持有到季末。',
        '第三步：u(k)=w(k)/max(1,Σ|w|)。股票的风格排名x在−1到1之间，g=Σu(k)×x(k)。Σ|u|≤1，所以|g|≤1。u是配方系数，不是六只资产的资金比例。',
        '第四步：新分数=A×(1+0.5g)。因此乘数在0.5到1.5之间，正负号不会颠倒。如果两只股票的正分数相差超过3倍，这个乘数无法把两者的高低关系翻转。邻近名次仍可能改变。',
        '保护有边界：符号和大量排序被保留，不代表持仓不变，更不保证收益改善。实测分数秩相关约0.973～0.978，理想入选股票重合约83%～85%，真实持仓只数重合约50%～53%。'
    ])
    charts(book,S,I,PERF,R,W,C)
    book.textpage('实验结论：哪些解释获得了支持？',[
        '慢更新：每月、每周、每日更新在5/6市场的平均月收益均低于季度更新，上证50是例外。每日更新相对原版每月差：纳指−0.300、沪深300−0.285、中证1000−0.222个百分点。费用加回后差距几乎相同。',
        '方向具有市场差异：冻结2022年前的配方，沪深300每月落后原版0.557、上证50落后0.273、中证1000落后0.099个百分点；但标普500、纳指、科创50的平均值并未落后。动态择时的增量不能在所有市场上一概而论。',
        '六维融合并非六份独立保险：仅保留liq20、vol20，5/6市场平均月收益下降；但月胜率不一定更低。只用流动性在三个市场平均更好，说明没有统一的最优删减规则。',
        '半年尺度优于更短的63日：63日版本在6/6市场的平均值更低；252日版本在4/6更低。现有证据支持保留126日作基准，但不证明126恰好是最优参数。',
        '修复强度：减半在6/6市场平均更低；加倍在4/6略高，却没有可靠的普遍增益。原版0.5是可保留的基准，不应把“温和有保护”夸大为“任何更强修复都更差”。'
    ])
    book.textpage('失败案例和改进实验同样重要',[
        '2025Q3不是所有市场共同失败。沪深300的M6_q在3个月都胜过A；中证1000则3个月都落后A，平均每月落后0.845个百分点。中证1000季初仍主要偏低成交额、低波动，事后高风格影子账户反而全部占优。',
        '这说明同样的低频规则会在市场风格延续时受益、反转时滞后。但影子信号代理并不是实际利润归因，不能把六个线性贡献直接解释为账户的真实损益。',
        '唯一预设改进候选：75%原版有效配方＋25%在2022年前冻结的配方。六市场同期平均月增量为−0.0289个百分点；3个月分块95%区间为[−0.0665,+0.0097]，6个月分块为[−0.0719,+0.0165]。不建议替换原版。',
        '统计边界：主分析只有46个月、15个完整季度；6个市场与41个因子并不独立。102个单市场干预比较经过保守的多重校正后，主设定下没有一项区间完全离开0。因此“5/6更好”等主要是描述性机制证据。',
        '这些历史已被多轮研究查看过，不是新的未见测试集。无前视的逐日计算与从未见过的验证样本是两回事；后者本轮并不存在。'
    ])
    book.textpage('复现与继续研究的落点',[
        '入口：M6_q_解释报告.html为完整文字、内嵌图片和可交互的小例子；本PDF是便于阅读和分享的图文导读。results内保留15张新PNG及各项CSV；旧weight_example.py和旧图片未覆盖。',
        '复现：先运行research.py --resume，再运行analyze.py和report.py。三个信息截止/账户克隆/修复边界测试由test_research.py执行。逐日账户保存在runs/m6_explained，旧研究文件只读。',
        '审计：六市场A、B、M6_q的逐日因子收益和组合交易指标与原记录一致；18项原有月胜率核对通过。影子均值和季度权重独立重算通过，所有主动退出只数均未超过10%上限。',
        '训练边界：原方向在2018年标普500样本确定；原版在线账户通常2020年启动，科创50为2020年7月。M6_q本身不拟合未来收益标签；冻结配方仅用2022年7月前信息。本轮统一干预期从2022年7月开始。',
        '建议的下一步：把“方向是否失效”和“是否停止修复”设为独立问题，保留慢配方，单独研究强度开关。先用可用历史确定触发器，再冻结到新增日期检验，同时保留A/B/M6_q对照；不要根据这张历史表为六市场各挑一个赢家。'
    ])

    # Full written explanation. All numerical claims use the same fixed comparison window.
    headline='<div class="callout"><b>我的判断：</b>M6_q值得继续作为主基准。它的优势更像“慢速、有限幅度、按市场调整的风格修复”，而不是精准预测每一次行情。它比B的月胜率在六个市场都超过50%，但对A的优势主要集中在四个市场；本轮没有得到可以确认替换它的改进方案。</div>'
    headline+='<p>本次独立重放了<b>6个市场×20种方法×41个因子账户</b>，并事先固定17种对照改动。以下解释区分三种证据：<b>数学保证</b>（由公式直接推导）、<b>样本观察</b>（数据中呈现的关系）、<b>干预对照</b>（仅改一个机制后重放真实账户）。后两者不能保证未来仍然成立。</p>'
    headline+='<p>有三个结论需要放在前面：第一，六个风格特征其实只有约两类独立信息；第二，季度更新的优势在五个市场可见，费用差异不是主要解释；第三，归一化后的总强度几乎一直饱和，M6_q还不是一个完善的“该不该修复”诊断器。</p>'
    book.section('1. 先给结论：为什么值得保留，又不能神化',headline+book.embed('04_胜率与因子覆盖'))

    body='<p><b>因子就是一张股票评分表。</b>同一天，给每只股票一个数，排序越靠前越值得买。这里的A是原评分规则；每个市场有41个这样的因子，分别持仓、分别计算收益。研究中的组合先把41个账户的日收益等权平均，再按天复利。</p>'
    body+='<p><b>修复就是在保留原评分信息的基础上调整排名。</b>它不是修改过去价格，也不是在亏损之后把损失抹掉。M6_q为股票增加一个“现在更适合哪种风格”的乘数。它不直接预测指数涨跌，也不以减仓到现金为主要动作。</p>'
    body+='<p>同一个市场的41个因子使用同一组六维配方，各自保留自己的原分数和账户。也就是说，M6_q诊断的是这组因子共有的市场风格偏好，<b>并没有为每个因子单独判断失效原因</b>。这种共享减少需要单独选择的规则，但本轮没有做逐因子专属信号的对照，不能直接宣称共享本身带来了多少收益。</p>'
    body+='<p><b>风格</b>描述股票属性：liq是过去若干天的平均成交金额，大表示成交更活跃；它只是流动性的代理，不等于买卖价差或真实冲击成本。vol是日收益变化的标准差，大表示涨跌更剧烈。各取5、20、60个交易日，组成<code>liq5、liq20、liq60、vol5、vol20、vol60</code>。约20个交易日相当于一个月，具体随市场日历变化。</p>'
    body+='<p><b>影子账户</b>是模拟的反事实对照：保持原来的41个因子、交易费用和持仓约束，一组始终给“高于中位数”的某风格股票施加1.5倍分数，另一组给“低于中位数”的股票施加1.5倍分数，其余股票乘1。比较两组账户的平均日净收益，就知道近期哪一种修复方向占优。这是修复策略的历史成绩，不是纯粹高风格股票篮子减低风格股票篮子。</p>'
    body+='<p><b>B与M6_q的区别：</b>B在高/低20日成交额、高/低20日波动率四种修复里，根据最近两个完整季度相对A的平均增益选一种；都没有正增益则回到A。M6_q用六个连续信号融合，不只选单项。B是二元条件修复，M6_q使用连续风格排名，因此二者差异不只是维度数。</p>'
    body+='<p><b>“q”在方法名M6_q里指quarterly（季度更新）。</b>后面公式中的q<sub>k,t</sub>另指用于标准化的历史分位数，二者不要混淆。权重为负意味着偏向该风格较低的一侧，实际股票账户依然只做多。</p>'
    book.section('2. 零基础词典：A、B、风格和影子账户',body+book.embed('01_机制流程'))

    body='<h3>第一层：判断哪个修复方向最近较好</h3><p>记d<sub>k,t</sub>为第k个风格的高侧影子账户收益减低侧收益。正数代表高侧修复近期更好，负数代表低侧更好。所有六个维度使用同一个126交易日观察期；5、20、60只决定股票属性如何计算。</p>'
    body+='<div class="formula">d(k,t) = 高风格影子账户日净收益 − 低风格影子账户日净收益\nm(k,t) = [d(k,t−127) + … + d(k,t−2)] / 126\nq(k,t) = 历史全部可用 |m(k,s)| 的90%分位数（至少250个有效值）\nw(k,t) = clip[m(k,t) / q(k,t), −1, 1]</div>'
    body+='<p>clip是“截断”：1.4变成1，−1.4变成−1。分位数给每个市场、每个风格一把自己的尺子，避免天然波动较大的序列只因量纲就主导配方。历史不足或尺度为零时，原版把权重设为0。尺度包含当日已能计算的m，但该m只使用截至t−2的收益。<b>90%是历史尺度位置，不是预测正确概率。</b></p>'
    body+='<p>每季度第一个交易日计算出的六个w，固定到季末。个股特征用截至前一交易日的数据，原因子和风格截面排名每天更新。因此季度冻结并不等于持仓三个月不动。</p>'
    sig=pd.read_parquet(r.OUT/'csi300/signals.parquet');day=pd.Timestamp('2023-04-03');row=sig.loc[day];wvec=row[['quarter_'+k for k in r.DIMS]].to_numpy(float);den=max(1,abs(wvec).sum())
    body+=f'<h3>一个可核对的真实数字</h3><p>沪深300、liq20、2023年4月3日：观察窗口是2022年9月21日至2023年3月30日的126个交易日。高侧减低侧平均每天<b>{row.mean_liq20*10000:+.4f}bp</b>，历史尺度为<b>{row.scale_liq20*10000:.4f}bp</b>，所以原始w={row.quarter_liq20:.6f}。这说明过去半年偏低成交额的修复更好。六个|w|之和为<b>{den:.6f}</b>，故该维度最终有效系数u为<b>{row.quarter_liq20/den:.6f}</b>，不是投入82.84%的资金去做空。</p>'
    body+=book.embed('02_真实权重计算')
    body+='<h3>第二层：把六个方向合成股票的乘数</h3><div class="formula">u(k) = w(k) / max(1, Σ|w(k)|)\nx(i,k) = 股票i在第k个风格的截面排名，范围[−1,1]\ng(i) = Σ u(k) × x(i,k)\n修复分数(i) = A(i) × [1 + λ × g(i)]，原版λ=0.5</div>'
    body+='<p>截面就是“同一天把可选股票放在一起”。成交额最高的股票liq排名接近1，最低接近−1，中间接近0。原始因子也先变成带固定方向的截面排名分数。方向在2018年标普500样本确定，之后共享到所有市场。</p>'
    body+='<p>由三角不等式，|g|≤Σ|u|≤1，因此乘数必在[0.5,1.5]，原分数正负号不变。对两个正分数，如果较大者超过较小者3倍，那么即使大者乘0.5、小者乘1.5，仍无法交换顺序。这是<b>数学保证</b>；它不保证月收益、不保证全市场排名相关有固定下界，也不保证持仓只改一点点。</p>'
    book.section('3. 严格公式与真实算例：从历史收益到新分数',body+book.embed('03_股票排序例子'))

    body='<p><b>分数上的温和，不等于持仓上的微小。</b>实测六市场的平均Spearman秩相关为0.973～0.978，说明大部分股票相对顺序保留。理想前20%入选名单的重合率约83%～85%，但实际持仓的只数重合仅约50%～53%。</p>'
    body+='<p>这个差异来自三个层次：全股票排序的相关性可能掩盖入选边缘的变化；每日只允许少量主动退出，当前持仓还记得过去的排名；A与M6_q长期走出了不同的持仓路径。最后一项是与执行规则相符的解释，本轮没有改变调仓上限来单独识别其贡献。由此不能只凭“相关性0.98”就宣布因子完全没变；也不能只凭持仓不同就宣布原因子已被破坏。</p>'
    body+='<p>本轮的“保留信息”标准分三层看：符号与排序、理想入选名单、真实账户持仓。收益是否改善必须另行检验。图中按每月首个交易日采样，再按因子求时间平均；没有把每天相近的观测当成大量独立证据。</p>'+book.embed('08_保留原因子')
    body+='<div class="toy"><b>动手看：总强度与修复系数有什么不同？</b><p>下表为教学数据。拖动R（六个原始系数绝对值之和），观察归一化后G=min(1,R)；R超过1后，单纯同比例放大配方已经不再提高总强度。λ决定最后乘数的幅度。</p><label>原始总量 R <input id="raw" type="range" min="0" max="2" step="0.05" value="1"></label><br><label>修复系数 λ <input id="lam" type="range" min="0" max="1" step="0.05" value="0.5"></label><p id="strength"></p><table><thead><tr><th>股票</th><th>A分数</th><th>g</th><th>乘数</th><th>新分数</th><th>新排名</th></tr></thead><tbody id="toybody"></tbody></table></div>'
    body+='''<script>(()=>{const rows=[['甲',.90,-.8],['乙',.75,.8],['丙',.65,.1],['丁',.40,.7],['戊',-.10,-.8],['己',-.50,.8]];function update(){let R=+document.getElementById('raw').value,L=+document.getElementById('lam').value,G=Math.min(1,R);let values=rows.map((a,i)=>({name:a[0],A:a[1],g:a[2]*G,m:1+L*a[2]*G,i}));values.forEach(a=>a.score=a.A*a.m);[...values].sort((a,b)=>b.score-a.score||a.i-b.i).forEach((a,i)=>a.rank=i+1);document.getElementById('strength').textContent=`R=${R.toFixed(2)}，G=${G.toFixed(2)}，λ=${L.toFixed(2)}；理论乘数范围[${(1-L*G).toFixed(2)}, ${(1+L*G).toFixed(2)}]。`;document.getElementById('toybody').innerHTML=values.map(a=>`<tr><td>${a.name}</td><td>${a.A.toFixed(3)}</td><td>${a.g.toFixed(3)}</td><td>${a.m.toFixed(3)}</td><td>${a.score.toFixed(3)}</td><td>${a.rank}</td></tr>`).join('')}document.getElementById('raw').addEventListener('input',update);document.getElementById('lam').addEventListener('input',update);update()})();</script>'''
    book.section('4. 怎样判断“修复”还是“破坏”？',body)

    body='<p>本轮使用相同的六市场行情、成分资格、41因子、已冻结的方向、停牌和交易限制。买入费5bp、卖出费15bp，均继承原账户。每日主动退出只数上限为目标持仓的10%：标普500为10只，纳指2只，沪深300为6只，科创50和上证50各1只，中证1000为20只。</p>'
    body+='<p><b>这个10%不是总成交金额上限。</b>成分资格被撤销造成的强制退出、等权目标引起的存量股票金额调整沿用原执行规则；因而双边日换手率可以超过10%。季度首日配方改变，也不能越过这条主动退出约束。</p>'
    body+='<p>A、B、M6_q从原在线起点连续重放。所有17个替代方法，在2022年7月1日首次干预前<b>复制M6_q完全相同的现金和持仓</b>，然后各自执行规则。这样比较的是改变规则后的增量，而不是谁用全现金重启、谁背着旧持仓。A和B维持各自真实的连续路径。</p>'
    body+='<p>主统计期为<b>2022年7月至2026年4月的46个完整月</b>；季度统计为2022Q3至2026Q1的15个完整季度。原始账户跑到2026年5月28日；不完整的5月不放入月胜率，未完结的2026Q2不放入季度胜率。完整月和完整季度的截止时间因此不同。</p>'
    body+='<p>所谓训练集，需要分开说：①原因子方向由2018年标普500确定；②M6_q没有拟合未来收益标签，每个时点用自己的可用历史计算126日均值和尺度；③冻结风格对照仅取在线起点至2022年6月底的有效配方均值；④本轮2022年7月以后虽为统一干预观察期，但我们已经在此前研究中多次看过，<b>不是从未见过的测试集</b>。科创50历史较短，252日版本有33个交易日触发历史不足回退，最初该季度还会继续持有季初回退配方。</p>'
    body+='<p>审计结果：六市场A/B/M6_q的逐日因子收益和组合收益、换手、费用、现金、陈旧价格权重均复现原记录，最大误差为0；原生风格倾斜用保存的float32数据执行，独立双精度计算的差异仅在float32舍入范围内。原始126日信号和季度权重重算一致；18项历史月胜率核对通过；没有主动退出超过上限的情况。</p>'
    book.section('5. 对照实验怎样保证可比？数据与训练边界',body)

    rows=[]
    for m in MARKETS:
        rows.append([MN[m],f'{stat(m,col="win_rate")*100:.1f}%',f'{stat(m,b="B",col="win_rate")*100:.1f}%',f'{stat(m,b="both",col="win_rate")*100:.1f}%',f'{stat(m):+.3f}',f'{stat(m,b="B"):+.3f}',f'{stat(m,col="factors_winning_majority"):.0f}/41',f'{stat(m,b="B",col="factors_winning_majority"):.0f}/41'])
    baseline=pd.DataFrame(rows,columns=['市场','月胜率对A','月胜率对B','同时胜A/B','月均差对A(pp)','月均差对B(pp)','多数月份胜A的因子','多数月份胜B的因子'])
    body='<p>“最终赚更多”只看终点。“多数时间有效”则看一个个互不重叠的月是否胜出。这里以收益差&gt;10⁻¹⁰记为赢，近似相等记平，平局保留在分母。比如纳指对B为31/46=67.4%，不是未来67.4%的保证概率。</p>'+table(baseline)
    body+='<p>沪深300最符合“修复多数时间都有用”的直觉：对A月胜率71.7%，40/41个因子在多数月份胜过自己的A。中证1000也有较广的因子覆盖。相反，标普500和科创50对A仅45.7%，平均月增量分别只有0.006和0.020个百分点；它们不支持“无论何时都应修复”。科创50对B的组合月胜率虽58.7%，但多数月份胜B的因子只有18个，也没有覆盖多数因子。</p>'
    body+='<p>如果按季度看，沪深300对A是14/15=93.3%，纳指、上证50、中证1000为12/15=80%；但科创50对A和对B均只有6/15=40%。同一个策略的“稳定”会随评价尺度变化。季度样本更少，不能因为百分比高就忽视误差；标普500对A季度胜率66.7%，平均季度差却略负，也说明频率和金额并不等价。</p>'
    body+='<p>未做跨市场多重校正的3个月分块95%区间中，纳指对B月胜率约54.3%～80.4%，沪深300对A约60.9%～82.6%。多数其他区间仍跨过50%。这些区间是对已有样本的依赖结构做近似，不是实际胜率的绝对保证。</p>'+book.embed('05_相对净值路径')+book.embed('14_收益与风险边界')
    body+='<p>科创50最大回撤为−53.1%，比A的−51.0%还深。这里的稳定是相对效果和参数表现的概念，不是本金安全，也不是指数下跌时自动防守。</p>'
    book.section('6. “稳定”究竟有多稳定？逐市场核对',body)

    body='<p>最重要的对照是：把2022年7月前的有效配方取平均，之后永远不变。如果这样也一样好，那么M6_q的优势可能主要是长期固定风格，未必需要动态择时。</p>'
    body+='<p><b>结果存在明显市场差异。</b>冻结配方相对原版，沪深300平均每月−0.557个百分点、上证50−0.273、中证1000−0.099；标普500+0.049、纳指+0.009、科创50+0.036。后面三个正数很小、区间宽，不能当成可靠提升，但它们足以阻止我们声称“每个市场都必须动态更新”。</p>'
    body+='<p>固定平均配方可能因历史正负抵消而更弱。因此又做了“固定历史方向比例、使用当前原版总强度”的控制。沪深300仍−0.555、上证50−0.265、中证1000−0.097；纳指则+0.097、标普+0.070、科创+0.062个百分点。<b>在前三个市场，方向/分配随时间改变确实有描述性增量；后三个市场没有同样强的证据。</b>这里“方向”包括各维度的正负及相对比例，并非只变符号。</p>'
    body+='<p>另把六个方向完全反转：沪深300每月−0.960、纳指−0.584、中证1000−0.423、上证50−0.368；标普则+0.022。方向并不是完全无关的装饰，但也不是每个市场都被正确识别。以上干预同时经过真实股票排序与执行，仍属于已知历史上的对照证据。</p>'
    body+='<p>风格路径图能解释为什么不能统一说“只是低波、低流动性”：评估期标普和纳指的流动性有效系数平均为正；沪深300、中证1000更多为负。六维总绝对权重中，负方向份额在美股约29%～36%，沪深300和中证1000约70%～72%。<b>长期偏好确实存在，但方向取决于市场，且会变化。</b></p>'+book.embed('06_六维风格路径')
    book.section('7. 稳定来源之一：方向有效，但不能全归因于择时',body)

    body='<p>“六个维度”容易让人联想到六个互不相关的专家。但liq5与liq60的截面相关性约0.85～0.95，同一股票的短、中、长窗口成交额排名通常相似。六维特征的有效维数约1.84～2.47。它衡量输入冗余，并不是投资组合风险里的六个独立押注。</p>'+book.embed('07_六维并不独立')
    body+='<p>仅保留liq20和vol20，5/6市场的平均月收益下降，原版比这个简化版平均多约0.010～0.110个百分点，标普则简化版略高0.004。但简化版在纳指、标普、科创50的月胜率仍超过原版50%；这提醒我们，原版的部分收益优势可能来自少数幅度较大的月份。</p>'
    body+='<p>只留最强一个维度，同时保持总强度：中证1000和上证50平均更好，另外四个更差。保留方向但把权重等分：三个市场平均更好，三个更差，上证50损失最多。只保留流动性：三个平均更好、三个更差；只保留波动率：科创50更好，其余五个更差。</p>'
    body+='<p><b>能支持的解释是“多个时间尺度提供了平滑、折中和互补机会”，不是“六维分散一定更好”。</b>多尺度降低对单个属性窗口的依赖，是合理的机制假设；收益对照只部分支持它。只有改变参数仍普遍有效、且在新时期重复出现，才能把它上升为稳健结论。</p>'+book.embed('09_完整对照实验')+book.embed('10_对照实验月胜率')
    book.section('8. 稳定来源之二：多尺度融合，而非六份独立保险',body)

    body='<p>在信号的计算完全相同、交易上限完全相同的情况下，只把配方更新频率改成月、周、日。结果三种更频繁方案均在5/6市场的平均月收益低于季度版；上证50例外。</p>'
    body+='<p>每日更新相对M6_q：标普−0.012、纳指−0.300、沪深300−0.285、科创−0.151、中证1000−0.222个百分点/月，上证50+0.088。更频繁并没有在多数市场带来更好的趋势跟随。</p>'
    body+='<p>为确认这不是主要靠少付手续费，我们把每条已执行路径的当日费用加回，再复利到月度。原版相对每日更新的优势，纳指从0.2995变为0.3012，沪深300从0.2848变为0.2854，中证1000从0.2217变为0.2226个百分点。方向与数量级几乎不变。<b>这是同一路径的费用敏感性诊断，不是重新跑了零费用最优账户。</b></p>'
    body+='<p>为什么慢反而可能更好？126日均值本来就在观察半年趋势。把每天很小的变化立刻传导给选股排序，可能追逐短暂波动，或让持仓在旧名单尚未换完时又收到新配方。季度冻结减少这种干扰，相当于对策略的时间变化加了一条约束。<b>这是与实验相符的解释；本轮没有把“预测噪声”和“执行滞后”单独分离到一个精确收益占比。</b>上证50的例外也表明慢并非普适真理。</p>'
    body+='<p>把观察期从126日改成63日，六市场平均都更差；改成252日，四个更差、两个略好。一个合理解释是半年在当前样本中折中了短期波动与过长记忆，但这不等于我们已经证明了“126为全局最优”。</p>'
    body+='<p>另外，历史影子账户在部分季度末缺少已结算收益，原版填0。我们改为126个交易日窗口内忽略缺失、至少101个有效值后再计算，平均月变化大多很小：约−0.015～+0.004个百分点。它不支持“稳定主要来自填零的偶然效果”。这个对照改变的是缺失处理，<b>并没有恢复那些缺失日的真实影子收益</b>。</p>'
    book.section('9. 稳定来源之三：慢更新与半年记忆，主要不是省费用',body)

    body='<p>原版令G=Σ|u|≤1，看上去似乎能在信号弱时自动少修复。数学上确实可以；但六个|w|相加很容易超过1，归一化后便达到G=1。<b>本次评估期，六市场在93.4%～100%的交易日已经饱和，而且没有一天六个维度全为0。</b></p>'
    body+='<p>所以当六个原始信号一起变弱、但绝对值总和仍大于1时，同倍数的弱化会被归一化抵消。原版更多是在改变“配方的相对比例”，而不是决定“是否不修复”。还要注意，G=1不表示每只股票都被拉满；若各维度相互抵消，或个股特征接近中间，g仍会较小。</p>'+book.embed('15_强度并非自动开关')
    body+='<p>将λ从0.5减到0.25，六市场平均月收益均低于原版；加到1，四个略高、两个略低，最大的正值在沪深300，每月+0.066个百分点，但未得到多重比较后的可靠优势。λ=1时乘数范围变为[0,2]，保护边界也更宽；它改变的是股票排序，不是加杠杆或提高10%调仓上限。</p>'
    body+='<p><b>因此不能把“有限修复”说成收益最优的证明。</b>它是一条可验证的结构约束，加上当前参数对照后，原版0.5仍是合理基准。本次没有找到跨市场可信的统一强度提升。</p>'
    book.section('10. 最重要的新发现：当前M6_q几乎没有“不修复”开关',body)

    body='<p>不能把“2025Q3没抓到”概括到全部市场。沪深300原版M6_q在Q3的三个自然月全部胜过A，平均月增量+0.711个百分点；中证1000则三个自然月全部落后A，平均月增量−0.845个百分点。上证50Q3仍为2/3月胜A，但2025年10月以后7个月只有2个月胜A。失效发生在哪个市场、哪个阶段，必须分别看。</p>'+book.embed('11_分时期稳定性')
    body+='<p>事后看中证1000，2025Q3季初对三个流动性维度的有效系数约−0.245、−0.267、−0.129，对短中期波动率也主要为负；但Q3高侧减低侧影子收益的累加在六维全部转正，约+2.0～+4.7个百分点。这是明确的风格延续假设失效：它仍按过去偏低风格，后来较高风格表现更好。</p>'
    body+='<p>沪深300季初三个流动性系数却已经为正，对应Q3高成交额影子方向获利；它同时仍偏低波动，二者产生对冲。这能解释同一套规则为何在两市场遇到不同结果。图左只计算u×影子收益差，属于“方向是否押对”的诊断代理；真实股票排序、执行约束和收益复利都是非线性的，<b>不能把左边求和当成实际利润的精确归因</b>。</p>'+book.embed('12_Q3信号与真实收益')
    body+='<p>这也解释了为何“全面加快更新”不是已经成立的补救：更快会减少部分反转滞后，却同时破坏其他时期的持有纪律。全样本每日、每周控制已经显示这种代价。更有价值的下一问是：能否在方向出现可信的失效迹象时有条件减弱修复，而不把所有小变化都当成新趋势？本轮尚未证明存在这样的可靠诊断器。</p>'
    book.section('11. 2025Q3的反例：失效不是统一发生的',body)

    body='<p>我在读取新重放结果前，只指定了一个改进候选：<b>u新=0.75×u原版+0.25×u历史固定</b>。历史固定配方仅用2022年7月前的记录，之后不再重估；没有尝试多个混合比例再挑最好。</p>'+book.embed('13_改进候选与不确定性')
    body+='<p>它的六市场同期平均月增量为<b>−0.0289个百分点</b>，仅2/6市场均值为正；同期六市场平均增量为正的月份占36.96%。3个月分块95%区间为[−0.0665,+0.0097]个百分点，6个月分块为[−0.0719,+0.0165]。既没有平均改善，也没有排除零增量，<b>不建议用它替换原版</b>。</p>'
    body+='<p>所有17个单市场干预的102项比较都保留在表中。用3个月分块、10万次循环bootstrap，并对102项均值差作Bonferroni同时区间后，没有任何一项区间完全离开0。6个月敏感性下有三项显著负差：沪深300反向、沪深300每周更新、上证50等权方向；没有正差通过。因为两种块长的结论不同，不能只报告有显著性的那一种。</p>'
    body+='<p>这不是说实验毫无信息，而是需要控制措辞：固定方向、缩短信号、频繁更新等对照给出了可重复核对的收益变化，帮助排除某些简单解释；46个月的样本和很多并行比较，却不足以确认细小提升。多重校正也不能撤销此前多轮研究对这段历史的反复查看。</p>'
    book.section('12. 有得到更好的M6_q吗？这次没有确认',body)

    body='<p><b>我建议保留原版作为主基准，把下一步的改进目标收窄为“何时降低修复强度”。</b>这比继续叠加一个复杂趋势模型更直接对应本轮发现：配方有作用，但总强度长期饱和、缺少关闭机制。</p>'
    body+='<p>第一条研究线是明确分离“配方方向”和“修复强度”：保留季度u的方向比例，用独立的0～1门控系数控制λ或u的整体大小。触发器只能使用当时已结算的历史信息，例如近期修复影子相对A的恶化、长期和短期方向的持续冲突；不能用未来一个季度的输赢定义当日状态。</p>'
    body+='<p>第二条是判断“信号相互确认”是否真的可靠。六维有冗余，三个流动性窗口同向不能简单算三票；应先按流动性、波动率两类信息合并，再检查它们是否持续分歧。不过分歧有时恰好能带来对冲收益，不能未经对照就把分歧自动当成停修复的理由。</p>'
    body+='<p>第三条是把市场差异变成事先规则，而不是事后选赢家。沪深300与中证1000更像需要动态方向；标普、科创50则缺少稳定胜A的证据。未来如果做分市场参数，必须在训练期锁定市场分类和阈值，再在新增数据上统一检验。无论哪条线，都继续保留A/B/M6_q三条基准和10%上限，报告多数月份、多数因子及最差阶段。</p>'
    body+='<p>本轮没有把这三条思路包装成已验证改进。当前历史已经被反复研究，继续在同一表上找最优触发器很容易扩大选择偏差。下一次确认性结论应来自冻结方案之后新增、未参与挑选的时期。</p>'
    book.section('13. 继续研究应瞄准什么？',body)

    body='<h3>统计口径</h3><p>月收益R=∏(1+r日)−1；均值增量=各月(替代策略R−参考策略R)的算术平均；1个百分点=100bp。月胜率=严格正增量月份数÷完整月份数。因子覆盖分别以各因子的月收益计算，不把因子月收益平均后冒充组合月收益。最大回撤从共同起点净值1计算，年化波动率使用日收益标准差×√252。</p>'
    body+='<p>bootstrap意为重复抽取已有时间片段来估计不确定性。我们同步抽取六市场同一组月份，循环3个月块为主、6个月块为敏感性，每次拼接并截为46个月，做100000次。这样保留块内连续性和市场同期共振；仍依赖这段历史代表未来的近似。均值差区间用百分位法；102项同时区间每端尾概率为0.025/102，10万次抽样每端约25个极端样本，尾部估计本身有Monte Carlo误差。随机种子=20261110+块长。</p>'
    body+='<p>单一收缩候选的预设主终点是六市场同期等权平均的月收益差，其余单市场结果和胜率为描述性次终点。该平均只是统计摘要，不假设六个市场独立，也不模拟一个带汇率、时区和跨国资金调拨的实际组合。没有把41个相关因子当成独立试验，没有对多数月份的胜率声称贝叶斯后验概率。</p>'
    defs=[('M2_q','仅保留liq20、vol20，重新用max(1,Σ|w|)归一化。'),('liq_only_q / vol_only_q','仅保留对应三个维度，重新归一化；同时改变配方和可能的总强度。'),('winner_q','将原版总强度全部给|w|最大的维度，保留该维度方向；固定维度顺序解决并列。'),('equal_sign_q','原版总强度均分到非零维度，保留各自正负号。'),('reverse_q','原版有效系数全部反号。'),('static_pre2022','冻结在线起点至2022年6月的有效配方日均值。'),('static_direction_q','固定历史平均配方的方向和比例，总强度使用原版当期数值。'),('monthly / weekly / daily','相同126日信号、相同历史尺度，分别按月首、周首、每日更新；周从周一开始。'),('lookback63_q / lookback252_q','只改历史收益观察长度；自己的250个有效均值形成尺度，历史不足回退到原版当日信号，再季度冻结。'),('strength_half / strength_double','配方不变，λ分别0.25/1.00。'),('shrink25_static','75%原版＋25%历史冻结有效系数，混合后不再归一化。'),('observed_only_q','126交易日窗口忽略缺失影子值，至少101有效值；不插值，不恢复缺失真值。')]
    body+=table(pd.DataFrame(defs,columns=['方法','精确定义']))
    body+='<h3>局限与文献定位</h3><p>原版不拟合未来标签，不代表完全没有“训练选择”：126、90%、250、0.5、六维结构和季度更新都经过研究过程；这段历史也已被反复使用。我们验证的是当前代码、缓存和账户的一致性，继承既有行情与成分资格数据，没有另行重建整个原始数据供应链，也没有证明可实现的无限容量。</p>'
    body+='<p>先前发现的M6_state训练标签跨界问题不用于本轮论证。原生M6_q不读取那套未来63日目标，也不依赖M6_state参数；本报告不把M6_state的旧排名当成严格样本外比较。关于“复杂模型不如简单模型”，本轮并未对所有模型做复杂度的随机化控制，不能把它视为已识别的因果结论。</p>'
    body+='<p>与外部研究的关系只能是启发：<a href="https://www.aqr.com/Insights/Datasets/Time-Series-Momentum-Original-Paper-Data">Moskowitz、Ooi、Pedersen的时间序列动量研究及AQR原始数据说明</a>考察资产自身过去收益与未来表现，资产、样本和策略均不同于本项目。<a href="https://arxiv.org/abs/2009.04824">Falck、Rej、Thesmar关于因子动量的研究</a>进一步提醒，因子动量可能与股票动量及因子暴露重叠，需要控制这些来源。这些论文不构成M6_q的独立验证；本轮也没有做完整的股票动量或Barra暴露回归归因。</p>'
    body+='<h3>文件和复现</h3><p>主入口：本HTML（全部图片内嵌，可离线阅读）；<a href="results/M6_q_图文报告.pdf">图文导读PDF</a>；<a href="protocol.json">实验协议</a>；<a href="research.py">账户重放代码</a>；<a href="analyze.py">统计代码</a>；<a href="report.py">报告代码</a>；<a href="test_research.py">信息时点与账户克隆测试</a>。</p>'
    body+='<div class="formula">.venv/bin/python possible_dir/m6_explained/test_research.py\n.venv/bin/python possible_dir/m6_explained/research.py --resume\n.venv/bin/python possible_dir/m6_explained/analyze.py\n.venv/bin/python possible_dir/m6_explained/report.py</div>'
    body+='<p>原始新重放账户、逐日配方、风格路径和校验哈希在<code>runs/m6_explained/&lt;market&gt;</code>，保留旧研究输入只读。HTML只是展示，不发起网络请求，不自动执行研究代码。</p>'
    csvs=['summary','factor_summary','window_paths','performance','rank_preservation','weight_diagnostics','style_correlations','paired_inference','improvement_primary','baseline_inference','frequency_fee_addback','quarter_shadow_diagnostics']
    body+='<p>完整数值：'+ ' · '.join(f'<a href="results/{name}.csv">{name}.csv</a>' for name in csvs)+'</p>'
    body+='<p>审计：<a href="results/analysis_audit.json">统计审计</a>、<a href="results/report_manifest.json">报告文件校验与页数</a>。旧的weight_example.py和weight_liq20_csi300.png保留，15张新图使用中文编号文件名，均可直接打开。</p>'
    book.section('14. 方法附录、证据限制与可复现文件',body)


if __name__=='__main__':main()
