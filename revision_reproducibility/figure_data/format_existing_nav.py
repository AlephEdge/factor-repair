"""Format saved NAV curves only. Does not read returns, replay accounts or compound NAV.
python format_existing_nav.py --source /path/to/daily_nav.csv --out /path/to/figure_data
"""
from pathlib import Path
import argparse,json,hashlib,os
import tempfile
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'quantaleph_nav_mpl_cache'))
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
MARKETS=['sp500','nasdaq100','csi300','star50','sse50','csi1000']
TITLES=['S&P 500','Nasdaq 100','CSI 300','STAR 50','SSE 50','CSI 1000']
COLS=['A','B_0.5','M6_q_0.5']
COLORS=['#66717C','#C77D16','#007D8C']
STYLES=[(0,(5,2.1)),(0,(2.3,1.3)),'-']
LABELS=[r'$A$: original factor',r'$B$: quarterly selection',r'$M_6$: momentum repair']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(source,out):
 out.mkdir(parents=True,exist_ok=True)
 saved=pd.read_csv(source)
 d=saved.loc[saved.scope.eq('paper46')&saved.market.isin(MARKETS),['scope','market','valuation_open',*COLS]].copy()
 d.to_csv(out/'existing_nav_selected.csv',index=False)
 audits=[]
 plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral'],'mathtext.fontset':'stix','font.size':9,'axes.titlesize':10,'axes.titleweight':'bold','axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#929BA3','axes.linewidth':.6})
 fig,axes=plt.subplots(3,2,figsize=(7.3,7.0),sharex=True,sharey=True)
 fig.subplots_adjust(left=.09,right=.975,bottom=.075,top=.92,wspace=.12,hspace=.29)
 handles=[Line2D([0],[0],color=c,ls=s,lw=1.7,label=l) for c,s,l in zip(COLORS,STYLES,LABELS)]
 fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.53,.995),ncol=3,frameon=False,handlelength=2.8,columnspacing=2,fontsize=10)
 for i,(market,title,ax) in enumerate(zip(MARKETS,TITLES,axes.flat)):
  q=d[d.market.eq(market)].sort_values('valuation_open')
  assert not q.valuation_open.duplicated().any()
  assert q.valuation_open.iloc[0]=='2022-07-01' and q[COLS].iloc[0].eq(1).all()
  x=pd.to_datetime(q.valuation_open)
  ax.axhline(1,color='#89939C',lw=.75,ls=':',zorder=1)
  ax.grid(axis='y',color='#E4E7EA',lw=.5)
  for j,(col,c,s) in enumerate(zip(COLS,COLORS,STYLES)):
   ax.plot(x,q[col],color=c,ls=s,lw=1.3 if j==2 else 1.15,zorder=3)
   ax.plot(x.iloc[-1],q[col].iloc[-1],marker=['s','^','o'][j],color=c,markersize=3.1,zorder=4)
  ax.set_title(f'({chr(97+i)}) {title}',loc='left',pad=7)
  ax.set_xlim(pd.Timestamp('2022-07-01'),pd.Timestamp('2026-05-28'))
  ax.set_ylim(.4,1.8);ax.set_yticks([.5,.75,1,1.25,1.5,1.75])
  ax.xaxis.set_major_locator(mdates.YearLocator());ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
  ax.tick_params(axis='both',length=3,width=.6)
  if i%2==0:ax.set_ylabel('Net asset value')
  if i>=4:ax.set_xlabel('Valuation date')
  audits.append({'market':market,'saved_points':len(q),'first_valuation':str(q.valuation_open.iloc[0]),'last_valuation':str(q.valuation_open.iloc[-1]),'saved_terminal_NAV':q[COLS].iloc[-1].to_dict()})
 fig.savefig(out/'figure_native_nav.pdf',bbox_inches='tight',pad_inches=.04,metadata={'Title':'Saved nativeA,B,M6 NAVcurves','Subject':'Existingpaper46NAVcolumnsA,B_0.5,M6_q_0.5;formattingonly'})
 fig.savefig(out/'figure_native_nav.png',dpi=220,bbox_inches='tight',pad_inches=.04);plt.close(fig)
 manifest={'source_path':str(source),'source_sha256':sha(source),'selection':{'scope':'paper46','markets':MARKETS,'NAV_columns':COLS,'x_column':'valuation_open'},'transformation':'Select saved NAV columns and plot them unchanged with English labels. No return aggregation, compounding, portfolio replay, or inference.','formatter_sha256':sha(Path(__file__)),'panels':audits}
 (out/'existing_nav_provenance.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print('Formatted the existing NAV values for all six markets; no NAV recalculation.')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.source,a.out)
