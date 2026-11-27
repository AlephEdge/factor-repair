#!/usr/bin/env python3
"""Compare the three executed cap10 lines without merging their distinct aims."""
import json
import os
import tempfile
import numpy as np
import pandas as pd
import study_common as c


def main():
    rows=[];native_reference=None
    for line in [1,2,3]:
        out,here=c.folders(line)
        result=here/'results'
        manifest=json.loads((result/'manifest.json').read_text())
        assert manifest['status']=='complete' and manifest['execution_cap']==.1
        assert json.loads((result/'audit.json').read_text())['status']=='passed'
        metrics=pd.read_csv(result/'metrics_mean.csv')
        primary=pd.read_csv(result/'primary_results.csv').set_index('framework')
        native=metrics[metrics.variant=='native'].set_index('framework').sort_index()
        if native_reference is None:native_reference=native
        else:pd.testing.assert_frame_equal(native,native_reference)
        variant=c.C[f'line{line}']['primary']
        for fw in ['B','M6_q']:
            d=metrics[(metrics.framework==fw)&(metrics.variant==variant)].iloc[0]
            b=native.loc[fw]
            p=primary.loc[fw]
            rows.append({'line':line,'study':c.NAMES[line],'framework':fw,'variant':variant,
                         'cagr_pct':d.cagr_pct,'native_cagr_pct':b.cagr_pct,'delta_cagr_pp':d.cagr_pct-b.cagr_pct,
                         'max_drawdown_pct':d.max_drawdown_pct,'native_max_drawdown_pct':b.max_drawdown_pct,
                         'delta_max_drawdown_pp':d.max_drawdown_pct-b.max_drawdown_pct,
                         'annual_cost_pct':d.annual_cost_pct,'native_annual_cost_pct':b.annual_cost_pct,
                         'mean_exposure_pct':d.mean_actual_exposure_pct,
                         'primary_endpoint':p.endpoint,'primary_reference':p.reference,'primary_effect_pp_per_quarter':p.mean_pp,
                         'ci95_low_pp':p.ci95_low_pp,'ci95_high_pp':p.ci95_high_pp,
                         'family_ci_low_pp':p.ci_family_low_pp,'family_ci_high_pp':p.ci_family_high_pp,
                         'positive_markets':p.markets_positive})
    d=pd.DataFrame(rows)
    result=c.HERE/'results'
    d.to_csv(result/'three_line_summary.csv',index=False)
    os.environ.setdefault('MPLCONFIGDIR',tempfile.mkdtemp(prefix='three-lines-mpl-'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    labels={1:'Local IC gate',2:'Trade confirmation',3:'Risk budget'}
    colors={1:'#247fa8',2:'#d26924',3:'#4a985f'}
    for ax,fw in zip(axes,['B','M6_q']):
        b=native_reference.loc[fw]
        ax.scatter(b.max_drawdown_pct,b.cagr_pct,color='black',marker='x',s=70,label='Native')
        for row in d[d.framework==fw].itertuples():
            ax.scatter(row.max_drawdown_pct,row.cagr_pct,color=colors[row.line],s=70,label=labels[row.line])
        ax.set_xlabel('Mean market maximum drawdown (%)')
        ax.set_ylabel('Mean market CAGR (%)')
        ax.set_title(fw)
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.suptitle('Three cap10 research lines: July 2022-March 2026; lower drawdown and higher return preferred')
    fig.tight_layout();fig.savefig(result/'three_line_comparison.png',dpi=160);plt.close(fig)
    (result/'three_line_manifest.json').write_text(json.dumps({'status':'complete','summary_code_sha256':c.sha(__file__),
        'studies':{c.NAMES[line]:c.sha(c.folders(line)[1]/'results/manifest.json') for line in [1,2,3]},
        'cap':.1,'period':[c.C['activation_date'],c.C['evaluation_end']],
        'primary_note':'Lines 1/2 use net return vs native; line3 uses gamma=3 quadratic utility vs fixed exposure.'},indent=2))
    print(d.round(4).to_string(index=False))


if __name__=='__main__':main()
