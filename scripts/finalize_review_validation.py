"""Verify supplementary artifacts and prepare descriptive, non-selective summaries."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from review_validation_protocol import ROOT,OUT,read,dump,freeze,sha

sys.path.insert(0,str(ROOT/'backend'))
from app.services.backtest import _nav_metrics


def main():
    protocol=freeze()
    summary=read(OUT/'temporal_summary.json')
    manifest=summary['data_manifest']
    assert manifest['evaluation_trading_days']==82
    mapping=read(OUT/'parameter_mapping.json')
    assert mapping['record_count']==54 and mapping['unique_backtests']==30
    files=sorted((OUT/'backtests').glob('*.json'))
    assert len(files)==30
    for p in files:
        r=read(p);s=pd.DataFrame(r['series'])
        assert len(s)==82 and s.date.is_unique
        assert s.date.min()=='2026-07-01' and s.date.max()=='2026-10-30'
        recomputed=_nav_metrics(s.strategy_nav,s.baseline_nav)
        assert all(abs(recomputed[k]-v)<=.011 for k,v in r['metrics'].items()),p.name
        assert r['engine_sha256']==sha(ROOT/'backend/app/services/backtest.py')
    df=pd.read_csv(OUT/'temporal_records.csv')
    assert len(df)==54 and df.groupby('mode').size().eq(9).all()
    all_group=df.groupby('mode')[['return_rate','max_drawdown','sharpe_ratio']].mean()
    cells=df.groupby(['strategy','mode'])[['return_rate','max_drawdown','sharpe_ratio']].mean()
    full=cells.xs('full',level='mode');base=cells.xs('base',level='mode')
    paired=(full-base).reset_index()
    paired.to_csv(OUT/'temporal_strategy_differences.csv',index=False)

    # Inspect adherence, not whether verdicts favour either method. Quotes can be
    # verbatim while the judgement still violates the assigned assessment scope.
    scope_flags=[]
    for p in sorted((OUT/'semantic_judge').glob('*.json')):
        result=read(p)
        assert result['valid']
        for side,row in result['assessment'].items():
            for issue in row['issues']:
                reason=issue['reason']
                if any(t in reason for t in ['无实质不符','整体忠实','准确概括','可接受','无过度归因','属于超出证据范围']):
                    scope_flags.append({'packet':p.stem,'side':side,'issue':issue,
                        'reason':'Potential scope/label contradiction; needs human adjudication'})
    assert scope_flags, 'Inspect the judge outputs before deciding their admissibility'
    dump(OUT/'semantic_admissibility_audit.json',{
        'fit_for_comparative_semantic_quality_claims':False,
        'scope_adherence_flags':scope_flags,
        'decision':'Do not convert raw model labels into a comparative error rate. No extra judging calls or strategy reruns.',
        'reason':'Some responses put accurate summaries, out-of-scope metrics and explicitly proposed hypotheses into the issue list despite the fixed rubric.',
        'raw_responses_retained':27,'independent_human_adjudication':'not available'})

    font=FontProperties(fname='/System/Library/Fonts/Supplemental/Songti.ttc',size=12)
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,
        'axes.edgecolor':'#9ca8b4','axes.labelcolor':'#243443','font.size':11,
        'axes.unicode_minus':False,'savefig.facecolor':'white'})
    labels=['双均线','截面动量','估值代理多因子']
    ids=['moving_average','momentum','fama_french']
    fig,axes=plt.subplots(1,2,figsize=(10.2,4.4),layout='constrained')
    x=np.arange(3);width=.32
    for ax,metric,title in zip(axes,['return_rate','max_drawdown'],['（a）四个月累计收益（%）','（b）最大回撤（%）']):
        for offset,mode,label,color in [(-width/2,'base','原始模板','#9daab5'),(width/2,'full','完整协同','#215d79')]:
            values=[cells.loc[(i,mode),metric] for i in ids]
            bars=ax.bar(x+offset,values,width,label=label,color=color,zorder=3)
            ax.bar_label(bars,labels=[f'{v:.2f}' for v in values],padding=4,fontsize=10)
        ax.axhline(0,color='#445664',lw=.7)
        ax.set_xticks(x,labels,fontproperties=font)
        ax.set_title(title,fontproperties=font,pad=15)
        ax.grid(axis='y',color='#e5e9ec',zorder=0)
        ax.legend(prop=font,frameon=False,loc='upper left' if metric=='return_rate' else 'upper right')
        ax.set_ylim((-34,17) if metric=='return_rate' else (0,35))
    fig.savefig(OUT/'temporal_comparison.png',dpi=250)
    plt.close(fig)
    quality=read(OUT/'artifact_quality_summary.json')
    judge=read(OUT/'semantic_summary.json')
    result={'protocol':protocol['fingerprint'],'original_evidence_hashes_verified':True,
        'nav_metrics_recomputed':30,'extension_records':54,'evaluation_trading_days':82,
        'full_minus_base':{k:float(all_group.loc['full',k]-all_group.loc['base',k]) for k in all_group.columns},
        'quality_groups':quality['groups'],'semantic_labels_used_as_correctness_gold':False,
        'new_model_calls':judge['budget']['http_attempts'],
        'new_model_tokens':judge['budget']['charged_or_reserved_tokens'],
        'new_strategy_optimization_calls':0,
        'interpretation':'Descriptive retrospective extension, not strict prospective blind validation; unchanged parameters and original results.'}
    dump(OUT/'validation_summary.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
