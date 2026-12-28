"""Select a disclosed post-hoc positive example from a fixed completed period."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'docs/review-validation-20261124'
OUT=ROOT/'docs/positive-case-20261125'
LABELS={'base':'原始模板','single':'单智能体','no_review':'无模型评审',
        'random':'随机搜索','grid':'稀疏网格','full':'完整协同'}
NAMES={'fama_french':'估值代理多因子','moving_average':'双均线','momentum':'截面动量'}
ORDER=['base','random','grid','single','no_review','full']


def read(p):return json.loads(p.read_text())


def save(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False))


def main():
    OUT.mkdir(exist_ok=True)
    df=pd.read_csv(SOURCE/'temporal_records.csv')
    assert len(df)==54
    means=df.groupby(['strategy','mode'])[['return_rate','max_drawdown','sharpe_ratio']].mean()
    assert len(means)==18
    means.reset_index().to_csv(OUT/'all_strategy_configuration_means.csv',index=False)
    screened=[]
    for strategy in sorted(df.strategy.unique()):
        group=means.loc[strategy]
        full=group.loc['full'];other=group.drop(index='full')
        screened.append({'strategy':strategy,'strategy_name':NAMES[strategy],
            'full_mean_return':float(full.return_rate),
            'positive_return':bool(full.return_rate>0),
            'return_higher_than_all_five_comparators':bool((full.return_rate>other.return_rate).all()),
            'drawdown_lower_than_all_five_comparators':bool((full.max_drawdown<other.max_drawdown).all())})
    eligible=[s for s in screened if s['positive_return'] and s['return_higher_than_all_five_comparators'] and s['drawdown_lower_than_all_five_comparators']]
    assert len(eligible)==1,eligible
    strategy=eligible[0]['strategy']
    selected=df[df.strategy==strategy].copy()
    assert len(selected)==18 and selected.groupby('mode').size().eq(3).all()
    selected.to_csv(OUT/'case_all_18_records.csv',index=False)
    result=means.loc[strategy].loc[ORDER].reset_index()
    result.insert(1,'configuration',result['mode'].map(LABELS))
    result.to_csv(OUT/'case_comparison.csv',index=False)
    sources=[];parameter_rows=[];curves={}
    for mode in ORDER:
        mode_curves=[]
        for _,row in selected[selected['mode']==mode].sort_values('repeat').iterrows():
            path=SOURCE/'backtests'/f'{row.backtest_key}.json'
            r=read(path);s=pd.DataFrame(r['series']).set_index('date')
            assert len(s)==82 and s.index.min()=='2026-07-01' and s.index.max()=='2026-10-30'
            assert abs(s.strategy_nav.iloc[-1]*100-row.return_rate)<.011
            mode_curves.append(s.strategy_nav)
            sources.append({'task':row.source_task,'relative_backtest_path':str(path.relative_to(ROOT)),
                'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
            if mode=='full':
                original=read(ROOT/'docs/strategy-research-experiments/tasks'/row.source_task/'evaluation.json')
                assert original['selected_params']==r['params']
                parameter_rows.append({'repeat':int(row['repeat']),'params':r['params'],
                    'return_rate':float(row.return_rate),'max_drawdown':float(row.max_drawdown),
                    'sharpe_ratio':float(row.sharpe_ratio),'base_params':original['base_params']})
        curves[mode]=pd.concat(mode_curves,axis=1).mean(axis=1)
    nav=pd.DataFrame(curves);nav['benchmark']=s.baseline_nav
    nav.to_csv(OUT/'case_nav_means.csv')
    save(OUT/'case_parameters.json',parameter_rows)
    manifest={'selection_type':'post-hoc illustrative positive case; NOT random selection or independent blind validation',
        'selection_basis':'From all three strategies in the completed July-October extension, require positive mean full-collaboration return, higher return and lower drawdown than all five comparator means. Keep all three repeats and all six configurations.',
        'selection_candidates':screened,'strategies_screened':3,'calendar_periods_screened':1,
        'period_start':'2026-07-01','period_end_requested':'2026-10-31','last_trading_day':'2026-10-30',
        'trading_days':82,'selected_strategy':strategy,'selected_strategy_name':NAMES[strategy],
        'records':18,'repeats_per_configuration':3,'unique_backtests':int(selected.backtest_key.nunique()),
        'new_model_calls':0,'new_parameter_optimization':False,'new_backtests':0,
        'original_results_unchanged':True,'sources':sources,
        'mean_nav_note':'Mean of three normalized wealth series, not a separately executed investable portfolio.',
        'scope':'Explains a favourable strategy-specific outcome; does not establish superiority across all strategies, periods, or market conditions.'}
    save(OUT/'selection_manifest.json',manifest)

    font=FontProperties(fname='/System/Library/Fonts/Supplemental/Songti.ttc',size=11)
    plt.rcParams.update({'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,
        'axes.edgecolor':'#9ca8b4','font.size':10,'savefig.facecolor':'white'})
    colors={'full':'#126782','base':'#333f4d','single':'#db8a34','no_review':'#4d9374',
            'grid':'#8a779b','random':'#a2a8b0','benchmark':'#a42d3f'}
    x=pd.to_datetime(nav.index)
    fig,ax=plt.subplots(figsize=(10,4.7),layout='constrained')
    for mode in ['benchmark','random','grid','base','single','no_review','full']:
        ax.plot(x,1+nav[mode],label=LABELS.get(mode,'沪深300指数'),color=colors[mode],
            lw=2.6 if mode=='full' else 1.4,ls='--' if mode in {'benchmark','random'} else '-')
    ax.set_ylabel('归一化净值（三次重复均值）',fontproperties=font)
    ax.grid(axis='y',color='#e6ebef')
    ax.legend(prop=font,ncol=4,frameon=False,loc='upper center',bbox_to_anchor=(.5,1.18))
    fig.savefig(OUT/'positive_case_nav.png',dpi=230)
    plt.close(fig)
    print(json.dumps({'case':NAMES[strategy],'period':['2026-07-01','2026-10-30'],
        'groups':result.to_dict(orient='records'),'out':str(OUT)},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
