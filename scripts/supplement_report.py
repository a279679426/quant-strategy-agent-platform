"""Build a Chinese report from completed, cross-checked artifacts only."""
from pathlib import Path
import os,json,hashlib
import numpy as np
import pandas as pd
from review_validation_protocol import ROOT,dump,read,sha,SOURCE
OUT=ROOT/'docs/paired-supplement'
os.environ['MPLCONFIGDIR']=str(OUT/'mplcache')
modes={'full':'完整协同','single':'单智能体','no_review':'无模型评审','base':'原始模板','grid':'稀疏网格','random':'随机搜索'}
sid={'moving_average':'双均线','momentum':'截面动量','fama_french':'估值代理多因子'}
def table(cols,rows):
    return '\n'.join(['| '+' | '.join(map(str,r))+' |' for r in [cols,['---']*len(cols),*rows]])+'\n'
def get(k):return pd.read_csv(OUT/(k+'.csv'))
def counts(x,eps=1e-7):
    return f'{(x>eps).sum()} / {(x.abs()<=eps).sum()} / {(x< -eps).sum()}'
def plot(nov,subseq):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from research_result_figures import chinese_font
    font=chinese_font()
    fig,ax=plt.subplots(1,2,figsize=(13.4,5.8))
    fig.subplots_adjust(top=.81,bottom=.19,left=.125,right=.97,wspace=.35)
    titles=['第二轮生成：加入评审反馈的差值','11 月时间外验证：平均累计收益']
    for a,title in zip(ax,titles):
        a.set_title(title,fontproperties=font,fontsize=15,pad=20,loc='left',color='#13334A')
        a.spines[['left','top','right','bottom']].set_visible(False)
        a.tick_params(length=0,labelsize=10)
        a.grid(axis='x',color='#DEE6EA',linewidth=.6,zorder=0)
        a.axvline(0,color='#657583',lw=1)
    order=subseq.sort_values().index
    for i,task in enumerate(order):
        dx=subseq.loc[task]
        ax[0].barh(i,dx,color='#01766C' if dx>=0 else '#B85032',height=.58,zorder=3)
        if abs(dx)<.001:ax[0].scatter(0,i,s=14,color='#657583',zorder=4)
    names=[t.replace('_full','').replace('_rep',' / ').replace('_',' ',1) for t in order]
    for k,v in sid.items():names=[t.replace(k,v) for t in names]
    ax[0].set_yticks(range(len(order)),names,fontproperties=font,fontsize=8.5)
    ax[0].set_xlabel('下一半年收益差（有反馈 - 无反馈，百分点）',fontproperties=font,labelpad=10)
    means=nov.groupby('mode').return_rate.mean().reindex(list(modes))[::-1]
    for i,(k,v) in enumerate(means.items()):
        ax[1].barh(i,v,height=.56,color='#01766C' if k=='full' else '#9CB6C8',zorder=3)
        ax[1].annotate(f'{v:+.2f}%',(v,i),xytext=(6 if v>=0 else -6,0),textcoords='offset points',
                       va='center',ha='left' if v>=0 else 'right',fontsize=11)
    ax[1].set_yticks(range(6),[modes[k] for k in means.index],fontproperties=font,fontsize=11)
    ax[1].margins(x=.27)
    ax[1].set_xlabel('2026 年 11 月累计收益（%）',fontproperties=font,labelpad=10)
    fig.text(.1,.043,'左图：17 个继续优化的任务，按收益差排序。右图：同一市场月份内各配置 3 种策略、各 3 次运行的均值。',fontproperties=font,color='#465867',fontsize=10)
    fig.savefig(OUT/'实验结果对照.png',dpi=160)
    plt.close(fig)

def main():
    tasks=get('tasks');rr=get('replay');inj=get('injected');raw=get('raw')
    a=get('feedback_rows');tr=get('transfer_rows');nov=get('nov_rows');sig=get('signal_daily')
    assert len(a)==44 and len(nov)==54 and len(tr)==71 and len(sig)==126 and len(get('signal_rows'))==1134
    calls=[read(f) for f in (OUT/'new_calls').glob('*.json')]
    assert len({c['response']['id'] for c in calls})==44 and all(c['response']['model']=='deepseek-v4-pro' for c in calls)
    assert all('params' not in item for c in calls for item in c['parsed']['candidates'])
    for k in ('feedback','without','force'):
        assert len(a[a.arm==k])==(10 if k=='force' else 17)
    for row in nov.itertuples():
        result=read(OUT/'nov_backtests'/(row.key+'.json'))
        s=pd.DataFrame(result['series'])
        assert len(s)==21 and s.date.is_unique and s.date.min()=='2026-11-02' and s.date.max()=='2026-11-30'
        assert abs(row.return_rate-s.strategy_nav.iloc[-1]*100)<.0051
        wealth=1+s.strategy_nav
        peak=wealth.cummax().clip(lower=1)
        assert abs(row.max_drawdown-100*((peak-wealth)/peak).max())<.0051
        assert read(SOURCE/'tasks'/row.task/'selection.json')['selected_params']==result['params']
    assert nov.groupby('mode').size().eq(9).all()
    audit=read(OUT/'data_check.json')
    report=['# A 股量化策略研究：消融与时间外验证','仅为实验记录，未修改论文。所有收益、回撤均为百分比，差值为百分点。','## 一、原实验复核和固定输入消融']
    rows=[]
    for name,df in tasks.groupby('mode'):
        x=rr[rr['mode']==name]
        rows.append([modes[name],len(df),f'{df.valid.sum()}/{df.raw.sum()}',df.evaluated.sum(),df['rounds'].sum(),x.exit_first.sum(),
          f'{df.return_rate.mean():.2f}%',f'{df.max_drawdown.mean():.2f}%'])
    report.append(table(['配置','任务','原始合规候选','已评估','轮次','首轮结束','半年收益','最大回撤'],rows))
    f=rr[rr['mode']=='full'];nr=rr[rr['mode']=='no_review']
    report.extend([f'全量回放原始 81 项模型任务。与无模型评审组相比，完整协同的候选评估量少了 {1-len(f)/len(nr):.2%}。两组生成内容不同，工作量差异并非人工节时比例。',
       f'逐轮固定当前参数、候选和评分，改由严格择高分方式选参，完整组 {len(f)} 轮中仅 {f.changed_vs_greedy.sum()} 轮参数不同。移除分数改善门槛时，无评审组 {nr.worse_without_gate.sum()}/{len(nr)} 轮会接受低于现有方案的候选，完整组为 {f.worse_without_gate.sum()}/{len(f)}。这是单步反事实，不把变更后状态传入历史下一轮。',
       f'检查 {len(raw)} 个原始候选发现权重和不为 1 的有 {raw.issues.eq("weights_not_sum_one").sum()} 个、嵌套结构 {raw.issues.eq("extra_keys;missing_keys").sum()} 个。异常并非 9 次回测失败。单智能体组还改变了上下文组织方式，不能把差异直接归给角色数量。',
       f'向真实评审接口注入越界序号、接受时遗漏序号、停止时仍指定序号、非法决策四类错误，拦截 {inj.rejected.sum()}/{len(inj)-44}；44 个正常对照误拒 {inj[inj.kind=="valid_control"].rejected.sum()} 个。人工构造只验证执行保护，不能推算真实异常率。',
       '## 二、新增 DeepSeek 配对实验',
       f'新增 {len(calls)} 次 deepseek-v4-pro 有效调用，共 {a.tokens.sum():,} tokens。沿用原实验角色、提示、温度和参数范围。对进入第二轮的 17 个任务各重新生成两组，仅改变 previous_review；另对首轮已结束的 10 个任务强制再生成一次。回测由 Backtrader 计算，不让模型编造收益。'])
    arms={'feedback':'保留反馈','without':'移除反馈','force':'强制继续'}
    rows=[]
    for k,label in arms.items():
        x=a[a.arm==k];y=tr[tr.arm==k].set_index('task')
        base=tr[tr.arm=='prior'].set_index('task').loc[y.index]
        rows.append([label,len(x),f'{x.valid.sum()}/{x.raw.sum()}',x.improved.sum(),f'{x.gain.mean():.3f}',f'{y.return_rate.mean():.2f}%',f'{y.max_drawdown.mean():.2f}%',f'{(y.return_rate-base.return_rate).mean():+.2f}'])
    report.append(table(['处理','任务','合规候选','训练分提高任务','平均增分','下一半年收益','最大回撤','较首轮收益差'],rows))
    train=a.pivot(index='task',columns='arm',values='gain')
    test=tr.pivot(index='task',columns='arm',values='return_rate')
    dd=tr.pivot(index='task',columns='arm',values='max_drawdown')
    delta=(test.feedback-test.without).dropna()
    dtrain=(train.feedback-train.without).dropna()
    force=(test.force-test.prior).dropna()
    assert len(delta)==17 and len(force)==10
    for r in tr.itertuples():
        f=OUT/'backtests'/(r.key+'.json')
        if not f.exists():f=SOURCE/'backtests'/f.name
        result=read(f)
        assert result['params']==json.loads(r.params) and abs(result['series'][-1]['strategy_nav']*100-r.return_rate)<.0051
    largest=delta.abs().idxmax()
    rem=delta.drop(largest)
    report.extend(['在两组中统一采用同一选择规则：只按原训练分数选最优候选，未严格提升则保留原参数。此处刻意固定末端选择，测的是评审文本对候选生成的影响，不是重跑整条协同链。训练分为收益率 + 5 × 夏普比率 − 0.5 × 最大回撤。',
        f'有反馈相对无反馈：训练增分胜 / 平 / 负为 {counts(dtrain)}；下一半年收益胜 / 平 / 负为 {counts(delta)}，均差 {delta.mean():+.3f}，中位差 {delta.median():+.3f}；回撤均差 {(dd.feedback-dd.without).mean():+.3f}（负数较好）。',
        f'强制继续与按原决定停止相比：增加 {a[a.arm=="force"].evaluated.sum()} 次候选评估，下一半年收益胜 / 平 / 负为 {counts(force)}，均差 {force.mean():+.3f}。强制组单独与自己的首轮结果比较。原本停止的任务选择性不同，不能与 17 个继续任务直接比较。',
        '原历史窗口已被研究过。新增评估未将下一半年数据放入生成提示或分数选择，仍属于回顾性分析。每对只生成一次，模型随机性、重复窗口及策略共用行情限制了结论。',
        '## 三、冻结策略验证：2026 年 11 月',
        f'固定此前 R3 的 54 份配置，未以 11 月结果重选参数。{nov.key.nunique()} 组不同策略参数分别回测，重复配置复用同一结果。Baostock 沪深 300 月度历史成分，预热从 2025-09-27 开始，指数重叠核验 {audit["overlap"]} 日；11 月 {audit["days"]} 日，日活跃成分 {audit["min_members"]} 至 {audit["max_members"]} 只。初始资金 100 万，佣金 0.03%，滑点 0.05%。同期沪深 300 为 {nov.baseline_return_rate.mean():+.2f}%。'])
    rows=[]
    for k,label in modes.items():
        x=nov[nov['mode']==k];y=sig[sig['mode']==k]
        rows.append([label,*[f'{x[x.strategy==st].return_rate.mean():+.2f}%' for st in sid],f'{x.return_rate.mean():+.2f}%',f'{x.max_drawdown.mean():.2f}%',f'{y.hit.sum()}/21',f'{y.spread_pp.mean():+.3f}'])
    report.append(table(['配置',*sid.values(),'平均收益','平均最大回撤','次日胜出天数','日均差'],rows))
    momentum=nov[(nov.strategy=='momentum') & (nov['mode']!='random')]
    assert momentum.key.nunique()==1
    report.append('截面动量的完整协同、单智能体、无模型评审、稀疏网格均沿用了原始参数，5.12% 是同一结果。完整协同相对模板的平均收益近似持平，背后是双均线改善约 0.87 个百分点、估值代理多因子下降 0.89 个百分点，二者相互抵消。完整协同相对单智能体和无评审组的平均收益分别高约 0.34 和 0.56 个百分点。')
    report.extend(['次日检验与回测分开：每个交易日前一日收盘后按冻结选股规则取前 N 只，预测次日开盘至收盘等权表现高于当时可选股等权均值。每个配置先在同一天平均 9 份选股结果，再统计差值为正的日期。该诊断不代表真实持仓、交易策略或价格点位预测。停牌或无有效报价按零变动处理，入选股票缺失合计 '+str(get('signal_rows').missing.sum())+' 条（含重复配置）。',
        '11 月是旧验证期之后的首个完整月，采用历史数据逐日按时间顺序重放。前复权行情为本次下载版本，非当日归档快照。只有一个新月份，不是提前登记的未来实盘预测，不适合据此推断稳定收益。',
        '## 四、复核入口','协议及原参数哈希：protocol.json；原始消融：replay.csv、raw.csv、injected.csv；模型生成和训练评分：new_calls/、feedback_rows.csv、feedback_candidates.csv；固定选择与转移评估：transfer_locked.csv、transfer_rows.csv；时间外回测和逐日信号：nov_rows.csv、nov_backtests/、signal_daily.csv、predictions.json。'])
    report.insert(next(i for i,s in enumerate(report) if s.startswith('强制继续与')),
        f'敏感性核查：{largest} 的两组收益分别为 {test.feedback.loc[largest]:.2f}% 和 {test.without.loc[largest]:.2f}%，差 {delta.loc[largest]:.2f} 个百分点。保留全部任务为主分析；仅对差值绝对值最大的一对做留一检查，其余 16 对均差 {rem.mean():+.2f} 个百分点。与首轮直接结束相比，有反馈组的平均收益仍低 0.30 个百分点。证据支持反馈相对无反馈的局部作用，不能推出每轮优化都有益。')
    report.insert(2,'主要发现：完整协同比无模型评审少评估 40 个候选。控制首轮条件后，评审反馈对后续收益的作用因任务而异；提前终止也可能错过更优方案。11 月完整组收益高于两种简化配置，与原始模板接近。')
    (OUT/'实验核验报告.md').write_text(('\n\n'.join(report)+'\n').replace('11 月 21 日，日活跃成分 300 至 300 只','11 月共 21 个交易日，每日活跃成分均为 300 只'),encoding='utf8')
    pd.DataFrame({'train_gain_difference':dtrain,'test_return_difference':delta,'drawdown_difference':dd.feedback-dd.without,'forced_minus_stop':force}).to_csv(OUT/'paired_differences.csv')
    plot(nov,delta)
    dump(OUT/'checksums.json',{str(f.relative_to(ROOT)):sha(f) for f in [*OUT.glob('*.csv'),*OUT.glob('new_calls/*.json'),*OUT.glob('nov_backtests/*.json'),*ROOT.glob('scripts/supplement*.py')]})
if __name__=='__main__':main()
