"""Frozen R3 parameters, first complete month after the previous extension."""
import sys, socket, hashlib, json
from datetime import datetime, timezone
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from review_validation_protocol import ROOT, SOURCE, sha, dump, read
sys.path.insert(0,str(ROOT/'backend'))
from app.services.hs300_dataset import HS300DatasetBuilder
from app.services.backtest import BacktestEngine

OUT=ROOT/'docs/paired-supplement'
DATA=OUT/'november'
START='2026-11-01'
END='2026-11-30'
WARM='2025-09-27'

def protocol():
    files=sorted(SOURCE.glob('tasks/R3_*/selection.json'))
    assert len(files)==54
    inputs={str(f.relative_to(ROOT)):sha(f) for f in files}
    old=read(ROOT/'docs/review-validation-20261124/protocol.json')
    checks={r['path']:r['sha256'] for r in old['input_files']}
    assert all(checks[p]==h for p,h in inputs.items())
    spec={'window':[START,END], 'warm':WARM,'inputs':inputs,'commission':.0003,'slippage':.0005,
          'engine':sha(ROOT/'backend/app/services/backtest.py'),'dataset':sha(ROOT/'backend/app/services/hs300_dataset.py'),
          'classification':'Retrospective fixed-parameter extension; not a prospective trial',
          'feedback':'17 full continuing tasks; matched new second round calls +/- previous_review; same first-round state. Train metrics only.',
          'termination':'10 exited tasks: force a second generation with archived feedback, compare best available improvement before review.',
          'ablation':'One-step paired replay: same candidates, incumbent and objective; gate, rank, termination, raw contract.'}
    path=OUT/'protocol.json'
    if path.exists():
        assert read(path)['spec']==spec
    else:
        dump(path,{'spec':spec,'recorded_utc':datetime.now(timezone.utc).isoformat()})
    return [read(f) for f in files]

def one(job):
    key,r=job
    dest=OUT/'nov_backtests'/f'{key}.json'
    if not dest.exists():
        ds=HS300DatasetBuilder(DATA)._load()
        metrics,series=BacktestEngine(ds.stock_data,ds.baseline_data,initial_cash=1000000,
             commission=.0003,slippage=.0005,evaluation_start=START,trade_start=START).run(r['strategy'],r['selected_params'])
        assert len(series)==21, len(series)
        dump(dest,dict(strategy=r['strategy'],params=r['selected_params'],series=series,metrics=metrics))
    return key,read(dest)['metrics']

def main():
    records=protocol()
    socket.setdefaulttimeout(30)
    ds=HS300DatasetBuilder(DATA).load_or_build(WARM,END)
    b=ds.baseline_data
    bt=b[b.date>=START]
    assert len(bt)==21 and str(bt.date.max().date())==END and b.date.is_unique
    x=ds.stock_data
    assert not x.duplicated(['date','stock_code']).any()
    assert ds.membership_snapshots.effective_date.max()>=pd.Timestamp('2026-10-01')
    assert x[['open','high','low','close']].gt(0).all().all()
    members=x[x.date>=START].groupby('date').active_member.sum()
    assert len(members)==21 and members.min()>=270
    old=pd.read_csv(ROOT/'docs/review-validation-20261124/data/benchmark_000300.csv',parse_dates=['date'])
    both=b.merge(old,on='date')
    assert len(both)>200 and (both.close_x-both.close_y).abs().max()<.01, 'inconsistent benchmark overlap'
    checks={n:sha(DATA/n) for n in ('prices.csv.gz','benchmark_000300.csv','membership_snapshots.csv')}
    dump(OUT/'data_check.json',dict(files=checks,overlap=len(both),days=len(bt),min_members=int(members.min()),max_members=int(members.max())))
    mapping={};unique={}
    for r in records:
        k=hashlib.sha256(json.dumps([r['strategy'],r['selected_params'],checks,sha(OUT/'protocol.json')],sort_keys=True).encode()).hexdigest()
        mapping[r['task_id']]=k
        unique[k]=r
    print('unique',len(unique),flush=True)
    results={}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for k,m in pool.map(one,unique.items()):
            results[k]=m
            dump(OUT/'nov_status.json',dict(done=len(results),total=len(unique)))
    df=pd.DataFrame([dict(task=r['task_id'],strategy=r['strategy'],mode=r['mode'],repeat=r['repeat'],key=mapping[r['task_id']],
                         **results[mapping[r['task_id']]]) for r in records])
    df.to_csv(OUT/'nov_rows.csv',index=False)
    for keys in [['mode'],['strategy','mode']]:
        s=df.groupby(keys)[['return_rate','max_drawdown','sharpe_ratio','baseline_return_rate']].mean()
        s.to_csv(OUT/('nov_'+'_'.join(keys)+'.csv'))
        print(s.to_string())

if __name__=='__main__':
    main()
