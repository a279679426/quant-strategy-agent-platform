"""Separate predictive diagnostic: signal at t close vs t+1 open-to-close cross section."""
from supplement_november import OUT,DATA,START,END,protocol,HS300DatasetBuilder,dump,sha,read
import pandas as pd
import numpy as np
from app.services.backtest import _sanitize_strategy_params
from datetime import datetime,timezone
import time,sys

def choose(history,day,sid,params):
    p=_sanitize_strategy_params(sid,params,history.groupby('stock_code').size().max())
    eligible=day[(day.active_member==1)&(day.volume>0)&(day.close>0)]
    df=eligible[eligible.turnover_rate>=p['min_turnover_rate']].sort_index()
    if sid=='moving_average':
        close=history.pivot(index='date',columns='stock_code',values='close')
        short=close.tail(p['short_window']).mean()
        long=close.tail(p['long_window']).mean()
        ok=(short>long)&(close.tail(p['long_window']).count()==p['long_window'])
        ids=[i for i in df.index if ok.get(i,False)]
    elif sid=='momentum':
        past=history.groupby('stock_code').close.nth(-p['lookback_window']-1)
        past=history.loc[past.index].set_index('stock_code').close
        ids=(df.close/past.reindex(df.index)-1).dropna().sort_values(ascending=False,kind='stable').index.tolist()[:p['top_n']]
    elif sid=='fama_french':
        df=df.dropna(subset=['profitability','book_to_market','total_market_value'])
        score=sum(p[w]*(1-(df[col].rank(method='first',ascending=asc)-1)/len(df)) for w,col,asc in [
          ('quality_weight','profitability',False),('value_weight','book_to_market',False),('size_weight','total_market_value',True)])
        ids=score.sort_values(ascending=False,kind='stable').index.tolist()[:p['top_n']]
    else:raise ValueError(sid)
    return ids[:p['max_positions']],eligible.index.tolist()

def main():
    rec=protocol()
    path=OUT/'signal_plan.json'
    if not path.exists():
        dump(path,dict(time=datetime.now(timezone.utc).isoformat(),signal='Top strategy picks at previous close, not actual portfolio holdings',
             target='Equal-weight mean t+1 open-to-close return above equal-weight eligible universe as of t; no costs, no simulated intraday trading',
             missing='Zero daily return for suspended or missing next quotes; count and report',
             samples='All November trading dates, all 54 frozen specifications. Never treat replicas as independent dates.'))
    if '--plan' in sys.argv:return
    for _ in range(600):
        if (OUT/'data_check.json').exists():break
        time.sleep(6)
    checks=read(OUT/'data_check.json')
    for n,h in checks['files'].items():assert sha(DATA/n)==h
    ds=HS300DatasetBuilder(DATA)._load()
    dates=list(ds.baseline_data.date)
    stock=ds.stock_data.sort_values(['date','stock_code']).reset_index(drop=True)
    stocks=stock.set_index('date')
    preds=[]
    for i,target in enumerate(dates):
        if target<pd.Timestamp(START):continue
        t=dates[i-1]
        hist=stock[stock.date<=t]
        day=hist[hist.date==t].set_index('stock_code')
        assert hist.date.max()<target and t>=pd.Timestamp('2026-10-30')
        # Only observed bars count for a newly listed or suspended stock.
        cache={}
        for r in rec:
            k=(r['strategy'],str(sorted(r['selected_params'].items())))
            if k not in cache:cache[k]=choose(hist,day,*[r['strategy'],r['selected_params']])
            ids,universe=cache[k]
            assert ids and set(ids)<=set(universe)
            preds.append(dict(task=r['task_id'],mode=r['mode'],strategy=r['strategy'],signal=str(t.date()),
                              target=str(target.date()),picks=ids,universe=universe))
    assert len(preds)==54*21
    dump(OUT/'predictions.json',preds)
    scored=[]
    for row in read(OUT/'predictions.json'):
        target=pd.Timestamp(row['target'])
        quotes=stocks.loc[target].set_index('stock_code')
        valid=quotes[(quotes.volume>0)&(quotes.trade_status==1)&(quotes.open>0)]
        ret=100*(valid.close/valid.open-1)
        group=ret.reindex(row.pop('universe'))
        picks=ret.reindex(row.pop('picks'))
        portfolio=picks.fillna(0).mean();benchmark=group.fillna(0).mean()
        scored.append(dict(**row,n=len(picks),missing=int(picks.isna().sum()),missing_universe=int(group.isna().sum()),
                           picks_pct=portfolio,universe_pct=benchmark,spread_pp=portfolio-benchmark,hit=int(portfolio>benchmark)))
    df=pd.DataFrame(scored)
    df.to_csv(OUT/'signal_rows.csv',index=False)
    daily=df.groupby(['mode','target'])['spread_pp'].mean().reset_index()
    daily['hit']=(daily.spread_pp>0).astype(int)
    daily.to_csv(OUT/'signal_daily.csv',index=False)
    print(daily.groupby('mode').agg(days=('target','size'),hits=('hit','sum'),spread=('spread_pp','mean')))
    print('missing',df.missing.sum())
if __name__=='__main__':main()
