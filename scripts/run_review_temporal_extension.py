"""Resumable real-data extension; evaluate only the frozen R3 parameters."""
from __future__ import annotations
import concurrent.futures
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import sys
import time

import numpy as np
import pandas as pd

from review_validation_protocol import ROOT, SOURCE, OUT, read, dump, sha, freeze

sys.path.insert(0, str(ROOT/'backend'))
os.chdir(ROOT/'backend')
from app.services.hs300_dataset import HS300DatasetBuilder, HS300Dataset
from app.services.backtest import BacktestEngine

DATA = OUT/'data'
STATUS = OUT/'temporal_progress.json'


def progress(stage, completed=0, total=1, **kwargs):
    dump(STATUS, {'stage': stage, 'completed': completed, 'total': total,
                  'updated_at_utc': datetime.now(timezone.utc).isoformat(), **kwargs})


def history_exposure_audit():
    hits=[]; maximum=None
    for p in sorted(SOURCE.glob('tasks/*/evaluation.json')):
        r=read(p)
        for date in r.get('fold',[])[1:]:
            if isinstance(date,str) and len(date)==10:
                maximum=max(maximum or date,date)
                if date>'2026-06-30': hits.append({'file':str(p.relative_to(ROOT)),'date':date})
    price_ranges=[]
    for p in sorted((ROOT/'backend/data').glob('**/benchmark_000300.csv')):
        d=pd.read_csv(p,usecols=['date'])['date'].dropna()
        price_ranges.append({'path':str(p.relative_to(ROOT)),'start':str(d.min()),'end':str(d.max())})
        if str(d.max())>'2026-06-30':hits.append({'file':str(p.relative_to(ROOT)),'date':str(d.max())})
    result={'original_evaluation_end':maximum,'later_observations_in_original_files':hits,
            'benchmark_file_ranges':price_ranges,
            'scope':'Checks retained experiment artifacts only; absence of a local record is not proof that no human or model had prior knowledge.',
            'classification':'retrospective chronological extension, not prospective blind test'}
    dump(OUT/'history_exposure_audit.json',result)
    return result


def query_with_deadline(fn, seconds=40):
    def alarm(*_):raise TimeoutError('Baostock query deadline')
    old=signal.signal(signal.SIGALRM,alarm);signal.alarm(seconds)
    try:return fn()
    finally:signal.alarm(0);signal.signal(signal.SIGALRM,old)


def build_extension(spec):
    import baostock as bs
    DATA.mkdir(parents=True,exist_ok=True)
    manifest_path=DATA/'manifest.json'
    if manifest_path.exists():
        m=read(manifest_path)
        assert m['protocol']==spec['fingerprint']
        for row in m['files']:assert sha(DATA/row['path'])==row['sha256']
        return HS300DatasetBuilder(DATA)._load()
    socket.setdefaulttimeout(15)
    builder=HS300DatasetBuilder(DATA)
    dates=spec['holdout'];start=dates['start'];end=dates['end']
    warm=(pd.Timestamp(start)-pd.Timedelta(days=dates['warmup_calendar_days'])).strftime('%Y-%m-%d')
    login=query_with_deadline(bs.login,20)
    if login.error_code!='0':raise RuntimeError('Baostock login error '+login.error_code)
    try:
        # Probe availability before downloading hundreds of stock series.
        index_path=DATA/'benchmark_000300.csv'
        if index_path.exists():baseline=pd.read_csv(index_path,parse_dates=['date'])
        else:
            baseline=query_with_deadline(lambda:builder._fetch_index(warm,end))
            baseline.to_csv(index_path,index=False)
        test_dates=baseline.loc[baseline.date>=start,'date']
        if test_dates.empty or test_dates.max()<pd.Timestamp(end)-pd.Timedelta(days=7):
            raise RuntimeError('Requested chronological extension is not fully available; refusing date substitution')
        mempath=DATA/'membership_snapshots.csv'
        if mempath.exists():membership=pd.read_csv(mempath,parse_dates=['effective_date'],dtype={'stock_code':str})
        else:
            old=pd.read_csv(ROOT/'backend/data/hs300_formal_2024_2026/membership_snapshots.csv',parse_dates=['effective_date'],dtype={'stock_code':str})
            first=old.loc[old.effective_date<=warm,'effective_date'].max()
            old=old.loc[(old.effective_date>=first)&(old.effective_date<=pd.Timestamp('2026-06-30'))]
            extra=query_with_deadline(lambda:builder._fetch_membership_snapshots(start,end),100)
            if extra.effective_date.max()<pd.Timestamp('2026-10-01'):raise RuntimeError('New historical membership snapshots not available')
            membership=pd.concat([old,extra]).drop_duplicates(['effective_date','stock_code']).sort_values(['effective_date','stock_code'])
            membership.to_csv(mempath,index=False)
        membership['stock_code']=membership.stock_code.str.zfill(6)
        codes=sorted(membership.stock_code.unique());names=membership.drop_duplicates('stock_code',keep='last').set_index('stock_code').stock_name.to_dict()
        frames=[]
        for i,code in enumerate(codes,1):
            cache=builder.raw_price_dir/f'{code}.csv.gz'
            if cache.exists():frame=pd.read_csv(cache,parse_dates=['date'],dtype={'stock_code':str,'is_st':str})
            else:
                error=None
                for attempt in range(2):
                    try:
                        frame=query_with_deadline(lambda:builder._fetch_stock(code,names[code],warm,end))
                        frame.to_csv(cache,index=False,compression='gzip');error=None;break
                    except Exception as e:
                        error=e
                        if attempt==0:query_with_deadline(builder._reconnect,20)
                if error:raise RuntimeError(f'Download failed for {code}: {type(error).__name__}')
            frame['stock_code']=frame.stock_code.str.zfill(6)
            frame=frame[frame.date.isin(baseline.date)].copy()
            if frame.empty:raise RuntimeError('Empty real observations for '+code)
            frames.append(frame)
            progress('data_download',i,len(codes),stock_code=code)
            if i%25==0 or i==len(codes):print(f'[data] {i}/{len(codes)}',flush=True)
        stock=pd.concat(frames,ignore_index=True)
        stock=builder._attach_membership(stock,membership)
        for col in ['profitability','book_to_market','total_market_value']:
            stock[col]=stock[col].fillna(stock.groupby('date')[col].transform('median'))
        stock=stock.sort_values(['date','stock_code']).reset_index(drop=True)
        if (stock.duplicated(['date','stock_code'])).any():raise RuntimeError('Duplicate stock/date observations')
        if not np.isfinite(stock[['open','high','low','close']].to_numpy()).all():raise RuntimeError('Nonfinite market prices')
        stock.to_csv(DATA/'prices.csv.gz',index=False,compression='gzip')
        m=builder._build_manifest(stock,baseline,membership,warm,end)
        m.update(dataset_id='hs300-review-temporal-extension',protocol=spec['fingerprint'],
                 evaluation_start=start,evaluation_end=end,actual_evaluation_first_date=str(test_dates.min().date()),
                 actual_evaluation_last_date=str(test_dates.max().date()),evaluation_trading_days=len(test_dates),
                 adjustment_vintage='All stock OHLC and factor proxies fetched together in this extension; original price files untouched')
        m['files']=[{'path':n,'sha256':sha(DATA/n)} for n in ['prices.csv.gz','benchmark_000300.csv','membership_snapshots.csv']]
        dump(manifest_path,m)
        return HS300Dataset(stock,baseline,membership,m)
    finally:
        query_with_deadline(bs.logout,10)


def run_one(job):
    spec=read(OUT/'protocol.json');key,record=job
    dest=OUT/'backtests'/f'{key}.json'
    if dest.exists():
        saved=read(dest);assert saved['protocol']==spec['fingerprint'];return key,saved
    dataset=HS300DatasetBuilder(DATA)._load()
    start,end=spec['holdout']['start'],spec['holdout']['end']
    begun=time.monotonic()
    metrics,series=BacktestEngine(dataset.stock_data,dataset.baseline_data,initial_cash=1000000,
                                 commission=.0003,slippage=.0005,evaluation_start=start,trade_start=start).run(record['strategy'],record['selected_params'])
    if not series:raise RuntimeError('Empty extension NAV series')
    result={'protocol':spec['fingerprint'],'strategy':record['strategy'],'params':record['selected_params'],
            'evaluation_start':start,'evaluation_end':end,'metrics':metrics,'series':series,
            'wall_seconds':time.monotonic()-begun,'engine_sha256':sha(ROOT/'backend/app/services/backtest.py')}
    dump(dest,result)
    return key,result


def main():
    spec=freeze();history_exposure_audit();progress('data_prepare')
    dataset=build_extension(spec)
    if dataset.manifest['evaluation_trading_days']<60:raise RuntimeError('Extension has too few observed trading days')
    records=[read(ROOT/p) for p in spec['holdout']['parameter_sources']]
    unique={};mapping={}
    for r in records:
        key=hashlib.sha256(json.dumps({'strategy':r['strategy'],'params':r['selected_params'],'protocol':spec['fingerprint']},sort_keys=True).encode()).hexdigest()
        unique.setdefault(key,r);mapping[r['task_id']]=key
    dump(OUT/'parameter_mapping.json',{'protocol':spec['fingerprint'],'tasks':mapping,'unique_backtests':len(unique),'record_count':len(records)})
    results={};progress('backtests',0,len(unique));print(f'[backtests] {len(unique)} unique / 54 records',flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=spec['resource_budget']['holdout_workers']) as pool:
        future=[pool.submit(run_one,j) for j in unique.items()]
        for f in concurrent.futures.as_completed(future):
            key,result=f.result();results[key]=result
            progress('backtests',len(results),len(unique));print(f'[backtests] {len(results)}/{len(unique)}',flush=True)
    rows=[]
    for r in records:
        result=results[mapping[r['task_id']]]
        rows.append({'source_task':r['task_id'],'mode':r['mode'],'strategy':r['strategy'],'repeat':r['repeat'],
                     'backtest_key':mapping[r['task_id']],**result['metrics']})
    pd.DataFrame(rows).to_csv(OUT/'temporal_records.csv',index=False)
    df=pd.DataFrame(rows)
    mean=df.groupby('mode')[['return_rate','max_drawdown','sharpe_ratio','baseline_return_rate']].mean().reset_index()
    mean.to_csv(OUT/'temporal_group_means.csv',index=False)
    dump(OUT/'temporal_summary.json',{'protocol':spec['fingerprint'],'data_manifest':dataset.manifest,
          'records':len(rows),'unique_backtests':len(unique),'groups':mean.to_dict(orient='records'),
          'interpretation':'Retrospective four-month fixed-parameter extension. Do not mix with half-year means or claim prospective blindness.',
          'new_optimization_model_calls':0})
    progress('complete',len(rows),len(rows));print('[complete] real-data extension saved',flush=True)


if __name__=='__main__':
    try:main()
    except Exception as e:
        progress('failed',error_type=type(e).__name__,error=str(e));raise
