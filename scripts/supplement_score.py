"""Score second-round candidates on original training folds, reusing exact cached runs."""
import time,json
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from collections import Counter
import pandas as pd
from supplement_feedback import jobs,core,exp,OUT,CALLS,SOURCE,ROOT,read,dump,sha
from organize_process_evidence import candidate_issues

def init():
    global ds
    ds=core.load_dataset()
    exp.OUT=OUT
    exp.PROTOCOL=read(SOURCE/'protocol.json')

def score_new(j):
    k,sid,p,start,end=j
    m,_,_=exp.cached_backtest(ds,sid,p,start,end)
    return k,m

def prepare(todo):
    for r,p,m,arm,body in todo:
        key=r['task_id']+'_'+arm
        path=CALLS/(key+'.json')
        if not path.exists():continue
        call=read(path)
        assert call['request']==body and call['response']['model']==body['model']
        sid=r['strategy']
        assert call['response']['choices'][0]['finish_reason']=='stop'
        raw=call['parsed'].get('candidates') or []
        invalid=sum(bool(candidate_issues(v,core.PARAM_RANGES[sid],sid)) for v in raw)
        candidates=core.dedupe_candidates([n for v in raw if (n:=core.normalize_candidate(sid,p,v)) is not None])[:4]
        existing=[j['params'] for j in r['candidates'] if j['round_id']==1]
        yield key,dict(task=r['task_id'],arm=arm,strategy=sid,prior=core.objective_score(m),
                       raw=len(raw),invalid=invalid,valid=len(raw)-invalid,evaluated=len(candidates),
                       repeated=sum(n in existing for n in candidates),tokens=call['response']['usage']['total_tokens']),candidates,r['fold'][1:3]

def main():
    proto=read(SOURCE/'protocol.json')
    for f,h in proto['files'].items():
        if f.startswith('backend/'):assert sha(ROOT/f)==h,f
    todo=jobs()
    starttime=time.time()
    metrics={};futures={};known=set();old=0
    with ProcessPoolExecutor(max_workers=4,initializer=init) as pool:
        while time.time()-starttime<7200:
            rows=[];details=[];n=0
            for k,row,candidates,(start,end) in prepare(todo):
                n+=1;ids=[]
                for cand in candidates:
                    key=exp.digest(dict(protocol=proto['fingerprint'],strategy=row['strategy'],params=cand,start=start,end=end,cost=1.0))
                    ids.append(key)
                    if key in known:continue
                    known.add(key)
                    cache=SOURCE/'backtests'/(key+'.json')
                    if cache.exists():
                        data=read(cache)
                        assert data['params']==cand and data['protocol']==proto['fingerprint']
                        metrics[key]=data['metrics'];old+=1
                    else:
                        futures[pool.submit(score_new,(key,row['strategy'],cand,start,end))]=key
                if not all(x in metrics for x in ids):continue
                scores=[core.objective_score(metrics[x]) for x in ids]
                for ix,(x,c) in enumerate(zip(ids,candidates)):
                    details.append(dict(task=row['task'],arm=row['arm'],index=ix,score=scores[ix],prior=row['prior'],
                                        cache_key=x,params=json.dumps(c,sort_keys=True),**metrics[x]))
                row.update(best=max(scores,default=None),gain=max([row['prior']]+scores)-row['prior'],
                           improved=int(any(s>row['prior'] for s in scores)),better_candidates=sum(s>row['prior'] for s in scores))
                rows.append(row)
            status=dict(calls=n,scored=len(rows),unique=len(known),reused=old,pending=len(futures),total=len(todo))
            dump(OUT/'score_status.json',status)
            if rows:
                pd.DataFrame(rows).to_csv(OUT/'feedback_rows.csv',index=False)
                pd.DataFrame(details).to_csv(OUT/'feedback_candidates.csv',index=False)
            if len(rows)==len(todo):
                print(status)
                print(pd.DataFrame(rows).groupby('arm')[['evaluated','valid','improved','gain','repeated','tokens']].sum())
                return
            if futures:
                for f in wait(futures,timeout=10,return_when=FIRST_COMPLETED).done:
                    key,m=f.result()
                    metrics[key]=m
                    del futures[f]
            else:time.sleep(8)
    raise TimeoutError('Incomplete model outputs; inspect score_status.json')
if __name__=='__main__':main()
