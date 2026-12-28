"""Apply the same score rule to both ablated sets. Pick strictly on training data."""
import json,time
from concurrent.futures import ProcessPoolExecutor,as_completed
import pandas as pd
from supplement_score import OUT,SOURCE,read,dump,core,exp,init,score_new,jobs

def main():
    plan=OUT/'transfer_plan.json'
    spec=dict(selection='Keep first-round incumbent unless strictly improved by highest training objective; ties retain earlier candidate.',
             evaluation='Original subsequent semester only; retrospective, not blind. No retuning and no review calls. One common selector isolates generator output.',
             force='Compare forced second round with stopping after round one.')
    if not plan.exists():dump(plan,spec)
    assert read(plan)==spec
    for _ in range(900):
        if (OUT/'score_status.json').exists() and read(OUT/'score_status.json')['scored']==44:break
        time.sleep(6)
    rows=pd.read_csv(OUT/'feedback_rows.csv')
    cand=pd.read_csv(OUT/'feedback_candidates.csv')
    assert len(rows)==44 and (rows.evaluated>=2).all()
    params=[];todo={}
    proto=read(SOURCE/'protocol.json')
    for r,incumbent,metrics,arm,body in jobs():
        applicable=cand[(cand.task==r['task_id'])&(cand.arm==arm)].sort_values('index')
        best=applicable.loc[applicable.score.idxmax()]
        chosen=incumbent if best.score<=core.objective_score(metrics) else json.loads(best.params)
        start,end=r['fold'][3:]
        for name,p in [('prior',incumbent),(arm,chosen)]:
            key=exp.digest(dict(protocol=proto['fingerprint'],strategy=r['strategy'],params=p,start=start,end=end,cost=1.0))
            todo[key]=(key,r['strategy'],p,start,end)
            params.append(dict(task=r['task_id'],strategy=r['strategy'],arm=name,key=key,params=json.dumps(p,sort_keys=True)))
    frame=pd.DataFrame(params).drop_duplicates(['task','arm'])
    assert len(frame)==71
    frame.to_csv(OUT/'transfer_locked.csv',index=False)
    results={};pending=[]
    for key,j in todo.items():
        cache=SOURCE/'backtests'/(key+'.json')
        if cache.exists():
            old=read(cache)
            assert old['params']==j[2] and old['protocol']==proto['fingerprint']
            results[key]=old['metrics']
        else:pending.append(j)
    print('unique, cached, new:',len(todo),len(results),len(pending))
    with ProcessPoolExecutor(max_workers=3,initializer=init) as pool:
        for f in as_completed([pool.submit(score_new,j) for j in pending]):
            key,m=f.result()
            results[key]=m
            dump(OUT/'transfer_status.json',dict(done=len(results),total=len(todo)))
    df=pd.DataFrame([dict(**r,**results[r['key']]) for r in frame.to_dict(orient='records')])
    df.to_csv(OUT/'transfer_rows.csv',index=False)
    print(df.groupby('arm')[['return_rate','sharpe_ratio','max_drawdown']].mean().to_string())
if __name__=='__main__':main()
