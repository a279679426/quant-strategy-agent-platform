"""Independent one-step contrasts; never reuse counterfactual state for later rounds."""
from collections import Counter
import pandas as pd
from supplement_feedback import core,OUT,SOURCE,read,dump,ROOT,sha
from organize_process_evidence import candidate_issues,replay

def main():
    old=read(ROOT/'docs/review-validation-20261124/protocol.json')
    checks={r['path']:r['sha256'] for r in old['input_files']}
    records=[];rounds=[];faults=[];raw_rows=[]
    for f in sorted(SOURCE.glob('tasks/*/selection.json')):
        r=read(f)
        if r['mode'] not in ('full','single','no_review'):continue
        assert sha(f)==checks[str(f.relative_to(ROOT))] and not replay(r)[0]
        sid=r['strategy'];allowed=core.PARAM_RANGES[sid]
        task=r['task_id'];mode=r['mode']
        current=r['base_params'];metrics=r['base_metrics']
        valid=0;n=0
        for idx,(v,o) in enumerate(zip(r['reviews'],r['optimizer_outputs']),1):
            path=f.parent/'calls'/f'main_{sid}_optimizer_r{idx}.json'
            raw=read(path)
            assert raw['source']=='live_api' and raw['parsed']['candidates']==o['candidates']
            for ix,c in enumerate(o['candidates']):
                issues=candidate_issues(c,allowed,sid)
                valid+=int(not issues);n+=1
                raw_rows.append(dict(task=task,mode=mode,round=idx,candidate=ix+1,valid=int(not issues),issues=';'.join(issues)))
            rows=[core.CandidateResult(**j) for j in r['candidates'] if j['round_id']==idx]
            ranked=sorted(rows,key=lambda j:-j.score)
            p,m,a=core.apply_candidate_review(current,metrics,rows,v)
            gp,gm,ga=core.apply_candidate_review(current,metrics,rows,{'decision':'optimize','accepted_rank':1})
            assert a['applied']==r['selection_audit'][idx-1]['applied']
            ungated=ranked[v['accepted_rank']-1].score if v['accepted_rank'] is not None else core.objective_score(metrics)
            rounds.append(dict(task=task,mode=mode,strategy=sid,round=idx,decision=v['decision'],
                  prior=core.objective_score(metrics),selected=core.objective_score(m),best=ranked[0].score,
                  greedy=core.objective_score(gm),ungated=ungated,worse_without_gate=int(ungated<core.objective_score(metrics)),
                  changed_vs_greedy=int(p!=gp),replaced=int(a['applied']),exit_first=int(idx==1 and v['decision']!='optimize')))
            if mode=='full':
                # Invalid decisions would flow through an unchecked interface. Test actual execution guard.
                for label,decision,rank in [('out_of_range','accept',len(rows)+1),('missing_rank','accept',None),
                          ('stop_with_rank','stop',1),('invalid_decision','retry',None),('valid_control',v['decision'],v['accepted_rank'])]:
                    try:
                        core.apply_candidate_review(current,metrics,rows,dict(decision=decision,accepted_rank=rank))
                        rejected=0
                    except ValueError:rejected=1
                    faults.append(dict(task=task,round=idx,kind=label,rejected=rejected))
            current,metrics=p,m
        ev=read(f.parent/'evaluation.json')
        records.append(dict(task=task,mode=mode,strategy=sid,raw=n,valid=valid,evaluated=len(r['candidates']),
                            rounds=len(r['reviews']),**ev['test_metrics']))
    assert len(records)==81
    for name,rows in [('raw',raw_rows),('replay',rounds),('tasks',records),('injected',faults)]:
        df=pd.DataFrame(rows)
        df.to_csv(OUT/(name+'.csv'),index=False)
        if name=='replay':print(df.groupby('mode')[['worse_without_gate','changed_vs_greedy','exit_first','replaced']].sum().to_string())
        if name=='tasks':
            print(df.groupby('mode')[['raw','valid','evaluated','rounds']].sum().to_string())
            print(df.groupby('mode')[['return_rate','max_drawdown','sharpe_ratio']].mean().to_string())
        if name=='injected':print(df.groupby('kind').rejected.agg(['sum','count']))
if __name__=='__main__':main()
