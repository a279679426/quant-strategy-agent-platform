"""Conditional ablation on saved first-round states. No test observations in model inputs."""
import sys, json, time, random, threading, copy
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import requests
from review_validation_protocol import SOURCE, dump, read, sha, ROOT
import run_research_completion as exp
from app.services.llm import _safe_json_object
core=exp.core
OUT=ROOT/'docs/paired-supplement'
CALLS=OUT/'new_calls'
STOP=threading.Event()

def jobs():
    todo=[]
    for f in sorted(SOURCE.glob('tasks/R*_full/selection.json')):
        r=read(f);sid=r['strategy'];v=r['reviews'][0]
        first=read(f.parent/'calls'/f'main_{sid}_optimizer_r1.json')
        assert first['source']=='live_api'
        raw=copy.deepcopy(first['request'])
        assert raw['model']=='deepseek-v4-pro'
        rows=[core.CandidateResult(**c) for c in r['candidates'] if c['round_id']==1]
        params,metrics,a=core.apply_candidate_review(r['base_params'],r['base_metrics'],rows,v)
        assert a['applied']==r['selection_audit'][0]['applied']
        lines=raw['messages'][1]['content'].splitlines()
        edit=dict(round=2,current_params=params,current_metrics=metrics,previous_review=v)
        for i,line in enumerate(lines):
            field=line.split('=')[0]
            if field in edit:lines[i]=field+'='+json.dumps(edit.pop(field),ensure_ascii=False)
        assert not edit
        raw['messages'][1]['content']='\n'.join(lines)
        if v['decision']=='optimize':
            truebody=read(f.parent/'calls'/f'main_{sid}_optimizer_r2.json')['request']
            assert raw==truebody,f.name
            todo.append((r,params,metrics,'feedback',raw))
            empty=copy.deepcopy(raw)
            assert lines[-1].startswith('previous_review=')
            empty['messages'][1]['content']='\n'.join(lines[:-1]+['previous_review={}'])
            todo.append((r,params,metrics,'without',empty))
        else:
            todo.append((r,params,metrics,'force',raw))
    assert len(todo)==44
    random.Random(1206).shuffle(todo)
    return todo

def call(job):
    r,p,m,arm,body=job
    key=r['task_id']+'_'+arm
    dest=CALLS/(key+'.json')
    if dest.exists():
        assert read(dest)['request']==body
        return
    if STOP.is_set():return
    llm=core.research_llm
    assert llm.base_url.rstrip('/') in ('https://api.deepseek.com','https://api.deepseek.com/v1') and llm.api_key
    t=time.time()
    response=requests.post(llm.base_url.rstrip('/')+'/chat/completions',json=body,
        headers={'Authorization':'Bearer '+llm.api_key},timeout=(15,240),allow_redirects=False)
    if response.status_code!=200:
        STOP.set()
        raise RuntimeError('DeepSeek HTTP '+str(response.status_code))
    resp=response.json()
    choice=resp['choices'][0]
    parsed=_safe_json_object(choice['message']['content'] or '') or {}
    dump(dest,dict(task=r['task_id'],arm=arm,source='live_api',request=body,response=resp,
                   parsed=parsed,started=t,seconds=time.time()-t))
    if resp['model']!=body['model'] or choice['finish_reason']!='stop' or not parsed:
        STOP.set()
        raise ValueError('Unexpected model or malformed completion: '+key)
    print(key,resp['model'],resp['usage']['total_tokens'],flush=True)

def main():
    todo=jobs()
    read(OUT/'protocol.json')
    print('Validated all archived prompts; total requests',len(todo))
    if '--check' in sys.argv:return
    pending=[j for j in todo if not (CALLS/(j[0]['task_id']+'_'+j[3]+'.json')).exists()]
    if not pending:return
    call(pending[0])
    if '--probe' in sys.argv:return
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(call,j) for j in pending[1:]]
        for f in as_completed(futures):
            try:f.result()
            except Exception:
                STOP.set()
                raise
            saved=list(CALLS.glob('*.json'))
            dump(OUT/'feedback_status.json',dict(saved=len(saved),total=len(todo),tokens=sum(read(p)['response']['usage']['total_tokens'] for p in saved)))
if __name__=='__main__':main()
