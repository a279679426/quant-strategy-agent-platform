"""Content-grounded checks and blinded packets from saved model artifacts only."""
from __future__ import annotations
import csv
import hashlib
import json
import math
from pathlib import Path
import re

import pandas as pd

from review_validation_protocol import ROOT, SOURCE, OUT, read, dump, sha, freeze
from organize_process_evidence import candidate_issues, objective, prompt_value, replay

PARAMETER = r'(?:short_window|long_window|lookback_window|top_n|max_positions|rebalance_interval|max_single_weight|min_turnover_rate|stop_loss|take_profit|max_holding_days|quality_weight|value_weight|size_weight)'
INEQUALITY = re.compile(r'\b('+PARAMETER+r')\s*(<=|>=|==|=|<|>|≤|≥)\s*('+PARAMETER+r'|-?\d+(?:\.\d+)?)(%)?')
LABELS = {
    'excess_return_rate': r'超额收益(?:率)?',
    'baseline_return_rate': r'基准收益(?:率)?',
    'return_rate': r'策略收益(?:率)?|(?<!超额)(?<!基准)收益率',
    'max_drawdown': r'最大回撤|(?<!最大)回撤',
    'sharpe_ratio': r'夏普(?:比率)?|Sharpe(?:比率)?',
    'win_rate': r'胜率', 'profit_loss_ratio': r'盈亏比',
    'objective_score': r'综合(?:得分|分数)|(?<!综合)得分',
}
METRIC_LABEL = re.compile('|'.join(f'(?P<{k}>{v})' for k,v in LABELS.items()),re.I)


def leaves(obj):
    if isinstance(obj,dict):
        for v in obj.values():yield from leaves(v)
    elif isinstance(obj,list):
        for v in obj:yield from leaves(v)
    elif isinstance(obj,str):yield obj


def compare(a, op, b):
    return {'<=':a<=b+1e-9,'≤':a<=b+1e-9,'>=':a>=b-1e-9,'≥':a>=b-1e-9,
            '<':a<b-1e-9,'>':a>b+1e-9,'=':abs(a-b)<1e-9,'==':abs(a-b)<1e-9}[op]


def explicit_constraints(context,allowed,selected):
    risk=context.get('risk',{})
    scope=risk.get('hard_constraints',[]) if isinstance(risk,dict) else []
    results=[]
    for statement in leaves(scope):
        for m in INEQUALITY.finditer(statement):
            key,op,rhs,percent=m.groups()
            if key not in allowed:continue
            # Keep normative inequalities only, excluding descriptions of current values,
            # examples of forbidden values, and the last term of a sum equation.
            if op in {'=','=='}:continue
            prefix=statement[:m.start()]
            if re.search(r'violated:|当前|不在|(?:例如|如)',prefix,re.I):continue
            if re.search(r'\+\s*$',prefix):continue
            field=rhs in allowed
            if not field:
                rhs=float(rhs)
                if percent and key in {'max_single_weight','stop_loss','take_profit','quality_weight','value_weight','size_weight'}:rhs/=100
            values=allowed[rhs] if field else [rhs]
            feasible=any(compare(float(a),op,float(b)) for a in allowed[key] for b in values)
            actual=compare(float(selected[key]),op,float(selected[rhs] if field else rhs))
            results.append({'statement':statement,'expression':m.group(0),'field':key,'operator':op,
                            'rhs':rhs,'feasible_in_declared_grid':feasible,'selected_satisfies':actual,
                            'interpretation':'Model-generated hard constraint, not an independently specified user requirement'})
    return results


def numeric_claims(review,incumbent,candidates):
    available={}
    all_metrics=[incumbent]+[c['train_metrics'] for c in candidates]
    for key in LABELS:
        available[key]=[objective(m) if key=='objective_score' else float(m[key]) for m in all_metrics if key=='objective_score' or key in m]
    results=[]
    for group in ['summary','strengths','weaknesses']:
        for statement in leaves(review.get(group,[])):
            labels=list(METRIC_LABEL.finditer(statement))
            for i,m in enumerate(labels):
                field=m.lastgroup
                end=labels[i+1].start() if i+1<len(labels) else len(statement)
                segment=statement[m.end():end]
                segment=re.split(r'[，,。；;\n]',segment,maxsplit=1)[0][:70]
                # Bind numbers locally, never cross a metric label or consume its minus sign.
                # Comparisons (e.g. below 50%) and approximate values are not exact assertions.
                rate=field in {'return_rate','baseline_return_rate','excess_return_rate','max_drawdown','win_rate'}
                unit=r'\s*%' if rate else r'(?![\d.%])'
                preceding=re.search(r'(?<![A-Za-z0-9选.])([-−]?\d+(?:\.\d+)?)'+(r'\s*%' if rate else '')+r'的$',statement[:m.start()])
                direct=re.match(r'^\s*(?:(?:仍为|转正为|约为|达到|仅为|为|是|由|从|仅|升至|降至|提升至|提高至|仍)\s*)?([-−]?\d+(?:\.\d+)?)'+unit,segment)
                values=[]
                if preceding:values.append(float(preceding[1].replace('−','-')))
                elif direct:
                    # A leading comparison number is a threshold rather than an observation.
                    rest=segment[direct.end():]
                    if not re.match(r'^\s*(?:以上|以下|左右)',rest):
                        values.append(float(direct[1].replace('−','-')))
                    second=re.match(r'^\s*(?:提升至|提高至|转正为|下降至|降低至|降至|升至|至|到)\s*([-−]?\d+(?:\.\d+)?)'+unit,rest)
                    if second:values.append(float(second[1].replace('−','-')))
                for value in values:
                    supported=any(abs(value-v)<=.011 for v in available[field])
                    results.append({'field':field,'asserted_value':value,'supported_by_displayed_metrics':supported,
                                    'available_values':available[field],'quote':statement,
                                    'section':group,'interpretation':'Numeric provenance check only; matching a value does not prove the correct candidate was discussed'})
    return results


def check_tests():
    assert explicit_constraints({'risk':{'hard_constraints':['min_turnover_rate >= 0.6']}},
                                {'min_turnover_rate':[.1,.3,.5]},{'min_turnover_rate':.3})[0]['feasible_in_declared_grid'] is False
    assert explicit_constraints({'risk':{'hard_constraints':['short_window < long_window']}},
                                {'short_window':[5,10],'long_window':[10,20]},{'short_window':5,'long_window':20})[0]['selected_satisfies'] is True
    assert not explicit_constraints({'risk':{'hard_constraints':['quality_weight + value_weight + size_weight = 1.0','当前max_positions=8不在允许范围内']}},
                                    {'size_weight':[.1,.2],'max_positions':[10,20]},{'size_weight':.1,'max_positions':10})
    metrics={'return_rate':5,'max_drawdown':3,'sharpe_ratio':1,'baseline_return_rate':2,'excess_return_rate':3,'win_rate':50,'profit_loss_ratio':1}
    claims=numeric_claims({'summary':'收益率5%，最大回撤99%，夏普比率1'},metrics,[])
    assert [(c['field'],c['supported_by_displayed_metrics']) for c in claims]==[('return_rate',True),('max_drawdown',False),('sharpe_ratio',True)],claims
    assert not numeric_claims({'next_round_focus':'收益率99%'},metrics,[])
    assert not numeric_claims({'summary':'胜率仍低于50%，最大回撤接近9%'},metrics,[])
    assert not numeric_claims({'summary':'最高得分候选1为18.765'},metrics,[])
    assert numeric_claims({'summary':'夏普比率由-0.98提升至1'},metrics,[])[0]['asserted_value']==-.98
    assert numeric_claims({'summary':'收益率5%、3%的最大回撤和1的夏普比率'},metrics,[])[1]['asserted_value']==3
    assert numeric_claims({'summary':'候选rank1的综合得分18.505'},metrics,[])[0]['asserted_value']==18.505
    assert not numeric_claims({'summary':'候选3的夏普比率接近基线'},metrics,[])


def retrieval_evidence(task):
    for p in sorted((SOURCE/'tasks'/task/'calls').glob('*.json')):
        call=read(p)
        if 'parsed' not in call:continue
        data=prompt_value(call,'retrieved_evidence')
        if isinstance(data,list):return data
    raise ValueError('No saved retrieval evidence for '+task)


def main():
    check_tests();spec=freeze();rules=spec['quality_checks'];ranges=read(SOURCE/'protocol.json')['parameter_space']
    records={p.parent.name:read(p) for p in SOURCE.glob('tasks/*/evaluation.json')}
    all_rows=[];claim_rows=[];constraint_rows=[];packets=[]
    for task,r in sorted(records.items()):
        if r['mode'] not in {'full','single'}:continue
        allowed=ranges[r['strategy']]
        calls=[];raw=[]
        for p in sorted((SOURCE/'tasks'/task/'calls').glob('*.json')):
            c=read(p)
            if 'parsed' not in c:continue
            calls.append(c)
            if 'optimizer' in c['stage']:raw+=c['parsed'].get('candidates',[])
        issue_count=sum(bool(candidate_issues(c,allowed,r['strategy'])) for c in raw)
        retained=r['selected_params']==r['base_params']
        final_issues=[] if retained else candidate_issues(r['selected_params'],allowed,r['strategy'])
        # Normalized factor weights may be continuous after rounding; report the applied
        # normalization separately rather than interpreting it as a raw generation error.
        if r['strategy']=='fama_french' and not retained:
            final_issues=[i for i in final_issues if i!='not_allowed_numeric_value']
        cr=explicit_constraints(r['context'],allowed,r['selected_params'])
        for row in cr:constraint_rows.append({'task':task,'mode':r['mode'],**row})
        incumbent=r['base_metrics'];task_claims=[]
        for round_id,review in enumerate(r['reviews'],1):
            candidates=[c for c in r['candidates'] if c['round_id']==round_id]
            new=numeric_claims(review,incumbent,candidates)
            task_claims+=new
            for c in new:claim_rows.append({'task':task,'mode':r['mode'],'round':round_id,**c})
            audit=r['selection_audit'][round_id-1]
            if audit.get('applied'):
                incumbent=next(c['train_metrics'] for c in candidates if c['params']==audit['candidate_params'])
        errs,_=replay(r)
        usage=[c.get('response',{}).get('usage',{}) for c in calls]
        row={'task':task,'mode':r['mode'],'strategy':r['strategy'],'fold':r['fold'][0],'repeat':r['repeat'],
             'raw_candidates':len(raw),'raw_candidate_issues':issue_count,'final_retains_original':retained,
             'final_contract_issues':len(final_issues),'explicit_generated_constraints':len(cr),
             'infeasible_generated_constraints':sum(not c['feasible_in_declared_grid'] for c in cr),
             'selected_violates_generated_constraints':sum(not c['selected_satisfies'] for c in cr),
             'checkable_numeric_claims':len(task_claims),
             'unsupported_numeric_claims':sum(not c['supported_by_displayed_metrics'] for c in task_claims),
             'selection_replay_errors':len(errs),'successful_calls':len(calls),
             'total_tokens':sum(u.get('total_tokens',0) for u in usage),
             'output_tokens':sum(u.get('completion_tokens',0) for u in usage),
             'input_tokens':sum(u.get('prompt_tokens',0) for u in usage)}
        all_rows.append(row)
    assert len(all_rows)==54
    # Blind retrieval-content evaluation does not show mode names, costs, role count,
    # selection outcomes, or evaluation-period returns to the assessor.
    pairs={}
    for row in all_rows:
        base=row['task'].rsplit('_',1)[0];pairs.setdefault(base,{})[row['mode']]=row['task']
    private=[]
    for key,group in sorted(pairs.items()):
        assert set(group)=={'full','single'}
        pseudonym=hashlib.sha256(('quality-blind-1124:'+key).encode()).hexdigest()[:12]
        methods=['full','single']
        if int(pseudonym,16)%2:methods.reverse()
        sides={};evidence=retrieval_evidence(group['full'])
        for side,mode in zip(['A','B'],methods):
            task=group[mode];r=records[task]
            assert retrieval_evidence(task)==evidence
            sides[side]={'retrieval_artifact':r['context']['retrieval']}
        packet={'packet_id':pseudonym,'task':{'strategy':records[group['full']]['strategy'],
                 'screening_period':records[group['full']]['fold'][1:3]},'provided_evidence':evidence,'artifacts':sides,
                'assessment_scope':'Whether retrieval statements are supported by provided evidence; no assessment of profitability or method superiority.'}
        dump(OUT/'blinded_packets'/f'{pseudonym}.json',packet);packets.append(packet)
        private.append({'packet_id':pseudonym,'A_task':group[methods[0]],'B_task':group[methods[1]]})
    assert len(packets)==27
    dump(OUT/'blinded_mapping_private.json',private)
    pd.DataFrame(all_rows).to_csv(OUT/'artifact_quality_tasks.csv',index=False)
    dump(OUT/'numeric_claim_checks.json',claim_rows);dump(OUT/'explicit_constraint_checks.json',constraint_rows)
    groups=[]
    for mode in ['full','single']:
        rows=[r for r in all_rows if r['mode']==mode]
        numeric=sum(r['checkable_numeric_claims'] for r in rows)
        unsupported=sum(r['unsupported_numeric_claims'] for r in rows)
        groups.append({'mode':mode,'tasks':len(rows),
                       'raw_candidates':sum(r['raw_candidates'] for r in rows),
                       'raw_candidate_issues':sum(r['raw_candidate_issues'] for r in rows),
                       'numeric_claims':numeric,'unsupported_numeric_claims':unsupported,
                       'tasks_with_checkable_numeric_claims':sum(r['checkable_numeric_claims']>0 for r in rows),
                       'tasks_with_unsupported_numeric_claims':sum(r['unsupported_numeric_claims']>0 for r in rows),
                       'generated_constraint_checks':sum(r['explicit_generated_constraints'] for r in rows),
                       'tasks_with_explicit_generated_constraints':sum(r['explicit_generated_constraints']>0 for r in rows),
                       'tasks_with_infeasible_generated_constraints':sum(r['infeasible_generated_constraints']>0 for r in rows),
                       'tasks_with_violated_generated_constraints':sum(r['selected_violates_generated_constraints']>0 for r in rows),
                       'successful_calls':sum(r['successful_calls'] for r in rows),
                       'total_tokens':sum(r['total_tokens'] for r in rows),
                       'median_tokens_per_task':float(pd.Series([r['total_tokens'] for r in rows]).median()),
                       'mean_tokens_per_task':sum(r['total_tokens'] for r in rows)/len(rows),
                       'selection_replay_error_tasks':sum(r['selection_replay_errors']>0 for r in rows)})
    dump(OUT/'artifact_quality_summary.json',{'protocol':spec['fingerprint'],'groups':groups,'matched_pairs':27,
        'limitations':['Retrospective operational checks, not a semantic correctness gold standard.',
                       'Only explicit numeric constraints and labelled metric claims can be checked automatically.',
                       'Task/fold repeats share historical data and do not create independent market samples.',
                       'Generated risk constraints may be contradictory or unsupported; they are not user-provided hard requirements.',
                       'Blinded packets require independent review; any later model labels are exploratory, not human labels.'],
        'new_strategy_model_calls':0,'blinded_packets':len(packets)})
    print(json.dumps({'quality_tasks':54,'pairs':27,'groups':groups},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
