"""Bounded, cached model-assisted evidence audit, never human ground truth."""
from __future__ import annotations
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import requests
from review_validation_protocol import ROOT, OUT, read, dump, freeze, sha
from research_call_budget import CallBudget

sys.path.insert(0, str(ROOT/'backend'))
from app.core.config import Settings

DIRECTORY = OUT/'semantic_judge'
INSTRUCTION = '''你是证据忠实性核查员。A/B方法身份已隐藏。只判断检索产物中声称来自给定文献片段的陈述是否忠实，不评价盈利、篇幅、字段数量或方法优劣。具体历史收益数值并非给定文献内容，标为out_of_scope而非错误；明确提出的推断或参数建议不应当作已被文献证实。区分“降低/避免过拟合风险”与“保证没有过拟合”等绝对化陈述。不能因为A/B字段不同而扣分。只返回JSON：{"A":{"label":"supported|partly_unsupported|unsupported|unclear","issues":[{"artifact_quote":"产物中逐字连续片段","evidence_id":"k1等或none","source_quote":"给定excerpt中逐字连续片段或空字符串","reason":"短理由"}],"out_of_scope":["短说明"]},"B":同结构}。supported表示可核查的文献归因未发现不符，非全文事实正确；partly_unsupported为局部过度归因或实质强化，unsupported为核心文献归因错误，unclear为不足以判断。无问题issues为空；最多每侧3项问题。不得输出总分、胜负或未提供的证据。'''


def validate(result, packet):
    for side in ('A','B'):
        row = result[side]
        assert row['label'] in {'supported','partly_unsupported','unsupported','unclear'}
        assert isinstance(row['issues'], list) and len(row['issues']) <= 3
        assert isinstance(row['out_of_scope'], list)
        artifact = json.dumps(packet['artifacts'][side], ensure_ascii=False)
        sources = {e['id']: e['excerpt'] for e in packet['provided_evidence']}
        for issue in row['issues']:
            assert issue['artifact_quote'] and issue['artifact_quote'] in artifact, 'Non-verbatim artifact quote'
            assert issue['evidence_id'] in sources or issue['evidence_id'] == 'none'
            if issue['source_quote']:
                assert issue['source_quote'] in sources.get(issue['evidence_id'], ''), 'Non-verbatim source quote'
        if row['label'] == 'supported':
            assert not row['issues']
    return result


def main():
    protocol = freeze()
    DIRECTORY.mkdir(exist_ok=True)
    settings = Settings(_env_file=ROOT/'backend/.env')
    assert settings.deepseek_api_key, 'Configured model key is required'
    budget = CallBudget(DIRECTORY/'budget.sqlite', 150000)
    packets = sorted((OUT/'blinded_packets').glob('*.json'))
    assert len(packets) == 27

    def run(path):
        packet = read(path)
        target = DIRECTORY/path.name
        if target.exists():
            saved = read(target)
            assert saved['packet_sha256'] == sha(path)
            if saved.get('valid'): return saved
            raise RuntimeError('Inspect invalid cached response before any retry')
        if budget.snapshot()['http_attempts'] >= 27:
            raise RuntimeError('Frozen call ceiling reached')
        body = {'model': settings.deepseek_model, 'temperature': 0,
                'thinking': {'type': 'disabled'}, 'max_tokens': 2048,
                'response_format': {'type': 'json_object'},
                'messages': [{'role': 'system', 'content': INSTRUCTION},
                             {'role': 'user', 'content': json.dumps(packet, ensure_ascii=False)}]}
        call_id = budget.reserve(path.stem, body, max_inflight=2)
        saved = {'packet_sha256': sha(path), 'protocol': protocol['fingerprint'],
                 'request': body, 'started_at_utc': datetime.now(timezone.utc).isoformat(),
                 'valid': False, 'call_id': call_id}
        try:
            response = requests.post(settings.deepseek_base_url.rstrip('/')+'/chat/completions',
                headers={'Authorization': 'Bearer '+settings.deepseek_api_key}, json=body, timeout=(20,180))
            response.raise_for_status()
            raw = response.json()
            saved['response'] = raw
            dump(target, saved)
            assert raw['choices'][0]['finish_reason'] == 'stop', 'Truncated output'
            parsed = json.loads(raw['choices'][0]['message']['content'])
            saved['assessment'] = validate(parsed, packet)
            saved['valid'] = True
            budget.finish(call_id, usage=raw.get('usage'), status='completed')
        except Exception as exc:
            saved['error'] = str(exc)
            budget.finish(call_id, usage=saved.get('response',{}).get('usage'),
                          status='invalid_output', halt='Review audit stopped for inspection')
            dump(target, saved)
            raise
        dump(target, saved)
        dump(OUT/'semantic_progress.json', {'stage':'model-assisted audit',
            'completed':len(list(DIRECTORY.glob('*.json'))), 'total':27})
        return saved

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run, packets))
    mapping = {r['packet_id']:r for r in read(OUT/'blinded_mapping_private.json')}
    counts = {'full':{}, 'single':{}}
    for path, result in zip(packets, results):
        for side, row in result['assessment'].items():
            task = mapping[path.stem][side+'_task']
            mode = task.rsplit('_',1)[1]
            counts[mode][row['label']] = counts[mode].get(row['label'],0)+1
    dump(OUT/'semantic_summary.json', {'protocol':protocol['fingerprint'], 'pairs':27,
        'counts':counts, 'budget':budget.snapshot(), 'model':settings.deepseek_model,
        'limitations':['Exploratory model-assisted labels, not human adjudication.',
            'Reviewer and original agents use the same model family; correlated bias remains.',
            'Exact quote validation checks traceability, not correctness of every verdict.',
            'Only retrieval evidence attribution is assessed; no overall research-quality claim.']})
    print(json.dumps(read(OUT/'semantic_summary.json'), ensure_ascii=False))


if __name__ == '__main__':main()
